//! Measures the heap that decoding really takes against its `DecodeLimits`.
//!
//! For every format, the tests look for the smallest ceiling that a decode
//! accepts, which is what its checks count. The measured peak must fit into it.
//! That count includes conversion scratch for the worst case, which can hide a
//! buffer that nobody counted. So the peak must also fit into the buffers that
//! the test names, up to less than one byte per pixel.
//!
//! The allocator sees only Rust allocations, so the pictures inside of `dav1d`
//! and `libheif` do not count here. `docs/INVARIANTS.md` leaves out the memory
//! of a codec as well.

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use xl_view::decode::{
    AnimationStream, DecodeError, DecodeLimits, decode_file_preview, decode_memory,
};

const KIB: usize = 1024;
const MIB: usize = 1024 * KIB;

/// Bytes that are allocated now, by all threads.
static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
/// The most that `LIVE_BYTES` reached since the last reset.
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);
/// The tests share the counters of their process, so one of them runs at a time.
static MEASURE_LOCK: Mutex<()> = Mutex::new(());

struct CountingAllocator;

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

/// The default `realloc` allocates, copies and frees. So a buffer that grows
/// counts with both of its copies, the most that any allocator needs.
#[allow(unsafe_code)] // The only way to see every allocation.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: The caller keeps the contract of `alloc`, which is that of `System`.
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            let live = LIVE_BYTES.fetch_add(layout.size(), Ordering::SeqCst) + layout.size();
            PEAK_BYTES.fetch_max(live, Ordering::SeqCst);
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: `alloc` got this pointer from `System` for the same layout.
        unsafe { System.dealloc(pointer, layout) };
        LIVE_BYTES.fetch_sub(layout.size(), Ordering::SeqCst);
    }
}

type Measuring = MutexGuard<'static, ()>;

/// INVARIANT: Every test takes this before it makes its files, and so drops it
/// after them. Otherwise, they would count in the measurement of another test
/// that runs in parallel.
fn start_measuring() -> Measuring {
    // A failed test must not fail the others.
    MEASURE_LOCK.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Runs `work` and returns the most heap that was allocated during it, beyond
/// what was there before.
fn peak_of<T>(_measuring: &Measuring, work: impl FnOnce() -> T) -> (T, usize) {
    let baseline = LIVE_BYTES.load(Ordering::SeqCst);
    PEAK_BYTES.store(baseline, Ordering::SeqCst);
    let result = work();
    let peak = PEAK_BYTES.load(Ordering::SeqCst);
    (result, peak.saturating_sub(baseline))
}

const fn ceiling(memory_ceiling_bytes: usize) -> DecodeLimits {
    DecodeLimits {
        memory_ceiling_bytes,
    }
}

fn is_limit_error(error: &DecodeError) -> bool {
    matches!(
        error,
        DecodeError::OutputMemoryLimit { .. } | DecodeError::DecoderMemoryLimit { .. }
    )
}

/// Decodes a file and returns the bytes of the result.
type Decode<'a> = &'a dyn Fn(DecodeLimits) -> Result<usize, DecodeError>;

struct Ceilings {
    /// Too small for the decode.
    refused: usize,
    /// The next larger one, or one that is at most a sixteenth larger if the
    /// errors do not tell how much is needed.
    accepted: usize,
}

fn tightest_ceilings(name: &str, decode: Decode<'_>) -> Ceilings {
    let mut refused = 0;
    let mut next = 64 * KIB;
    loop {
        match decode(ceiling(next)) {
            Ok(_) => {
                return Ceilings {
                    refused,
                    accepted: next,
                };
            }
            Err(DecodeError::OutputMemoryLimit { required, .. }) => {
                let required = usize::try_from(required).unwrap();
                assert!(required > next, "{name}: {required} bytes fit into {next}");
                refused = required - 1;
                next = required;
            }
            Err(DecodeError::DecoderMemoryLimit { .. }) => {
                refused = next;
                next += next / 16;
            }
            Err(error) => panic!("{name} with {next} bytes: {error}"),
        }
    }
}

/// What a decode may hold at once.
#[derive(Clone, Copy, Default)]
struct Budget {
    /// Of the image, which bounds everything that has no name here.
    pixels: usize,
    /// The file, if the decode reads or owns it.
    file: usize,
    /// Pixels before their conversion, and other named buffers beside the result.
    buffers: usize,
    /// Rust allocations of the codec that the ceiling does not cover.
    codec: usize,
}

impl Budget {
    /// Everything without a name. A conversion thread takes 16 KiB and converts
    /// at least 65,536 pixels, which is a quarter of a byte per pixel. The rest
    /// does not depend on the size of the image.
    const fn unnamed(self) -> usize {
        self.pixels / 4 + 32 * KIB
    }
}

/// Checks the peak of a decode under the smallest ceiling that it accepts, and
/// that a smaller one refuses it before the result is allocated.
fn assert_fits(measuring: &Measuring, name: &str, budget: Budget, decode: Decode<'_>) {
    // A buffer with one byte per pixel must not pass as unnamed.
    assert!(budget.unnamed() < budget.pixels, "{name}");
    // The first decode also makes what the process keeps, such as threads.
    let result = decode(ceiling(512 * MIB)).expect(name);
    let Ceilings { refused, accepted } = tightest_ceilings(name, decode);

    let (decoded, peak) = peak_of(measuring, || decode(ceiling(accepted)));
    assert_eq!(decoded.expect(name), result, "{name}");
    assert!(peak >= result, "{name}: {peak} bytes hold {result}");
    let checked = accepted + budget.file + budget.codec;
    assert!(peak <= checked, "{name}: {peak} bytes, {checked} checked");
    let named = result + budget.file + budget.buffers + budget.codec + budget.unnamed();
    assert!(peak <= named, "{name}: {peak} bytes, {named} named");

    let (error, peak) = peak_of(measuring, || decode(ceiling(refused)));
    let error = error.expect_err(name);
    assert!(is_limit_error(&error), "{name}: {error}");
    let early = budget.file + result / 2;
    assert!(peak < early, "{name}: refused after {peak} bytes");
}

fn assert_image_fits(measuring: &Measuring, name: &str, file: &[u8], budget: Budget) {
    // The test owns the file, so only the decode's own buffers count.
    assert_eq!(budget.file, 0, "{name}");
    assert_fits(measuring, name, budget, &|limits| {
        let image = decode_memory(file, limits)?;
        let (width, height) = image.store.dimensions();
        assert_eq!(width as usize * height as usize, budget.pixels, "{name}");
        Ok(image.memory_cost_bytes)
    });
}

/// The bytes per pixel in `budget` are those of the decoded pixels and of the
/// strips of the converted image. In small images, the strips are all of it.
fn assert_preview_fits(measuring: &Measuring, name: &str, path: &Path, mut budget: Budget) {
    const READ_CHUNK: usize = 64 * KIB;
    let length = usize::try_from(path.metadata().unwrap().len()).unwrap();
    budget.file = length + READ_CHUNK;
    assert_fits(measuring, name, budget, &|limits| {
        let preview = decode_file_preview(path, limits, THUMBNAIL)?;
        Ok(size_of_val(preview.pixels.as_slice()))
    });
}

/// Plays all three frames twice.
fn assert_animation_fits(measuring: &Measuring, name: &str, file: &[u8], mut budget: Budget) {
    budget.file = file.len();
    assert_fits(measuring, name, budget, &|limits| {
        let stream = AnimationStream::open_memory(file.to_vec(), limits)?;
        let mut stream = stream.expect("an animation");
        let mut frame_bytes = Vec::with_capacity(6);
        for _ in 0..2 {
            while let Some(frame) = stream.next_frame()? {
                frame_bytes.push(frame.memory_bytes());
            }
            stream.rewind()?;
        }
        assert_eq!(frame_bytes, [budget.pixels * 8; 6], "{name}");
        Ok(frame_bytes[0])
    });
}

const WIDTH: u32 = 512;
const HEIGHT: u32 = 384;
/// Of the images made here and of the `gradient` fixtures.
const PIXELS: usize = WIDTH as usize * HEIGHT as usize;
/// The linear value of every 16-bit code.
const U16_TABLE: usize = 256 * KIB;
const THUMBNAIL: (u32, u32) = (160, 120);
/// `zone-plate.jpg`.
const JPEG_PIXELS: usize = 320 * 224;

/// For an image of `PIXELS`.
fn bytes_per_pixel(buffers: usize) -> Budget {
    Budget {
        pixels: PIXELS,
        buffers: PIXELS * buffers,
        ..Budget::default()
    }
}

/// Cargo's folder for the files of integration tests.
fn write_file(name: &str, file: &[u8]) -> PathBuf {
    let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("memory-budget-{name}"));
    std::fs::write(&path, file).unwrap();
    path
}

fn fixture_path(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(fixture_path(name)).unwrap()
}

/// Runs and noise, so that every codec has something to do.
fn samples(bytes_per_pixel: usize) -> Vec<u8> {
    (0..u32::try_from(PIXELS * bytes_per_pixel).unwrap())
        .map(|index| ((index / 97) ^ (index.wrapping_mul(0x9E37_79B1) >> 30)).to_le_bytes()[0])
        .collect()
}

fn png(color: png::ColorType, depth: png::BitDepth, frames: u32) -> Vec<u8> {
    let mut file = Vec::new();
    let mut encoder = png::Encoder::new(&mut file, WIDTH, HEIGHT);
    encoder.set_color(color);
    encoder.set_depth(depth);
    if frames > 1 {
        encoder.set_animated(frames, 0).unwrap();
        // Needs a copy of the canvas.
        encoder.set_dispose_op(png::DisposeOp::Previous).unwrap();
        encoder.set_blend_op(png::BlendOp::Over).unwrap();
    }
    let mut writer = encoder.write_header().unwrap();
    let bytes_per_pixel = color.samples() * depth as usize / 8;
    for _ in 0..frames {
        writer.write_image_data(&samples(bytes_per_pixel)).unwrap();
    }
    writer.finish().unwrap();
    file
}

fn gif(frames: usize) -> Vec<u8> {
    let (width, height) = (WIDTH.try_into().unwrap(), HEIGHT.try_into().unwrap());
    let palette: Vec<u8> = (0..=u8::MAX).flat_map(|v| [v, 255 - v, v / 2]).collect();
    let mut file = Vec::new();
    let mut encoder = gif::Encoder::new(&mut file, width, height, &palette).unwrap();
    for _ in 0..frames {
        let mut frame = gif::Frame::from_indexed_pixels(width, height, samples(1), None);
        frame.dispose = gif::DisposalMethod::Previous;
        encoder.write_frame(&frame).unwrap();
    }
    drop(encoder);
    file
}

fn webp() -> Vec<u8> {
    let mut file = Vec::new();
    image_webp::WebPEncoder::new(&mut file)
        .encode(&samples(4), WIDTH, HEIGHT, image_webp::ColorType::Rgba8)
        .unwrap();
    file
}

fn tiff() -> Vec<u8> {
    use tiff::encoder::{Compression, TiffEncoder, colortype::RGB8};

    let mut file = Cursor::new(Vec::new());
    let encoder = TiffEncoder::new(&mut file).unwrap();
    let mut encoder = encoder.with_compression(Compression::Lzw);
    let mut image = encoder.new_image::<RGB8>(WIDTH, HEIGHT).unwrap();
    image.rows_per_strip(16).unwrap();
    image.write_data(&samples(3)).unwrap();
    file.into_inner()
}

/// `convert` picks the type of the samples.
fn exr<T: exr::prelude::IntoSample>(convert: impl Fn(f32) -> T + Sync) -> Vec<u8> {
    use exr::prelude::{
        Encoding, Image, Layer, LayerAttributes, SpecificChannels, Vec2, WritableImage,
    };

    let channels = SpecificChannels::rgb(|Vec2(x, y): Vec2<usize>| {
        let value = f32::from(u16::try_from(x ^ y).unwrap()) / 128.0;
        (convert(value), convert(value / 2.0), convert(0.25))
    });
    let mut file = Vec::new();
    Image::from_layer(Layer::new(
        (WIDTH as usize, HEIGHT as usize),
        LayerAttributes::named("main"),
        Encoding::SMALL_LOSSLESS,
        channels,
    ))
    .write()
    .to_buffered(Cursor::new(&mut file))
    .unwrap();
    file
}

#[test]
fn png_images_fit_their_budget() {
    let measuring = start_measuring();
    let file = png(png::ColorType::Rgb, png::BitDepth::Eight, 1);
    assert_image_fits(&measuring, "8-bit PNG", &file, bytes_per_pixel(3));

    let file = png(png::ColorType::Rgba, png::BitDepth::Sixteen, 1);
    let mut budget = bytes_per_pixel(8);
    budget.buffers += U16_TABLE;
    assert_image_fits(&measuring, "16-bit PNG", &file, budget);
}

#[test]
fn jpeg_images_fit_their_budget() {
    let measuring = start_measuring();
    let budget = Budget {
        pixels: JPEG_PIXELS,
        buffers: JPEG_PIXELS * 3,
        ..Budget::default()
    };
    assert_image_fits(&measuring, "JPEG", &fixture("zone-plate.jpg"), budget);
}

#[test]
fn tiff_images_fit_their_budget() {
    let measuring = start_measuring();
    assert_image_fits(&measuring, "TIFF", &tiff(), bytes_per_pixel(3));
}

#[test]
fn exr_images_fit_their_budget() {
    let measuring = start_measuring();
    let file = exr(|value| value);
    assert_image_fits(&measuring, "32-bit EXR", &file, bytes_per_pixel(12));

    // Halves are decoded into the image. Beside it are the three copies of a
    // block of 16 rows that `exr` takes.
    let file = exr(half::f16::from_f32);
    let mut budget = bytes_per_pixel(0);
    budget.buffers = WIDTH as usize * 16 * 6 * 3;
    assert_image_fits(&measuring, "16-bit EXR", &file, budget);
}

#[test]
fn webp_images_fit_their_budget() {
    let measuring = start_measuring();
    assert_image_fits(&measuring, "WebP", &webp(), bytes_per_pixel(4));
}

#[test]
fn gif_images_fit_their_budget() {
    let measuring = start_measuring();
    assert_image_fits(&measuring, "GIF", &gif(1), bytes_per_pixel(4));
}

#[test]
fn avif_images_fit_their_budget() {
    let measuring = start_measuring();
    let file = fixture("gradient.avif");
    assert_image_fits(&measuring, "AVIF", &file, bytes_per_pixel(3));
}

#[cfg(feature = "heic")]
#[test]
fn heic_images_fit_their_budget() {
    let measuring = start_measuring();
    let file = fixture("gradient.heic");
    assert_image_fits(&measuring, "HEIC", &file, bytes_per_pixel(3));
}

/// `jxl` writes into the image. Its own buffers grow with the number of threads
/// up to one per group of 256 x 256 pixels.
#[test]
fn jxl_images_fit_their_budget() {
    let measuring = start_measuring();
    let pixels = 1_024 * 1_024;
    let budget = Budget {
        pixels,
        codec: pixels * 16,
        ..Budget::default()
    };
    let file = fixture("jxl/pattern-srgb.jxl");
    assert_image_fits(&measuring, "JPEG XL", &file, budget);
}

/// An SVG is drawn as large as the ceiling allows, so there is no smallest one.
#[test]
fn svg_images_shrink_to_fit_their_budget() {
    let measuring = start_measuring();
    let file = br##"<svg xmlns="http://www.w3.org/2000/svg" width="512" height="384">
        <rect width="300" height="200" fill="#c83"/>
        <circle cx="300" cy="200" r="150" fill="#38c" opacity="0.5"/></svg>"##;
    let decode = |bytes: usize| {
        peak_of(&measuring, || {
            let image = decode_memory(file, ceiling(bytes))?;
            let (width, height) = image.store.dimensions();
            Ok((width as usize * height as usize, image.memory_cost_bytes))
        })
    };
    decode(512 * MIB).0.expect("SVG");

    let mut largest = 0;
    for mib in [4, 16, 64] {
        let (image, peak) = decode(mib * MIB);
        let (pixels, result): (usize, usize) = image.expect("SVG");
        assert!(pixels > largest, "{pixels} pixels in {mib} MiB");
        largest = pixels;
        assert!(peak <= mib * MIB, "{peak} bytes in {mib} MiB");
        let budget = Budget {
            pixels,
            ..Budget::default()
        };
        let named = result + pixels * 4 + budget.unnamed();
        assert!(peak <= named, "{peak} bytes, {named} named");
    }

    let (error, _) = decode(KIB);
    let error: DecodeError = error.expect_err("1 KiB");
    assert!(is_limit_error(&error), "{error}");
}

#[test]
fn previews_fit_their_budget() {
    let measuring = start_measuring();
    let png = png(png::ColorType::Rgb, png::BitDepth::Eight, 1);
    for (name, path, buffers) in [
        ("PNG", write_file("preview.png", &png), 3 + 6),
        ("TIFF", write_file("preview.tiff", &tiff()), 3 + 6),
        ("WebP", write_file("preview.webp", &webp()), 4 + 8),
        ("GIF", write_file("preview.gif", &gif(1)), 4 + 8),
        ("AVIF", fixture_path("gradient.avif"), 3 + 6),
        #[cfg(feature = "heic")]
        ("HEIC", fixture_path("gradient.heic"), 3 + 6),
    ] {
        assert_preview_fits(&measuring, name, &path, bytes_per_pixel(buffers));
    }
    let budget = Budget {
        pixels: JPEG_PIXELS,
        buffers: JPEG_PIXELS * (3 + 6),
        ..Budget::default()
    };
    assert_preview_fits(&measuring, "JPEG", &fixture_path("zone-plate.jpg"), budget);
}

/// The strips of a large image are only a part of it.
#[test]
fn previews_never_hold_the_whole_image() {
    let measuring = start_measuring();
    let (width, height) = (4_096, 2_048);
    let pixels = 4_096 * 2_048;
    let mut file = Vec::new();
    let encoder = png::Encoder::new(&mut file, width, height);
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&vec![90; pixels]).unwrap();
    writer.finish().unwrap();
    let path = write_file("large.png", &file);

    let (preview, peak) = peak_of(&measuring, || {
        decode_file_preview(&path, ceiling(512 * MIB), THUMBNAIL)
    });
    let result = size_of_val(preview.expect("PNG").pixels.as_slice());
    let whole = pixels * 6;
    // Up to 18 threads hold a strip each.
    assert!(peak < result + pixels + whole / 4, "{peak} bytes");
}

#[test]
fn animations_fit_their_budget() {
    let measuring = start_measuring();
    let rgba = png::ColorType::Rgba;
    // The canvas and its copy have 16 bytes per pixel, and a frame 4 or 8.
    for (name, depth, buffers) in [
        ("8-bit APNG", png::BitDepth::Eight, 2 * 16 + 4),
        ("16-bit APNG", png::BitDepth::Sixteen, 2 * 16 + 8),
    ] {
        let mut budget = bytes_per_pixel(buffers);
        budget.buffers += U16_TABLE;
        assert_animation_fits(&measuring, name, &png(rgba, depth, 3), budget);
    }
    // The canvas and its copy have 8 bytes per pixel, and a frame has indices.
    let budget = bytes_per_pixel(2 * 8 + 1);
    assert_animation_fits(&measuring, "GIF", &gif(3), budget);
    // The canvas has 4 bytes per pixel, and a frame 3.
    let file = fixture("gradient-animation.webp");
    assert_animation_fits(&measuring, "WebP", &file, bytes_per_pixel(4 + 3));
    let file = fixture("gradient-animation.avif");
    assert_animation_fits(&measuring, "AVIF", &file, bytes_per_pixel(3));
    // Candela holds the decoded frame while it packs the result. `jxl` alone
    // takes 31 bytes per pixel on one thread and more on several.
    let file = fixture("gradient-animation.jxl");
    let mut budget = bytes_per_pixel(8);
    budget.codec = PIXELS * 64;
    assert_animation_fits(&measuring, "JPEG XL", &file, budget);
}

/// A few bytes can declare an image of any size.
#[test]
fn huge_images_are_refused_before_they_are_allocated() {
    // Codecs reject much larger ones on their own.
    const SIDE: u32 = 16_000;
    let measuring = start_measuring();
    let mut png = Vec::new();
    let encoder = png::Encoder::new(&mut png, SIDE, SIDE);
    let mut writer = encoder.write_header().unwrap();
    writer.write_chunk(png::chunk::IDAT, &[]).unwrap();
    drop(writer);
    let mut jpeg = fixture("zone-plate.jpg");
    let frame = jpeg.windows(2).position(|marker| marker == [0xFF, 0xC2]);
    jpeg[frame.unwrap() + 5..][..4].copy_from_slice(&[0x3E, 0x80, 0x3E, 0x80]);
    let mut gif = gif(1);
    gif[6..10].copy_from_slice(&[0x80, 0x3E, 0x80, 0x3E]);
    let mut qoi = b"qoif".to_vec();
    qoi.extend([SIDE; 2].map(u32::to_be_bytes).as_flattened());
    qoi.extend([3, 0, 0, 0, 0, 0, 0, 0, 0, 1]);
    let ppm = b"P6 16000 16000 255\n".to_vec();

    for (name, file) in [
        ("PNG", png),
        ("JPEG", jpeg),
        ("GIF", gif),
        ("QOI", qoi),
        ("PPM", ppm),
    ] {
        let (image, peak) = peak_of(&measuring, || decode_memory(&file, ceiling(256 * MIB)));
        let error = image.expect_err(name);
        assert!(is_limit_error(&error), "{name}: {error}");
        assert!(peak < 256 * KIB, "{name}: refused after {peak} bytes");
    }
}
