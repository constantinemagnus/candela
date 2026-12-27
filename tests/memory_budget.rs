//! Measures the heap that decoding really takes against its `DecodeLimits`.
//!
//! For every format, the tests look for the smallest ceiling that a decode
//! accepts, which is what its checks count. The measured peak must fit into it.
//! That count includes conversion scratch for the worst case, which can hide a
//! buffer that nobody counted. So the peak must also fit into the buffers that
//! the test names, up to less than one byte per pixel.
//!
//! Decoders use as many threads as the ceiling allows, and only one under the
//! smallest. So files whose shape makes such buffers large are also decoded under
//! larger ceilings (`assert_ceilings_hold`).
//!
//! The allocator sees only Rust allocations, so the pictures inside of `dav1d`
//! and `libheif` do not count here. `docs/INVARIANTS.md` leaves out the memory
//! of a codec as well.

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use tiff::encoder::Compression;
use xl_view::decode::{
    AnimationStream, DecodeError, DecodeLimits, GainMapStatus, decode_file, decode_file_preview,
    decode_memory,
};

const KIB: usize = 1024;
const MIB: usize = 1024 * KIB;

/// Allocations whose size does not depend on the file, such as small tables.
const FIXED: usize = 32 * KIB;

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
    /// The file, if the decode owns it until the end.
    file: usize,
    /// What is read from the disk before a decode can be refused. It must be free
    /// before the peak, so it does not count there.
    read: usize,
    /// Pixels before their conversion, and other named buffers beside the result.
    buffers: usize,
    /// Rust allocations of the codec that the ceiling does not cover.
    codec: usize,
}

impl Budget {
    /// Everything without a name. A conversion thread takes 16 KiB and converts
    /// at least 65,536 pixels, which is a quarter of a byte per pixel.
    const fn unnamed(self) -> usize {
        self.pixels / 4 + FIXED
    }
}

/// Checks the peak of a decode under the smallest ceiling that it accepts, and
/// that a smaller one refuses it before the result is allocated.
fn assert_fits(measuring: &Measuring, name: &str, budget: Budget, decode: Decode<'_>) {
    // Neither a buffer with one byte per pixel nor one of 256 KiB may pass as
    // unnamed. Only the memory of a codec can hide one.
    assert!(budget.unnamed() < budget.pixels, "{name}");
    assert!(
        budget.unnamed() < 256 * KIB || budget.codec > 0,
        "{name}: use a smaller image"
    );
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
    let early = budget.file + budget.read + result / 2;
    assert!(peak < early, "{name}: refused after {peak} bytes");
}

/// Checks the peak of a decode under the smallest ceiling that it accepts, and
/// under larger ones. `beside` are the file and the codec, which no ceiling covers.
fn assert_ceilings_hold(measuring: &Measuring, name: &str, beside: usize, decode: Decode<'_>) {
    decode(ceiling(512 * MIB)).expect(name);
    let mut bytes = tightest_ceilings(name, decode).accepted;
    for _ in 0..6 {
        let (decoded, peak) = peak_of(measuring, || decode(ceiling(bytes)));
        decoded.expect(name);
        let allowed = bytes + beside + FIXED;
        assert!(
            peak <= allowed,
            "{name}: {peak} bytes with a ceiling of {bytes}"
        );
        bytes += bytes / 2;
    }
}

fn assert_image_fits(measuring: &Measuring, name: &str, file: &[u8], budget: Budget) {
    // The test owns the file, so only the decode's own buffers count.
    assert_fits(measuring, name, budget, &|limits| {
        let image = decode_memory(file, limits)?;
        let (width, height) = image.store.dimensions();
        assert_eq!(width as usize * height as usize, budget.pixels, "{name}");
        Ok(image.memory_cost_bytes)
    });
}

fn image_bytes(file: &[u8], limits: DecodeLimits) -> Result<usize, DecodeError> {
    decode_memory(file, limits).map(|image| image.memory_cost_bytes)
}

fn preview_bytes(path: &Path, limits: DecodeLimits) -> Result<usize, DecodeError> {
    decode_file_preview(path, limits, THUMBNAIL)
        .map(|preview| size_of_val(preview.pixels.as_slice()))
}

/// Plays an animation twice and returns the bytes of a frame.
fn animation_bytes(file: &[u8], frames: usize, limits: DecodeLimits) -> Result<usize, DecodeError> {
    let stream = AnimationStream::open_memory(file.to_vec(), limits)?;
    let mut stream = stream.expect("an animation");
    let mut bytes = 0;
    for _ in 0..2 {
        let mut played = 0;
        while let Some(frame) = stream.next_frame()? {
            bytes = frame.memory_bytes();
            played += 1;
        }
        assert_eq!(played, frames);
        stream.rewind()?;
    }
    Ok(bytes)
}

/// What a decode of `path` reads: the file, in chunks.
fn read_bytes(path: &Path) -> usize {
    const READ_CHUNK: usize = 64 * KIB;
    usize::try_from(path.metadata().unwrap().len()).unwrap() + READ_CHUNK
}

/// The bytes per pixel in `budget` are those of the decoded pixels and of the
/// strips of the converted image. In small images, the strips are all of it.
fn assert_preview_fits(measuring: &Measuring, name: &str, path: &Path, mut budget: Budget) {
    budget.read = read_bytes(path);
    assert_fits(measuring, name, budget, &|limits| {
        preview_bytes(path, limits)
    });
}

fn assert_animation_fits(measuring: &Measuring, name: &str, file: &[u8], mut budget: Budget) {
    budget.file = file.len();
    assert_fits(measuring, name, budget, &|limits| {
        let bytes = animation_bytes(file, 3, limits)?;
        assert_eq!(bytes, budget.pixels * 8, "{name}");
        Ok(bytes)
    });
}

const WIDTH: u32 = 512;
const HEIGHT: u32 = 384;
/// Of most images made here and of the `gradient` fixtures.
const SIZE: (u32, u32) = (WIDTH, HEIGHT);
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
fn samples(count: usize) -> Vec<u8> {
    (0..u32::try_from(count).unwrap())
        .map(|index| ((index / 97) ^ (index.wrapping_mul(0x9E37_79B1) >> 30)).to_le_bytes()[0])
        .collect()
}

fn png(
    (width, height): (u32, u32),
    color: png::ColorType,
    depth: png::BitDepth,
    frames: u32,
) -> Vec<u8> {
    let mut file = Vec::new();
    let mut encoder = png::Encoder::new(&mut file, width, height);
    encoder.set_color(color);
    encoder.set_depth(depth);
    if frames > 1 {
        encoder.set_animated(frames, 0).unwrap();
        // Needs a copy of the canvas.
        encoder.set_dispose_op(png::DisposeOp::Previous).unwrap();
        encoder.set_blend_op(png::BlendOp::Over).unwrap();
    }
    let mut writer = encoder.write_header().unwrap();
    let pixels = width as usize * height as usize;
    let data = samples(pixels * color.samples() * depth as usize / 8);
    for _ in 0..frames {
        writer.write_image_data(&data).unwrap();
    }
    writer.finish().unwrap();
    file
}

/// Frames of these widths, each of which needs a copy of what it covers.
fn gif(widths: &[u16]) -> Vec<u8> {
    let (width, height) = (WIDTH.try_into().unwrap(), HEIGHT.try_into().unwrap());
    let palette: Vec<u8> = (0..=u8::MAX).flat_map(|v| [v, 255 - v, v / 2]).collect();
    let mut file = Vec::new();
    let mut encoder = gif::Encoder::new(&mut file, width, height, &palette).unwrap();
    for &width in widths {
        let data = samples(usize::from(width) * usize::from(height));
        let mut frame = gif::Frame::from_indexed_pixels(width, height, data, None);
        frame.dispose = gif::DisposalMethod::Previous;
        encoder.write_frame(&frame).unwrap();
    }
    drop(encoder);
    file
}

fn webp() -> Vec<u8> {
    let mut file = Vec::new();
    image_webp::WebPEncoder::new(&mut file)
        .encode(
            &samples(PIXELS * 4),
            WIDTH,
            HEIGHT,
            image_webp::ColorType::Rgba8,
        )
        .unwrap();
    file
}

fn tiff((width, height): (u32, u32), compression: Compression, rows_per_strip: u32) -> Vec<u8> {
    let mut file = Cursor::new(Vec::new());
    let encoder = tiff::encoder::TiffEncoder::new(&mut file).unwrap();
    let mut encoder = encoder.with_compression(compression);
    let mut image = encoder
        .new_image::<tiff::encoder::colortype::RGB8>(width, height)
        .unwrap();
    image.rows_per_strip(rows_per_strip).unwrap();
    let data = samples(width as usize * height as usize * 3);
    image.write_data(&data).unwrap();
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
    let file = png(SIZE, png::ColorType::Rgb, png::BitDepth::Eight, 1);
    assert_image_fits(&measuring, "8-bit PNG", &file, bytes_per_pixel(3));

    let file = png(SIZE, png::ColorType::Rgba, png::BitDepth::Sixteen, 1);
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
    assert_image_fits(
        &measuring,
        "TIFF",
        &tiff(SIZE, Compression::Lzw, 16),
        bytes_per_pixel(3),
    );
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
    assert_image_fits(&measuring, "GIF", &gif(&[512]), bytes_per_pixel(4));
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
    let png = png(SIZE, png::ColorType::Rgb, png::BitDepth::Eight, 1);
    let tiff = tiff(SIZE, Compression::Lzw, 16);
    for (name, path, buffers) in [
        ("PNG", write_file("preview.png", &png), 3 + 6),
        ("TIFF", write_file("preview.tiff", &tiff), 3 + 6),
        ("WebP", write_file("preview.webp", &webp()), 4 + 8),
        ("GIF", write_file("preview.gif", &gif(&[512])), 4 + 8),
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
        assert_animation_fits(&measuring, name, &png(SIZE, rgba, depth, 3), budget);
    }
    // The canvas and its copy have 8 bytes per pixel, and a frame has indices.
    // The copy grows, but only by a little.
    let budget = bytes_per_pixel(2 * 8 + 1);
    assert_animation_fits(&measuring, "GIF", &gif(&[500, 512, 512]), budget);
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

/// Memory use peaks in the conversion, and these files are as large as their
/// pixels. So this fails if one is still in memory then.
#[test]
fn files_are_freed_before_the_conversion() {
    let measuring = start_measuring();
    let mut ppm = b"P6 512 384 255\n".to_vec();
    ppm.extend(samples(PIXELS * 3));
    let tiff = tiff(SIZE, Compression::Uncompressed, 16);
    for (name, path) in [
        ("PPM", write_file("freed.ppm", &ppm)),
        ("TIFF", write_file("freed.tiff", &tiff)),
    ] {
        let mut budget = bytes_per_pixel(3);
        budget.read = read_bytes(&path);
        assert!(budget.read > PIXELS * 3);
        assert_fits(&measuring, name, budget, &|limits| {
            decode_file(&path, limits).map(|image| image.memory_cost_bytes)
        });
        assert_preview_fits(&measuring, name, &path, bytes_per_pixel(3 + 6));
    }
}

/// `png` keeps several rows, and here a row is the whole image.
#[test]
fn previews_of_a_very_wide_png_count_the_rows_of_the_codec() {
    let measuring = start_measuring();
    let size = (262_144, 1);
    let file = png(size, png::ColorType::Rgba, png::BitDepth::Sixteen, 1);
    let path = write_file("wide.png", &file);
    assert_ceilings_hold(&measuring, "wide PNG", file.len(), &|limits| {
        preview_bytes(&path, limits)
    });
}

/// Each thread that composites a frame has buffers for a row, and here a frame has
/// only four.
#[test]
fn short_apngs_count_the_row_buffers_of_each_thread() {
    let measuring = start_measuring();
    let size = (65_536, 4);
    let file = png(size, png::ColorType::Rgba, png::BitDepth::Sixteen, 2);
    // `png` keeps about as many rows itself.
    let codec = 65_536 * 4 * 8;
    assert_ceilings_hold(&measuring, "short APNG", file.len() + codec, &|limits| {
        animation_bytes(&file, 2, limits)
    });
}

/// A color profile makes each thread take 2 MiB to convert a frame.
#[test]
fn gifs_with_a_profile_count_the_memory_of_each_thread() {
    let measuring = start_measuring();
    let mut file = gif(&[500, 512, 512]);
    let mut extension = b"\x21\xff\x0bICCRGBG1012".to_vec();
    for block in color_profile(0).chunks(255) {
        extension.push(u8::try_from(block.len()).unwrap());
        extension.extend(block);
    }
    extension.push(0);
    // After the header and the palette.
    let start = 13 + 256 * 3;
    file.splice(start..start, extension);
    assert_ceilings_hold(&measuring, "GIF with a profile", file.len(), &|limits| {
        animation_bytes(&file, 3, limits)
    });
}

/// Opaque images need no alpha buffers, so only this one counts them.
///
/// The image is 16384 x 16. Its groups of 256 x 16 pixels keep the buffers of
/// `jxl` smaller than those of the conversion, which takes 65,536 pixels at once.
#[test]
fn jxl_animations_count_the_alpha_of_each_thread() {
    let measuring = start_measuring();
    let file = fixture("gradient-long-alpha.jxl");
    let codec = 512 * KIB + rayon::current_num_threads() * 48 * KIB;
    let beside = file.len() + codec;
    assert_ceilings_hold(&measuring, "JPEG XL with alpha", beside, &|limits| {
        animation_bytes(&file, 1, limits)
    });
}

/// Every thread has a decoder with tables of all strips. With 100,000 strips,
/// about eight decoders outweigh what is counted for the image.
#[test]
fn tiffs_with_many_strips_count_the_tables_of_each_thread() {
    let measuring = start_measuring();
    let file = tiff((4, 100_000), Compression::Uncompressed, 1);
    assert_ceilings_hold(&measuring, "TIFF with many strips", 0, &|limits| {
        image_bytes(&file, limits)
    });
}

/// Display P3, padded to `length` bytes if it is shorter.
fn color_profile(length: usize) -> Vec<u8> {
    let mut profile = moxcms::ColorProfile::new_display_p3().encode().unwrap();
    profile.resize(length.max(profile.len()), 0);
    let length = u32::try_from(profile.len()).unwrap();
    profile[..4].copy_from_slice(&length.to_be_bytes());
    profile
}

/// A box of an AVIF file.
fn avif_box(kind: [u8; 4], body: &[u8]) -> Vec<u8> {
    let length = u32::try_from(body.len() + 8).unwrap();
    [&length.to_be_bytes(), &kind[..], body].concat()
}

fn avif_full_box(kind: [u8; 4], version: u8, body: &[u8]) -> Vec<u8> {
    avif_box(kind, &[&[version, 0, 0, 0], body].concat())
}

/// An image of 4 x 4 pixels with a profile. With `alternate`, it also has a gain
/// map whose HDR image has that profile.
fn avif_with_profiles(profile: &[u8], alternate: Option<&[u8]>) -> Vec<u8> {
    const PICTURE: &[u8] = &[
        18, 0, 10, 8, 56, 4, 125, 180, 4, 52, 6, 64, 50, 9, 16, 0, 0, 0, 15, 248, 142, 171, 73,
    ];
    const GAIN_MAP: &[u8] = &[
        18, 0, 10, 5, 24, 4, 125, 181, 64, 50, 8, 16, 0, 0, 24, 222, 162, 149, 80,
    ];
    let color = |profile: &[u8]| avif_box(*b"colr", &[b"prof", profile].concat());
    // Each item has a type, data, and its properties, counted from 1.
    let mut items: Vec<(&[u8; 4], Vec<u8>, &[u8])> = vec![(b"av01", PICTURE.to_vec(), &[1, 2])];
    let mut properties = avif_full_box(*b"ispe", 0, &[0, 0, 0, 4, 0, 0, 0, 4]);
    properties.extend(color(profile));
    let mut references = Vec::new();
    if let Some(alternate) = alternate {
        properties.extend(color(alternate));
        // Up to two stops, as ISO 21496-1 fractions.
        let mut metadata = vec![0, 0, 0, 0, 0, 0x40];
        for value in [0_u32, 1, 2, 1, 0, 1, 2, 1, 1, 1, 0, 1, 0, 1] {
            metadata.extend(value.to_be_bytes());
        }
        items.push((b"av01", GAIN_MAP.to_vec(), &[1]));
        items.push((b"tmap", metadata, &[1, 3]));
        let inputs = avif_box(*b"dimg", &[0, 3, 0, 2, 0, 1, 0, 2]);
        references.extend(avif_full_box(*b"iref", 0, &inputs));
        let group = [0, 0, 0, 9, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 1];
        references.extend(avif_box(*b"grpl", &avif_full_box(*b"altr", 0, &group)));
    }

    let count = u8::try_from(items.len()).unwrap();
    let mut types = vec![0, count];
    let mut locations = vec![0x44, 0, 0, count];
    let mut associations = vec![0, 0, 0, count];
    let mut data = Vec::new();
    for (id, (kind, item, properties)) in (1_u8..).zip(items) {
        let entry = [&[0, id, 0, 0], &kind[..], &[0]].concat();
        types.extend(avif_full_box(*b"infe", 2, &entry));
        locations.extend([0, id, 0, 1, 0, 0, 0, 1]);
        for value in [data.len(), item.len()] {
            locations.extend(u32::try_from(value).unwrap().to_be_bytes());
        }
        data.extend(item);
        associations.extend([0, id, u8::try_from(properties.len()).unwrap()]);
        associations.extend(properties);
    }
    let properties = [
        avif_box(*b"ipco", &properties),
        avif_full_box(*b"ipma", 0, &associations),
    ];
    let meta = [
        avif_full_box(*b"pitm", 0, &[0, 1]),
        avif_full_box(*b"iinf", 0, &types),
        avif_full_box(*b"iloc", 1, &locations),
        avif_box(*b"iprp", &properties.concat()),
        references,
        avif_box(*b"idat", &data),
    ];
    let brands = avif_box(*b"ftyp", b"avif\0\0\0\0mif1miafavif");
    [brands, avif_full_box(*b"meta", 0, &meta.concat())].concat()
}

/// The profiles are far larger than the image, so that each copy counts.
#[test]
fn avif_images_count_every_copy_of_a_profile() {
    let measuring = start_measuring();
    let file = avif_with_profiles(&color_profile(600 * KIB), None);
    assert_ceilings_hold(&measuring, "AVIF with a profile", 0, &|limits| {
        image_bytes(&file, limits)
    });

    for (name, length) in [
        ("AVIF with a large alternate profile", 0),
        ("AVIF with two large profiles", 600 * KIB),
    ] {
        let alternate = color_profile(800 * KIB);
        let file = avif_with_profiles(&color_profile(length), Some(&alternate));
        drop(alternate);
        let image = decode_memory(&file, ceiling(512 * MIB)).unwrap();
        assert!(matches!(
            image.gain_map,
            Some(GainMapStatus::Applied { .. })
        ));
        drop(image);
        assert_ceilings_hold(&measuring, name, 0, &|limits| image_bytes(&file, limits));
    }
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
    let mut gif = gif(&[512]);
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
