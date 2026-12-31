//! Measures the heap that decoding really takes against its `DecodeLimits`.
//!
//! For every format except JPEG XR, the tests look for the smallest ceiling that
//! a decode accepts, which is what its checks count. The measured peak must fit
//! into it. That count includes conversion scratch for the worst case, which can
//! hide a buffer that nobody counted. So the peak must also fit into the buffers
//! that the test names, up to less than one byte per pixel. An SVG has no smallest
//! ceiling, so its size is compared instead. Of JPEG XR, whose codec allocates in Rust,
//! only the copy of the profile is measured.
//!
//! Decoders use as many threads as the ceiling allows, and only one under the
//! smallest. So files whose shape makes such buffers large are also decoded under
//! larger ceilings (`assert_ceilings_hold`). Where the number of threads decides what
//! a test finds, it brings its own (`thread_pool`).
//!
//! The allocator sees only Rust allocations, so the pictures inside of `dav1d`
//! and `libheif` do not count here. `docs/INVARIANTS.md` leaves out the memory
//! of a codec as well.

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

use jxl::api::{Event, JxlDecoder, JxlDecoderOptions, JxlPixelFormat};
use tiff::encoder::Compression;
use xl_view::decode::{
    AnimationFrame, AnimationStream, DecodeError, DecodeLimits, DecodedImage, GainMapSkipReason,
    GainMapStatus, SourceColorEncoding, decode_file, decode_file_preview, decode_memory,
};

const KIB: usize = 1024;
const MIB: usize = 1024 * KIB;

/// Allocations whose size does not depend on the file, such as small tables.
const FIXED: usize = 32 * KIB;

/// Bytes that are allocated now, by all threads.
static LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
/// The most that `LIVE_BYTES` reached since the last reset.
static PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);
/// Allocations of at least `LARGE_ALLOCATION` since the process started.
static LARGE_ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);
/// In the tests that count them, only the profile of `animation-large-icc.jxl` and the type of an
/// auxiliary image are as large.
const LARGE_ALLOCATION: usize = 800 * KIB;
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
            if layout.size() >= LARGE_ALLOCATION {
                LARGE_ALLOCATIONS.fetch_add(1, Ordering::SeqCst);
            }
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
    let measuring = MEASURE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    // Starting the thread pool takes about 12 KiB per thread. In the first measurement,
    // this would look like memory for the image.
    rayon::broadcast(|_| ());
    measuring
}

/// Decoders in it use as many threads on any machine.
fn thread_pool(threads: usize) -> rayon::ThreadPool {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads);
    pool.build().unwrap()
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

/// The smallest ceiling that a decode accepts.
///
/// An error can name more than that, because a preview is checked in two ways and
/// reports only one of them. So a smaller ceiling is always tried.
fn tightest_ceiling(name: &str, decode: Decode<'_>) -> usize {
    let mut refused = 0;
    let mut next = 64 * KIB;
    let mut accepted = loop {
        match decode(ceiling(next)) {
            Ok(_) => break next,
            Err(DecodeError::OutputMemoryLimit { required, .. }) => {
                let required = usize::try_from(required).unwrap();
                assert!(required > next, "{name}: {required} bytes fit into {next}");
                refused = next;
                next = required;
            }
            Err(DecodeError::DecoderMemoryLimit { .. }) => {
                refused = next;
                next += next / 16;
            }
            Err(error) => panic!("{name} with {next} bytes: {error}"),
        }
    };
    let mut probe = accepted - 1;
    while probe > refused {
        match decode(ceiling(probe)) {
            Ok(_) => accepted = probe,
            Err(error) => {
                assert!(is_limit_error(&error), "{name} with {probe} bytes: {error}");
                refused = probe;
            }
        }
        probe = usize::midpoint(refused, accepted);
    }
    accepted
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
    let accepted = tightest_ceiling(name, decode);

    let (decoded, peak) = peak_of(measuring, || decode(ceiling(accepted)));
    assert_eq!(decoded.expect(name), result, "{name}");
    assert!(peak >= result, "{name}: {peak} bytes hold {result}");
    let checked = accepted + budget.file + budget.codec;
    assert!(peak <= checked, "{name}: {peak} bytes, {checked} checked");
    let named = result + budget.file + budget.buffers + budget.codec + budget.unnamed();
    assert!(peak <= named, "{name}: {peak} bytes, {named} named");

    let (error, peak) = peak_of(measuring, || decode(ceiling(accepted - 1)));
    let error = error.expect_err(name);
    assert!(is_limit_error(&error), "{name}: {error}");
    let early = budget.file + budget.read + result / 2;
    assert!(peak < early, "{name}: refused after {peak} bytes");
}

/// Checks the peak of a decode under the smallest ceiling that it accepts, under
/// larger ones, and under the next smaller one, which refuses it. `beside` are the
/// file and the codec, which no ceiling covers.
fn assert_ceilings_hold(measuring: &Measuring, name: &str, beside: usize, decode: Decode<'_>) {
    decode(ceiling(512 * MIB)).expect(name);
    let accepted = tightest_ceiling(name, decode);
    assert_refused_within(measuring, name, beside, accepted - 1, decode);
    assert_peaks_fit(measuring, name, beside, larger_ceilings(accepted), decode);
}

/// Like [`assert_ceilings_hold`], and also under ceilings far below the smallest accepted
/// one. A codec that copies parts of the file goes beyond those.
fn assert_all_ceilings_hold(measuring: &Measuring, name: &str, beside: usize, decode: Decode<'_>) {
    decode(ceiling(512 * MIB)).expect(name);
    let accepted = tightest_ceiling(name, decode);
    assert_refusals_hold(measuring, name, beside, accepted, 24, decode);
    assert_peaks_fit(measuring, name, beside, larger_ceilings(accepted), decode);
}

/// Checks ceilings below the smallest accepted one, down to one of so many `steps`. A check
/// that comes too late shows only where the file already takes more than the ceiling.
fn assert_refusals_hold(
    measuring: &Measuring,
    name: &str,
    beside: usize,
    accepted: usize,
    steps: usize,
    decode: Decode<'_>,
) {
    assert_refused_within(measuring, name, beside, accepted - 1, decode);
    for step in 1..steps {
        let bytes = accepted / steps * step;
        assert_refused_within(measuring, name, beside, bytes, decode);
    }
}

/// Six ceilings from `bytes` on, each half as large again as the last one.
fn larger_ceilings(bytes: usize) -> impl Iterator<Item = usize> {
    std::iter::successors(Some(bytes), |bytes| Some(bytes + bytes / 2)).take(6)
}

fn assert_peaks_fit(
    measuring: &Measuring,
    name: &str,
    beside: usize,
    ceilings: impl IntoIterator<Item = usize>,
    decode: Decode<'_>,
) {
    for bytes in ceilings {
        let (decoded, peak) = peak_of(measuring, || decode(ceiling(bytes)));
        decoded.expect(name);
        let allowed = bytes + beside + FIXED;
        assert!(
            peak <= allowed,
            "{name}: {peak} bytes with a ceiling of {bytes}"
        );
    }
}

fn assert_refused_within(
    measuring: &Measuring,
    name: &str,
    beside: usize,
    bytes: usize,
    decode: Decode<'_>,
) {
    let (error, peak) = peak_of(measuring, || decode(ceiling(bytes)));
    let error = error.expect_err(name);
    assert!(is_limit_error(&error), "{name}: {error}");
    let allowed = bytes + beside + FIXED;
    assert!(
        peak <= allowed,
        "{name}: refused after {peak} bytes with a ceiling of {bytes}"
    );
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

fn animation_bytes(file: &[u8], frames: usize, limits: DecodeLimits) -> Result<usize, DecodeError> {
    play(file, frames, limits, |_| {})
}

/// Plays an animation twice and returns the bytes of a frame.
fn play(
    file: &[u8],
    frames: usize,
    limits: DecodeLimits,
    check: impl Fn(&AnimationFrame),
) -> Result<usize, DecodeError> {
    let stream = AnimationStream::open_memory(file.to_vec(), limits)?;
    let mut stream = stream.expect("an animation");
    let mut bytes = 0;
    for _ in 0..2 {
        let mut played = 0;
        while let Some(frame) = stream.next_frame()? {
            check(&frame);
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

/// Checks a preview of an image with 8-bit samples.
///
/// One thread makes it, so exactly one strip of the converted image is in memory. If
/// the budget allowed for more strips than there are, a file could hide in the rest.
fn assert_preview_fits(
    measuring: &Measuring,
    name: &str,
    path: &Path,
    pixels: usize,
    channels: usize,
) {
    const STRIP_PIXELS: usize = 65_536;
    let budget = Budget {
        pixels,
        read: read_bytes(path),
        buffers: (pixels + STRIP_PIXELS * size_of::<u16>()) * channels,
        ..Budget::default()
    };
    thread_pool(1).install(|| {
        assert_fits(measuring, name, budget, &|limits| {
            preview_bytes(path, limits)
        });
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
/// The most that a segment of a JPEG takes. `zune-jpeg` reads each into a buffer.
const JPEG_SEGMENT: usize = 64 * KIB;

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
fn gif((width, height): (u32, u32), widths: &[u16]) -> Vec<u8> {
    let (width, height) = (width.try_into().unwrap(), height.try_into().unwrap());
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

/// With an empty profile, the file has none.
fn webp((width, height): (u32, u32), profile: &[u8]) -> Vec<u8> {
    let mut file = Vec::new();
    let mut encoder = image_webp::WebPEncoder::new(&mut file);
    encoder.set_icc_profile(profile.to_vec());
    let data = samples(width as usize * height as usize * 4);
    encoder
        .encode(&data, width, height, image_webp::ColorType::Rgba8)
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
    assert_image_fits(&measuring, "WebP", &webp(SIZE, &[]), bytes_per_pixel(4));
}

#[test]
fn gif_images_fit_their_budget() {
    let measuring = start_measuring();
    assert_image_fits(&measuring, "GIF", &gif(SIZE, &[512]), bytes_per_pixel(4));
}

#[test]
fn bmp_images_fit_their_budget() {
    let measuring = start_measuring();
    assert_image_fits(&measuring, "BMP", &bmp(SIZE), bytes_per_pixel(4));
}

#[test]
fn ico_images_fit_their_budget() {
    let measuring = start_measuring();
    let file = ico(&ico_bitmap(SIZE));
    assert_image_fits(&measuring, "ICO", &file, bytes_per_pixel(4));
}

#[test]
fn qoi_images_fit_their_budget() {
    let measuring = start_measuring();
    assert_image_fits(&measuring, "QOI", &qoi(SIZE), bytes_per_pixel(4));
}

#[test]
fn radiance_images_fit_their_budget() {
    let measuring = start_measuring();
    let file = radiance(SIZE);
    assert_image_fits(&measuring, "Radiance HDR", &file, bytes_per_pixel(12));
}

/// With one thread, less conversion scratch is counted than these pixels take before
/// their conversion. So it cannot hide them if a decoder does not count them.
#[test]
fn decoded_pixels_count_beside_the_converted_ones() {
    let measuring = start_measuring();
    let size = (1_024, 640);
    // Without the size of a screen, only the second check counts the canvas.
    let mut gif = gif(size, &[1_024]);
    // Here the frame takes more than the converted image needs for everything, so the
    // canvas fits only if the check counts both.
    let mut large_frame = gif.clone();
    large_frame[6..10].copy_from_slice(&[200, 0, 200, 0]);
    gif[6..10].fill(0);
    let files = [
        ("BMP", bmp(size)),
        ("ICO", ico(&ico_bitmap(size))),
        ("QOI", qoi(size)),
        ("Radiance HDR", radiance(size)),
        ("GIF without a screen", gif),
        ("GIF with a frame larger than its screen", large_frame),
    ];
    thread_pool(1).install(|| {
        for (name, file) in &files {
            let decode = |limits| image_bytes(file, limits);
            let accepted = tightest_ceiling(name, &decode);
            assert_refused_within(&measuring, name, 0, accepted - 1, &decode);
            assert_peaks_fit(&measuring, name, 0, [accepted], &decode);
        }
    });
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

/// A JPEG XL file is read in blocks of up to 1 MiB, two of which are kept beside the image.
/// Large boxes around the image fill them before it is decoded and until it is converted. The
/// same file in memory shows what the rest takes, so the memory of the codec hides nothing.
#[test]
fn jxl_files_count_the_blocks_that_they_are_read_in() {
    let measuring = start_measuring();
    let jxl_box = |kind: &[u8; 4], body: &[u8]| {
        let length = u32::try_from(8 + body.len()).unwrap();
        [&length.to_be_bytes(), &kind[..], body].concat()
    };
    // Large enough for a ceiling of more than 32 MiB, up to which the blocks stay small.
    let junk = jxl_box(b"junk", &vec![7; 3 * MIB]);
    let file = [
        jxl_box(b"JXL ", &[0x0D, 0x0A, 0x87, 0x0A]),
        jxl_box(b"ftyp", b"jxl \0\0\0\0jxl "),
        junk.clone(),
        jxl_box(b"jxlc", &fixture("gray-large.jxl")),
        junk,
    ]
    .concat();
    let path = write_file("blocks.jxl", &file);
    let name = "JPEG XL file";
    // One thread, so that the peaks do not depend on timing.
    thread_pool(1).install(|| {
        let from_file: Decode<'_> =
            &|limits| decode_file(&path, limits).map(|image| image.memory_cost_bytes);
        let from_memory: Decode<'_> = &|limits| image_bytes(&file, limits);
        let bytes = from_memory(ceiling(512 * MIB)).expect(name);
        assert_eq!(from_file(ceiling(512 * MIB)).expect(name), bytes);
        let peak = |decode: Decode<'_>, bytes| {
            let (decoded, peak) = peak_of(&measuring, || decode(ceiling(bytes)));
            decoded.expect(name);
            peak
        };

        // The smallest ceiling leaves room for the blocks, and not much more.
        let without_blocks = tightest_ceiling(name, from_memory);
        let accepted = tightest_ceiling(name, from_file);
        let counted = accepted - without_blocks;
        let beside = peak(from_memory, accepted);
        let taken = peak(from_file, accepted) - beside;
        assert!(counted > 256 * KIB, "{counted} bytes");
        assert!(taken <= counted + FIXED, "{taken} bytes, {counted} counted");
        // Otherwise, this would measure nothing. The peaks are not at the same moment.
        assert!(taken > counted / 2, "{taken} bytes, {counted} counted");
        assert_refused_within(&measuring, name, beside, accepted - 1, from_file);

        // The blocks grow by a byte each at 33,816,608 bytes, where the image does not fit
        // yet. Even there, the next ceiling does not miss more.
        let missing = |bytes| match from_file(ceiling(bytes)) {
            Err(DecodeError::OutputMemoryLimit { required, .. }) => {
                usize::try_from(required).unwrap() - bytes
            }
            other => panic!("{name} with {bytes} bytes: {other:?}"),
        };
        let missing: Vec<_> = (33_816_606..=33_816_609).map(missing).collect();
        assert!(
            missing.is_sorted_by(|less, more| less >= more),
            "{missing:?}"
        );

        // They never take more than two whole ones, however large the ceiling is.
        let taken = peak(from_file, 512 * MIB) - peak(from_memory, 512 * MIB);
        assert!(taken <= 2 * MIB + FIXED, "{taken} bytes");
        assert!(taken > MIB, "{taken} bytes");
    });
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
    for (name, path, channels) in [
        ("PNG", write_file("preview.png", &png), 3),
        ("TIFF", write_file("preview.tiff", &tiff), 3),
        ("WebP", write_file("preview.webp", &webp(SIZE, &[])), 4),
        ("GIF", write_file("preview.gif", &gif(SIZE, &[512])), 4),
        ("AVIF", fixture_path("gradient.avif"), 3),
        #[cfg(feature = "heic")]
        ("HEIC", fixture_path("gradient.heic"), 3),
    ] {
        assert_preview_fits(&measuring, name, &path, PIXELS, channels);
    }
    let path = fixture_path("zone-plate.jpg");
    assert_preview_fits(&measuring, "JPEG", &path, JPEG_PIXELS, 3);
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
    assert_animation_fits(&measuring, "GIF", &gif(SIZE, &[500, 512, 512]), budget);
    // The canvas has 4 bytes per pixel, and a frame 3.
    let file = fixture("gradient-animation.webp");
    assert_animation_fits(&measuring, "WebP", &file, bytes_per_pixel(4 + 3));
    let file = fixture("gradient-animation.avif");
    assert_animation_fits(&measuring, "AVIF", &file, bytes_per_pixel(3));
    // The frame is converted in place. `jxl` alone takes 31 bytes per pixel on one
    // thread and more on several.
    let file = fixture("gradient-animation.jxl");
    let mut budget = bytes_per_pixel(0);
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
        assert_preview_fits(&measuring, name, &path, PIXELS, 3);
    }
}

/// `png` keeps several rows, and here a row is the whole image.
///
/// KNOWN EXCEPTION: under the smallest ceiling, this takes more than it allows. The row
/// buffer of `png` holds its old copy while it grows, and that is not counted where the
/// preview is allowed because the whole image is. For this image, the excess over the
/// ceiling, the file and `FIXED` is less than a row and 64 KiB. The buffer doubles, so
/// wider images can take more, and one row is no general bound. Here, the larger ceilings
/// hold, from one half as large again.
#[test]
fn previews_of_a_very_wide_png_count_the_rows_of_the_codec() {
    const ROW: usize = 262_144 * 4 * 2;
    let measuring = start_measuring();
    let size = (262_144, 1);
    let file = png(size, png::ColorType::Rgba, png::BitDepth::Sixteen, 1);
    let path = write_file("wide.png", &file);
    let decode = |limits| preview_bytes(&path, limits);
    let name = "wide PNG";
    decode(ceiling(512 * MIB)).expect(name);
    let accepted = tightest_ceiling(name, &decode);
    assert_refused_within(&measuring, name, file.len(), accepted - 1, &decode);
    let larger = larger_ceilings(accepted).skip(1);
    assert_peaks_fit(&measuring, name, file.len(), larger, &decode);

    let (_, peak) = peak_of(&measuring, || decode(ceiling(accepted)));
    let excess = peak - (accepted + file.len() + FIXED);
    assert!(excess > 0, "The exception is no longer needed");
    // The tables of the codec are what exceeds a row.
    assert!(excess < ROW + 64 * KIB, "{excess} bytes too much");
}

/// The buffers for a row are larger than the output of a frame that has only one. One
/// thread composites it, because each has at least eight rows, whose output is larger
/// (`row_buffers_fit_the_output_that_is_not_allocated_yet`).
#[test]
fn short_apngs_count_the_buffers_for_a_row() {
    const ROW: usize = 65_536 * 4 * 2;
    let measuring = start_measuring();
    let size = (65_536, 1);
    let file = png(size, png::ColorType::Rgba, png::BitDepth::Sixteen, 2);
    // `png` keeps two rows itself.
    let beside = file.len() + 2 * ROW;
    assert_ceilings_hold(&measuring, "short APNG", beside, &|limits| {
        animation_bytes(&file, 2, limits)
    });
}

/// A color profile makes each thread take 2 MiB to convert a frame.
#[test]
fn gifs_with_a_profile_count_the_memory_of_each_thread() {
    let measuring = start_measuring();
    let file = gif_with_profile(SIZE, &[500, 512, 512], &color_profile(0));
    assert_ceilings_hold(&measuring, "GIF with a profile", file.len(), &|limits| {
        animation_bytes(&file, 3, limits)
    });
}

/// Opaque images need no alpha buffers, so only this one counts them.
///
/// The image is 16384 x 16. Its groups of 256 x 16 pixels keep the buffers of
/// `jxl` smaller than those of the conversion, which takes 65,536 pixels at once.
/// Four threads therefore have a part each. Their alpha takes 1 MiB, and `jxl` less
/// than 600 KiB. With more threads, it would take more and could hide the alpha.
///
/// Threads that do not run at the same time take less than they may. So one thread is
/// measured alone first, which does not depend on timing. What it takes must fit into a
/// quarter of what the smallest ceiling for four threads counts beside the frame. Its
/// alpha takes 256 KiB, and `jxl` less than 450 KiB.
#[test]
fn jxl_animations_count_the_alpha_of_each_thread() {
    const THREADS: usize = 4;
    let measuring = start_measuring();
    let name = "JPEG XL with alpha";
    let file = fixture("gradient-long-alpha.jxl");
    let decode = |limits| animation_bytes(&file, 1, limits);
    let pool = thread_pool(THREADS);
    let accepted = pool.install(|| tightest_ceiling(name, &decode));

    let (frame, peak) =
        thread_pool(1).install(|| peak_of(&measuring, || decode(ceiling(512 * MIB))));
    let frame = frame.expect(name);
    let taken = peak - file.len() - frame;
    let counted = (accepted - frame) / THREADS;
    assert!(
        taken <= counted + 512 * KIB,
        "{name}: a thread takes {taken} bytes, {counted} counted"
    );

    let beside = file.len() + 640 * KIB;
    pool.install(|| assert_ceilings_hold(&measuring, name, beside, &decode));
}

/// Every thread has a decoder with tables of all strips. Eight threads take more than
/// 100 MiB for them, and one takes less than 20 MiB for everything.
///
/// The pool has as many threads on any machine. They need almost 300 MiB by the
/// estimate, so the last ceiling is the one that allows them.
#[test]
fn tiffs_with_many_strips_count_the_tables_of_each_thread() {
    let measuring = start_measuring();
    let file = tiff((1, 360_000), Compression::Uncompressed, 1);
    thread_pool(8).install(|| {
        let decode = |limits| image_bytes(&file, limits);
        let ceilings: Vec<_> = larger_ceilings(48 * MIB).collect();
        let last = ceiling(*ceilings.last().unwrap());
        assert_peaks_fit(&measuring, "TIFF with many strips", 0, ceilings, &decode);
        let (_, serial) = peak_of(&measuring, || decode(ceiling(48 * MIB)));
        let (_, parallel) = peak_of(&measuring, || decode(last));
        assert!(parallel > serial * 2, "{parallel} bytes, {serial} serially");
    });
}

/// Puts a color profile behind the header of a PNG.
fn png_with_profile(mut file: Vec<u8>, profile: &[u8]) -> Vec<u8> {
    let mut chunk = b"iCCPprofile\0\0".to_vec();
    let mut encoder = flate2::write::ZlibEncoder::new(&mut chunk, flate2::Compression::fast());
    encoder.write_all(profile).unwrap();
    encoder.finish().unwrap();
    file.splice(33..33, png_chunk(&chunk));
    file
}

/// A rating of 4 before white space, `length` bytes long. The reference in it makes the
/// parser copy the value.
fn xmp_with_rating(length: usize) -> Vec<u8> {
    const START: &[u8] = br#"<a xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="&#52;"#;
    let mut xmp = START.to_vec();
    xmp.resize(length - 3, b' ');
    xmp.extend(b"\"/>");
    xmp
}

fn png_with_xmp(file: Vec<u8>, length: usize, is_compressed: bool) -> Vec<u8> {
    png_with_xmp_text(file, &xmp_with_rating(length), is_compressed)
}

fn png_with_xmp_text(mut file: Vec<u8>, xmp: &[u8], is_compressed: bool) -> Vec<u8> {
    let mut chunk = b"iTXtXML:com.adobe.xmp\0".to_vec();
    chunk.extend([u8::from(is_compressed), 0, 0, 0]);
    if is_compressed {
        let mut encoder = flate2::write::ZlibEncoder::new(&mut chunk, flate2::Compression::fast());
        encoder.write_all(xmp).unwrap();
        encoder.finish().unwrap();
    } else {
        chunk.extend(xmp);
    }
    file.splice(33..33, png_chunk(&chunk));
    file
}

/// Adds the length and the checksum to a type and its data.
fn png_chunk(chunk: &[u8]) -> Vec<u8> {
    let mut crc = flate2::Crc::new();
    crc.update(chunk);
    let length = u32::try_from(chunk.len() - 4).unwrap();
    [&length.to_be_bytes(), chunk, &crc.sum().to_be_bytes()].concat()
}

fn gif_with_profile(size: (u32, u32), widths: &[u16], profile: &[u8]) -> Vec<u8> {
    let mut extension = b"\x21\xff\x0bICCRGBG1012".to_vec();
    for block in profile.chunks(255) {
        extension.push(u8::try_from(block.len()).unwrap());
        extension.extend(block);
    }
    extension.push(0);
    let mut file = gif(size, widths);
    // After the header and the palette.
    let start = 13 + 256 * 3;
    file.splice(start..start, extension);
    file
}

/// Three frames of the whole size, and a profile of an even length.
fn animated_webp_with_profile(size: (u32, u32), profile: &[u8]) -> Vec<u8> {
    fn chunk(name: [u8; 4], data: &[u8]) -> Vec<u8> {
        let length = u32::try_from(data.len()).unwrap();
        [&name, &length.to_le_bytes()[..], data].concat()
    }
    let (width, height) = (size.0 - 1, size.1 - 1);
    let size_bytes = [&width.to_le_bytes()[..3], &height.to_le_bytes()[..3]].concat();
    // The flags for a profile, alpha and an animation.
    let header = [&[0x32, 0, 0, 0], &size_bytes[..]].concat();
    // At the top left, for 100 ms, and replacing what was there.
    let frame = [&[0; 6], &size_bytes[..], &[100, 0, 0, 2]].concat();
    // The chunk of a still image, behind the header of its file.
    let frame = [&frame[..], &webp(size, &[])[12..]].concat();
    let mut body = b"WEBP".to_vec();
    body.extend(chunk(*b"VP8X", &header));
    body.extend(chunk(*b"ICCP", profile));
    body.extend(chunk(*b"ANIM", &[0; 6]));
    body.extend(chunk(*b"ANMF", &frame).repeat(3));
    chunk(*b"RIFF", &body)
}

fn dib_header((width, height): (u32, u32), bits_per_pixel: u8) -> Vec<u8> {
    let mut header = vec![0; 40];
    header[0] = 40;
    header[4..8].copy_from_slice(&width.to_le_bytes());
    header[8..12].copy_from_slice(&height.to_le_bytes());
    header[12] = 1;
    header[14] = bits_per_pixel;
    header
}

/// 24-bit pixels in rows of a multiple of four bytes.
fn bmp(size: (u32, u32)) -> Vec<u8> {
    let mut file = b"BM\0\0\0\0\0\0\0\0\x36\0\0\0".to_vec();
    file.extend(dib_header(size, 24));
    file.extend(samples(size.0 as usize * size.1 as usize * 3));
    file
}

/// An entry of an icon with 32-bit pixels. Its header counts the rows of the
/// transparency mask as well.
fn ico_bitmap((width, height): (u32, u32)) -> Vec<u8> {
    let mut bitmap = dib_header((width, height * 2), 32);
    let pixels = width as usize * height as usize;
    bitmap.extend(samples(pixels * 4 + pixels / 8));
    bitmap
}

fn qoi((width, height): (u32, u32)) -> Vec<u8> {
    let data = samples(width as usize * height as usize * 4);
    qoi::encode_to_vec(data, width, height).unwrap()
}

fn radiance((width, height): (u32, u32)) -> Vec<u8> {
    let header = format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {height} +X {width}\n");
    let mut file = header.into_bytes();
    // The first byte starts no run, and the last one is the exponent.
    let pixels = samples(width as usize * height as usize);
    file.extend(pixels.iter().flat_map(|&v| [v | 128, v, v / 2, 128]));
    file
}

/// An icon with one entry. Its size in the directory does not matter.
fn ico(entry: &[u8]) -> Vec<u8> {
    let mut file = vec![0, 0, 1, 0, 1, 0, 128, 128, 0, 0, 1, 0, 32, 0];
    file.extend(u32::try_from(entry.len()).unwrap().to_le_bytes());
    file.extend(22_u32.to_le_bytes());
    file.extend(entry);
    file
}

/// The profiles are far larger than the images, so that each copy counts, also one
/// that a codec makes.
#[test]
fn images_count_every_copy_of_a_profile() {
    let measuring = start_measuring();
    let size = (128, 128);
    let profile = color_profile(MIB);
    let png = png(size, png::ColorType::Rgb, png::BitDepth::Eight, 1);
    let png = png_with_profile(png, &profile);
    let ico = ico(&png);
    let gif = gif_with_profile(size, &[128], &profile);
    let webp = webp(size, &profile);
    let length = profile.len();
    drop(profile);
    for (name, file) in [("PNG", png), ("ICO", ico), ("GIF", gif), ("WebP", webp)] {
        assert_ceilings_hold(&measuring, name, 0, &|limits| {
            let image = decode_memory(&file, limits)?;
            assert_uses_profile(&image, length);
            Ok(image.memory_cost_bytes)
        });

        let path = write_file(&format!("profile.{name}"), &file);
        let preview = |limits| decode_file_preview(&path, limits, THUMBNAIL);
        let expected = preview(ceiling(512 * MIB)).expect(name).pixels;
        // The file is in memory until the pixels are decoded. Only PNG compresses the
        // profile, so for the others this leaves room for another copy.
        let beside = read_bytes(&path);
        assert_ceilings_hold(&measuring, name, beside, &|limits| {
            let pixels = preview(limits)?.pixels;
            assert!(pixels == expected, "{name} with {limits:?}");
            Ok(size_of_val(pixels.as_slice()))
        });
    }
}

/// The profile is larger than everything that counts for the pixels. So the smallest
/// ceiling is as large as the profile, and has no room for a second copy, however short
/// it lives.
#[test]
fn animations_count_every_copy_of_a_profile() {
    let measuring = start_measuring();
    let size = (128, 128);
    let profile = color_profile(2 * MIB);
    let apng = png(size, png::ColorType::Rgba, png::BitDepth::Eight, 3);
    let files = [
        // The decompressors of `png` and of the profile take about 100 KiB.
        ("APNG", png_with_profile(apng, &profile), 128 * KIB),
        ("GIF", gif_with_profile(size, &[120, 128, 128], &profile), 0),
        ("WebP", animated_webp_with_profile(size, &profile), 0),
    ];
    let length = profile.len();
    drop(profile);
    for (name, file, codec) in files {
        let stream = AnimationStream::open_memory(file.clone(), ceiling(512 * MIB));
        let expected = stream.unwrap().unwrap().next_frame().unwrap().unwrap();
        let decode = |limits| {
            play(&file, 3, limits, |frame| {
                let same = frame.index != 0 || frame.pixels == expected.pixels;
                assert!(same, "{name} with {limits:?}");
            })
        };
        decode(ceiling(length)).expect(name);
        assert_all_ceilings_hold(&measuring, name, file.len() + codec, &decode);
    }
}

/// Reads the header of a JPEG XL as an animation does, but with `jxl` alone.
fn read_jxl_header(file: &[u8], sets_pixel_format: bool) -> JxlDecoder {
    let mut options = JxlDecoderOptions::default();
    options.adjust_orientation = true;
    options.coalescing = true;
    options.skip_preview = true;
    let mut decoder = JxlDecoder::new(options);
    let event = decoder.process(&mut &file[..], None, None).unwrap();
    assert_eq!(event, Event::BasicInfo);
    if sets_pixel_format {
        let format = JxlPixelFormat::rgba_f16(0);
        decoder.set_pixel_format(format).unwrap();
    }
    decoder
}

/// `jxl` keeps two copies of the profile, which no ceiling covers. Beside them, there is none,
/// also if the header is refused. A short-lived copy can hide below the peak of `jxl`, so the
/// allocations are counted as well.
#[test]
fn jxl_animations_never_copy_their_profile() {
    let measuring = start_measuring();
    let name = "JPEG XL with a large profile";
    let path = fixture_path("animation-large-icc.jxl");
    let file = fixture("animation-large-icc.jxl");
    let image = decode_memory(&file, ceiling(512 * MIB)).expect(name);
    let SourceColorEncoding::Icc { profile_bytes, .. } = image.metadata.color_encoding else {
        panic!("{name}: {:?}", image.metadata.color_encoding);
    };
    assert!(profile_bytes >= LARGE_ALLOCATION);
    assert!(file.len() < FIXED);

    let decode = |limits| animation_bytes(&file, 3, limits);
    decode(ceiling(512 * MIB)).expect(name);
    let accepted = tightest_ceiling(name, &decode);
    assert!(accepted < profile_bytes, "{accepted} bytes");
    let copies_of = |work: &dyn Fn()| {
        let before = LARGE_ALLOCATIONS.load(Ordering::SeqCst);
        let ((), peak) = peak_of(&measuring, work);
        (LARGE_ALLOCATIONS.load(Ordering::SeqCst) - before, peak)
    };

    let (copies, peak) = copies_of(&|| drop(read_jxl_header(&file, true)));
    assert!(copies >= 2, "{copies} copies");
    let opened = |stream: Result<Option<AnimationStream>, DecodeError>| {
        assert!(stream.expect(name).is_some());
    };
    let from_memory = || {
        opened(AnimationStream::open_memory(
            file.clone(),
            ceiling(accepted),
        ));
    };
    let from_file = || opened(AnimationStream::open_file(&path, ceiling(accepted)));
    for open in [&from_memory as &dyn Fn(), &from_file] {
        let (opened_copies, opened_peak) = copies_of(open);
        assert_eq!(opened_copies, copies);
        let allowed = peak + file.len() + FIXED;
        assert!(
            opened_peak <= allowed,
            "{opened_peak} bytes, {allowed} allowed"
        );
    }

    let (copies, _) = copies_of(&|| drop(read_jxl_header(&file, false)));
    let (refused_copies, _) = copies_of(&|| {
        let stream = AnimationStream::open_memory(file.clone(), ceiling(accepted - 1));
        assert!(is_limit_error(&stream.err().expect(name)));
    });
    assert_eq!(refused_copies, copies);

    // The buffers of `jxl` for a frame stay while it reads the header again.
    let codec = peak + 128 * 128 * 64;
    assert_all_ceilings_hold(&measuring, name, file.len() + codec, &decode);
}

/// A small ceiling refuses an image and must not change its colors.
fn assert_uses_profile(image: &DecodedImage, length: usize) {
    let encoding = &image.metadata.color_encoding;
    assert!(
        matches!(encoding, SourceColorEncoding::Icc { profile_bytes, .. } if *profile_bytes == length),
        "{encoding:?}"
    );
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

/// What an AVIF file consists of.
#[derive(Clone, Copy)]
struct Avif<'a> {
    picture: &'a [u8],
    size: (u32, u32),
    /// How often the image lists the bytes of its picture.
    copies: u16,
    /// Pictures in a row. With more than one, the image is a grid.
    tiles: u8,
    alpha: &'a [u8],
    profile: Option<&'a [u8]>,
    /// Of the HDR image. With this, the file has a gain map.
    alternate: Option<&'a [u8]>,
    /// Whether the gain map applies in the colors of that profile.
    uses_alternate: bool,
    gain_map: &'a [u8],
    gain_map_size: (u32, u32),
    /// Quarter turns of the gain map.
    gain_map_turns: u8,
    exif: &'a [u8],
    xmp: &'a [u8],
    /// More boxes of entity groups.
    groups: &'a [u8],
    /// More boxes of references between items.
    references: &'a [u8],
    /// The clean aperture of the image, in its middle.
    aperture: Option<(u32, u32)>,
}

/// The type, the data and the properties, counted from 1.
type AvifItem = ([u8; 4], Vec<u8>, Vec<u8>);

/// Returns the number of the item, counted from 1.
fn add_avif_item(items: &mut Vec<AvifItem>, item: AvifItem) -> u8 {
    items.push(item);
    u8::try_from(items.len()).unwrap()
}

impl Avif<'_> {
    /// 4 x 4 pixels and nothing else.
    const SMALL: Self = Self {
        picture: &[
            18, 0, 10, 8, 56, 4, 125, 180, 4, 52, 6, 64, 50, 9, 16, 0, 0, 0, 15, 248, 142, 171, 73,
        ],
        size: (4, 4),
        copies: 1,
        tiles: 1,
        alpha: &[],
        profile: None,
        alternate: None,
        uses_alternate: false,
        gain_map: &[
            18, 0, 10, 5, 24, 4, 125, 181, 64, 50, 8, 16, 0, 0, 24, 222, 162, 149, 80,
        ],
        gain_map_size: (4, 4),
        gain_map_turns: 0,
        exif: &[],
        xmp: &[],
        groups: &[],
        references: &[],
        aperture: None,
    };

    fn encode(self) -> Vec<u8> {
        let size = |(width, height): (u32, u32)| {
            avif_full_box(
                *b"ispe",
                0,
                [width, height].map(u32::to_be_bytes).as_flattened(),
            )
        };
        let color = |profile: &[u8]| avif_box(*b"colr", &[b"prof", profile].concat());
        let mut properties = vec![size(self.size)];
        let mut associated = vec![1];
        if let Some(profile) = self.profile {
            properties.push(color(profile));
            associated.push(2);
        }
        if let Some((width, height)) = self.aperture {
            let numbers = [width, 1, height, 1, 0, 1, 0, 1].map(u32::to_be_bytes);
            properties.push(avif_box(*b"clap", numbers.as_flattened()));
            associated.push(u8::try_from(properties.len()).unwrap());
        }
        let mut items = Vec::new();
        let mut references = self.references.to_vec();
        let mut groups = self.groups.to_vec();
        let mut main_size = 1;
        if self.tiles == 1 {
            add_avif_item(&mut items, (*b"av01", self.picture.to_vec(), associated));
        } else {
            let (width, height) = (self.size.0 * u32::from(self.tiles), self.size.1);
            properties.push(size((width, height)));
            main_size = u8::try_from(properties.len()).unwrap();
            associated[0] = main_size;
            let mut grid = vec![0, 1, 0, self.tiles - 1];
            grid.extend([width, height].map(u32::to_be_bytes).as_flattened());
            add_avif_item(&mut items, (*b"grid", grid, associated));
            let tile = add_avif_item(&mut items, (*b"av01", self.picture.to_vec(), vec![1]));
            let tiles = [0, tile].repeat(self.tiles.into());
            let list = [&[0, 1, 0, self.tiles], &tiles[..]].concat();
            references.extend(avif_box(*b"dimg", &list));
        }
        if let Some(alternate) = self.alternate {
            let metadata = [vec![0], iso_gain_map(self.uses_alternate)].concat();
            let turns = avif_box(*b"irot", &[self.gain_map_turns]);
            properties.extend([size(self.gain_map_size), turns, color(alternate)]);
            let last = u8::try_from(properties.len()).unwrap();
            let gain_map = (*b"av01", self.gain_map.to_vec(), vec![last - 2, last - 1]);
            let gain_map = add_avif_item(&mut items, gain_map);
            let hdr = add_avif_item(&mut items, (*b"tmap", metadata, vec![1, last]));
            references.extend(avif_box(*b"dimg", &[0, hdr, 0, 2, 0, 1, 0, gain_map]));
            let group = [0, 0, 0, 9, 0, 0, 0, 2, 0, 0, 0, hdr, 0, 0, 0, 1];
            groups.extend(avif_full_box(*b"altr", 0, &group));
        }
        if !self.alpha.is_empty() {
            properties.push(avif_alpha_type());
            let last = u8::try_from(properties.len()).unwrap();
            let alpha = (*b"av01", self.alpha.to_vec(), vec![main_size, last]);
            let alpha = add_avif_item(&mut items, alpha);
            references.extend(avif_box(*b"auxl", &[0, alpha, 0, 1, 0, 1]));
        }
        for (kind, data) in [(*b"Exif", self.exif), (*b"mime", self.xmp)] {
            if !data.is_empty() {
                let id = add_avif_item(&mut items, (kind, data.to_vec(), Vec::new()));
                references.extend(avif_box(*b"cdsc", &[0, id, 0, 1, 0, 1]));
            }
        }

        let boxes = [
            avif_box(*b"ipco", &properties.concat()),
            avif_full_box(*b"iref", 0, &references),
            avif_box(*b"grpl", &groups),
        ];
        avif_file(*b"avif", items, self.copies, boxes)
    }
}

/// `copies` is how often the first item lists its data, and `boxes` have the properties, the
/// references and the entity groups.
fn avif_file(brand: [u8; 4], items: Vec<AvifItem>, copies: u16, boxes: [Vec<u8>; 3]) -> Vec<u8> {
    let count = u8::try_from(items.len()).unwrap();
    let mut types = vec![0, count];
    let mut locations = vec![0x44, 0, 0, count];
    let mut associations = vec![0, 0, 0, count];
    let mut data = Vec::new();
    for (id, (kind, item, properties)) in (1_u8..).zip(items) {
        let mut entry = [&[0, id, 0, 0], &kind[..], &[0]].concat();
        if kind == *b"mime" {
            entry.extend(b"application/rdf+xml\0");
        }
        types.extend(avif_full_box(*b"infe", 2, &entry));
        locations.extend([0, id, 0, 1, 0, 0]);
        let copies = if id == 1 { copies } else { 1 };
        locations.extend(copies.to_be_bytes());
        let range = [data.len(), item.len()].map(|value| u32::try_from(value).unwrap());
        let range = range.map(u32::to_be_bytes);
        locations.extend(range.as_flattened().repeat(copies.into()));
        data.extend(item);
        associations.extend([0, id, u8::try_from(properties.len()).unwrap()]);
        associations.extend(properties);
    }
    let [properties, references, groups] = boxes;
    let properties = [properties, avif_full_box(*b"ipma", 0, &associations)];
    // `libheif` needs it.
    let handler = [&[0; 4], &b"pict"[..], &[0; 13]].concat();
    let meta = [
        avif_full_box(*b"hdlr", 0, &handler),
        avif_full_box(*b"pitm", 0, &[0, 1]),
        avif_full_box(*b"iinf", 0, &types),
        avif_full_box(*b"iloc", 1, &locations),
        avif_box(*b"iprp", &properties.concat()),
        references,
        groups,
        avif_box(*b"idat", &data),
    ];
    let brands = [&brand[..], &[0; 4], b"mif1miaf", &brand].concat();
    let brands = avif_box(*b"ftyp", &brands);
    [brands, avif_full_box(*b"meta", 0, &meta.concat())].concat()
}

/// ISO 21496-1 metadata of a gain map of up to two stops.
fn iso_gain_map(uses_alternate: bool) -> Vec<u8> {
    let flags = if uses_alternate { 0 } else { 0x40 };
    let mut metadata = vec![0, 0, 0, 0, flags];
    for fraction in [[0_u32, 1], [2, 1], [0, 1], [2, 1], [1, 1], [0, 1], [0, 1]] {
        metadata.extend(fraction.map(u32::to_be_bytes).as_flattened());
    }
    metadata
}

fn avif_alpha_type() -> Vec<u8> {
    const URN: &[u8] = b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0";
    avif_full_box(*b"auxC", 0, URN)
}

/// A picture with zeros behind it, which `dav1d` skips.
fn padded(picture: &[u8], length: usize) -> Vec<u8> {
    let mut data = picture.to_vec();
    data.resize(length, 0);
    data
}

/// Entity groups that nothing uses, which take about 200 KB each in the file and in memory.
fn avif_tables(groups: usize) -> Vec<u8> {
    const ENTITIES: u32 = 50_000;
    let mut group = [0, ENTITIES].map(u32::to_be_bytes).concat();
    group.resize(group.len() + 4 * ENTITIES as usize, 0);
    avif_full_box(*b"altr", 0, &group).repeat(groups)
}

/// The AV1 picture of `gradient.avif`, which is in the `mdat` box at the end.
fn gradient_picture() -> Vec<u8> {
    fixture("gradient.avif").split_off(275)
}

/// The profiles are far larger than the small image, so that each copy counts. The
/// other one takes more when it is converted, beside one copy, than two copies.
#[test]
fn avif_images_count_every_copy_of_a_profile() {
    let measuring = start_measuring();
    let gradient = Avif {
        picture: &gradient_picture(),
        size: (200, 200),
        ..Avif::SMALL
    };
    for (name, image) in [
        ("small AVIF with a profile", Avif::SMALL),
        ("AVIF with a profile", gradient),
    ] {
        let file = Avif {
            profile: Some(&color_profile(600 * KIB)),
            ..image
        };
        let file = file.encode();
        assert_all_ceilings_hold(&measuring, name, 0, &|limits| image_bytes(&file, limits));
    }

    for (name, length) in [
        ("AVIF with a large alternate profile", 0),
        ("AVIF with two large profiles", 600 * KIB),
    ] {
        let alternate = color_profile(800 * KIB);
        let file = Avif {
            profile: Some(&color_profile(length)),
            alternate: Some(&alternate),
            ..Avif::SMALL
        };
        let file = file.encode();
        drop(alternate);
        let image = decode_memory(&file, ceiling(512 * MIB)).unwrap();
        assert!(matches!(
            image.gain_map,
            Some(GainMapStatus::Applied { .. })
        ));
        drop(image);
        assert_all_ceilings_hold(&measuring, name, 0, &|limits| image_bytes(&file, limits));
    }
}

/// The container keeps its copies of all profiles until the picture is decoded and
/// converted, also if the image has none that applies.
#[test]
fn avif_images_count_profiles_that_are_not_copied() {
    let measuring = start_measuring();
    let picture = gradient_picture();
    let alternate = color_profile(4 * MIB);
    let mut gray = color_profile(0);
    gray[16..20].copy_from_slice(b"GRAY");
    for (name, profile) in [
        ("AVIF without a main profile", None),
        ("AVIF with a gray profile", Some(&gray[..])),
    ] {
        let file = Avif {
            picture: &picture,
            size: (200, 200),
            profile,
            alternate: Some(&alternate),
            ..Avif::SMALL
        };
        let file = file.encode();
        assert_all_ceilings_hold(&measuring, name, 0, &|limits| image_bytes(&file, limits));
    }
}

/// The compressed data of a picture is read while the container still holds its profiles
/// and its tables, and alpha while the colors are decoded.
#[test]
fn avif_items_count_beside_what_the_container_holds() {
    let measuring = start_measuring();
    let long = padded(Avif::SMALL.picture, 700 * KIB);
    let short = padded(Avif::SMALL.picture, 7 * KIB);
    let profile = color_profile(600 * KIB);
    let with_profile = Avif {
        profile: Some(&profile),
        ..Avif::SMALL
    };
    let tables = avif_tables(4);
    for (name, image) in [
        (
            "AVIF with a long picture",
            Avif {
                picture: &long,
                ..with_profile
            },
        ),
        (
            "AVIF that repeats its picture",
            Avif {
                picture: &short,
                copies: 100,
                ..with_profile
            },
        ),
        (
            "AVIF with long alpha",
            Avif {
                alpha: &long,
                ..with_profile
            },
        ),
        (
            "AVIF grid with long pictures",
            Avif {
                picture: &long,
                tiles: 3,
                ..with_profile
            },
        ),
        (
            "AVIF with large tables",
            Avif {
                picture: &long,
                groups: &tables,
                ..Avif::SMALL
            },
        ),
    ] {
        let file = image.encode();
        assert_all_ceilings_hold(&measuring, name, 0, &|limits| image_bytes(&file, limits));
    }

    // Each thread reads a picture of its own, which takes more than its pixels.
    let picture = padded(Avif::SMALL.picture, 400 * KIB);
    let tables = avif_tables(8);
    let file = Avif {
        picture: &picture,
        tiles: 17,
        groups: &tables,
        ..Avif::SMALL
    };
    let file = file.encode();
    thread_pool(8).install(|| {
        let decode = |limits| image_bytes(&file, limits);
        assert_all_ceilings_hold(&measuring, "AVIF grid", 0, &decode);
        let ceilings = (16..40).map(|eighths| eighths * MIB / 8);
        assert_peaks_fit(&measuring, "AVIF grid", 0, ceilings, &decode);
    });
}

/// The canvas of a grid is allocated while the container holds its tables, and compressed
/// alpha is read beside both.
#[test]
fn avif_grids_and_their_alpha_count_beside_what_the_container_holds() {
    let measuring = start_measuring();
    // More than the check before decoding asks for, or that would refuse the file.
    let tables = avif_tables(75);
    let file = Avif {
        picture: &gradient_picture(),
        size: SIZE,
        tiles: 2,
        alpha: &padded(FLAT_PICTURES[0], 700 * KIB),
        groups: &tables,
        ..Avif::SMALL
    };
    let file = file.encode();
    let name = "AVIF grid with alpha";
    thread_pool(1).install(|| {
        let decode = |limits| image_bytes(&file, limits);
        decode(ceiling(512 * MIB)).expect(name);
        let accepted = tightest_ceiling(name, &decode);
        assert_peaks_fit(&measuring, name, 0, [accepted], &decode);
        for bytes in (tables.len()..accepted).step_by(256 * KIB) {
            assert_refused_within(&measuring, name, 0, bytes, &decode);
        }
    });
}

/// 1024 x 768 gray pixels with 4:2:0 and 8 bits, and without colors and 10 bits.
const FLAT_PICTURES: [&[u8]; 2] = [
    &[
        18, 0, 10, 10, 25, 102, 127, 251, 255, 146, 2, 26, 13, 8, 50, 91, 24, 0, 0, 0, 42, 69, 127,
        255, 255, 205, 213, 62, 107, 210, 187, 89, 68, 168, 184, 66, 242, 19, 1, 165, 248, 57, 50,
        188, 243, 225, 169, 24, 118, 125, 169, 5, 201, 49, 74, 129, 96, 65, 79, 131, 23, 38, 131,
        32, 69, 127, 255, 255, 205, 213, 62, 107, 210, 187, 89, 68, 168, 184, 66, 242, 19, 1, 165,
        248, 57, 50, 188, 243, 225, 169, 24, 118, 125, 169, 5, 201, 49, 74, 129, 96, 65, 79, 131,
        23, 38, 131, 32,
    ],
    &[
        18, 0, 10, 10, 25, 102, 127, 251, 253, 190, 2, 26, 13, 64, 50, 77, 24, 30, 24, 134, 0, 1,
        148, 0, 8, 0, 32, 76, 94, 59, 76, 54, 105, 56, 125, 99, 240, 178, 209, 117, 139, 204, 107,
        140, 195, 155, 237, 154, 93, 149, 151, 33, 165, 11, 82, 60, 193, 223, 119, 64, 76, 94, 59,
        76, 54, 105, 56, 125, 99, 240, 178, 209, 117, 139, 204, 107, 140, 195, 155, 237, 154, 93,
        149, 151, 33, 165, 11, 82, 60, 193, 223, 119, 64,
    ],
];

/// All samples of the image then take 16 bits. The check before decoding assumes that, but
/// here the declared size is not that of the pictures. One thread, so that the memory
/// counted for the conversion does not hide them.
#[test]
fn avif_images_count_the_larger_depth_of_color_and_alpha() {
    let measuring = start_measuring();
    let [picture, alpha] = FLAT_PICTURES;
    let still = Avif {
        picture,
        alpha,
        size: (1, 1_000),
        ..Avif::SMALL
    };
    let sequence = Avis {
        pictures: [picture, alpha],
        size: (1, 1_000),
        samples: 1,
        ..Avis::SMALL
    };
    for (name, file) in [
        ("AVIF with 10-bit alpha", still.encode()),
        ("AVIS with 10-bit alpha", sequence.encode()),
    ] {
        thread_pool(1).install(|| {
            assert_all_ceilings_hold(&measuring, name, 0, &|limits| {
                // `dav1d` refuses the pictures with an error of its own below this.
                let least = 6 * 1_024 * 768;
                if limits.memory_ceiling_bytes < least {
                    return Err(DecodeError::DecoderMemoryLimit {
                        limit: limits.memory_ceiling_bytes,
                    });
                }
                image_bytes(&file, limits)
            });
        });
    }
}

/// Only the clean aperture gets pixels, so the whole picture does not count with 16 bits.
#[test]
fn avif_images_count_the_depth_of_alpha_only_for_visible_pixels() {
    let _measuring = start_measuring();
    let [picture, alpha] = FLAT_PICTURES;
    let file = Avif {
        picture,
        alpha,
        size: (1, 1_000),
        aperture: Some((4, 4)),
        ..Avif::SMALL
    };
    let file = file.encode();
    thread_pool(1).install(|| {
        // Little more than `dav1d` asks for.
        let image = decode_memory(&file, ceiling(5 * MIB)).unwrap();
        assert_eq!(image.store.dimensions(), (4, 4));
    });
}

/// Has so many references between items, each of which is far larger in the container.
fn assert_references_fit(name: &str, count: u32) {
    let measuring = start_measuring();
    let references = (0..count).map(|index| {
        let kind = (index >> 16).to_be_bytes();
        let [.., high, low] = index.to_be_bytes();
        avif_box(kind, &[high, low, 0, 0])
    });
    let file = Avif {
        references: &references.collect::<Vec<_>>().concat(),
        ..Avif::SMALL
    };
    let file = file.encode();
    assert_all_ceilings_hold(&measuring, name, 0, &|limits| image_bytes(&file, limits));
}

/// A map holds its old copy while it grows.
#[test]
fn avif_containers_count_tables_that_grow() {
    assert_references_fit("AVIF with a new table", 28_673);
}

/// A map keeps one of eight slots empty.
#[test]
fn avif_containers_count_all_of_their_tables() {
    assert_references_fit("AVIF with a full table", 57_344);
}

/// Entity groups can name the gain map again and again.
#[test]
fn avif_gain_maps_are_found_without_a_list() {
    const ENTITIES: usize = 50_000;
    let measuring = start_measuring();
    let mut group = vec![0, 0, 0, 0];
    group.extend(u32::try_from(ENTITIES).unwrap().to_be_bytes());
    group.extend(1_u32.to_be_bytes());
    group.extend(3_u32.to_be_bytes().repeat(ENTITIES - 1));
    let file = Avif {
        alternate: Some(&color_profile(KIB)),
        groups: &avif_full_box(*b"altr", 0, &group).repeat(10),
        ..Avif::SMALL
    };
    let file = file.encode();
    let decode = |limits| image_bytes(&file, limits);
    assert_all_ceilings_hold(&measuring, "AVIF with long groups", 0, &decode);
}

/// The gain map is decoded while the pixels and the profile of the base image are in memory,
/// from a container that is read again with all its profiles. Its samples stay beside the
/// converted image. Where it does not fit, the image opens without it.
fn assert_gain_map_fits(name: &str, image: Avif<'_>) {
    let measuring = start_measuring();
    assert!(assert_gain_map_file_fits(&measuring, name, &image.encode(), 0) > 0);
}

/// `codec` is what no ceiling covers. Returns what the gain map needs more than the image.
fn assert_gain_map_file_fits(
    measuring: &Measuring,
    name: &str,
    file: &[u8],
    codec: usize,
) -> usize {
    let decode = |limits| image_bytes(file, limits);
    let is_applied = |bytes| {
        let status = decode_memory(file, ceiling(bytes)).unwrap().gain_map;
        match status {
            Some(GainMapStatus::Applied { .. }) => true,
            Some(GainMapStatus::NotApplied(GainMapSkipReason::TooLarge)) => false,
            status => panic!("{name}: {status:?}"),
        }
    };
    thread_pool(1).install(|| {
        decode(ceiling(512 * MIB)).expect(name);
        let accepted = tightest_ceiling(name, &decode);
        assert_refusals_hold(measuring, name, codec, accepted, 8, &decode);
        assert_peaks_fit(measuring, name, codec, larger_ceilings(accepted), &decode);

        // Whatever is not counted shows where the gain map only just fits, or not yet.
        let (mut left_out, mut applied) = (accepted, accepted + 8 * MIB);
        assert!(is_applied(applied), "{name}");
        for step in 0..8 {
            let bytes = accepted + step * MIB / 2;
            assert_peaks_fit(measuring, name, codec, [bytes], &decode);
            if is_applied(bytes) {
                applied = bytes;
                break;
            }
            left_out = bytes;
        }
        while applied - left_out > KIB {
            let middle = usize::midpoint(left_out, applied);
            if is_applied(middle) {
                applied = middle;
            } else {
                left_out = middle;
            }
        }
        assert_peaks_fit(measuring, name, codec, [left_out, applied], &decode);
        applied - accepted
    })
}

#[test]
fn avif_gain_maps_count_beside_the_base_image() {
    let [profile, alternate] = [500, 300].map(|kib| color_profile(kib * KIB));
    let image = Avif {
        gain_map: &padded(Avif::SMALL.gain_map, 700 * KIB),
        profile: Some(&profile),
        alternate: Some(&alternate),
        uses_alternate: true,
        ..Avif::SMALL
    };
    assert_gain_map_fits("AVIF with a long gain map", image);
}

#[test]
fn avif_gain_maps_larger_than_the_base_image_count_beside_it() {
    let [profile, alternate] = [500, 300].map(|kib| color_profile(kib * KIB));
    let image = Avif {
        gain_map: &gradient_picture(),
        gain_map_size: SIZE,
        profile: Some(&profile),
        alternate: Some(&alternate),
        ..Avif::SMALL
    };
    assert_gain_map_fits("AVIF with a large gain map", image);
}

/// The container takes more than the samples and the picture.
#[test]
fn avif_gain_maps_count_beside_large_tables() {
    let image = Avif {
        gain_map: &gradient_picture(),
        gain_map_size: SIZE,
        alternate: Some(&color_profile(KIB)),
        groups: &avif_tables(15),
        ..Avif::SMALL
    };
    assert_gain_map_fits("AVIF with a large gain map and tables", image);
}

/// Turning the samples takes a second copy.
#[test]
fn turned_avif_gain_maps_count_twice() {
    let image = Avif {
        gain_map: &gradient_picture(),
        gain_map_size: SIZE,
        gain_map_turns: 1,
        alternate: Some(&color_profile(KIB)),
        ..Avif::SMALL
    };
    assert_gain_map_fits("AVIF with a turned gain map", image);
}

#[test]
fn avif_gain_maps_as_large_as_the_base_image_count_beside_it() {
    let gradient = gradient_picture();
    let image = Avif {
        picture: &gradient,
        size: SIZE,
        gain_map: &gradient,
        gain_map_size: SIZE,
        alternate: Some(&color_profile(300 * KIB)),
        ..Avif::SMALL
    };
    let measuring = start_measuring();
    let name = "AVIF with a gain map as large as the image";
    // The planes of the image are free by then, so it fits wherever the image does.
    let missing = assert_gain_map_file_fits(&measuring, name, &image.encode(), 0);
    assert_eq!(missing, 0);
}

/// An image without its metadata is better than none.
#[test]
fn avif_metadata_is_left_out_where_it_does_not_fit() {
    let measuring = start_measuring();
    // A TIFF header with an empty directory, after the offset of that header.
    let mut exif = b"\0\0\0\0II\x2a\0\x08\0\0\0\0\0\0\0\0\0".to_vec();
    exif.resize(MIB, 0);
    let mut xmp = b"<a/>".to_vec();
    xmp.resize(MIB, b' ');
    // The parser can take three times the XMP beside it.
    for (name, exif, xmp, enough) in [
        ("AVIF with EXIF", &exif[..], &[][..], MIB * 5 / 2),
        ("AVIF with XMP", &[][..], &xmp[..], MIB * 11 / 2),
    ] {
        let file = Avif {
            profile: Some(&color_profile(MIB / 2)),
            exif,
            xmp,
            ..Avif::SMALL
        };
        let file = file.encode();
        let has_metadata = |limits| {
            let metadata = &decode_memory(&file, limits).expect(name).metadata;
            metadata.exif.is_some() || metadata.xmp.is_some()
        };
        assert!(has_metadata(ceiling(enough)), "{name}");
        assert!(!has_metadata(ceiling(MIB * 5 / 4)), "{name}");
        let decode = |limits| image_bytes(&file, limits);
        assert_all_ceilings_hold(&measuring, name, 0, &decode);
        let ceilings = (10..32).map(|eighths| eighths * MIB / 8);
        assert_peaks_fit(&measuring, name, 0, ceilings, &decode);
    }
}

/// The reference in the value makes the parser copy it.
#[test]
fn avif_xmp_counts_what_the_parser_takes() {
    let measuring = start_measuring();
    let xmp = xmp_with_rating(500 * KIB);
    let file = Avif {
        xmp: &xmp,
        ..Avif::SMALL
    };
    let file = file.encode();
    let name = "AVIF with XMP";
    let decode = |limits| image_bytes(&file, limits);
    assert_all_ceilings_hold(&measuring, name, 0, &decode);
    let ceilings = (4..48).map(|sixteenths| sixteenths * MIB / 16);
    assert_peaks_fit(&measuring, name, 0, ceilings, &decode);

    let xmp = |limits| decode_memory(&file, limits).unwrap().metadata.xmp.clone();
    assert_eq!(xmp(ceiling(3 * MIB)).unwrap().rating, Some(4.0));
    assert!(xmp(ceiling(MIB)).is_none());
}

/// A few kilobytes can hold text of any size.
#[test]
fn png_text_is_decompressed_only_as_far_as_it_fits() {
    let measuring = start_measuring();
    let image = |frames| {
        let color = png::ColorType::Rgba;
        png((128, 128), color, png::BitDepth::Eight, frames)
    };
    let xmp = |file: &[u8], limits| {
        let image = decode_memory(file, limits).unwrap();
        image.metadata.xmp.clone().unwrap()
    };

    let file = png_with_xmp(image(1), 8 * MIB, true);
    assert!(file.len() < 128 * KIB);
    let decode = |limits| image_bytes(&file, limits);
    assert_ceilings_hold(&measuring, "PNG with compressed XMP", 0, &decode);
    let ceilings = (1..16).map(|step| step * 2 * MIB);
    assert_peaks_fit(&measuring, "PNG with compressed XMP", 0, ceilings, &decode);
    assert_eq!(xmp(&file, ceiling(512 * MIB)).rating, Some(4.0));
    // The image opens without what does not fit.
    let cut = xmp(&file, ceiling(4 * MIB));
    assert!(cut.rating.is_none() && cut.parse_error.is_some());

    // No XMP is larger than 16 MiB, whatever the ceiling is.
    let file = png_with_xmp(image(1), 17 * MIB, true);
    let (cut, peak) = peak_of(&measuring, || xmp(&file, ceiling(512 * MIB)));
    assert!(cut.rating.is_none() && cut.parse_error.is_some());
    assert!(peak < MIB, "{peak} bytes");

    // Of text that is not compressed, only the value is copied. `png` holds the text twice.
    let file = png_with_xmp(image(1), MIB, false);
    let codec = 2 * file.len();
    assert_ceilings_hold(&measuring, "PNG with XMP", codec, &|limits| {
        image_bytes(&file, limits)
    });
    assert_eq!(xmp(&file, ceiling(512 * MIB)).rating, Some(4.0));

    // An animation does not need it.
    let play = |file: &[u8]| {
        let (frame, peak) = peak_of(&measuring, || animation_bytes(file, 3, ceiling(512 * MIB)));
        frame.unwrap();
        peak - file.len()
    };
    let plain = image(3);
    play(&plain);
    let file = png_with_xmp(plain.clone(), 8 * MIB, true);
    let (without, with) = (play(&plain), play(&file));
    assert!(with < without + MIB, "{with} bytes, not {without}");
}

/// The parser copies the names of elements, also into its errors, and keeps tables of
/// elements and attributes. The error stays while EXIF is read.
#[test]
fn broken_png_xmp_counts_what_the_parser_takes() {
    let measuring = start_measuring();
    let [a, b] = ["a", "b"].map(|letter| letter.repeat(400 * KIB));
    let attributes = (0..17_000).map(|index| format!("{index:x}=''"));
    let attributes = attributes.collect::<Vec<_>>().concat();
    let mut exif = b"eXIfII\x2a\0\x08\0\0\0\0\0\0\0\0\0".to_vec();
    exif.resize(700 * KIB, 0);
    let exif = png_chunk(&exif);
    for (name, xmp) in [
        ("an unmatched end", format!("</{a}>")),
        ("a mismatched end", format!("<{a}></{b}>")),
        ("a long name before another", format!("<{a}><b>")),
        ("many elements", format!("<{a}>{}", "<>".repeat(33_000))),
        ("many attributes", format!("<a {attributes}>")),
    ] {
        for (is_compressed, has_exif) in [(true, false), (true, true), (false, false)] {
            let name = format!("{name}, compressed: {is_compressed}, EXIF: {has_exif}");
            let image = png((128, 128), png::ColorType::Rgb, png::BitDepth::Eight, 1);
            let mut file = png_with_xmp_text(image, xmp.as_bytes(), is_compressed);
            // `png` holds the chunk twice.
            let codec = 2 * file.len();
            if has_exif {
                let end = file.len() - 12;
                file.splice(end..end, exif.iter().copied());
            }
            let decode = |limits| image_bytes(&file, limits);
            assert_ceilings_hold(&measuring, &name, codec, &decode);

            let image = decode_memory(&file, ceiling(512 * MIB)).expect(&name);
            let error = image.metadata.xmp.clone().unwrap().parse_error.unwrap();
            assert!(error.starts_with("invalid XMP XML: "), "{name}: {error}");
            assert!(error.len() < KIB, "{name}: {} bytes", error.len());
        }
    }
}

/// So it does not matter how little the profile leaves.
#[test]
fn png_exif_is_read_without_a_copy() {
    let measuring = start_measuring();
    // A TIFF directory with the orientation 6.
    let mut exif = b"eXIfII\x2a\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0".to_vec();
    exif.resize(700 * KIB, 0);
    let image = png((128, 96), png::ColorType::Rgb, png::BitDepth::Eight, 1);
    let mut file = png_with_profile(image, &color_profile(700 * KIB));
    // `png` does not read what comes behind the pixels.
    let end = file.len() - 12;
    file.splice(end..end, png_chunk(&exif));
    drop(exif);
    let decode = |limits| {
        let image = decode_memory(&file, limits)?;
        assert_uses_profile(&image, 700 * KIB);
        assert_eq!(image.store.dimensions(), (96, 128));
        let exif = image.metadata.exif.clone().unwrap();
        assert_eq!((exif.orientation, exif.parse_error), (Some(6), None));
        Ok(image.memory_cost_bytes)
    };
    assert_ceilings_hold(&measuring, "PNG with EXIF", 0, &decode);
    let ceilings = (11..24).map(|eighths| eighths * MIB / 8);
    assert_peaks_fit(&measuring, "PNG with EXIF", 0, ceilings, &decode);
}

/// The tag, the type, the number of values, and the value or its offset.
type ExifEntry = (u16, u16, u32, u32);

/// EXIF with a directory of `entries`, filled up to `length` bytes with copies of `fill`.
fn exif_block(entries: &[ExifEntry], fill: ExifEntry, length: usize) -> Vec<u8> {
    let bytes = |(tag, kind, count, value): ExifEntry| {
        let mut entry = [tag, kind].map(u16::to_le_bytes).as_flattened().to_vec();
        entry.extend([count, value].map(u32::to_le_bytes).as_flattened());
        entry
    };
    let mut exif = b"II\x2a\0\x08\0\0\0".to_vec();
    exif.extend(u16::try_from(entries.len()).unwrap().to_le_bytes());
    exif.extend(entries.iter().flat_map(|&entry| bytes(entry)));
    exif.extend([0; 4]);
    let missing = length - exif.len();
    exif.extend(bytes(fill).into_iter().cycle().take(missing));
    exif
}

/// EXIF that lists far more than fits into it. All directories and values lie on top of
/// each other.
fn crafted_exif(length: usize) -> [(&'static str, Vec<u8>); 5] {
    const POINTERS: u32 = 100;
    // Behind the header, the directory and the offset of the next one.
    let filled = |entries: u32| 8 + 2 + entries * 12 + 4;
    // Each directory starts with the end of a copy of `fill`, which says 3,840 entries.
    let directories = |fill| {
        let starts = (1..=POINTERS).map(|index| filled(POINTERS) + index * 12 - 2);
        let entries: Vec<_> = starts.map(|start| (0x8769, 4, 1, start)).collect();
        exif_block(&entries, fill, length)
    };
    // The maker, the model, the software, the artist and the copyright.
    let texts = |fill| {
        let start = filled(5);
        let count = u32::try_from(length).unwrap() - start;
        let entries = [0x010F, 0x0110, 0x0131, 0x013B, 0x8298].map(|tag| (tag, 2, count, start));
        exif_block(&entries, fill, length)
    };
    let start = filled(POINTERS);
    let count = (u32::try_from(length).unwrap() - start) / 4;
    let long_pointers = [(0x8769, 4, count, start); POINTERS as usize];
    let letters = u32::from_le_bytes(*b"aaaa");
    [
        ("directories", directories((0x0100, 3, 1, 0x0F00_0000))),
        ("errors", directories((0x0100, 4, u32::MAX, 0x0F00_0000))),
        ("pointers", exif_block(&long_pointers, (0, 0, 0, 0), length)),
        ("empty texts", texts((0, 0, 0, 0))),
        ("texts", texts((0x6161, 0x6161, letters, letters))),
    ]
}

/// 8 x 8 gray pixels with EXIF.
fn jpeg_with_exif(exif: &[u8]) -> Vec<u8> {
    let exif = (0xE1, [b"Exif\0\0", exif].concat());
    jpeg((8, 8), 1, &[exif], &[])
}

/// The marker and the data of a part of a JPEG.
type JpegSegment = (u8, Vec<u8>);

/// Gray pixels in so many `components`, with segments before the pixels and `behind` them.
fn jpeg(
    (width, height): (u16, u16),
    components: u8,
    before: &[JpegSegment],
    behind: &[JpegSegment],
) -> Vec<u8> {
    let segment = |(marker, data): &JpegSegment| {
        let length = u16::try_from(data.len() + 2).unwrap().to_be_bytes();
        [&[0xFF, *marker], &length[..], data].concat()
    };
    // The only code is one bit long and means 0.
    let codes = |table: u8| (0xC4, [&[table, 1][..], &[0; 16]].concat());
    let mut frame = vec![8];
    frame.extend([height, width].map(u16::to_be_bytes).as_flattened());
    frame.push(components);
    frame.extend((1..=components).flat_map(|id| [id, 0x11, 0]));
    let mut scan = vec![components];
    scan.extend((1..=components).flat_map(|id| [id, 0]));
    scan.extend([0, 63, 0]);
    let mut file = vec![0xFF, 0xD8];
    file.extend(before.iter().flat_map(segment));
    file.extend(segment(&(0xDB, [&[0][..], &[1; 64]].concat())));
    file.extend(
        [(0xC0, frame), codes(0), codes(0x10), (0xDA, scan)]
            .iter()
            .flat_map(segment),
    );
    // Two codes for each block, and ones at the end.
    let blocks = usize::from(width.div_ceil(8)) * usize::from(height.div_ceil(8));
    let bits = blocks * usize::from(components) * 2;
    file.resize(file.len() + bits / 8, 0);
    if !bits.is_multiple_of(8) {
        file.push(0xFF >> (bits % 8));
    }
    file.extend(behind.iter().flat_map(segment));
    file.extend([0xFF, 0xD9]);
    file
}

/// The segments of a profile.
fn jpeg_profile(profile: &[u8]) -> Vec<JpegSegment> {
    let chunks = profile.chunks(JPEG_SEGMENT - 32);
    let count = u8::try_from(chunks.len()).unwrap();
    let segment = |(number, chunk)| {
        (
            0xE2,
            [&b"ICC_PROFILE\0"[..], &[number, count], chunk].concat(),
        )
    };
    (1..).zip(chunks).map(segment).collect()
}

fn jpeg_xmp(xmp: &[u8]) -> JpegSegment {
    (0xE1, [b"http://ns.adobe.com/xap/1.0/\0", xmp].concat())
}

/// The segment of a gain map of up to two stops.
fn jpeg_gain_map_metadata(uses_alternate: bool) -> JpegSegment {
    let metadata = iso_gain_map(uses_alternate);
    (
        0xE2,
        [b"urn:iso:std:iso:ts:21496:-1\0", &metadata[..]].concat(),
    )
}

/// Puts more images behind a JPEG, and a list of them into it.
fn jpeg_with_images(jpeg: &[u8], images: &[Vec<u8>]) -> Vec<u8> {
    const START: usize = 10; // Of the list, from which its offsets count.
    let number = |value: usize| u32::try_from(value).unwrap().to_le_bytes();
    let count = images.len() + 1;
    let mut list = b"MPF\0II\x2a\0\x08\0\0\0\x02\0".to_vec();
    list.extend([&b"\x01\xb0\x04\0"[..], &number(1), &number(count)].concat());
    list.extend([&b"\x02\xb0\x07\0"[..], &number(16 * count), &number(38)].concat());
    list.extend([0; 4 + 16]);
    let mut end = jpeg.len() + 4 + list.len() + 16 * images.len();
    for image in images {
        list.extend([[0; 4], number(image.len()), number(end - START), [0; 4]].concat());
        end += image.len();
    }
    let length = u16::try_from(list.len() + 2).unwrap().to_be_bytes();
    let (start, rest) = jpeg.split_at(2);
    let images = images.concat();
    [start, &[0xFF, 0xE2], &length, &list, rest, &images].concat()
}

/// Reading EXIF copies nothing, however often the block refers to the same bytes.
#[test]
fn crafted_exif_takes_no_memory() {
    const JPEG_EXIF: usize = 65_527; // As much as fits.
    let measuring = start_measuring();
    let png = png((128, 96), png::ColorType::Rgb, png::BitDepth::Eight, 1);
    let png_with_exif = |exif: &[u8]| {
        // `png` does not read what comes behind the pixels.
        let (image, end) = png.split_at(png.len() - 12);
        [image, &png_chunk(&[b"eXIf", exif].concat()), end].concat()
    };
    let pngs = crafted_exif(700 * KIB).map(|(name, exif)| (name, png_with_exif(&exif)));
    let jpegs = crafted_exif(JPEG_EXIF).map(|(name, exif)| (name, jpeg_with_exif(&exif)));
    // `zune-jpeg` copies the block, whatever is in it.
    let plain_jpeg = jpeg_with_exif(&exif_block(&[], (0, 0, 0, 0), JPEG_EXIF));
    let decode = |file: &[u8]| {
        peak_of(&measuring, || {
            decode_memory(file, ceiling(512 * MIB)).unwrap()
        })
    };
    thread_pool(1).install(|| {
        for (format, plain, crafted) in [("PNG", &png, pngs), ("JPEG", &plain_jpeg, jpegs)] {
            // The first decode also makes what the process keeps.
            decode(plain);
            let (_, expected) = decode(plain);
            for (name, file) in crafted {
                let (image, peak) = decode(&file);
                let exif = image.metadata.exif.as_ref().expect(name);
                let is_whole = exif.parse_error.is_none();
                assert_eq!(
                    is_whole,
                    name.contains("texts"),
                    "{format}, {name}: {exif:?}"
                );
                assert_eq!(
                    exif.copyright.is_some(),
                    name == "texts",
                    "{format}, {name}"
                );
                assert!(
                    peak <= expected + 8 * KIB,
                    "{format}, {name}: {peak} bytes, {expected} without them"
                );
            }
        }
    });
}

/// What an AVIF sequence without a still image consists of. The samples of a track are all
/// the same picture.
#[derive(Clone, Copy)]
struct Avis<'a> {
    /// The color and the alpha.
    pictures: [&'a [u8]; 2],
    size: (u16, u16),
    has_alpha: bool,
    samples: u32,
    profile: &'a [u8],
    /// Of the alpha, where nothing uses it.
    alpha_profile: &'a [u8],
}

impl Avis<'_> {
    const SMALL: Self = Self {
        pictures: [Avif::SMALL.picture; 2],
        size: (4, 4),
        has_alpha: true,
        samples: 1,
        profile: &[],
        alpha_profile: &[],
    };
    /// So many samples lie in a row, and all groups of them on top of each other. So a few
    /// kilobytes declare any number of samples.
    const GROUP: u32 = 256;

    fn encode(self) -> Vec<u8> {
        let tracks = if self.has_alpha { 2 } else { 1 };
        let pictures = &self.pictures[..tracks];
        let mut data = Vec::new();
        let mut starts = Vec::new();
        for picture in pictures {
            starts.push(u32::try_from(data.len()).unwrap());
            data.extend(picture.repeat(self.samples.min(Self::GROUP) as usize));
        }
        let brands = avif_box(*b"ftyp", b"avis\0\0\0\0msf1miafavifavis");
        // Nothing but the offsets depends on where the data starts.
        let movie = |first: u32| {
            let tracks = starts.iter().enumerate();
            let tracks = tracks.map(|(index, start)| self.track(index, first + start));
            avif_box(*b"moov", &tracks.collect::<Vec<_>>().concat())
        };
        let first = u32::try_from(brands.len() + movie(0).len() + 8).unwrap();
        [brands, movie(first), avif_box(*b"mdat", &data)].concat()
    }

    fn track(self, index: usize, first: u32) -> Vec<u8> {
        let number = |value: u32| value.to_be_bytes();
        let (width, height) = self.size;
        let mut header = vec![0; 80];
        header[8..12].copy_from_slice(&number(u32::try_from(index + 1).unwrap()));
        let mut references = Vec::new();
        let mut handler = b"\0\0\0\0pict".to_vec();
        let mut entry = vec![0; 78];
        entry[24..26].copy_from_slice(&width.to_be_bytes());
        entry[26..28].copy_from_slice(&height.to_be_bytes());
        entry.extend(avif_box(*b"av1C", &[0x81, 0, 0, 0]));
        if index == 1 {
            references = avif_box(*b"tref", &avif_box(*b"auxl", &number(1)));
            handler[4..].copy_from_slice(b"auxv");
            entry.extend(avif_alpha_type());
        }
        let profile = [self.profile, self.alpha_profile][index];
        if !profile.is_empty() {
            let color = [b"prof", profile].concat();
            entry.extend(avif_box(*b"colr", &color));
        }
        let description = [&number(1)[..], &avif_box(*b"av01", &entry)].concat();
        let size = u32::try_from(self.pictures[index].len()).unwrap();
        let groups = self.samples.div_ceil(Self::GROUP);
        let offsets = [number(groups), number(first)].concat();
        let last = [number(first)].concat().repeat(groups as usize - 1);
        let table = [
            avif_full_box(*b"stsd", 0, &description),
            avif_full_box(
                *b"stts",
                0,
                [1, self.samples, 40].map(number).as_flattened(),
            ),
            avif_full_box(
                *b"stsc",
                0,
                [1, 1, Self::GROUP, 1].map(number).as_flattened(),
            ),
            avif_full_box(*b"stsz", 0, [size, self.samples].map(number).as_flattened()),
            avif_full_box(*b"stco", 0, &[offsets, last].concat()),
        ];
        let media = [
            avif_full_box(*b"mdhd", 0, [0, 0, 1_000, 0, 0].map(number).as_flattened()),
            avif_full_box(*b"hdlr", 0, &handler),
            avif_box(*b"minf", &avif_box(*b"stbl", &table.concat())),
        ];
        let track = [
            avif_full_box(*b"tkhd", 0, &header),
            references,
            avif_box(*b"mdia", &media.concat()),
        ];
        avif_box(*b"trak", &track.concat())
    }
}

/// A table of samples takes 48 bytes for each, however small the file is, and stays until the
/// last picture is decoded.
#[test]
fn avis_images_count_their_tables_of_samples() {
    let measuring = start_measuring();
    let profile = color_profile(MIB);
    for has_alpha in [false, true] {
        for profile in [&[][..], &profile] {
            let file = Avis {
                has_alpha,
                samples: 50_000,
                profile,
                ..Avis::SMALL
            };
            let file = file.encode();
            assert!(file.len() < profile.len() + 16 * KIB);
            let name = format!("alpha: {has_alpha}, profile: {} bytes", profile.len());
            let decode = |limits| image_bytes(&file, limits);
            assert_all_ceilings_hold(&measuring, &format!("AVIS image, {name}"), 0, &decode);
            let first_frame = |limits| {
                let stream = AnimationStream::open_memory(file.clone(), limits)?;
                let frame = stream.expect("an animation").next_frame()?;
                Ok(frame.expect("a frame").memory_bytes())
            };
            let name = format!("AVIS animation, {name}");
            assert_all_ceilings_hold(&measuring, &name, file.len(), &first_frame);
        }
    }
}

#[test]
fn avis_animations_do_not_keep_a_profile_of_the_alpha() {
    let measuring = start_measuring();
    let profile = color_profile(MIB);
    let file = Avis {
        samples: 50_000,
        alpha_profile: &profile,
        ..Avis::SMALL
    };
    let file = file.encode();
    let first_frame = |limits| {
        let stream = AnimationStream::open_memory(file.clone(), limits)?;
        let frame = stream.expect("an animation").next_frame()?;
        Ok(frame.expect("a frame").memory_bytes())
    };
    let name = "AVIS animation with a profile of the alpha";
    assert_all_ceilings_hold(&measuring, name, file.len(), &first_frame);
}

/// `gradient-animation.avif` with a profile in its track and without the still
/// image, so that a decode takes the first frame.
fn avis_with_profile(profile: &[u8]) -> Vec<u8> {
    let mut file = fixture("gradient-animation.avif");
    let color = avif_box(*b"colr", &[b"prof", profile].concat());
    let added = u32::try_from(color.len()).unwrap();
    // The boxes around the end of the sample entry, from `moov` to `av01`.
    for start in [279, 407, 563, 648, 712, 720, 736] {
        change_u32(&mut file, start, |length| length + added);
    }
    let still_image = 44..279;
    let removed = u32::try_from(still_image.len()).unwrap();
    // Where the frames start.
    change_u32(&mut file, 969, |offset| offset + added - removed);
    file.splice(869..869, color);
    file.drain(still_image);
    file
}

fn change_u32(file: &mut [u8], offset: usize, change: impl FnOnce(u32) -> u32) {
    let bytes = file[offset..].first_chunk_mut().unwrap();
    *bytes = change(u32::from_be_bytes(*bytes)).to_be_bytes();
}

/// Smaller and larger than what one thread takes for the images of `SIZE` with them.
/// Two copies of the smaller one fit into what the converted image needs later, and two
/// of the larger one do not.
const PROFILES_AROUND_AN_IMAGE: [usize; 2] = [4 * MIB, 8 * MIB];

#[test]
fn avis_images_count_the_profile_of_the_track() {
    let measuring = start_measuring();
    for length in PROFILES_AROUND_AN_IMAGE {
        let profile = color_profile(length);
        let file = avis_with_profile(&profile);
        drop(profile);
        thread_pool(1).install(|| {
            assert_all_ceilings_hold(&measuring, "AVIS with a profile", 0, &|limits| {
                let image = decode_memory(&file, limits)?;
                assert_uses_profile(&image, length);
                Ok(image.memory_cost_bytes)
            });
        });
    }
}

/// `dav1d` shares its picture, so nothing copies the planes.
#[test]
fn avis_images_count_their_picture_once() {
    let measuring = start_measuring();
    let length = 8 * MIB;
    let file = avis_with_profile(&color_profile(length));
    // The copy of the file, the profile, and three bytes for every two pixels.
    let picture = PIXELS * 3 / 2;
    let one_picture = file.len() + length + picture;
    thread_pool(1).install(|| {
        for bytes in [one_picture + FIXED, one_picture + picture - FIXED] {
            let (image, peak) = peak_of(&measuring, || decode_memory(&file, ceiling(bytes)));
            assert_uses_profile(&image.unwrap(), length);
            assert!(peak <= bytes, "{peak} bytes with a ceiling of {bytes}");
        }
        let error = image_bytes(&file, ceiling(one_picture)).unwrap_err();
        assert!(is_limit_error(&error), "{error}");
    });
}

/// A coded picture. `config` is what its `hvcC` box has.
#[cfg(feature = "heic")]
#[derive(Clone, Copy)]
struct HeicPicture {
    config: &'static [u8],
    data: &'static [u8],
    size: (u32, u32),
}

/// White, encoded with `heif-enc -q 100`.
#[cfg(feature = "heic")]
const HEIC_64X64: HeicPicture = HeicPicture {
    config: &[
        1, 3, 112, 0, 0, 0, 144, 0, 0, 0, 0, 0, 30, 240, 0, 252, 253, 248, 248, 0, 0, 15, 3, 96, 0,
        1, 0, 24, 64, 1, 12, 1, 255, 255, 3, 112, 0, 0, 3, 0, 144, 0, 0, 3, 0, 0, 3, 0, 30, 186, 2,
        64, 97, 0, 1, 0, 43, 66, 1, 1, 3, 112, 0, 0, 3, 0, 144, 0, 0, 3, 0, 0, 3, 0, 30, 160, 32,
        129, 5, 150, 234, 73, 41, 174, 110, 2, 26, 12, 8, 0, 0, 3, 0, 200, 0, 0, 3, 0, 8, 64, 98,
        0, 1, 0, 7, 68, 1, 193, 114, 176, 34, 64,
    ],
    data: &[
        0, 0, 0, 18, 40, 1, 175, 6, 184, 99, 226, 155, 20, 255, 181, 20, 89, 31, 17, 22, 131, 248,
    ],
    size: (64, 64),
};

/// One color, encoded with `heif-enc -q 90`.
#[cfg(feature = "heic")]
const HEIC_COLOR: HeicPicture = HeicPicture {
    config: &[
        1, 3, 112, 0, 0, 0, 144, 0, 0, 0, 0, 0, 63, 240, 0, 252, 253, 248, 248, 0, 0, 15, 3, 96, 0,
        1, 0, 24, 64, 1, 12, 1, 255, 255, 3, 112, 0, 0, 3, 0, 144, 0, 0, 3, 0, 0, 3, 0, 63, 186, 2,
        64, 97, 0, 1, 0, 44, 66, 1, 1, 3, 112, 0, 0, 3, 0, 144, 0, 0, 3, 0, 0, 3, 0, 63, 160, 4, 2,
        1, 129, 101, 186, 146, 74, 107, 155, 128, 134, 131, 2, 0, 0, 3, 0, 50, 0, 0, 3, 0, 2, 16,
        98, 0, 1, 0, 7, 68, 1, 193, 114, 176, 98, 64,
    ],
    data: &[
        0, 0, 0, 182, 40, 1, 175, 6, 51, 26, 247, 154, 89, 88, 90, 252, 253, 55, 245, 119, 191,
        255, 254, 65, 31, 161, 248, 67, 138, 175, 16, 152, 251, 188, 157, 90, 188, 219, 137, 184,
        22, 112, 224, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 145, 128, 25, 110, 5, 156,
        235, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 3, 50, 0, 0,
        3, 0, 206, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 50, 96, 0, 0, 19,
        128, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 16, 112, 0, 0, 92, 128, 0, 0, 3, 0,
        0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 17, 176, 0, 0, 222, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3,
        0, 0, 3, 0, 2, 14,
    ],
    size: SIZE,
};

/// One gray without color planes, encoded with `heif-enc -q 90`.
#[cfg(feature = "heic")]
const HEIC_GRAY: HeicPicture = HeicPicture {
    config: &[
        1, 4, 8, 0, 0, 0, 159, 248, 0, 0, 0, 0, 63, 240, 0, 252, 252, 248, 248, 0, 0, 15, 3, 96, 0,
        1, 0, 23, 64, 1, 12, 1, 255, 255, 4, 8, 0, 0, 3, 0, 159, 248, 0, 0, 3, 0, 0, 63, 186, 2,
        64, 97, 0, 1, 0, 40, 66, 1, 1, 4, 8, 0, 0, 3, 0, 159, 248, 0, 0, 3, 0, 0, 63, 192, 16, 8,
        6, 5, 150, 234, 73, 41, 174, 108, 8, 0, 0, 3, 0, 200, 0, 0, 3, 0, 8, 64, 98, 0, 1, 0, 7,
        68, 1, 193, 114, 176, 98, 64,
    ],
    data: &[
        0, 0, 0, 94, 40, 1, 174, 12, 102, 45, 222, 213, 166, 117, 5, 229, 191, 229, 141, 72, 167,
        100, 213, 136, 54, 236, 84, 160, 0, 0, 3, 0, 0, 3, 0, 7, 44, 40, 224, 182, 128, 0, 0, 3, 0,
        0, 3, 0, 0, 3, 0, 9, 120, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 3, 1, 15, 0, 0, 3, 0, 0, 3, 0,
        0, 3, 0, 30, 208, 0, 0, 3, 0, 0, 3, 0, 0, 30, 48, 0, 0, 3, 0, 0, 3, 0, 3, 190,
    ],
    size: SIZE,
};

#[cfg(feature = "heic")]
impl HeicPicture {
    fn properties(self) -> [Vec<u8>; 2] {
        let size = [self.size.0, self.size.1].map(u32::to_be_bytes);
        [
            avif_full_box(*b"ispe", 0, size.as_flattened()),
            avif_box(*b"hvcC", self.config),
        ]
    }
}

/// What a HEIC file consists of.
#[cfg(feature = "heic")]
#[derive(Clone, Copy)]
struct Heic<'a> {
    picture: HeicPicture,
    profile: Option<&'a [u8]>,
    /// A profile that no item has.
    unused_profile: &'a [u8],
    gain_map: Option<HeicPicture>,
    /// Quarter turns of the gain map.
    gain_map_turns: u8,
    /// The type of an auxiliary image, which is then the gain map. Otherwise, it is one of
    /// ISO 21496-1.
    auxiliary_type: &'a [u8],
    /// Of the auxiliary image.
    gain_map_xmp: &'a [u8],
    /// So many boxes each say 1,000 times that this is one of the image. They are inside of the
    /// box that says it once, where only `libheif` finds them.
    repeated_references: usize,
    exif: &'a [u8],
    xmp: &'a [u8],
}

#[cfg(feature = "heic")]
const APPLE_GAIN_MAP: &[u8] = b"urn:com:apple:photo:2020:aux:hdrgainmap";

#[cfg(feature = "heic")]
impl Heic<'_> {
    /// 64 x 64 pixels and nothing else.
    const SMALL: Self = Self {
        picture: HEIC_64X64,
        profile: None,
        unused_profile: &[],
        gain_map: None,
        gain_map_turns: 0,
        auxiliary_type: &[],
        gain_map_xmp: &[],
        repeated_references: 0,
        exif: &[],
        xmp: &[],
    };

    /// With a headroom of two stops, but without the gain map.
    const APPLE: Self = Self {
        auxiliary_type: APPLE_GAIN_MAP,
        gain_map_xmp: br#"<a HDRGainMapHeadroom="4"/>"#,
        ..Self::SMALL
    };

    fn encode(self) -> Vec<u8> {
        fn add(properties: &mut Vec<Vec<u8>>, property: Vec<u8>) -> u8 {
            properties.push(property);
            u8::try_from(properties.len()).unwrap()
        }
        let color = |profile: &[u8]| avif_box(*b"colr", &[b"prof", profile].concat());
        let mut properties = Vec::new();
        let mut picture = |picture: HeicPicture| {
            let associated = picture
                .properties()
                .map(|property| add(&mut properties, property));
            (*b"hvc1", picture.data.to_vec(), associated.to_vec())
        };
        let mut items = vec![picture(self.picture)];
        let mut references = Vec::new();
        let mut groups = Vec::new();
        let gain_map = self.gain_map.map(&mut picture);
        if let Some(profile) = self.profile {
            items[0].2.push(add(&mut properties, color(profile)));
        }
        if !self.unused_profile.is_empty() {
            add(&mut properties, color(self.unused_profile));
        }
        if let Some(mut gain_map) = gain_map {
            let turns = avif_box(*b"irot", &[self.gain_map_turns]);
            gain_map.2.push(add(&mut properties, turns));
            if self.auxiliary_type.is_empty() {
                add_avif_item(&mut items, gain_map);
                let metadata = [vec![0], iso_gain_map(false)].concat();
                add_avif_item(&mut items, (*b"tmap", metadata, vec![1]));
                references.extend(avif_box(*b"dimg", &[0, 3, 0, 2, 0, 1, 0, 2]));
                let group = [0, 0, 0, 9, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 1];
                groups.extend(avif_full_box(*b"altr", 0, &group));
            } else {
                let kind = [self.auxiliary_type, &[0]].concat();
                let kind = avif_full_box(*b"auxC", 0, &kind);
                gain_map.2.push(add(&mut properties, kind));
                add_avif_item(&mut items, gain_map);
                let repeated = [&[0, 2, 0x03, 0xE8][..], &[0, 1].repeat(1_000)].concat();
                let repeated = avif_box(*b"auxl", &repeated).repeat(self.repeated_references);
                let reference = [&[0, 2, 0, 1, 0, 1][..], &repeated].concat();
                references.extend(avif_box(*b"auxl", &reference));
            }
        }
        for (kind, data, image) in [
            (*b"Exif", self.exif, 1),
            (*b"mime", self.xmp, 1),
            (*b"mime", self.gain_map_xmp, 2),
        ] {
            if !data.is_empty() {
                let id = add_avif_item(&mut items, (kind, data.to_vec(), Vec::new()));
                references.extend(avif_box(*b"cdsc", &[0, id, 0, 1, 0, image]));
            }
        }
        let boxes = [
            avif_box(*b"ipco", &properties.concat()),
            avif_full_box(*b"iref", 0, &references),
            avif_box(*b"grpl", &groups),
        ];
        avif_file(*b"heic", items, 1, boxes)
    }
}

/// `gradient.heic` with a profile.
#[cfg(feature = "heic")]
fn heic_with_profile(profile: &[u8]) -> Vec<u8> {
    let mut file = fixture("gradient.heic");
    let color = avif_box(*b"colr", &[b"prof", profile].concat());
    let added = u32::try_from(color.len()).unwrap();
    // `meta`, `iprp`, `ipco` and `ipma`. The last one lists one more property.
    for (start, added) in [(28, added + 1), (156, added + 1), (164, added), (348, 1)] {
        change_u32(&mut file, start, |length| length + added);
    }
    // Where the picture starts.
    change_u32(&mut file, 93, |offset| offset + added + 1);
    file[366] += 1;
    file.insert(371, 5);
    file.splice(348..348, color);
    file
}

#[cfg(feature = "heic")]
fn assert_heic_with_profile_fits(length: usize) {
    let measuring = start_measuring();
    let profile = color_profile(length);
    let file = heic_with_profile(&profile);
    drop(profile);
    thread_pool(1).install(|| {
        assert_all_ceilings_hold(&measuring, "HEIC with a profile", 0, &|limits| {
            let image = decode_memory(&file, limits)?;
            assert_uses_profile(&image, length);
            Ok(image.memory_cost_bytes)
        });
    });
}

#[cfg(feature = "heic")]
#[test]
fn heic_images_count_every_copy_of_a_profile() {
    assert_heic_with_profile_fits(PROFILES_AROUND_AN_IMAGE[0]);
}

#[cfg(feature = "heic")]
#[test]
fn heic_images_count_every_copy_of_a_large_profile() {
    assert_heic_with_profile_fits(PROFILES_AROUND_AN_IMAGE[1]);
}

/// Makes a file that `libheif` opens and our parser does not, because it has fewer
/// associations than it announces.
#[cfg(feature = "heic")]
fn heic_for_libheif(mut file: Vec<u8>) -> Vec<u8> {
    let ipma = file.windows(4).position(|kind| kind == b"ipma").unwrap();
    change_u32(&mut file, ipma + 8, |entries| entries + 1);
    file
}

/// The size of the profile is known only once it is copied.
#[cfg(feature = "heic")]
#[test]
fn heic_profiles_count_without_the_container() {
    let measuring = start_measuring();
    let pool = thread_pool(1);
    let file = Heic {
        picture: HEIC_COLOR,
        profile: Some(&color_profile(7 * MIB)),
        ..Heic::SMALL
    };
    let file = heic_for_libheif(file.encode());
    // `libheif` reports a profile above the limit as another error.
    for bytes in (15..28).map(|halves| halves * MIB / 2) {
        let (image, peak) = peak_of(&measuring, || {
            pool.install(|| decode_memory(&file, ceiling(bytes)))
        });
        match image {
            Ok(image) => assert_uses_profile(&image, 7 * MIB),
            Err(error) => assert!(is_limit_error(&error), "{error}"),
        }
        assert!(
            peak <= bytes + FIXED,
            "{peak} bytes with a ceiling of {bytes}"
        );
    }
}

/// Whatever the memory limit is. `libheif` refuses larger profiles, also those that nothing
/// uses.
#[cfg(feature = "heic")]
#[test]
fn heic_profiles_and_metadata_have_a_fixed_limit() {
    let _measuring = start_measuring();
    let decode = |file: Heic<'_>| decode_memory(&file.encode(), ceiling(512 * MIB));
    let small = Heic::SMALL;
    let long = color_profile(17 * MIB);
    let used = Heic {
        profile: Some(&long),
        ..small
    };
    let unused = Heic {
        unused_profile: &long,
        ..small
    };
    for file in [used, unused] {
        assert!(matches!(decode(file), Err(DecodeError::Decoder(_))));
    }
    // All metadata counts together.
    let block = |mib| [&b"\0\0\0\0II\x2a\0\x08"[..], &vec![0; mib * MIB]].concat();
    for (exif, xmp, kept) in [(17, 1, [false, true]), (9, 9, [true, false])] {
        let file = Heic {
            exif: &block(exif),
            xmp: &block(xmp),
            ..small
        };
        let metadata = &decode(file).unwrap().metadata;
        assert_eq!([metadata.exif.is_some(), metadata.xmp.is_some()], kept);
    }
}

/// The container keeps a copy of the profile, and needs more room with the pixels than the
/// converted image does.
#[cfg(feature = "heic")]
#[test]
fn heic_images_count_profiles_that_are_not_copied() {
    const LENGTH: usize = 6_700 * KIB;
    let measuring = start_measuring();
    let file = Heic {
        picture: HEIC_COLOR,
        unused_profile: &color_profile(LENGTH),
        ..Heic::SMALL
    };
    let file = file.encode();
    let name = "HEIC with an unused profile";
    let decode = |limits| image_bytes(&file, limits);
    thread_pool(1).install(|| {
        assert_all_ceilings_hold(&measuring, name, 0, &decode);
        // The planes, which `libheif` has, take three bytes for every two pixels.
        let accepted = tightest_ceiling(name, &decode);
        assert!(accepted >= LENGTH + PIXELS * 3 + PIXELS * 3 / 2);
    });
}

/// `libheif` takes the last profile of an item, and that of another item if there is none.
#[cfg(feature = "heic")]
#[test]
fn heic_images_count_the_profile_that_libheif_uses() {
    const LENGTH: usize = 700 * KIB;
    let measuring = start_measuring();
    let color = |length| avif_box(*b"colr", &[b"prof", &color_profile(length)[..]].concat());
    let [size, config] = HEIC_64X64.properties();
    let properties = [size, config, color(0), color(LENGTH)].concat();
    let picture = |id: u8| {
        let mut associated = vec![1, 2, 3, 4];
        if id == 2 {
            associated.remove(2);
        }
        (*b"hvc1", HEIC_64X64.data.to_vec(), associated)
    };
    let one_tile = vec![0, 0, 0, 0, 0, 64, 0, 64];
    for (name, items) in [
        ("two profiles", vec![picture(1)]),
        ("a grid", vec![(*b"grid", one_tile, vec![1]), picture(2)]),
        ("a copy", vec![(*b"iden", Vec::new(), vec![1]), picture(2)]),
    ] {
        let reference = match items.len() {
            1 => Vec::new(),
            _ => avif_box(*b"dimg", &[0, 1, 0, 1, 0, 2]),
        };
        let boxes = [
            avif_box(*b"ipco", &properties),
            avif_full_box(*b"iref", 0, &reference),
            Vec::new(),
        ];
        let file = avif_file(*b"heic", items, 1, boxes);
        assert_all_ceilings_hold(&measuring, name, 0, &|limits| {
            let image = decode_memory(&file, limits)?;
            assert_uses_profile(&image, LENGTH);
            Ok(image.memory_cost_bytes)
        });
    }
}

/// An image without its metadata is better than none.
#[cfg(feature = "heic")]
#[test]
fn heic_metadata_is_left_out_where_it_does_not_fit() {
    let measuring = start_measuring();
    let mut exif = b"\0\0\0\0II\x2a\0\x08\0\0\0\0\0\0\0\0\0".to_vec();
    exif.resize(MIB, 0);
    // The header is at the end, but the copy keeps what comes before it.
    let mut late_exif = u32::try_from(MIB - 18).unwrap().to_be_bytes().to_vec();
    late_exif.resize(MIB - 14, 0);
    late_exif.extend(&exif[4..18]);
    let mut xmp = b"<a/>".to_vec();
    xmp.resize(MIB, b' ');
    for (name, exif, xmp, enough) in [
        ("HEIC with EXIF", &exif[..], &[][..], MIB * 5 / 2),
        ("HEIC with XMP", &[][..], &xmp[..], MIB * 11 / 2),
        ("HEIC with both", &late_exif[..], &xmp[..], MIB * 13 / 2),
    ] {
        let file = Heic {
            profile: Some(&color_profile(MIB / 2)),
            exif,
            xmp,
            ..Heic::SMALL
        };
        let file = file.encode();
        let metadata = |limits| {
            let metadata = &decode_memory(&file, limits).expect(name).metadata;
            [metadata.exif.is_some(), metadata.xmp.is_some()]
        };
        let expected = [!exif.is_empty(), !xmp.is_empty()];
        assert_eq!(metadata(ceiling(enough)), expected, "{name}");
        assert_eq!(metadata(ceiling(MIB * 5 / 4)), [false; 2], "{name}");
        let decode = |limits| image_bytes(&file, limits);
        assert_all_ceilings_hold(&measuring, name, 0, &decode);
        let ceilings = (10..56).map(|eighths| eighths * MIB / 8);
        assert_peaks_fit(&measuring, name, 0, ceilings, &decode);
    }
}

/// The reference in the value makes the parser copy it.
#[cfg(feature = "heic")]
#[test]
fn heic_xmp_counts_what_the_parser_takes() {
    let measuring = start_measuring();
    let xmp = xmp_with_rating(500 * KIB);
    let file = Heic {
        xmp: &xmp,
        ..Heic::SMALL
    };
    let file = file.encode();
    let name = "HEIC with XMP";
    let decode = |limits| image_bytes(&file, limits);
    assert_all_ceilings_hold(&measuring, name, 0, &decode);
    let ceilings = (4..48).map(|sixteenths| sixteenths * MIB / 16);
    assert_peaks_fit(&measuring, name, 0, ceilings, &decode);

    let xmp = |limits| decode_memory(&file, limits).unwrap().metadata.xmp.clone();
    assert_eq!(xmp(ceiling(3 * MIB)).unwrap().rating, Some(4.0));
    assert!(xmp(ceiling(MIB)).is_none());
}

#[cfg(feature = "heic")]
#[test]
fn heic_gain_maps_count_beside_the_base_image() {
    let measuring = start_measuring();
    let file = Heic {
        gain_map: Some(HEIC_COLOR),
        profile: Some(&color_profile(500 * KIB)),
        ..Heic::SMALL
    };
    let name = "HEIC with a gain map";
    assert!(assert_gain_map_file_fits(&measuring, name, &file.encode(), 0) > 0);
}

/// What a gain map takes depends on its channels, and nothing else may keep it out.
#[cfg(feature = "heic")]
#[test]
fn heic_gain_maps_are_kept_where_they_fit() {
    let measuring = start_measuring();
    for (name, gain_map) in [("in color", HEIC_COLOR), ("in gray", HEIC_GRAY)] {
        let file = Heic {
            gain_map: Some(gain_map),
            profile: Some(&color_profile(100 * KIB)),
            ..Heic::SMALL
        };
        let file = file.encode();
        thread_pool(1).install(|| {
            assert_gain_maps_are_kept_where_they_fit(&measuring, name, &file);
        });
    }
}

/// Broken ones as well, which shows that they are not decoded first.
#[cfg(feature = "heic")]
#[test]
fn heic_gain_maps_that_do_not_fit_are_reported_as_such() {
    let _measuring = start_measuring();
    // A long unit of a type that no decoder reads comes behind the picture.
    let mut long = HEIC_64X64.data.to_vec();
    long.extend(u32::try_from(MIB).unwrap().to_be_bytes());
    long.extend([62 << 1, 1]);
    long.resize(long.len() + MIB - 2, 0xFF);
    let long = HeicPicture {
        data: long.leak(),
        ..HEIC_64X64
    };
    let broken = HeicPicture {
        data: &[0, 0, 0, 1, 0],
        ..HEIC_COLOR
    };
    for start in [Heic::SMALL, Heic::APPLE] {
        for (gain_map, is_broken) in [(broken, true), (long, false)] {
            let file = Heic {
                gain_map: Some(gain_map),
                ..start
            };
            let file = file.encode();
            let status = |bytes| decode_memory(&file, ceiling(bytes)).unwrap().gain_map;
            let small = status(MIB / 2 - 32 * KIB);
            assert!(
                matches!(
                    small,
                    Some(GainMapStatus::NotApplied(GainMapSkipReason::TooLarge))
                ),
                "{small:?}"
            );
            match status(8 * MIB) {
                Some(GainMapStatus::NotApplied(GainMapSkipReason::Malformed)) if is_broken => {}
                Some(GainMapStatus::Applied { .. }) if !is_broken => {}
                status => panic!("{status:?}"),
            }
        }
    }
}

/// The samples of such a gain map are made beside the planes, and turned into a second copy.
#[cfg(feature = "heic")]
#[test]
fn turned_apple_gain_maps_count_twice() {
    let measuring = start_measuring();
    let smallest_ceiling = |gain_map_turns| {
        let file = Heic {
            gain_map: Some(HEIC_GRAY),
            gain_map_turns,
            unused_profile: &color_profile(300 * KIB),
            ..Heic::APPLE
        };
        let name = "HEIC with a gain map by Apple";
        let file = file.encode();
        let missing = assert_gain_map_file_fits(&measuring, name, &file, 0);
        thread_pool(1).install(|| missing + tightest_ceiling(name, &|l| image_bytes(&file, l)))
    };
    // One byte per pixel in the plane, and two in each copy of the samples.
    assert!(smallest_ceiling(0) >= PIXELS * 3);
    assert!(smallest_ceiling(1) >= PIXELS * 4);
}

/// XMP and EXIF that are left out must not turn into a gain map with another headroom.
#[cfg(feature = "heic")]
#[test]
fn apple_gain_maps_do_not_change_where_metadata_does_not_fit() {
    let measuring = start_measuring();
    let xmp = |headroom: u8, length| {
        // The parser copies a value with a reference.
        let mut xmp = format!("<a HDRGainMapHeadroom=\"&#{};", b'0' + headroom).into_bytes();
        xmp.resize(length - 3, b' ');
        xmp.extend(b"\"/>");
        xmp
    };
    // The EXIF directory and the note of the camera in it, which stands for 8 times as bright.
    let mut exif = [0; 4].to_vec();
    exif.extend(exif_block(&[(0x8769, 4, 1, 26)], (0, 0, 0, 0), 26));
    exif.extend(&exif_block(&[(0x927C, 7, 32, 44)], (0, 0, 0, 0), 26)[8..]);
    exif.extend(b"Apple iOS\0\0\x01II\x01\0\x21\0\x04\0\x01\0\0\0\x01\0\0\0\0\0\0\0");
    let mut long_exif = exif.clone();
    long_exif.resize(400 * KIB, 0);
    let [short, long, last] = [xmp(2, 100), xmp(4, 400 * KIB), xmp(4, 100)];
    for (name, gain_map_xmp, xmp, exif, stops) in [
        ("XMP of the gain map", &long[..], &short[..], &exif[..], 2.0),
        ("XMP of the image", &[], &long, &exif, 2.0),
        ("XMP that is not needed", &last, &long, &exif, 2.0),
        ("EXIF", &[], &[], &long_exif, 3.0),
    ] {
        let file = Heic {
            gain_map: Some(HEIC_64X64),
            gain_map_xmp,
            xmp,
            exif,
            ..Heic::APPLE
        };
        let file = file.encode();
        let decode = |limits| image_bytes(&file, limits);
        let ceilings = || (4..40).map(|sixteenths| sixteenths * MIB / 16);
        assert_all_ceilings_hold(&measuring, name, 0, &decode);
        assert_peaks_fit(&measuring, name, 0, ceilings(), &decode);
        let mut applied = 0;
        for bytes in ceilings() {
            match decode_memory(&file, ceiling(bytes)).unwrap().gain_map {
                Some(GainMapStatus::Applied { headroom_stops, .. }) => {
                    assert!((headroom_stops - stops).abs() < 1e-6, "{name}, {bytes}");
                    applied += 1;
                }
                Some(GainMapStatus::NotApplied(GainMapSkipReason::TooLarge)) => {}
                status => panic!("{name}, {bytes}: {status:?}"),
            }
        }
        assert!(applied > 0, "{name}");
    }
}

/// `libheif` takes quadratic time to list auxiliary images, which took two minutes for this file
/// with 130,000 references. The list also takes 12 bytes for each.
#[cfg(feature = "heic")]
#[test]
fn repeated_references_do_not_stall_a_heic() {
    let measuring = start_measuring();
    let file = Heic {
        gain_map: Some(HEIC_64X64),
        repeated_references: 130,
        ..Heic::APPLE
    };
    let file = file.encode();
    for file in [heic_for_libheif(file.clone()), file] {
        let started = std::time::Instant::now();
        let decode = || decode_memory(&file, ceiling(4 * MIB)).unwrap();
        let (image, peak) = peak_of(&measuring, decode);
        assert!(started.elapsed().as_secs() < 5, "{:?}", started.elapsed());
        assert!(peak < MIB, "{peak} bytes");
        assert_gain_map_is_applied(&image);
    }
}

/// Without our parser, each look at the type of an auxiliary image copies it. All 900 copies of a
/// type with 16 MiB took 16 times as long as `libheif` takes to open the file. This counts the
/// copies, because their time depends on what else the machine does.
#[cfg(feature = "heic")]
#[test]
fn repeated_references_do_not_copy_a_long_type_each_time() {
    let _measuring = start_measuring();
    let file = Heic {
        gain_map: Some(HEIC_64X64),
        repeated_references: 900,
        auxiliary_type: &vec![b'x'; LARGE_ALLOCATION],
        ..Heic::APPLE
    };
    let file = file.encode();
    let copies = |file: &[u8]| {
        let before = LARGE_ALLOCATIONS.load(Ordering::SeqCst);
        let image = decode_memory(file, ceiling(64 * MIB)).unwrap();
        assert!(image.gain_map.is_none(), "{:?}", image.gain_map);
        LARGE_ALLOCATIONS.load(Ordering::SeqCst) - before
    };
    assert_eq!(copies(&file), 0);
    // `MAX_COPIED_TYPES`.
    assert_eq!(copies(&heic_for_libheif(file)), 64);
}

/// How often a file has the name of such a reference says nothing about its gain map.
#[cfg(feature = "heic")]
#[test]
fn text_in_a_heic_does_not_change_its_gain_map() {
    let _measuring = start_measuring();
    let xmp = format!("<a HDRGainMapHeadroom='4'>{}</a>", "auxl".repeat(20));
    for gain_map in [None, Some(HEIC_64X64)] {
        let file = Heic {
            gain_map,
            xmp: xmp.as_bytes(),
            ..Heic::APPLE
        };
        for file in [file.encode(), heic_for_libheif(file.encode())] {
            let image = decode_memory(&file, ceiling(MIB)).unwrap();
            match gain_map {
                Some(_) => assert_gain_map_is_applied(&image),
                None => assert!(image.gain_map.is_none(), "{:?}", image.gain_map),
            }
        }
    }
}

/// `libheif` takes the first gain map of an image, and none of another image.
#[cfg(feature = "heic")]
#[test]
fn a_heic_uses_the_first_gain_map_of_its_image() {
    let _measuring = start_measuring();
    let kind = |urn: &[u8]| avif_full_box(*b"auxC", 0, &[urn, &[0]].concat());
    let [size, config] = HEIC_64X64.properties();
    let [large, large_config] = HEIC_COLOR.properties();
    let other = kind(b"urn:com:apple:photo:2020:aux:another");
    let properties = [
        size,
        config,
        large,
        large_config,
        kind(APPLE_GAIN_MAP),
        other,
    ]
    .concat();
    let picture = |properties: &[u8]| (*b"hvc1", HEIC_64X64.data.to_vec(), properties.to_vec());
    let large = |kind| (*b"hvc1", HEIC_COLOR.data.to_vec(), vec![3, 4, kind]);
    // Two images, the gain map of the second one, and three pictures of the main image: one of
    // another kind, and two gain maps. Only the first of those fits.
    let items = vec![
        picture(&[1, 2]),
        picture(&[1, 2]),
        large(5),
        large(6),
        picture(&[1, 2, 5]),
        large(5),
        (
            *b"mime",
            b"<a HDRGainMapHeadroom='4'/>".to_vec(),
            Vec::new(),
        ),
    ];
    let reference = |kind: &[u8; 4], from, to| avif_box(*kind, &[0, from, 0, 1, 0, to]);
    let of_another = reference(b"auxl", 3, 2);
    let of_the_image = [6, 4, 5].map(|id| reference(b"auxl", id, 1)).concat();
    let description = reference(b"cdsc", 7, 1);
    // `libheif` ignores a second list, and `uuid` boxes have a longer header.
    let ignored = avif_full_box(*b"iref", 0, &reference(b"auxl", 3, 1));
    let long_header = avif_box(*b"uuid", &[&[0xFF; 16][..], &[0, 3, 0, 1, 0, 2]].concat());
    let file = |references: &[&[u8]]| {
        let references = avif_full_box(*b"iref", 0, &references.concat());
        let boxes = [
            avif_box(*b"ipco", &properties),
            [&references[..], &ignored].concat(),
            Vec::new(),
        ];
        avif_file(*b"heic", items.clone(), 1, boxes)
    };
    let both = file(&[&of_another, &of_the_image, &description]);
    let long = file(&[&long_header, &of_another, &of_the_image, &description]);
    let none = file(&[&of_another, &description]);
    for [both, none] in [
        [both.clone(), none.clone()],
        [both, none.clone()].map(heic_for_libheif),
        [long, none],
    ] {
        assert_gain_map_is_applied(&decode_memory(&both, ceiling(256 * KIB)).unwrap());
        let image = decode_memory(&none, ceiling(256 * KIB)).unwrap();
        assert!(image.gain_map.is_none(), "{:?}", image.gain_map);
    }
}

/// `libheif` refuses a picture of another size than its item declares, but not one of an item
/// that declares none.
#[cfg(feature = "heic")]
#[test]
fn heic_gain_maps_that_declare_no_size_fit() {
    let measuring = start_measuring();
    for start in [Heic::SMALL, Heic::APPLE] {
        let file = Heic {
            gain_map: Some(HEIC_COLOR),
            ..start
        };
        let mut file = file.encode();
        let size = file.windows(4).rposition(|kind| kind == b"ispe").unwrap();
        file[size..][..4].copy_from_slice(b"free");
        let image = decode_memory(&file, ceiling(8 * MIB)).unwrap();
        assert_gain_map_is_applied(&image);
        let decode = |limits| image_bytes(&file, limits);
        let ceilings = (4..64).map(|sixteenths| sixteenths * MIB / 16);
        assert_peaks_fit(&measuring, "no size", 0, ceilings, &decode);
    }
}

#[cfg(feature = "heic")]
fn assert_gain_map_is_applied(image: &DecodedImage) {
    let status = &image.gain_map;
    assert!(
        matches!(status, Some(GainMapStatus::Applied { .. })),
        "{status:?}"
    );
}

/// `libheif-rs` copies the type, which can be as long as the file.
#[cfg(feature = "heic")]
#[test]
fn heic_types_of_auxiliary_images_are_not_copied() {
    let measuring = start_measuring();
    let file = Heic {
        gain_map: Some(HEIC_64X64),
        auxiliary_type: &[APPLE_GAIN_MAP, &vec![b'x'; MIB]].concat(),
        ..Heic::APPLE
    };
    let file = file.encode();
    let decode = |limits| image_bytes(&file, limits);
    assert_all_ceilings_hold(&measuring, "a long type", 0, &decode);
    let broken = heic_for_libheif(file.clone());
    let decode = |limits| image_bytes(&broken, limits);
    assert_all_ceilings_hold(&measuring, "a long type without a container", 0, &decode);

    let file = Heic {
        gain_map: Some(HEIC_64X64),
        ..Heic::APPLE
    };
    for file in [file.encode(), heic_for_libheif(file.encode())] {
        let status = &decode_memory(&file, ceiling(MIB)).unwrap().gain_map;
        assert!(
            matches!(status, Some(GainMapStatus::Applied { .. })),
            "{status:?}"
        );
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
    let mut gif = gif(SIZE, &[512]);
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

/// The profile is far larger than the image, so that each copy counts.
#[test]
fn jpeg_images_count_every_copy_of_a_profile() {
    let measuring = start_measuring();
    let profile = color_profile(MIB);
    let file = jpeg((128, 128), 3, &jpeg_profile(&profile), &[]);
    let length = profile.len();
    drop(profile);
    assert_all_ceilings_hold(&measuring, "JPEG with a profile", JPEG_SEGMENT, &|limits| {
        let image = decode_memory(&file, limits)?;
        assert_uses_profile(&image, length);
        Ok(image.memory_cost_bytes)
    });
}

#[test]
fn jpeg_previews_count_every_copy_of_a_profile() {
    let measuring = start_measuring();
    let file = jpeg((128, 128), 3, &jpeg_profile(&color_profile(MIB)), &[]);
    assert_preview_with_profile_fits(&measuring, "profile.jpg", &file, JPEG_SEGMENT);
}

/// The file is in memory until the pixels are decoded.
fn assert_preview_with_profile_fits(measuring: &Measuring, name: &str, file: &[u8], codec: usize) {
    let path = write_file(name, file);
    let preview = |limits| decode_file_preview(&path, limits, THUMBNAIL);
    let expected = preview(ceiling(512 * MIB)).expect(name).pixels;
    let beside = read_bytes(&path) + codec;
    assert_ceilings_hold(measuring, name, beside, &|limits| {
        let pixels = preview(limits)?.pixels;
        assert!(pixels == expected, "{name} with {limits:?}");
        Ok(size_of_val(pixels.as_slice()))
    });
}

/// However much of it there is, and wherever it is.
#[test]
fn jpeg_metadata_that_nothing_uses_takes_no_memory() {
    let measuring = start_measuring();
    let broken_profile = || {
        let mut segments = jpeg_profile(&color_profile(2 * MIB));
        segments[1].1[12] = 1;
        segments
    };
    let small_segments = vec![(0xE2, b"ICC_PROFILE\0\x01\x01a".to_vec()); 40_000];
    let extended_xmp = |total: u32| {
        let mut data = b"http://ns.adobe.com/xmp/extension/\0".to_vec();
        data.extend([b'0'; 32]);
        data.extend(total.to_be_bytes());
        let length = 60_000_u32;
        let segment = |index: u32| {
            let offset = (index * length).to_be_bytes();
            (
                0xE1,
                [&data[..], &offset, &vec![b' '; length as usize]].concat(),
            )
        };
        (0..total / length).map(segment).collect::<Vec<_>>()
    };
    let size = (128, 128);
    let plain = jpeg(size, 3, &[], &[]);
    let decode = |file: &[u8]| {
        let (image, peak) = peak_of(&measuring, || decode_memory(file, ceiling(512 * MIB)));
        image.unwrap();
        peak
    };
    decode(&plain);
    let expected = decode(&plain) + JPEG_SEGMENT + FIXED;
    for (name, segments) in [
        ("a broken profile", broken_profile()),
        ("many segments of a profile", small_segments),
        ("extended XMP", extended_xmp(2_100_000)),
    ] {
        for (place, file) in [
            ("before", jpeg(size, 3, &segments, &[])),
            ("behind", jpeg(size, 3, &[], &segments)),
        ] {
            let peak = decode(&file);
            assert!(
                peak <= expected,
                "{name} {place} the pixels: {peak} bytes, {expected} without"
            );
        }
    }
}

/// As much text as fits into a segment, and what XML parsers keep of it.
fn jpeg_xmp_packets() -> Vec<(&'static str, String)> {
    let length = JPEG_SEGMENT - 1_000;
    let name = "a".repeat(length / 2 - 10);
    let attributes = (0..8_000).map(|index| format!("{index:x}=''"));
    let item = "<Item Length=''/>";
    let items = item.replace("''", "'1'").repeat(length / 20);
    vec![
        ("a mismatched end", format!("<{name}></b{name}>")),
        ("many elements", "<a>".repeat(length / 3)),
        (
            "many attributes",
            format!("<a {}>", attributes.collect::<Vec<_>>().concat()),
        ),
        ("many items", format!("<Directory>{items}</Directory>")),
    ]
}

#[test]
fn jpeg_xmp_counts_what_the_parsers_take() {
    let measuring = start_measuring();
    for (name, xmp) in jpeg_xmp_packets() {
        let file = jpeg((8, 8), 3, &[jpeg_xmp(xmp.as_bytes())], &[]);
        let decode = |limits| image_bytes(&file, limits);
        decode(ceiling(512 * MIB)).expect(name);
        let ceilings = (1..32).map(|step| step * 64 * KIB);
        assert_peaks_fit(&measuring, name, JPEG_SEGMENT, ceilings, &decode);

        // It is read beside the profile.
        let mut segments = jpeg_profile(&color_profile(MIB));
        segments.push(jpeg_xmp(xmp.as_bytes()));
        let file = jpeg((8, 8), 3, &segments, &[]);
        let decode = |limits| image_bytes(&file, limits);
        assert_all_ceilings_hold(&measuring, name, JPEG_SEGMENT, &decode);
    }
}

/// XMP of further images is read beside the pixels.
#[test]
fn jpeg_gain_map_xmp_counts_what_the_parser_takes() {
    let measuring = start_measuring();
    for (name, xmp) in jpeg_xmp_packets() {
        let second = jpeg((8, 8), 1, &[jpeg_xmp(xmp.as_bytes())], &[]);
        let file = jpeg_with_images(&jpeg((8, 8), 3, &[], &[]), &[second]);
        let decode = |limits| image_bytes(&file, limits);
        decode(ceiling(512 * MIB)).expect(name);
        let ceilings = (1..32).map(|step| step * 64 * KIB);
        assert_peaks_fit(&measuring, name, JPEG_SEGMENT, ceilings, &decode);
    }
}

/// The profile of the HDR image needs more room than the samples and the conversion.
#[test]
fn jpeg_gain_maps_count_beside_the_base_image() {
    let measuring = start_measuring();
    let mut segments = jpeg_profile(&color_profile(4 * MIB));
    segments.push(jpeg_gain_map_metadata(true));
    let gain_map = jpeg((640, 640), 1, &segments, &[]);
    let image = jpeg((256, 256), 3, &jpeg_profile(&color_profile(500 * KIB)), &[]);
    let file = jpeg_with_images(&image, &[gain_map]);
    drop((segments, image));
    let name = "JPEG with a gain map";
    assert!(assert_gain_map_file_fits(&measuring, name, &file, JPEG_SEGMENT) > 0);
}

/// The 8-bit samples are free before the conversion, so they fit into the room for it.
#[test]
fn jpeg_gain_maps_need_room_only_for_the_samples_that_stay() {
    let measuring = start_measuring();
    let gain_map = jpeg((640, 640), 1, &[jpeg_gain_map_metadata(false)], &[]);
    let file = jpeg_with_images(&jpeg((128, 128), 3, &[], &[]), &[gain_map]);
    thread_pool(1).install(|| {
        let accepted = tightest_ceiling("JPEG", &|limits| image_bytes(&file, limits));
        // The samples keep 800 KiB, and need 1,200 KiB for a moment.
        let status = decode_memory(&file, ceiling(accepted + MIB))
            .unwrap()
            .gain_map;
        let is_applied = matches!(status, Some(GainMapStatus::Applied { .. }));
        assert!(is_applied, "{status:?}");
        assert_gain_maps_are_kept_where_they_fit(&measuring, "a small image", &file);

        // Here they need more for a moment than the converted image takes.
        let gain_map = jpeg((640, 640), 1, &[jpeg_gain_map_metadata(false)], &[]);
        let file = jpeg_with_images(&jpeg((8, 8), 3, &[], &[]), &[gain_map]);
        assert_gain_maps_are_kept_where_they_fit(&measuring, "a tiny image", &file);
    });
}

#[test]
fn jpeg_gain_maps_are_kept_where_they_fit() {
    let measuring = start_measuring();
    let turned = [
        &b"Exif\0\0"[..],
        &exif_block(&[(0x0112, 3, 1, 6)], (0, 0, 0, 0), 64),
    ]
    .concat();
    // `moxcms` does not compute such curves, so there are no tables of what they give.
    let mut stored_curves = moxcms::ColorProfile::new_display_p3();
    let curve = moxcms::ToneReprCurve::Lut(vec![0, 20_000, u16::MAX]);
    stored_curves.red_trc = Some(curve.clone());
    stored_curves.green_trc = Some(curve.clone());
    stored_curves.blue_trc = Some(curve);
    let stored_curves = stored_curves.encode().unwrap();
    let square = (256, 256);
    for (name, segments, image, gain_map, components) in [
        ("as many pixels", vec![], square, square, 3),
        // Rows of 8,192 pixels, eight of which are read together.
        (
            "a turned image",
            vec![(0xE1, turned.clone())],
            (16, 8_192),
            (512, 512),
            3,
        ),
        // Fewer pixels than are read together.
        (
            "a small turned image",
            vec![(0xE1, turned)],
            (4, 8_192),
            (256, 128),
            1,
        ),
        (
            "a profile",
            jpeg_profile(&color_profile(100 * KIB)),
            square,
            (512, 512),
            3,
        ),
        (
            "stored curves",
            jpeg_profile(&stored_curves),
            square,
            (512, 512),
            3,
        ),
    ] {
        let gain_map = jpeg(gain_map, components, &[jpeg_gain_map_metadata(false)], &[]);
        let file = jpeg_with_images(&jpeg(image, 3, &segments, &[]), &[gain_map]);
        thread_pool(1).install(|| {
            assert_gain_maps_are_kept_where_they_fit(&measuring, name, &file);
        });
    }
}

/// Compares the smallest ceiling that keeps the gain map with what is really taken then.
fn assert_gain_maps_are_kept_where_they_fit(measuring: &Measuring, name: &str, file: &[u8]) {
    let is_applied = |image: &DecodedImage| match &image.gain_map {
        Some(GainMapStatus::Applied { .. }) => true,
        Some(GainMapStatus::NotApplied(GainMapSkipReason::TooLarge)) => false,
        status => panic!("{name}: {status:?}"),
    };
    let decode = |bytes| peak_of(measuring, || decode_memory(file, ceiling(bytes)).unwrap());
    let accepted = tightest_ceiling(name, &|limits| image_bytes(file, limits));
    let (mut left_out, mut kept) = (accepted - 1, accepted + 8 * MIB);
    while kept - left_out > KIB {
        let middle = usize::midpoint(left_out, kept);
        if is_applied(&decode(middle).0) {
            kept = middle;
        } else {
            left_out = middle;
        }
    }
    let (image, peak) = decode(kept);
    assert!(is_applied(&image), "{name}");
    assert!(
        peak <= kept + FIXED,
        "{name}: {peak} bytes with a ceiling of {kept}"
    );
    // A smaller ceiling refuses the image itself.
    assert!(
        kept <= accepted + KIB || kept <= peak + FIXED,
        "{name}: needs {kept} bytes and takes {peak}"
    );
}

/// A thumbnail without metadata comes before a gain map that does not fit. It must not be
/// taken for the gain map, whose metadata the image has as well.
#[test]
fn no_other_image_replaces_a_jpeg_gain_map_that_does_not_fit() {
    let _measuring = start_measuring();
    let thumbnail = jpeg((8, 8), 1, &[], &[]);
    let mut segments = jpeg_profile(&color_profile(4 * MIB));
    segments.push(jpeg_gain_map_metadata(true));
    let gain_map = jpeg((8, 8), 1, &segments, &[]);
    let image = jpeg((128, 128), 3, &[jpeg_gain_map_metadata(false)], &[]);
    let file = jpeg_with_images(&image, &[thumbnail, gain_map]);
    let status = |bytes| decode_memory(&file, ceiling(bytes)).unwrap().gain_map;
    let refused = status(2 * MIB);
    assert!(
        matches!(
            refused,
            Some(GainMapStatus::NotApplied(GainMapSkipReason::TooLarge))
        ),
        "{refused:?}"
    );
    let applied = status(32 * MIB);
    assert!(
        matches!(applied, Some(GainMapStatus::Applied { .. })),
        "{applied:?}"
    );
}

/// Only XMP tells of such a gain map, so XMP that does not fit must not hide that there is one.
#[test]
fn a_jpeg_gain_map_is_reported_if_its_xmp_does_not_fit() {
    let _measuring = start_measuring();
    let status = |semantic: &str| {
        let attributes =
            (0..6_000).fold(String::new(), |all, index| all + &format!(" a{index}=''"));
        let xmp = format!(
            "<a{attributes}><Directory><Item Semantic='{semantic}' Length='9'/></Directory></a>"
        );
        let file = jpeg((8, 8), 3, &[jpeg_xmp(xmp.as_bytes())], &[]);
        decode_memory(&file, ceiling(256 * KIB)).unwrap().gain_map
    };
    for semantic in ["GainMap", "gainmap"] {
        let reported = status(semantic);
        assert!(
            matches!(
                reported,
                Some(GainMapStatus::NotApplied(GainMapSkipReason::TooLarge))
            ),
            "{semantic}: {reported:?}"
        );
    }
    assert!(status("Depth").is_none());
    // A text about gain maps is none.
    let file = jpeg((8, 8), 3, &[large_jpeg_xmp("GainMap")], &[]);
    let image = decode_memory(&file, ceiling(256 * KIB)).unwrap();
    assert!(image.gain_map.is_none());
}

/// XMP that says nothing but `text`, and takes 0.4 MB to parse.
fn large_jpeg_xmp(text: &str) -> JpegSegment {
    let attributes = (0..6_000).fold(String::new(), |all, index| all + &format!(" a{index}=''"));
    jpeg_xmp(format!("<a{attributes}>{text}</a>").as_bytes())
}

/// Another image in the file can have more XMP than fits.
#[test]
fn large_xmp_of_a_thumbnail_does_not_hide_a_jpeg_gain_map() {
    let _measuring = start_measuring();
    // It can even mention one.
    for text in ["a thumbnail", "made with hdrgm"] {
        let thumbnail = jpeg((8, 8), 1, &[large_jpeg_xmp(text)], &[]);
        let gain_map = jpeg((8, 8), 1, &[jpeg_gain_map_metadata(false)], &[]);
        let file = jpeg_with_images(&jpeg((8, 8), 3, &[], &[]), &[thumbnail, gain_map]);
        let status = decode_memory(&file, ceiling(256 * KIB)).unwrap().gain_map;
        assert!(
            matches!(status, Some(GainMapStatus::Applied { .. })),
            "{text}: {status:?}"
        );
    }
}

/// XMP that is the metadata of a gain map does, so no other image stands in for that one.
#[test]
fn a_jpeg_gain_map_with_large_xmp_is_not_replaced() {
    let _measuring = start_measuring();
    let stops = |file: &[u8], bytes| match decode_memory(file, ceiling(bytes)).unwrap().gain_map {
        Some(GainMapStatus::Applied { headroom_stops, .. }) => Some(headroom_stops),
        Some(GainMapStatus::NotApplied(GainMapSkipReason::TooLarge)) => None,
        status => panic!("{status:?}"),
    };
    let thumbnail = jpeg((8, 8), 1, &[], &[]);
    // Of three stops, while the others have two.
    let xmp = large_jpeg_xmp("<b hdrgm:GainMapMax='3' hdrgm:HDRCapacityMax='3'/>");
    let gain_map = jpeg((8, 8), 1, &[xmp], &[]);
    let other = jpeg((8, 8), 1, &[jpeg_gain_map_metadata(false)], &[]);
    let image = jpeg((8, 8), 3, &[jpeg_gain_map_metadata(false)], &[]);
    for (images, large, small) in [
        ([&thumbnail, &gain_map], 3.0, None),
        ([&gain_map, &thumbnail], 3.0, None),
        ([&gain_map, &other], 3.0, None),
        ([&other, &gain_map], 2.0, Some(2.0)),
    ] {
        let file = jpeg_with_images(&image, &images.map(Clone::clone));
        assert_eq!(stops(&file, 4 * MIB), Some(large));
        assert_eq!(stops(&file, 256 * KIB), small);
    }
}

/// The metadata of the image applies to the first other image that has none of its own.
#[test]
fn large_jpeg_xmp_does_not_change_what_the_metadata_of_the_image_applies_to() {
    let _measuring = start_measuring();
    let status = |images: [&[u8]; 2], bytes| {
        let image = jpeg((8, 8), 3, &[jpeg_gain_map_metadata(false)], &[]);
        let file = jpeg_with_images(&image, &images.map(<[u8]>::to_vec));
        decode_memory(&file, ceiling(bytes)).unwrap().gain_map
    };
    let gain_map = jpeg((8, 8), 1, &[], &[]);
    // The other images are too large for a gain map.
    let xmp = [large_jpeg_xmp("made with hdrgm")];
    let thumbnail = jpeg((2_048, 2_048), 1, &xmp, &[]);
    let applied = status([&gain_map, &thumbnail], 256 * KIB);
    assert!(
        matches!(applied, Some(GainMapStatus::Applied { .. })),
        "{applied:?}"
    );
    // An image with broken XMP is not the one, which only shows once the XMP is read.
    let broken = jpeg((2_048, 2_048), 1, &[large_jpeg_xmp("</b>")], &[]);
    let applied = status([&broken, &gain_map], 4 * MIB);
    assert!(
        matches!(applied, Some(GainMapStatus::Applied { .. })),
        "{applied:?}"
    );
    // Another broken image does not hide the reason.
    for images in [
        [&broken, &gain_map],
        [&b"\xFF\xD8\xFF"[..].to_vec(), &broken],
    ] {
        let refused = status(images.map(Vec::as_slice), 256 * KIB);
        assert!(
            matches!(
                refused,
                Some(GainMapStatus::NotApplied(GainMapSkipReason::TooLarge))
            ),
            "{refused:?}"
        );
    }
}

/// A profile with nothing but a LUT, in which only black makes a difference.
fn cmyk_profile() -> Vec<u8> {
    use moxcms::{DataColorSpace, LutDataType, LutStore, LutType, LutWarehouse, Xyzd};
    // The first channel varies slowest. Lab has its zero in the middle of `a` and `b`.
    let clut = [[65_280, 32_768, 32_768], [0, 32_768, 32_768]]
        .concat()
        .repeat(8);
    let ramps = |count| LutStore::Store16([0, u16::MAX].repeat(count));
    let mut profile = moxcms::ColorProfile::new_srgb();
    for colorant in [
        &mut profile.red_colorant,
        &mut profile.green_colorant,
        &mut profile.blue_colorant,
    ] {
        *colorant = Xyzd::default();
    }
    (profile.red_trc, profile.green_trc, profile.blue_trc) = (None, None, None);
    profile.cicp = None;
    profile.color_space = DataColorSpace::Cmyk;
    profile.pcs = DataColorSpace::Lab;
    profile.lut_a_to_b_perceptual = Some(LutWarehouse::Lut(LutDataType {
        num_input_channels: 4,
        num_output_channels: 3,
        num_clut_grid_points: 2,
        matrix: moxcms::Matrix3d::IDENTITY,
        num_input_table_entries: 2,
        num_output_table_entries: 2,
        input_table: ramps(4),
        clut_table: LutStore::Store16(clut),
        output_table: ramps(3),
        lut_type: LutType::Lut16,
    }));
    profile.encode().unwrap()
}

/// The CMS gets four numbers for each pixel and gives three, and alpha is one more.
#[test]
fn cmyk_images_count_the_scratch_memory_of_the_cms() {
    /// `moxcms` makes a table of about this size for four inks, whatever the image is.
    const CMS_TABLE: usize = 2 * MIB;
    let measuring = start_measuring();
    let file = jpeg((256, 256), 4, &jpeg_profile(&cmyk_profile()), &[]);
    let decode = |limits| image_bytes(&file, limits);
    thread_pool(1).install(|| {
        let codecs = JPEG_SEGMENT + CMS_TABLE;
        assert_ceilings_hold(&measuring, "CMYK JPEG", codecs, &decode);
    });
}

/// Only the first of them can be needed later.
#[test]
fn jpegs_keep_no_profiles_of_further_images() {
    let measuring = start_measuring();
    let further = jpeg((8, 8), 1, &jpeg_profile(&color_profile(300 * KIB)), &[]);
    let file = jpeg_with_images(&jpeg((128, 128), 3, &[], &[]), &vec![further; 12]);
    let decode = |limits| image_bytes(&file, limits);
    assert_all_ceilings_hold(&measuring, "JPEG with many images", JPEG_SEGMENT, &decode);
}

fn tiff_with_tag(tag: u16, bytes: &[u8]) -> Vec<u8> {
    let mut file = Cursor::new(Vec::new());
    let mut encoder = tiff::encoder::TiffEncoder::new(&mut file).unwrap();
    let mut image = encoder
        .new_image::<tiff::encoder::colortype::RGB8>(128, 128)
        .unwrap();
    let tag = tiff::tags::Tag::Unknown(tag);
    image.encoder().write_tag(tag, bytes).unwrap();
    image.write_data(&samples(128 * 128 * 3)).unwrap();
    file.into_inner()
}

#[test]
fn tiff_images_count_every_copy_of_a_profile() {
    let measuring = start_measuring();
    let file = tiff_with_tag(34_675, &color_profile(MIB));
    assert_all_ceilings_hold(&measuring, "TIFF with a profile", 0, &|limits| {
        let image = decode_memory(&file, limits)?;
        assert_uses_profile(&image, MIB);
        Ok(image.memory_cost_bytes)
    });
    assert_preview_with_profile_fits(&measuring, "profile.tif", &file, 0);
}

/// The tables of `tiff` are free before the profile is copied.
#[test]
fn tiff_images_do_not_keep_tables_beside_a_profile() {
    const STRIPS: u32 = 230_000;
    let measuring = start_measuring();
    let mut profile = moxcms::ColorProfile::new_gray_with_gamma(2.2)
        .encode()
        .unwrap();
    profile.resize(8 * MIB, 0);
    let length = u32::try_from(profile.len()).unwrap();
    profile[..4].copy_from_slice(&length.to_be_bytes());
    let mut file = Cursor::new(Vec::new());
    let mut encoder = tiff::encoder::TiffEncoder::new(&mut file).unwrap();
    let mut image = encoder
        .new_image::<tiff::encoder::colortype::Gray8>(1, STRIPS)
        .unwrap();
    image.rows_per_strip(1).unwrap();
    let tag = tiff::tags::Tag::Unknown(34_675);
    image.encoder().write_tag(tag, &profile[..]).unwrap();
    image.write_data(&vec![7; STRIPS as usize]).unwrap();
    let file = file.into_inner();
    let name = "TIFF with many strips and a profile";
    let decode = |limits| image_bytes(&file, limits);
    thread_pool(1).install(|| {
        decode(ceiling(512 * MIB)).unwrap();
        let accepted = tightest_ceiling(name, &decode);
        assert_peaks_fit(&measuring, name, 0, [accepted], &decode);
    });
}

/// `tiff` turns each number of the two tables into 32 bytes while it opens the file.
#[test]
fn tiff_images_count_what_their_tables_of_strips_take() {
    const STRIPS: u32 = 20_000;
    let measuring = start_measuring();
    let mut file = Cursor::new(Vec::new());
    let mut encoder = tiff::encoder::TiffEncoder::new(&mut file).unwrap();
    let mut image = encoder
        .new_image::<tiff::encoder::colortype::Gray8>(1, STRIPS)
        .unwrap();
    image.rows_per_strip(1).unwrap();
    image.write_data(&vec![7; STRIPS as usize]).unwrap();
    let file = file.into_inner();
    let decode = |limits| image_bytes(&file, limits);
    thread_pool(1).install(|| {
        assert_all_ceilings_hold(&measuring, "TIFF with many strips", 0, &decode);
    });
}

/// The parser copies a value with a reference, and keeps a table of attributes.
fn assert_large_xmp_fits(measuring: &Measuring, name: &str, with_xmp: impl Fn(&[u8]) -> Vec<u8>) {
    let attributes = (0..70_000).map(|index| format!("{index:x}=''"));
    let attributes = format!("<a {}>", attributes.collect::<Vec<_>>().concat());
    for xmp in [xmp_with_rating(MIB), attributes.into_bytes()] {
        let file = with_xmp(&xmp);
        let decode = |limits| image_bytes(&file, limits);
        assert_all_ceilings_hold(measuring, name, 0, &decode);
        let ceilings = (5..48).map(|quarters| quarters * MIB / 4);
        assert_peaks_fit(measuring, name, 0, ceilings, &decode);
    }

    let file = with_xmp(&xmp_with_rating(MIB));
    let xmp = |limits| decode_memory(&file, limits).unwrap().metadata.xmp.clone();
    assert_eq!(xmp(ceiling(4 * MIB)).unwrap().rating, Some(4.0));
    assert!(xmp(ceiling(2 * MIB)).is_none());
}

#[test]
fn tiff_xmp_counts_what_the_parser_takes() {
    let measuring = start_measuring();
    assert_large_xmp_fits(&measuring, "TIFF with XMP", |xmp| tiff_with_tag(700, xmp));
}

#[test]
fn webp_xmp_counts_what_the_parser_takes() {
    let measuring = start_measuring();
    assert_large_xmp_fits(&measuring, "WebP with XMP", |xmp| {
        let mut file = webp((128, 128), &color_profile(KIB));
        let length = u32::try_from(xmp.len()).unwrap().to_le_bytes();
        file.extend([b"XMP ", &length[..], xmp].concat());
        file.resize(file.len().next_multiple_of(2), 0);
        let length = u32::try_from(file.len() - 8).unwrap();
        file[4..8].copy_from_slice(&length.to_le_bytes());
        file
    });
}

/// The memory of the codec depends on the pixels, so that of an image without a profile is
/// allowed.
#[test]
fn jxr_images_count_the_copy_of_a_profile() {
    use jxr::{ChannelLayout, EncodeRequest, PixelFormat, SourceImage, SourceSamples};

    let measuring = start_measuring();
    let pixels = samples(128 * 128 * 3);
    let format = PixelFormat::U8(ChannelLayout::Rgb);
    let source = SourceImage::new(128, 128, format, SourceSamples::U8(&pixels)).unwrap();
    let plain = jxr::encode(&source, &EncodeRequest::lossless()).unwrap();
    let decode = |limits| image_bytes(&plain, limits);
    let without = tightest_ceiling("JPEG XR", &decode);
    decode(ceiling(without)).unwrap();
    let (_, codec) = peak_of(&measuring, || decode(ceiling(without)));

    let length = 4 * MIB;
    let file = jxr_with_profile(&plain, &color_profile(length));
    let decode = |limits| {
        let image = decode_memory(&file, limits)?;
        assert_uses_profile(&image, length);
        Ok(image.memory_cost_bytes)
    };
    assert_all_ceilings_hold(&measuring, "JPEG XR with a profile", codec, &decode);
    let with = tightest_ceiling("JPEG XR with a profile", &decode);
    assert_eq!(with, without + length);
}

/// The CMS takes one more number for each pixel, but only with a profile for four channels.
#[test]
fn cmyk_jxr_images_count_the_scratch_memory_of_the_cms() {
    use jxr::{ChannelLayout, EncodeRequest, PixelFormat, SourceImage, SourceSamples};

    const SIDE: u32 = 128;
    const SCRATCH: usize = (SIDE * SIDE) as usize * size_of::<f32>();
    let _measuring = start_measuring();
    let pixels = samples((SIDE * SIDE * 4) as usize);
    let format = PixelFormat::U8(ChannelLayout::Cmyk);
    let source = SourceImage::new(SIDE, SIDE, format, SourceSamples::U8(&pixels)).unwrap();
    let plain = jxr::encode(&source, &EncodeRequest::lossless()).unwrap();
    let needs = |file: &[u8]| {
        thread_pool(1).install(|| tightest_ceiling("CMYK JPEG XR", &|l| image_bytes(file, l)))
    };
    let without = needs(&plain);
    let [cmyk, rgb] = [cmyk_profile(), color_profile(0)];
    let with_cmyk = needs(&jxr_with_profile(&plain, &cmyk));
    assert_eq!(with_cmyk, without + cmyk.len() + SCRATCH);
    let with_rgb = needs(&jxr_with_profile(&plain, &rgb));
    assert_eq!(with_rgb, without + rgb.len());
}

/// Adds a profile and a new directory at the end of the file.
fn jxr_with_profile(file: &[u8], profile: &[u8]) -> Vec<u8> {
    let number = |value: usize| u32::try_from(value).unwrap().to_le_bytes();
    let start = u32::from_le_bytes(*file[4..].first_chunk().unwrap()) as usize;
    let count = u16::from_le_bytes(*file[start..].first_chunk().unwrap());
    let entries = &file[start + 2..][..usize::from(count) * 12];
    let mut result = file.to_vec();
    result.extend(profile);
    result.resize(result.len().next_multiple_of(2), 0);
    let directory = number(result.len());
    result[4..8].copy_from_slice(&directory);
    result.extend((count + 1).to_le_bytes());
    // The tags are sorted, and all others are larger.
    result.extend(
        [
            &b"\x73\x87\x07\0"[..],
            &number(profile.len()),
            &number(file.len()),
        ]
        .concat(),
    );
    result.extend(entries);
    result.extend([0; 4]);
    result
}
