//! Makes the PNG of a copied image, with a bounded amount of memory.

use std::fs::{File, Metadata};
use std::io::{self, BufRead, BufReader, Cursor, Read, Write};
use std::sync::Arc;

use rayon::prelude::*;
use xl_view::color::{OutputTransform, SourceIntensityTarget};
use xl_view::decode::{AnimationFrame, DecodedImage, DecodedTileStore, ImageKey};
use xl_view::units::{mib_to_usize_bytes, u64_from_usize, usize_from_u32};

use super::super::thumbnails::{sdr_transform, srgb8};
use super::{Canceled, ClipboardError};

/// Pixels that one task converts, in buffers on its stack.
const SEGMENT_PIXELS: usize = 1024;
/// Pixels converted between two writes to the encoder.
const BAND_PIXELS: usize = 256 * SEGMENT_PIXELS;
/// The encoder allocates three rows without a check.
const MAX_ROW_BYTES: usize = mib_to_usize_bytes(64);
const IDAT_BYTES: usize = 64 * 1024;
const READ_CHUNK_BYTES: usize = 64 * 1024;
/// What `png` may allocate for the chunks before the pixels.
const HEADER_LIMIT_BYTES: usize = mib_to_usize_bytes(16);
const PNG_SIGNATURE: &[u8] = b"\x89PNG\r\n\x1a\n";

/// The shown pixels, shared with the viewer.
#[derive(Clone, Debug)]
pub(in super::super) struct CopySource {
    pixels: Pixels,
    source_peak: SourceIntensityTarget,
}

/// Premultiplied linear BT.2020 in 16-bit floats.
#[derive(Clone, Debug)]
enum Pixels {
    Still(Arc<DecodedTileStore>),
    Frame(Arc<AnimationFrame>),
}

impl CopySource {
    /// An SVG is copied at the resolution it was drawn at for its preview.
    pub(in super::super) fn from_image(image: &DecodedImage) -> Self {
        Self {
            pixels: Pixels::Still(Arc::clone(&image.store)),
            source_peak: image.source_peak,
        }
    }

    pub(in super::super) fn from_frame(frame: Arc<AnimationFrame>) -> Self {
        let source_peak = SourceIntensityTarget::new(f64::from(frame.source_peak_nits))
            .unwrap_or(SourceIntensityTarget::REFERENCE_WHITE);
        Self {
            pixels: Pixels::Frame(frame),
            source_peak,
        }
    }

    /// Whether these are the pixels of the file, not of an animation frame.
    pub(super) const fn is_still(&self) -> bool {
        matches!(self.pixels, Pixels::Still(_))
    }

    fn dimensions(&self) -> (u32, u32) {
        match &self.pixels {
            Pixels::Still(store) => store.dimensions(),
            Pixels::Frame(frame) => (frame.width, frame.height),
        }
    }

    fn is_opaque(&self) -> bool {
        match &self.pixels {
            Pixels::Still(store) => store.stored_bytes_per_pixel() == 3 * size_of::<u16>(),
            Pixels::Frame(_) => false,
        }
    }

    /// Read in row-major order from pixel `start`.
    fn read(&self, start: usize, mut output: &mut [[f32; 4]]) -> io::Result<()> {
        match &self.pixels {
            Pixels::Still(store) => {
                let width = usize_from_u32(store.dimensions().0);
                let mut next = start;
                while !output.is_empty() {
                    let column = next % width;
                    let count = output.len().min(width - column);
                    let (run, rest) = output.split_at_mut(count);
                    let position = |value: usize| u32::try_from(value).map_err(io::Error::other);
                    store.read_canonical_row_range_rgba_f32(
                        position(next / width)?,
                        position(column)?,
                        run.as_flattened_mut(),
                    )?;
                    next += count;
                    output = rest;
                }
            }
            Pixels::Frame(frame) => {
                let pixels = frame.pixels.as_chunks::<8>().0;
                let run = pixels
                    .get(start..start + output.len())
                    .ok_or_else(|| io::Error::other("the frame has too few pixels"))?;
                for (output, pixel) in output.iter_mut().zip(run) {
                    let samples = pixel.as_chunks::<2>().0;
                    for (output, sample) in output.iter_mut().zip(samples) {
                        *output = half::f16::from_le_bytes(*sample).to_f32();
                    }
                }
            }
        }
        Ok(())
    }
}

/// Bound both length and reserved capacity by `limit`.
fn append(bytes: &mut Vec<u8>, data: &[u8], limit: usize) -> Result<(), ClipboardError> {
    let needed = bytes
        .len()
        .checked_add(data.len())
        .filter(|needed| *needed <= limit)
        .ok_or(ClipboardError::TooLarge)?;
    if needed > bytes.capacity() {
        let capacity = needed.max(bytes.capacity().saturating_mul(2)).min(limit);
        bytes
            .try_reserve_exact(capacity - bytes.len())
            .map_err(|_| ClipboardError::OutOfMemory)?;
    }
    bytes.extend_from_slice(data);
    Ok(())
}

/// Reads all of `reader` if it is not longer than `limit`.
pub(super) fn read_bounded(
    mut reader: impl BufRead,
    limit: usize,
    canceled: &Canceled,
) -> Result<Vec<u8>, ClipboardError> {
    let mut bytes = Vec::new();
    loop {
        canceled.check()?;
        let count = match reader.fill_buf() {
            Ok([]) => return Ok(bytes),
            Ok(data) => {
                append(&mut bytes, data, limit)?;
                data.len()
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => 0,
            Err(error) => return Err(error.into()),
        };
        reader.consume(count);
    }
}

/// Preserve the write error that the PNG encoder would obscure.
struct PngSink {
    bytes: Vec<u8>,
    limit: usize,
    failure: Option<ClipboardError>,
}

impl Write for PngSink {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        match append(&mut self.bytes, data, self.limit) {
            Ok(()) => Ok(data.len()),
            Err(error) => {
                self.failure = Some(error);
                Err(io::Error::other("the copied image cannot be stored"))
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

/// INVARIANT: Encoding the SDR view as 8-bit sRGB needs one band and three rows beyond
/// the PNG, plus worker stacks (`an_image_that_is_too_large_is_not_copied`).
pub(super) fn encode_png(
    source: &CopySource,
    limit: usize,
    canceled: &Canceled,
) -> Result<Vec<u8>, ClipboardError> {
    let mut sink = PngSink {
        bytes: Vec::new(),
        limit,
        failure: None,
    };
    let written = write_png(source, &mut sink, canceled);
    match sink.failure {
        Some(failure) => Err(failure),
        None => written.map(|()| sink.bytes),
    }
}

fn write_png(
    source: &CopySource,
    sink: &mut PngSink,
    canceled: &Canceled,
) -> Result<(), ClipboardError> {
    let (width, height) = source.dimensions();
    let (color, channels) = if source.is_opaque() {
        (png::ColorType::Rgb, 3)
    } else {
        (png::ColorType::Rgba, 4)
    };
    let columns = usize_from_u32(width);
    if columns > MAX_ROW_BYTES / channels {
        return Err(ClipboardError::TooLarge);
    }
    let pixels = columns
        .checked_mul(usize_from_u32(height))
        .ok_or(ClipboardError::TooLarge)?;

    let mut encoder = png::Encoder::new(sink, width, height);
    encoder.set_color(color);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    encoder.set_compression(png::Compression::Fast);
    let mut writer = encoder.write_header()?;
    let mut stream = writer.stream_writer_with_size(IDAT_BYTES)?;

    let transform = sdr_transform(source.source_peak);
    let band_bytes = pixels.min(BAND_PIXELS) * channels;
    let mut band = Vec::new();
    band.try_reserve_exact(band_bytes)
        .map_err(|_| ClipboardError::OutOfMemory)?;
    band.resize(band_bytes, 0);
    for start in (0..pixels).step_by(BAND_PIXELS) {
        canceled.check()?;
        let band = &mut band[..(pixels - start).min(BAND_PIXELS) * channels];
        convert(source, transform, start, channels, band)?;
        stream.write_all(band)?;
    }
    stream.finish()?;
    writer.finish()?;
    Ok(())
}

/// Convert to 8-bit sRGB with straight alpha, omitting alpha for RGB.
fn convert(
    source: &CopySource,
    transform: OutputTransform,
    start: usize,
    channels: usize,
    output: &mut [u8],
) -> io::Result<()> {
    output
        .par_chunks_mut(SEGMENT_PIXELS * channels)
        .enumerate()
        .try_for_each(|(segment, output)| {
            let mut buffer = [[0.0; 4]; SEGMENT_PIXELS];
            let pixels = &mut buffer[..output.len() / channels];
            source.read(start + segment * SEGMENT_PIXELS, pixels)?;
            for (pixel, output) in pixels.iter().zip(output.chunks_exact_mut(channels)) {
                output.copy_from_slice(&srgb8(transform, straight(*pixel))[..channels]);
            }
            Ok(())
        })
}

/// Divides the color by alpha. Transparent pixels have no color.
fn straight(premultiplied: [f32; 4]) -> [f64; 4] {
    let [red, green, blue, alpha] = premultiplied.map(f64::from);
    if alpha <= 0.0 {
        return [0.0; 4];
    }
    [red / alpha, green / alpha, blue / alpha, alpha]
}

/// Reuse the PNG only if the file is unchanged and needs no color or orientation conversion.
pub(super) fn read_plain_png(
    key: &ImageKey,
    limit: usize,
    canceled: &Canceled,
) -> Result<Option<Vec<u8>>, ClipboardError> {
    let is_decoded_file = |metadata: &Metadata| {
        metadata.is_file()
            && metadata.len() == key.source_len
            && metadata
                .modified()
                .is_ok_and(|modified| modified == key.source_modified)
    };
    let path = &key.normalized_path;
    // Checked before opening, which waits forever for a pipe without a writer.
    if key.source_len > u64_from_usize(limit) || !is_decoded_file(&path.metadata()?) {
        return Ok(None);
    }
    let mut file = File::open(path)?;
    if !is_decoded_file(&file.metadata()?) {
        return Ok(None);
    }
    let mut signature = [0; PNG_SIGNATURE.len()];
    file.read_exact(&mut signature)?;
    if signature != PNG_SIGNATURE {
        return Ok(None);
    }
    // Not longer than it was, even if it grows meanwhile.
    let rest = file.take(key.source_len - u64_from_usize(signature.len()));
    let rest = BufReader::with_capacity(READ_CHUNK_BYTES, rest);
    let mut bytes = read_bounded(signature.chain(rest), limit, canceled)?;
    if !is_decoded_file(&path.metadata()?) {
        return Ok(None);
    }
    Ok(plain_png_len(&bytes).map(|len| {
        bytes.truncate(len);
        bytes
    }))
}

/// INVARIANT: Copy only complete, CRC-valid still sRGB PNGs through IEND. Trust an `sRGB`
/// override only if `png` accepts it (`only_plain_srgb_files_are_copied_as_they_are`).
fn plain_png_len(bytes: &[u8]) -> Option<usize> {
    let mut chunks = bytes.strip_prefix(PNG_SIGNATURE)?;
    let (mut has_pixels, mut srgb, mut calibrated) = (false, false, false);
    loop {
        let (length, rest) = chunks.split_first_chunk::<4>()?;
        let length = usize_from_u32(u32::from_be_bytes(*length));
        // The checksum covers the type and the data.
        let (checked, rest) = rest.split_at_checked(length.checked_add(4)?)?;
        let (checksum, rest) = rest.split_first_chunk::<4>()?;
        let mut crc = flate2::Crc::new();
        crc.update(checked);
        if crc.sum() != u32::from_be_bytes(*checksum) {
            return None;
        }
        chunks = rest;
        match checked.first_chunk::<4>()? {
            b"acTL" | b"cICP" | b"cLLI" | b"cLLi" | b"eXIf" | b"iCCP" | b"mDCV" | b"mDCv" => {
                return None;
            }
            // These come before the pixels, or they do not count.
            b"PLTE" | b"cHRM" | b"gAMA" | b"sRGB" | b"tRNS" if has_pixels => return None,
            b"sRGB" if srgb || length != 1 => return None,
            b"sRGB" => srgb = true,
            b"cHRM" | b"gAMA" => calibrated = true,
            b"IDAT" => has_pixels = true,
            b"IEND" => break,
            _ => {}
        }
    }
    (!calibrated || png_accepts_srgb(bytes)).then_some(bytes.len() - chunks.len())
}

fn png_accepts_srgb(bytes: &[u8]) -> bool {
    let limits = png::Limits {
        bytes: HEADER_LIMIT_BYTES,
    };
    png::Decoder::new_with_limits(Cursor::new(bytes), limits)
        .read_info()
        .is_ok_and(|reader| reader.info().srgb.is_some())
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use xl_view::decode::{DecodeLimits, decode_file, decode_memory};

    use super::*;
    use crate::test_utils::{TestTempDir, fixture_path};

    const LIMIT: usize = mib_to_usize_bytes(16);

    fn limits() -> DecodeLimits {
        DecodeLimits::from_memory_ceiling_mib(256)
    }

    fn encode(source: &CopySource) -> Vec<u8> {
        encode_png(source, LIMIT, &Canceled::default()).unwrap()
    }

    /// The color type, the size and the samples of an 8-bit PNG.
    fn decode(png: &[u8]) -> (png::ColorType, (u32, u32), Vec<u8>) {
        let mut reader = png::Decoder::new(io::Cursor::new(png)).read_info().unwrap();
        assert!(reader.info().srgb.is_some());
        let mut samples = vec![0; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut samples).unwrap();
        assert_eq!(info.bit_depth, png::BitDepth::Eight);
        (info.color_type, (info.width, info.height), samples)
    }

    fn png(color: png::ColorType, (width, height): (u32, u32), samples: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        let mut encoder = png::Encoder::new(&mut bytes, width, height);
        encoder.set_color(color);
        let mut writer = encoder.write_header().unwrap();
        writer.write_image_data(samples).unwrap();
        writer.finish().unwrap();
        bytes
    }

    fn assert_close(actual: &[u8], expected: &[u8]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                actual.abs_diff(*expected) <= 1,
                "sample {index}: {actual} instead of {expected}"
            );
        }
    }

    #[test]
    fn sdr_images_of_any_shape_keep_their_colors() {
        // Rows shorter and longer than a segment, and more than one band.
        for (width, height) in [(1, 1500), (7, 300), (1500, 3), (700, 400)] {
            let samples: Vec<u8> = (0..width * height * 3)
                .map(|index| u8::try_from(index * 7 % 251).unwrap())
                .collect();
            let original = png(png::ColorType::Rgb, (width, height), &samples);
            let image = decode_memory(&original, limits()).unwrap();
            let copy = decode(&encode(&CopySource::from_image(&image)));
            assert_eq!(copy.0, png::ColorType::Rgb);
            assert_eq!(copy.1, (width, height));
            assert_close(&copy.2, &samples);
        }
    }

    #[test]
    fn alpha_is_straight_and_transparent_pixels_have_no_color() {
        let samples = [
            [255, 128, 0, 255],
            [255, 128, 0, 128],
            [10, 200, 90, 40],
            [255, 255, 255, 0],
        ];
        let original = png(png::ColorType::Rgba, (2, 2), samples.as_flattened());
        let image = decode_memory(&original, limits()).unwrap();
        let (color, _, copy) = decode(&encode(&CopySource::from_image(&image)));
        assert_eq!(color, png::ColorType::Rgba);
        assert_close(&copy[..12], &samples.as_flattened()[..12]);
        assert_eq!(copy[12..], [0; 4]);
    }

    #[test]
    fn hdr_images_are_tone_mapped_instead_of_clipped() {
        let image = decode_file(&fixture_path("jxl/ramp-pq-1000.jxl"), limits()).unwrap();
        assert!(image.source_peak.nits() > 900.0);
        let (_, (width, height), copy) = decode(&encode(&CopySource::from_image(&image)));
        assert_eq!((width, height), (image.width, image.height));
        let transform = sdr_transform(image.source_peak);
        let mut row = vec![0.0; usize_from_u32(width) * 4];
        image
            .store
            .read_canonical_row_range_rgba_f32(0, 0, &mut row)
            .unwrap();
        let channels = copy.len() / (usize_from_u32(width) * usize_from_u32(height));
        let copied = copy.chunks_exact(channels);
        // Above reference white, where clipping would leave a single value.
        let mut highlights = std::collections::BTreeSet::new();
        for (pixel, copied) in row.as_chunks::<4>().0.iter().zip(copied) {
            let expected = srgb8(transform, pixel.map(f64::from));
            assert_eq!(copied[..3], expected[..3]);
            if pixel[1] > 1.0 {
                highlights.insert(copied[1]);
            }
        }
        assert!(highlights.len() > 5, "{highlights:?}");
    }

    #[test]
    fn an_animation_frame_is_copied_with_its_own_peak() {
        let sample = |value: f32| half::f16::from_f32(value).to_le_bytes();
        let frame = |peak, value| {
            // Half-transparent gray and an opaque pixel.
            let pixels = [value / 2.0, value / 2.0, value / 2.0, 0.5]
                .into_iter()
                .chain([value, value, value, 1.0])
                .flat_map(sample)
                .collect();
            let source = CopySource::from_frame(Arc::new(AnimationFrame {
                index: 3,
                width: 1,
                height: 2,
                delay: Duration::ZERO,
                source_peak_nits: peak,
                pixels,
            }));
            assert!(!source.is_still());
            decode(&encode(&source))
        };
        let (color, size, white) = frame(203.0, 1.0);
        assert_eq!((color, size), (png::ColorType::Rgba, (1, 2)));
        assert_eq!(white, [255, 255, 255, 128, 255, 255, 255, 255]);
        // White is darker beside highlights, which also need some range.
        assert!(frame(1000.0, 1.0).2[4] < 250);
    }

    #[test]
    fn an_image_that_is_too_large_is_not_copied() {
        let samples: Vec<u8> = (0..64_u32 * 64 * 3)
            .map(|index| u8::try_from(index.wrapping_mul(2_654_435_761) >> 24).unwrap())
            .collect();
        let original = png(png::ColorType::Rgb, (64, 64), &samples);
        let image = decode_memory(&original, limits()).unwrap();
        let source = CopySource::from_image(&image);
        let size = encode(&source).len();
        let limited = |limit| encode_png(&source, limit, &Canceled::default());
        let exact = limited(size).unwrap();
        assert_eq!(exact.len(), size);
        assert!(exact.capacity() <= size);
        for limit in [0, 20, size / 2, size - 1] {
            assert!(matches!(limited(limit), Err(ClipboardError::TooLarge)));
        }

        // The encoder's own rows count as well.
        let wide = u32::try_from(MAX_ROW_BYTES / 4 + 1).unwrap();
        let frame = CopySource::from_frame(Arc::new(AnimationFrame {
            index: 0,
            width: wide,
            height: 1,
            delay: Duration::ZERO,
            source_peak_nits: 203.0,
            pixels: Vec::new(),
        }));
        let result = encode_png(&frame, LIMIT, &Canceled::default());
        assert!(matches!(result, Err(ClipboardError::TooLarge)));
    }

    #[test]
    fn a_canceled_copy_stops() {
        let image = decode_file(&fixture_path("jxl/alpha.jxl"), limits()).unwrap();
        let canceled = Canceled::default();
        canceled.set();
        let result = encode_png(&CopySource::from_image(&image), LIMIT, &canceled);
        assert!(matches!(result, Err(ClipboardError::Canceled)));
    }

    #[test]
    fn a_frame_with_too_few_pixels_is_an_error() {
        let frame = |bytes| {
            let source = CopySource::from_frame(Arc::new(AnimationFrame {
                index: 0,
                width: 2,
                height: 2,
                delay: Duration::ZERO,
                source_peak_nits: 203.0,
                pixels: vec![0; bytes],
            }));
            encode_png(&source, LIMIT, &Canceled::default())
        };
        assert!(frame(4 * 8).is_ok());
        for bytes in [0, 8, 3 * 8, 4 * 8 - 1] {
            let error = frame(bytes).unwrap_err();
            assert!(matches!(error, ClipboardError::Io(_)), "{bytes}: {error}");
        }
    }

    #[test]
    fn reading_stops_at_the_limit() {
        let read = |size: u64, limit| {
            let mut source = io::repeat(7).take(size);
            let reader = BufReader::with_capacity(100, &mut source);
            let result = read_bounded(reader, limit, &Canceled::default());
            (result, size - source.limit())
        };
        let (bytes, _) = read(1000, 1000);
        let bytes = bytes.unwrap();
        assert_eq!(bytes, [7; 1000]);
        assert!(bytes.capacity() <= 1000);
        let (result, consumed) = read(u64::MAX, 1000);
        assert!(matches!(result, Err(ClipboardError::TooLarge)));
        assert_eq!(consumed, 1100);
    }

    fn crc(kind: [u8; 4], data: &[u8]) -> [u8; 4] {
        let mut crc = flate2::Crc::new();
        crc.update(&kind);
        crc.update(data);
        crc.sum().to_be_bytes()
    }

    /// Adds a chunk after the header, or before the end.
    fn with_chunk(png: &[u8], kind: [u8; 4], data: &[u8], at_end: bool) -> Vec<u8> {
        with_checksum(png, kind, data, at_end, crc(kind, data))
    }

    fn with_checksum(
        png: &[u8],
        kind: [u8; 4],
        data: &[u8],
        at_end: bool,
        checksum: [u8; 4],
    ) -> Vec<u8> {
        let position = if at_end { png.len() - 12 } else { 33 };
        let mut bytes = png[..position].to_vec();
        bytes.extend(u32::try_from(data.len()).unwrap().to_be_bytes());
        bytes.extend(kind);
        bytes.extend(data);
        bytes.extend(checksum);
        bytes.extend(&png[position..]);
        bytes
    }

    #[test]
    fn only_plain_srgb_files_are_copied_as_they_are() {
        let plain = png(png::ColorType::Rgb, (1, 1), &[1, 2, 3]);
        assert_eq!(plain_png_len(&plain), Some(plain.len()));
        for kind in [
            b"acTL", b"cICP", b"cLLI", b"cLLi", b"eXIf", b"iCCP", b"mDCV", b"mDCv",
        ] {
            for at_end in [false, true] {
                let bytes = with_chunk(&plain, *kind, &[0; 8], at_end);
                assert_eq!(plain_png_len(&bytes), None, "{kind:?}");
            }
        }
        // sRGB overrides the calibration that is there for old programs.
        let linear = with_chunk(&plain, *b"gAMA", &LINEAR_GAMMA, false);
        let primaries = with_chunk(&plain, *b"cHRM", &[1; 32], false);
        for calibrated in [&linear, &primaries] {
            assert_eq!(plain_png_len(calibrated), None);
            let srgb = with_chunk(calibrated, *b"sRGB", &[0], false);
            assert_eq!(plain_png_len(&srgb), Some(srgb.len()));
            // But not if the decoder ignores it, because of its checksum, its
            // place or its content.
            let ignored = [
                with_checksum(calibrated, *b"sRGB", &[0], false, [0; 4]),
                with_chunk(calibrated, *b"sRGB", &[0], true),
                with_chunk(calibrated, *b"sRGB", &[], false),
                with_chunk(calibrated, *b"sRGB", &[9], false),
            ];
            for (index, bytes) in ignored.iter().enumerate() {
                assert!(!png_accepts_srgb(bytes), "{index}");
                assert_eq!(plain_png_len(bytes), None, "{index}");
            }
            let long = with_chunk(calibrated, *b"sRGB", &[0, 0], false);
            assert_eq!(plain_png_len(&long), None);
        }
        // Without calibration, only the place and the checksums matter.
        let transparent = with_chunk(&plain, *b"tRNS", &[0, 1, 0, 2, 0, 3], false);
        assert_eq!(plain_png_len(&transparent), Some(transparent.len()));
        let late = with_chunk(&plain, *b"tRNS", &[0, 1, 0, 2, 0, 3], true);
        assert_eq!(plain_png_len(&late), None);
        // A malformed or repeated chunk is not left to other programs either.
        let srgb = with_chunk(&plain, *b"sRGB", &[0], false);
        assert_eq!(plain_png_len(&srgb), Some(srgb.len()));
        let long = with_chunk(&plain, *b"sRGB", &[0, 0], false);
        assert_eq!(plain_png_len(&long), None);
        let repeated = with_chunk(&srgb, *b"sRGB", &[0], false);
        assert_eq!(plain_png_len(&repeated), None);
        for kind in [b"sRGB", b"tRNS", b"tEXt"] {
            let bytes = with_checksum(&plain, *kind, &[0], false, [0; 4]);
            assert_eq!(plain_png_len(&bytes), None);
        }
        let text = with_chunk(&plain, *b"tEXt", b"a\0b", true);
        assert_eq!(plain_png_len(&text), Some(text.len()));

        // What follows the image is left out.
        let mut trailing = plain.clone();
        trailing.extend(b"hidden");
        assert_eq!(plain_png_len(&trailing), Some(plain.len()));
        for broken in [&plain[..plain.len() - 1], &plain[..40], b"GIF89a", b""] {
            assert_eq!(plain_png_len(broken), None);
        }
        let mut long = plain.clone();
        long[8..12].fill(0xff);
        assert_eq!(plain_png_len(&long), None);
    }

    #[test]
    fn a_file_with_too_much_before_its_pixels_is_encoded_again() {
        let plain = png(png::ColorType::Rgb, (1, 1), &[1, 2, 3]);
        let calibrated = with_chunk(&plain, *b"gAMA", &LINEAR_GAMMA, false);
        let srgb = with_chunk(&calibrated, *b"sRGB", &[0], false);
        // `png` counts each text chunk before the pixels as it stores it.
        let text = |length: usize| {
            let mut text = b"a\0".to_vec();
            text.resize(length, b'b');
            with_chunk(&srgb, *b"tEXt", &text, false)
        };
        let fitting = text(HEADER_LIMIT_BYTES / 4);
        assert!(png_accepts_srgb(&fitting));
        assert_eq!(plain_png_len(&fitting), Some(fitting.len()));
        let too_long = text(HEADER_LIMIT_BYTES + 1);
        assert!(!png_accepts_srgb(&too_long));
        assert_eq!(plain_png_len(&too_long), None);
    }

    /// Linear light, which looks much brighter than sRGB.
    const LINEAR_GAMMA: [u8; 4] = 100_000_u32.to_be_bytes();

    #[test]
    fn a_file_is_encoded_again_if_the_decoder_ignored_its_srgb_chunk() {
        let directory = TestTempDir::new("candela-copy-crc");
        let path = directory.path().join("image.png");
        let plain = png(png::ColorType::Rgb, (1, 1), &[90; 3]);
        let linear = with_chunk(&plain, *b"gAMA", &LINEAR_GAMMA, false);
        for (checksum, value) in [(crc(*b"sRGB", &[0]), 90), ([0; 4], 160)] {
            let bytes = with_checksum(&linear, *b"sRGB", &[0], false, checksum);
            std::fs::write(&path, &bytes).unwrap();
            let image = decode_file(&path, limits()).unwrap();
            let job = crate::app::clipboard::CopyJob {
                file: Some((String::new(), ImageKey::from_path(&path).unwrap())),
                source: CopySource::from_image(&image),
                sdr_limits: None,
            };
            let copied = job.run(&Canceled::default()).unwrap().png;
            assert_eq!(*copied == *bytes, value == 90);
            // The copy looks like the decoded image in every program.
            let mut reader = png::Decoder::new(Cursor::new(&copied)).read_info().unwrap();
            assert_eq!(reader.info().gama_chunk.is_some(), value == 90);
            let mut pixel = [0; 3];
            reader.next_frame(&mut pixel).unwrap();
            assert_close(&pixel, &[value; 3]);
        }
    }

    #[test]
    fn a_file_is_read_within_the_limit_and_only_as_it_was_decoded() {
        let directory = TestTempDir::new("candela-copy-png");
        let path = directory.path().join("image.png");
        let plain = png(png::ColorType::Rgb, (1, 1), &[1, 2, 3]);
        std::fs::write(&path, &plain).unwrap();
        let key = ImageKey::from_path(&path).unwrap();
        let read = |key: &ImageKey, limit| read_plain_png(key, limit, &Canceled::default());
        assert_eq!(read(&key, LIMIT).unwrap(), Some(plain.clone()));
        assert_eq!(read(&key, plain.len()).unwrap(), Some(plain.clone()));
        assert_eq!(read(&key, plain.len() - 1).unwrap(), None);
        let canceled = Canceled::default();
        canceled.set();
        assert!(read_plain_png(&key, LIMIT, &canceled).is_err());

        // Other pixels in a file of the same length, changed a second later.
        let other = png(png::ColorType::Rgb, (1, 1), &[4, 5, 6]);
        assert_eq!(other.len(), plain.len());
        let write = |bytes: &[u8], modified| {
            std::fs::write(&path, bytes).unwrap();
            let file = File::options().write(true).open(&path).unwrap();
            file.set_modified(modified).unwrap();
        };
        write(&other, key.source_modified + Duration::from_secs(1));
        assert_eq!(read(&key, LIMIT).unwrap(), None);
        // A file of another length, changed at the same time.
        let longer = with_chunk(&plain, *b"tEXt", b"a\0b", true);
        write(&longer, key.source_modified);
        assert_eq!(read(&key, LIMIT).unwrap(), None);
        let longer_key = ImageKey::from_path(&path).unwrap();
        assert_eq!(longer_key.source_modified, key.source_modified);
        write(&plain, key.source_modified);
        assert_eq!(read(&longer_key, LIMIT).unwrap(), None);
        assert_eq!(read(&key, LIMIT).unwrap(), Some(plain));
        std::fs::remove_file(&path).unwrap();
        assert!(read(&key, LIMIT).is_err());

        let other_format = ImageKey::from_path(&fixture_path("jxl/alpha.jxl")).unwrap();
        assert_eq!(read(&other_format, LIMIT).unwrap(), None);
    }
}
