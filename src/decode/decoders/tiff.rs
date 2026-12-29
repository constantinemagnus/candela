//! TIFF decoder backend powered by `tiff`, decoding the first IFD (page),
//! respecting `Tag::Orientation` and `Tag::ExtraSamples` (associated vs.
//! unassociated alpha), integer and float samples, grayscale, RGB(A), CMYK(A),
//! palette images, embedded ICC profiles (tag 34675), EXIF, and XMP (tag 700).

use std::io::Cursor;
use std::num::NonZeroUsize;

use rayon::prelude::*;
use tiff::decoder::{BufferLayoutPreference, ChunkType, Decoder, DecodingResult, Limits};
use tiff::tags::{CompressionMethod, SampleFormat, Tag, Type};
use tiff::{ColorType, TiffError};

use super::pipeline::{
    AlphaMode, ColorSpec, Orientation, PixelData, RawImage, SERIAL_CLEAR_BYTES, allocate_vec,
    cmyk_scratch_bytes, icc_is_mismatched, remaining_bytes, validate_image_memory,
};
use crate::color::HDR_REFERENCE_WHITE_NITS;
use crate::decode::{DecodeError, DecodeLimits, LinearUnit};
use crate::metadata::{MAX_METADATA_BYTES, parse_exif, parse_xmp_within};
use crate::units::{u64_from_usize, usize_from_u32};

const TAG_XMP: u16 = 700;
const TAG_ICC_PROFILE: u16 = 34_675;
/// More than one parsed directory entry takes in `tiff`. It keeps them in a `BTreeMap`, whose
/// nodes of 304 bytes hold six entries if they come in order.
const IFD_ENTRY_MEM_BYTES: u64 = 64;
/// More than the nodes above those take in a small directory.
const IFD_MEM_BYTES: u64 = 1_024;
/// What `tiff` takes for each number of a tag while it reads the tag: 32 bytes for a value of
/// any type, and 8 for the number that it becomes.
const TAG_READ_BYTES: u64 = 40;
/// The tags that `tiff` reads to open an image, and the orientation, which [`decode`] reads.
const TAGS_READ_ON_OPENING: [u16; 20] = [
    256, 257, 258, 259, 262, 273, 274, 277, 278, 279, 284, 317, 322, 323, 324, 325, 338, 339, 347,
    530,
];
/// More than the codec of a strip allocates: 32 KiB of input, and the 32 KiB
/// window and tables of Deflate or the 4,096-entry dictionary of LZW.
const STRIP_CODEC_BYTES: u64 = 256 * 1024;
/// More than `tiff` holds per strip while it opens a file: the two tables as
/// 8-byte numbers, and one of them as 32-byte values that can grow to twice that.
const STRIP_ENTRY_BYTES: u64 = 16 + 64;

#[expect(clippy::too_many_lines)]
pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    // `tiff 0.11.3` has no limits-first constructor: `Decoder::new` eagerly
    // parses IFD 0 under default limits before `.with_limits()` runs.
    let directory_bytes = precheck_ifd0(bytes, limits)?;
    let mut decoder = Decoder::new(Cursor::new(bytes))
        .map_err(|error| tiff_error(error, limits))?
        .with_limits(tiff_limits(limits));

    let (width, height) = decoder
        .dimensions()
        .map_err(|error| tiff_error(error, limits))?;
    let color_type = decoder
        .colortype()
        .map_err(|error| tiff_error(error, limits))?;

    let orientation = decoder
        .get_tag_u32(Tag::Orientation)
        .ok()
        .and_then(|value| u16::try_from(value).ok())
        .map_or(Orientation::Identity, Orientation::from_exif);

    // Only the first one matters, and whether there are more.
    let extra_samples = decoder.get_tag_u32_vec(Tag::ExtraSamples).ok();
    let extra_samples = extra_samples.map(|samples| samples[..samples.len().min(2)].to_vec());
    let color_type = grayscale_alpha_layout(color_type, extra_samples.as_deref(), &mut decoder);
    let alpha_kind = if matches!(extra_samples.as_deref(), Some([1, ..])) {
        AlphaMode::Associated
    } else {
        AlphaMode::Straight
    };
    // Both stay in the file. No memory limit decides whether a profile is used, because that
    // would change the colors.
    let metadata = |tag| find_bytes(bytes, tag).filter(|data| data.len() <= MAX_METADATA_BYTES);
    let icc = metadata(TAG_ICC_PROFILE);
    let xmp = metadata(TAG_XMP)
        .and_then(|raw| parse_xmp_within(raw, remaining_bytes(limits, [directory_bytes])));
    let exif = (bytes.len() <= MAX_METADATA_BYTES).then(|| parse_exif(bytes, 0));

    let (channels, alpha, is_cmyk, depth_bits) = match color_type {
        ColorType::Gray(bits) => (1_usize, AlphaMode::Opaque, false, bits),
        ColorType::GrayA(bits) => (2, alpha_kind, false, bits),
        ColorType::RGB(bits) | ColorType::Palette(bits) => (3, AlphaMode::Opaque, false, bits),
        ColorType::RGBA(bits) => (4, alpha_kind, false, bits),
        ColorType::CMYK(bits) => (4, AlphaMode::Opaque, true, bits),
        ColorType::CMYKA(bits) => (5, alpha_kind, true, bits),
        other => {
            return Err(DecodeError::Decoder(Box::new(std::io::Error::other(
                format!("unsupported TIFF color type {other:?}"),
            ))));
        }
    };

    let (out_w, out_h) = orientation.oriented_dimensions(width, height);
    let layout = decoder
        .image_buffer_layout()
        .map_err(|error| tiff_error(error, limits))?;
    let is_packed_gray = matches!(color_type, ColorType::Gray(1 | 2 | 4));
    if depth_bits < 8 && !is_packed_gray {
        return Err(unsupported_tiff(format!(
            "unsupported packed TIFF bit depth {depth_bits} for {color_type:?}"
        )));
    }
    if layout.planes > 1 && depth_bits < 8 {
        return Err(unsupported_tiff(format!(
            "unsupported planar sub-byte TIFF bit depth {depth_bits}"
        )));
    }
    if layout.planes > 1 && layout.planes != channels {
        return Err(unsupported_tiff(format!(
            "unsupported planar TIFF plane count {} for {channels} channels",
            layout.planes
        )));
    }

    let pixel_count = usize_from_u32(width)
        .checked_mul(usize_from_u32(height))
        .ok_or(DecodeError::SizeOverflow)?;
    let sample_count = pixel_count
        .checked_mul(channels)
        .ok_or(DecodeError::SizeOverflow)?;
    let sample_bytes = usize::from(depth_bits).div_ceil(8).max(1);
    let raw_decode_bytes = layout.complete_len;
    let is_palette = matches!(color_type, ColorType::Palette(_));
    let is_f32_conversion = matches!(
        (layout.sample_format, depth_bits),
        (SampleFormat::Uint, 32) | (SampleFormat::IEEEFP, 16 | 64)
    );
    // Planar interleaving and format conversion run sequentially; each holds
    // both its input and output buffer simultaneously.
    let interleave_extra = if layout.planes > 1 {
        sample_count
            .checked_mul(sample_bytes)
            .ok_or(DecodeError::SizeOverflow)?
    } else {
        0
    };
    let convert_extra = if is_palette {
        pixel_count
            .checked_mul(3)
            .and_then(|n| n.checked_mul(size_of::<u16>()))
            .ok_or(DecodeError::SizeOverflow)?
    } else if is_packed_gray {
        pixel_count
    } else if is_f32_conversion {
        sample_count
            .checked_mul(size_of::<f32>())
            .ok_or(DecodeError::SizeOverflow)?
    } else {
        0
    };
    let estimated_decode_bytes = raw_decode_bytes
        .checked_add(interleave_extra.max(convert_extra))
        .ok_or(DecodeError::SizeOverflow)?;
    let color_channels = channels - usize::from(alpha != AlphaMode::Opaque);
    // INVARIANT: the only copy of the profile is made beside the decoded pixels and stays
    // until they are converted (`tiff_images_count_every_copy_of_a_profile`).
    let icc_bytes = icc
        .filter(|icc| !icc_is_mismatched(icc, color_channels))
        .map_or(0, ColorSpec::copied_icc_bytes);
    let check_memory = |extra_bytes: u64| {
        let decode_bytes = u64_from_usize(estimated_decode_bytes)
            .checked_add(u64_from_usize(icc_bytes))
            .and_then(|bytes| bytes.checked_add(extra_bytes))
            .and_then(|bytes| {
                bytes.checked_add(cmyk_scratch_bytes(is_cmyk && icc_bytes > 0, out_w, out_h))
            })
            .ok_or(DecodeError::SizeOverflow)?;
        let channels = alpha.stored_channels();
        validate_image_memory(
            out_w,
            out_h,
            channels,
            decode_bytes,
            limits,
            maximum_retained_bytes,
        )
    };
    check_memory(0)?;

    let palette = if is_palette {
        Some(
            decoder
                .get_tag_u16_vec(Tag::ColorMap)
                .map_err(|error| tiff_error(error, limits))?,
        )
    } else {
        None
    };

    let strips = StripLayout::new(&mut decoder, &layout, depth_bits)
        .filter(|strips| strips.fits(directory_bytes, check_memory));
    let (mut result, actual_layout) =
        if let Some(result) = strips.and_then(|strips| strips.decode(bytes, limits)) {
            (result, layout)
        } else {
            let mut result = DecodingResult::U8(Vec::new());
            let actual_layout = decoder
                .read_image_to_buffer(&mut result)
                .map_err(|error| tiff_error(error, limits))?;
            (result, actual_layout)
        };
    // Its tables must not stay beside the copy of the profile
    // (`tiff_images_do_not_keep_tables_beside_a_profile`).
    drop(decoder);
    if result.as_buffer(0).as_bytes().len() < actual_layout.complete_len {
        return Err(DecodeError::DecoderMemoryLimit {
            limit: limits.memory_ceiling_bytes,
        });
    }
    if actual_layout.planes > 1 {
        if actual_layout.planes != channels {
            return Err(unsupported_tiff(format!(
                "unsupported planar TIFF plane count {} for {channels} channels",
                actual_layout.planes
            )));
        }
        result = interleave_decoding_result(result, &actual_layout, width, height, channels)?;
    }

    let is_float = palette.is_none()
        && matches!(
            result,
            DecodingResult::F16(_) | DecodingResult::F32(_) | DecodingResult::F64(_)
        );
    let color = resolve_tiff_color(icc, color_channels, is_cmyk, is_float)?;
    let pixels = if let Some(color_map) = palette {
        expand_palette(&result, &color_map, width, height)?
    } else if is_packed_gray {
        unpack_subbyte_gray(&result, &actual_layout, width, height, depth_bits)?
    } else {
        let narrow_channels = if color.is_narrow_range() {
            channels - usize::from(alpha != AlphaMode::Opaque)
        } else {
            0
        };
        convert_decoding_result(result, channels, narrow_channels, limits)?
    };

    let linear_unit = is_float
        .then_some(LinearUnit {
            nits: HDR_REFERENCE_WHITE_NITS,
            assumed: true,
        })
        .filter(|_| !matches!(color, ColorSpec::Icc(_)));

    Ok(RawImage {
        svg: None,
        width,
        height,
        pixels,
        alpha,
        is_cmyk,
        orientation,
        color,
        intensity_target: None,
        linear_unit,
        exif,
        xmp,
        sanitize_non_finite: is_float,
        clamp_to_nominal_range: !is_float,
        gain_map: None,
    })
}

/// An image in strips that several threads can decode, each with its own decoder.
struct StripLayout {
    count: usize,
    row_bytes: usize,
    bytes_per_strip: usize,
    samples: usize,
    sample_format: SampleFormat,
    depth_bits: u8,
}

impl StripLayout {
    /// `None` for images that `tiff` has to read as a whole: tiles, planes,
    /// unusual samples, small images, and codecs that hold a whole strip.
    ///
    /// INVARIANT: only images whose decoders allocate no more than
    /// [`Self::decoders_bytes`] pass, because every thread has one
    /// (`strips_with_uncounted_allocations_are_read_as_a_whole`).
    fn new(
        decoder: &mut Decoder<Cursor<&[u8]>>,
        layout: &BufferLayoutPreference,
        depth_bits: u8,
    ) -> Option<Self> {
        let sample_bytes = match (layout.sample_format, depth_bits) {
            (SampleFormat::Uint, 8) => 1,
            (SampleFormat::Uint | SampleFormat::IEEEFP, 16) => 2,
            (SampleFormat::IEEEFP, 32) => 4,
            _ => return None,
        };
        if decoder.get_chunk_type() != ChunkType::Strip
            || layout.planes != 1
            || layout.complete_len <= SERIAL_CLEAR_BYTES
        {
            return None;
        }
        let compression = decoder
            .find_tag_unsigned::<u16>(Tag::Compression)
            .ok()?
            .map_or(
                CompressionMethod::None,
                CompressionMethod::from_u16_exhaustive,
            );
        if !matches!(
            compression,
            CompressionMethod::None
                | CompressionMethod::LZW
                | CompressionMethod::Deflate
                | CompressionMethod::OldDeflate
                | CompressionMethod::PackBits
        ) {
            return None;
        }
        let (width, height) = decoder.dimensions().ok()?;
        let (width, height) = (usize_from_u32(width), usize_from_u32(height));
        let row_bytes = layout.row_stride?.get();
        // `tiff` reads a row with samples that it drops into a buffer of its own.
        let stored_samples = decoder
            .find_tag_unsigned::<u16>(Tag::SamplesPerPixel)
            .ok()?
            .map_or(1, usize::from);
        let stored_row_bytes = width
            .checked_mul(stored_samples)?
            .checked_mul(sample_bytes)?;
        if stored_row_bytes != row_bytes {
            return None;
        }
        let rows_per_strip = usize_from_u32(decoder.chunk_dimensions().1);
        // INVARIANT: `tiff` panics when a strip's buffer is too small, so the
        // strips must divide the rows exactly as it does.
        if rows_per_strip == 0
            || rows_per_strip >= height
            || row_bytes.checked_mul(height) != Some(layout.complete_len)
        {
            return None;
        }
        let count = height.div_ceil(rows_per_strip);
        if !reads_short_tags(decoder, stored_samples, count) {
            return None;
        }
        Some(Self {
            count,
            row_bytes,
            bytes_per_strip: row_bytes * rows_per_strip,
            samples: layout.complete_len / sample_bytes,
            sample_format: layout.sample_format,
            depth_bits,
        })
    }

    fn fits(
        &self,
        directory_bytes: u64,
        check_memory: impl Fn(u64) -> Result<(), DecodeError>,
    ) -> bool {
        // 0 means that `precheck_ifd0` could not follow the directory.
        directory_bytes != 0
            && self
                .decoders_bytes(directory_bytes)
                .is_some_and(|bytes| check_memory(bytes).is_ok())
    }

    /// Memory of one decoder per thread. Each one reads the directory again, and
    /// the floating point predictor copies a row.
    fn decoders_bytes(&self, directory_bytes: u64) -> Option<u64> {
        let strip_tables = u64_from_usize(self.count).checked_mul(STRIP_ENTRY_BYTES)?;
        let decoder = STRIP_CODEC_BYTES
            .checked_add(directory_bytes)?
            .checked_add(strip_tables)?
            .checked_add(u64_from_usize(self.row_bytes))?;
        decoder.checked_mul(u64_from_usize(rayon::current_num_threads()))
    }

    /// `None` on any problem. Then the caller reads the image as a whole, which
    /// also gives a broken file the same error every time.
    fn decode(&self, bytes: &[u8], limits: DecodeLimits) -> Option<DecodingResult> {
        let samples = self.samples;
        let mut result = match (self.sample_format, self.depth_bits) {
            (SampleFormat::Uint, 8) => DecodingResult::U8(allocate_vec(samples, false).ok()?),
            (SampleFormat::Uint, 16) => DecodingResult::U16(allocate_vec(samples, false).ok()?),
            (SampleFormat::IEEEFP, 16) => DecodingResult::F16(allocate_vec(samples, false).ok()?),
            (SampleFormat::IEEEFP, 32) => DecodingResult::F32(allocate_vec(samples, false).ok()?),
            _ => return None,
        };
        // Several groups per thread, since some strips take longer than others.
        let strips_per_group = self.count.div_ceil(rayon::current_num_threads() * 4);
        result
            .as_buffer(0)
            .as_bytes_mut()
            .par_chunks_mut(self.bytes_per_strip * strips_per_group)
            .enumerate()
            .try_for_each(|(group, output)| {
                let mut decoder =
                    Decoder::new(Cursor::new(bytes))?.with_limits(tiff_limits(limits));
                for (strip, output) in output.chunks_mut(self.bytes_per_strip).enumerate() {
                    let index = u32::try_from(group * strips_per_group + strip)?;
                    decoder.read_chunk_bytes(index, output)?;
                }
                Ok::<_, TiffError>(())
            })
            .ok()?;
        Some(result)
    }
}

/// Whether the tags that `tiff` reads to open an image are as long as they need to
/// be. It accepts some at any length, such as text that ends early or a list of
/// sample formats, and reads all of it for each decoder.
fn reads_short_tags(decoder: &mut Decoder<Cursor<&[u8]>>, samples: usize, strips: usize) -> bool {
    let directory = decoder.image_ifd();
    let count = |tag| directory.find_entry(tag).map_or(0, |entry| entry.count());
    let strips = u64_from_usize(strips);
    [
        Tag::ImageWidth,
        Tag::ImageLength,
        Tag::Compression,
        Tag::PhotometricInterpretation,
        Tag::SamplesPerPixel,
        Tag::RowsPerStrip,
        Tag::PlanarConfiguration,
        Tag::Predictor,
    ]
    .into_iter()
    .all(|tag| count(tag) <= 1)
        && [Tag::BitsPerSample, Tag::ExtraSamples, Tag::SampleFormat]
            .into_iter()
            .all(|tag| count(tag) <= u64_from_usize(samples))
        && count(Tag::ChromaSubsampling) <= 2
        && count(Tag::StripOffsets) == strips
        && count(Tag::StripByteCounts) == strips
}

// The TIFF decoder reports two-sample gray as Multiband even with explicit alpha.
fn grayscale_alpha_layout(
    color: ColorType,
    extra: Option<&[u32]>,
    decoder: &mut Decoder<Cursor<&[u8]>>,
) -> ColorType {
    if let ColorType::Multiband {
        bit_depth,
        num_samples: 2,
    } = color
        && matches!(extra, Some([1 | 2]))
        && matches!(
            decoder.get_tag_u32(Tag::PhotometricInterpretation),
            Ok(0 | 1)
        )
    {
        ColorType::GrayA(bit_depth)
    } else {
        color
    }
}

fn tiff_limits(limits: DecodeLimits) -> Limits {
    let mut tiff = Limits::default();
    tiff.decoding_buffer_size = limits.memory_ceiling_bytes;
    tiff.ifd_value_size = limits.memory_ceiling_bytes.min(MAX_METADATA_BYTES);
    tiff.intermediate_buffer_size = limits.memory_ceiling_bytes;
    tiff
}

fn resolve_tiff_color(
    icc: Option<&[u8]>,
    color_channels: usize,
    is_cmyk: bool,
    is_float: bool,
) -> Result<ColorSpec, DecodeError> {
    if let Some(bytes) = icc {
        // A broken `cicp` tag is an error also for other channels.
        if !icc_is_mismatched(bytes, color_channels)
            || ColorSpec::resolve_hdr_icc(bytes, false)?.is_some()
        {
            return ColorSpec::from_borrowed_icc(bytes);
        }
    }
    Ok(if is_float && !is_cmyk {
        ColorSpec::linear_rec709()
    } else {
        ColorSpec::srgb()
    })
}

/// Where the first directory of a file is.
#[derive(Clone, Copy)]
struct FirstDirectory {
    le: bool,
    bigtiff: bool,
    entry_count: u64,
    entries_start: usize,
}

impl FirstDirectory {
    /// `None` for files that `tiff` rejects.
    fn find(bytes: &[u8]) -> Option<Self> {
        let le = match bytes.get(0..2)? {
            b"II" => true,
            b"MM" => false,
            _ => return None,
        };
        let bigtiff = match read_u16(bytes, 2, le)? {
            42 => false,
            43 if read_u16(bytes, 4, le)? == 8 && read_u16(bytes, 6, le)? == 0 => true,
            _ => return None,
        };
        let (entry_count, entries_start) = if bigtiff {
            let offset = usize::try_from(read_u64(bytes, 8, le)?).ok()?;
            (read_u64(bytes, offset, le)?, offset.checked_add(8)?)
        } else {
            let offset = usize_from_u32(read_u32(bytes, 4, le)?);
            (read_u16(bytes, offset, le)?.into(), offset.checked_add(2)?)
        };
        Some(Self {
            le,
            bigtiff,
            entry_count,
            entries_start,
        })
    }

    /// The entries that `tiff` keeps, which are those of a known type. The last item is `None`
    /// if the table is cut short.
    fn entries(self, bytes: &[u8]) -> impl Iterator<Item = Option<&[u8]>> {
        let entry_bytes = if self.bigtiff { 20 } else { 12 };
        let mut start = Some(self.entries_start);
        (0..self.entry_count)
            .map_while(move |_| {
                let from = start?;
                let entry = from
                    .checked_add(entry_bytes)
                    .and_then(|end| bytes.get(from..end));
                let is_known = entry
                    .and_then(|entry| read_u16(entry, 2, self.le))
                    .is_some_and(|kind| raw_type_byte_size(kind) > 0);
                // `tiff` skips 12 bytes of an entry with an unknown type, also in a BigTIFF.
                start = entry.map(|_| from + if is_known { entry_bytes } else { 12 });
                Some((entry, is_known))
            })
            .filter(|(entry, is_known)| entry.is_none() || *is_known)
            .map(|(entry, _)| entry)
    }

    /// The last entry of a tag, which is the one that `tiff` uses.
    fn entry(self, bytes: &[u8], tag: u16) -> Option<&[u8]> {
        let mut found = None;
        for entry in self.entries(bytes) {
            let entry = entry?;
            if read_u16(entry, 0, self.le) == Some(tag) {
                found = Some(entry);
            }
        }
        found
    }

    /// How many values an entry has.
    fn count(self, entry: &[u8]) -> Option<u64> {
        if self.bigtiff {
            read_u64(entry, 4, self.le)
        } else {
            read_u32(entry, 4, self.le).map(u64::from)
        }
    }

    /// The value of an entry, or its offset.
    fn value(self, entry: &[u8]) -> &[u8] {
        &entry[if self.bigtiff { 12 } else { 8 }..]
    }
}

/// The bytes of a tag in the first directory.
///
/// INVARIANT: gives the same as `Decoder::get_tag_u8_vec`, and `None` where that fails or for
/// other types than bytes. But `tiff` 0.11.3 takes 33 bytes for each byte (`tiff_bytes_are_found_like_tiff_reads_them`,
/// `tiff_images_count_every_copy_of_a_profile`).
fn find_bytes(bytes: &[u8], tag: u16) -> Option<&[u8]> {
    let directory = FirstDirectory::find(bytes)?;
    let entry = directory.entry(bytes, tag)?;
    let le = directory.le;
    let value = directory.value(entry);
    let count = usize::try_from(directory.count(entry)?).ok()?;
    let is_inline = count <= value.len();
    let field_type = Type::from_u16(read_u16(entry, 2, le)?)?;
    let is_read = match field_type {
        Type::UNDEFINED => true,
        // `tiff` takes several of them in the entry itself for larger numbers.
        Type::BYTE => count <= 1 || !is_inline,
        // It gives text only as text.
        Type::ASCII => count == 0,
        _ => false,
    };
    if !is_read {
        return None;
    }
    if is_inline {
        return value.get(..count);
    }
    let offset = if directory.bigtiff {
        usize::try_from(read_u64(value, 0, le)?).ok()?
    } else {
        usize_from_u32(read_u32(value, 0, le)?)
    };
    bytes.get(offset..offset.checked_add(count)?)
}

/// Checks what `tiff` allocates to parse the first directory, and returns it. Files
/// that `tiff` rejects anyway count as 0, but a table that cannot be checked, because it
/// is cut short or its size overflows, is refused
/// (`tiff_ifd0_precheck_refuses_a_table_that_is_cut_short`).
fn precheck_ifd0(bytes: &[u8], limits: DecodeLimits) -> Result<u64, DecodeError> {
    // Let `Decoder::new` produce its standard format error.
    let Some(directory) = FirstDirectory::find(bytes) else {
        return Ok(0);
    };
    let ceiling = u64_from_usize(limits.memory_ceiling_bytes);
    let over_limit = || DecodeError::DecoderMemoryLimit {
        limit: limits.memory_ceiling_bytes,
    };
    let mut total_mem = directory
        .entry_count
        .checked_mul(IFD_ENTRY_MEM_BYTES)
        .and_then(|bytes| bytes.checked_add(IFD_MEM_BYTES))
        .filter(|&bytes| bytes <= ceiling)
        .ok_or_else(over_limit)?;

    let mut read_entries = [None; TAGS_READ_ON_OPENING.len()];
    for entry in directory.entries(bytes) {
        let entry = entry.ok_or_else(over_limit)?;
        let tag = read_u16(entry, 0, directory.le);
        if let Some(index) = TAGS_READ_ON_OPENING
            .iter()
            .position(|&read| Some(read) == tag)
        {
            read_entries[index] = Some(entry);
        }
    }
    // `None` if it is not a number in the entry itself.
    let compression = |entry: &[u8]| {
        let value = directory.value(entry);
        let kind = Type::from_u16(read_u16(entry, 2, directory.le)?)?;
        match kind {
            _ if directory.count(entry) != Some(1) => None,
            Type::BYTE | Type::UNDEFINED => value.first().map(|&number| number.into()),
            Type::SHORT => read_u16(value, 0, directory.le).map(u64::from),
            Type::LONG => read_u32(value, 0, directory.le).map(u64::from),
            Type::LONG8 if directory.bigtiff => read_u64(value, 0, directory.le),
            _ => None,
        }
    };
    let jpeg = u64::from(CompressionMethod::ModernJPEG.to_u16());
    let may_be_jpeg = TAGS_READ_ON_OPENING
        .iter()
        .zip(&read_entries)
        .filter(|&(&tag, _)| tag == Tag::Compression.to_u16())
        .any(|(_, entry)| {
            entry.is_some_and(|entry| compression(entry).is_none_or(|number| number == jpeg))
        });

    let mut largest_read = 0;
    for (&tag, entry) in TAGS_READ_ON_OPENING.iter().zip(&read_entries) {
        let Some(entry) = entry else { continue };
        let kind = read_u16(entry, 2, directory.le).unwrap_or(0);
        let kept_bytes = match tag {
            // StripOffsets, StripByteCounts, TileOffsets, TileByteCounts -> `Vec<u64>`.
            273 | 279 | 324 | 325 => 8,
            // JPEGTables.
            347 if may_be_jpeg => raw_type_byte_size(kind),
            347 => continue,
            // BitsPerSample, ExtraSamples, SampleFormat, ChromaSubsampling. `tiff` keeps
            // numbers of two bytes, or of one in a buffer that doubles.
            258 | 338 | 339 | 530 => raw_type_byte_size(kind).max(2),
            // Only one number is kept.
            _ => 0,
        };
        let count = directory.count(entry).ok_or_else(over_limit)?;
        let tag_bytes = count.checked_mul(kept_bytes).ok_or_else(over_limit)?;
        total_mem = total_mem.checked_add(tag_bytes).ok_or_else(over_limit)?;
        let read_bytes = count.checked_mul(TAG_READ_BYTES - kept_bytes);
        largest_read = largest_read.max(read_bytes.ok_or_else(over_limit)?);
    }
    // INVARIANT: `tiff` reads one tag after the other, and the last one can be the largest
    // (`tiff_images_count_what_their_tables_of_strips_take`,
    // `tiff_precheck_counts_what_opening_a_file_reads`).
    let required = total_mem.checked_add(largest_read);
    if required.is_none_or(|required| required > ceiling) {
        return Err(over_limit());
    }
    Ok(total_mem)
}

fn read_u16(bytes: &[u8], offset: usize, le: bool) -> Option<u16> {
    let slice: [u8; 2] = bytes.get(offset..offset.checked_add(2)?)?.try_into().ok()?;
    Some(if le {
        u16::from_le_bytes(slice)
    } else {
        u16::from_be_bytes(slice)
    })
}

fn read_u32(bytes: &[u8], offset: usize, le: bool) -> Option<u32> {
    let slice: [u8; 4] = bytes.get(offset..offset.checked_add(4)?)?.try_into().ok()?;
    Some(if le {
        u32::from_le_bytes(slice)
    } else {
        u32::from_be_bytes(slice)
    })
}

fn read_u64(bytes: &[u8], offset: usize, le: bool) -> Option<u64> {
    let slice: [u8; 8] = bytes.get(offset..offset.checked_add(8)?)?.try_into().ok()?;
    Some(if le {
        u64::from_le_bytes(slice)
    } else {
        u64::from_be_bytes(slice)
    })
}

const fn raw_type_byte_size(field_type: u16) -> u64 {
    match field_type {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 | 13 => 4,
        5 | 10 | 12 | 16..=18 => 8,
        _ => 0,
    }
}

fn interleave_decoding_result(
    result: DecodingResult,
    layout: &BufferLayoutPreference,
    width: u32,
    height: u32,
    planes: usize,
) -> Result<DecodingResult, DecodeError> {
    let w = usize_from_u32(width);
    let h = usize_from_u32(height);
    let plane_stride_bytes = layout.plane_stride.map_or(layout.len, NonZeroUsize::get);
    let row_stride_bytes = layout.row_stride.map(NonZeroUsize::get);
    match result {
        DecodingResult::U8(src) => Ok(DecodingResult::U8(interleave_planes(
            &src,
            plane_stride_bytes,
            row_stride_bytes,
            w,
            h,
            planes,
        )?)),
        DecodingResult::U16(src) => Ok(DecodingResult::U16(interleave_planes(
            &src,
            plane_stride_bytes,
            row_stride_bytes,
            w,
            h,
            planes,
        )?)),
        DecodingResult::U32(src) => Ok(DecodingResult::U32(interleave_planes(
            &src,
            plane_stride_bytes,
            row_stride_bytes,
            w,
            h,
            planes,
        )?)),
        DecodingResult::F16(src) => Ok(DecodingResult::F16(interleave_planes(
            &src,
            plane_stride_bytes,
            row_stride_bytes,
            w,
            h,
            planes,
        )?)),
        DecodingResult::F32(src) => Ok(DecodingResult::F32(interleave_planes(
            &src,
            plane_stride_bytes,
            row_stride_bytes,
            w,
            h,
            planes,
        )?)),
        DecodingResult::F64(src) => Ok(DecodingResult::F64(interleave_planes(
            &src,
            plane_stride_bytes,
            row_stride_bytes,
            w,
            h,
            planes,
        )?)),
        _ => Err(unsupported_tiff("unsupported planar TIFF sample format")),
    }
}

fn interleave_planes<T: Copy + Default + Send>(
    src: &[T],
    plane_stride_bytes: usize,
    row_stride_bytes: Option<usize>,
    width: usize,
    height: usize,
    planes: usize,
) -> Result<Vec<T>, DecodeError> {
    let elem = size_of::<T>();
    if !plane_stride_bytes.is_multiple_of(elem) {
        return Err(invalid_tiff("unaligned planar TIFF plane stride"));
    }
    let plane_stride = plane_stride_bytes / elem;
    let row_stride = match row_stride_bytes {
        Some(bytes) => {
            if !bytes.is_multiple_of(elem) {
                return Err(invalid_tiff("unaligned planar TIFF row stride"));
            }
            bytes / elem
        }
        None => width,
    };
    if row_stride < width || plane_stride < row_stride.saturating_mul(height) {
        return Err(invalid_tiff("invalid planar TIFF stride"));
    }
    let total_samples = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(planes))
        .ok_or(DecodeError::SizeOverflow)?;
    let mut dst = allocate_vec::<T>(total_samples, false)?;
    for plane in 0..planes {
        let plane_base = plane
            .checked_mul(plane_stride)
            .ok_or(DecodeError::SizeOverflow)?;
        for y in 0..height {
            let row_base = plane_base
                .checked_add(y * row_stride)
                .ok_or(DecodeError::SizeOverflow)?;
            let src_row = src
                .get(row_base..row_base + width)
                .ok_or_else(|| invalid_tiff("truncated planar TIFF plane data"))?;
            let dst_row_base = y * width * planes + plane;
            for (x, &sample) in src_row.iter().enumerate() {
                dst[dst_row_base + x * planes] = sample;
            }
        }
    }
    Ok(dst)
}

fn unpack_subbyte_gray(
    result: &DecodingResult,
    layout: &BufferLayoutPreference,
    width: u32,
    height: u32,
    bits: u8,
) -> Result<PixelData, DecodeError> {
    let DecodingResult::U8(packed) = result else {
        return Err(unsupported_tiff(
            "unsupported sample format for packed grayscale TIFF",
        ));
    };
    let w = usize_from_u32(width);
    let h = usize_from_u32(height);
    let bits_usize = usize::from(bits);
    let min_row_bytes = w
        .checked_mul(bits_usize)
        .ok_or(DecodeError::SizeOverflow)?
        .div_ceil(8);
    let row_stride = layout
        .row_stride
        .map_or(min_row_bytes, NonZeroUsize::get)
        .max(min_row_bytes);
    let pixel_count = w.checked_mul(h).ok_or(DecodeError::SizeOverflow)?;
    let mut samples = allocate_vec::<u8>(pixel_count, false)?;
    let pixels_per_byte = 8 / bits_usize;
    let mask = (1_u8 << bits) - 1;
    let scale = match bits {
        1 => 255_u8,
        2 => 85_u8,
        4 => 17_u8,
        _ => return Err(unsupported_tiff("unsupported packed grayscale TIFF depth")),
    };
    for y in 0..h {
        let row_start = y.checked_mul(row_stride).ok_or(DecodeError::SizeOverflow)?;
        let src_row = packed
            .get(row_start..row_start + min_row_bytes)
            .ok_or_else(|| invalid_tiff("truncated packed grayscale TIFF scanline"))?;
        let dst_row = &mut samples[y * w..(y + 1) * w];
        for (x, dst) in dst_row.iter_mut().enumerate() {
            let byte = src_row[x / pixels_per_byte];
            let shift = 8 - bits_usize * ((x % pixels_per_byte) + 1);
            *dst = ((byte >> shift) & mask) * scale;
        }
    }
    Ok(PixelData::U8 {
        samples,
        channels: 1,
    })
}

fn check_dual_buffer_limit(
    raw_bytes: usize,
    converted_bytes: usize,
    limits: DecodeLimits,
) -> Result<(), DecodeError> {
    let required = raw_bytes
        .checked_add(converted_bytes)
        .ok_or(DecodeError::SizeOverflow)?;
    if required > limits.memory_ceiling_bytes {
        return Err(DecodeError::OutputMemoryLimit {
            required: u64_from_usize(required),
            limit: u64_from_usize(limits.memory_ceiling_bytes),
        });
    }
    Ok(())
}

/// The first `narrow_channels` of each pixel are codes of a narrow range.
#[expect(clippy::cast_possible_truncation)]
fn convert_decoding_result(
    result: DecodingResult,
    channels: usize,
    narrow_channels: usize,
    limits: DecodeLimits,
) -> Result<PixelData, DecodeError> {
    match result {
        DecodingResult::U8(samples) => Ok(PixelData::U8 { samples, channels }),
        DecodingResult::U16(samples) => Ok(PixelData::U16 { samples, channels }),
        DecodingResult::U32(raw) => {
            check_dual_buffer_limit(
                raw.len().saturating_mul(size_of::<u32>()),
                raw.len().saturating_mul(size_of::<f32>()),
                limits,
            )?;
            let mut samples = allocate_vec::<f32>(raw.len(), false)?;
            for (index, (dst, src)) in samples.iter_mut().zip(raw).enumerate() {
                // `PixelData::narrow_range_params` expects shifted 8-bit codes.
                let maximum = if index % channels < narrow_channels {
                    u32::from(u8::MAX) << 24
                } else {
                    u32::MAX
                };
                *dst = (f64::from(src) / f64::from(maximum)) as f32;
            }
            Ok(PixelData::F32 { samples, channels })
        }
        DecodingResult::F16(raw) => {
            check_dual_buffer_limit(
                raw.len().saturating_mul(size_of::<u16>()),
                raw.len().saturating_mul(size_of::<f32>()),
                limits,
            )?;
            let mut samples = allocate_vec::<f32>(raw.len(), false)?;
            for (dst, src) in samples.iter_mut().zip(raw) {
                *dst = src.to_f32();
            }
            Ok(PixelData::F32 { samples, channels })
        }
        DecodingResult::F32(samples) => Ok(PixelData::F32 { samples, channels }),
        DecodingResult::F64(raw) => {
            check_dual_buffer_limit(
                raw.len().saturating_mul(size_of::<f64>()),
                raw.len().saturating_mul(size_of::<f32>()),
                limits,
            )?;
            let mut samples = allocate_vec::<f32>(raw.len(), false)?;
            for (dst, src) in samples.iter_mut().zip(raw) {
                *dst = src as f32;
            }
            Ok(PixelData::F32 { samples, channels })
        }
        _ => Err(unsupported_tiff("unsupported TIFF sample format")),
    }
}

fn expand_palette(
    result: &DecodingResult,
    color_map: &[u16],
    width: u32,
    height: u32,
) -> Result<PixelData, DecodeError> {
    if !color_map.len().is_multiple_of(3) || color_map.is_empty() {
        return Err(DecodeError::Decoder(Box::new(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid TIFF ColorMap length",
        ))));
    }
    let entries = color_map.len() / 3;
    let pixel_count = usize_from_u32(width)
        .checked_mul(usize_from_u32(height))
        .ok_or(DecodeError::SizeOverflow)?;
    let mut samples = allocate_vec::<u16>(
        pixel_count
            .checked_mul(3)
            .ok_or(DecodeError::SizeOverflow)?,
        false,
    )?;
    let lookup = |index: usize, dst: &mut [u16]| {
        let clamped = index.min(entries - 1);
        dst[0] = color_map[clamped];
        dst[1] = color_map[entries + clamped];
        dst[2] = color_map[entries * 2 + clamped];
    };
    match result {
        DecodingResult::U8(indices) => {
            for (dst, &index) in samples
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(indices.iter())
            {
                lookup(usize::from(index), dst);
            }
        }
        DecodingResult::U16(indices) => {
            for (dst, &index) in samples
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(indices.iter())
            {
                lookup(usize::from(index), dst);
            }
        }
        _ => {
            return Err(DecodeError::Decoder(Box::new(std::io::Error::other(
                "unsupported TIFF palette index sample format",
            ))));
        }
    }
    Ok(PixelData::U16 {
        samples,
        channels: 3,
    })
}

fn tiff_error(error: TiffError, limits: DecodeLimits) -> DecodeError {
    match error {
        TiffError::LimitsExceeded => DecodeError::DecoderMemoryLimit {
            limit: limits.memory_ceiling_bytes,
        },
        other => DecodeError::Decoder(Box::new(other)),
    }
}

fn unsupported_tiff(message: impl Into<String>) -> DecodeError {
    DecodeError::Decoder(Box::new(std::io::Error::other(message.into())))
}

fn invalid_tiff(message: &'static str) -> DecodeError {
    DecodeError::Decoder(Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message,
    )))
}

#[cfg(test)]
mod tests {
    use tiff::encoder::colortype::{ColorType as Encoded, Gray16, RGB8, RGB32Float};
    use tiff::encoder::{Compression, DeflateLevel, Predictor, TiffEncoder, TiffValue};

    use super::*;

    const WIDTH: u32 = 700;
    const HEIGHT: u32 = 901;

    fn limits() -> DecodeLimits {
        DecodeLimits::from_memory_ceiling_mib(256)
    }

    /// A tag's value field in a little-endian file with one directory.
    fn value_at(file: &[u8], tag: Tag) -> usize {
        let directory = usize::try_from(read_u32(file, 4, true).expect("offset")).expect("usize");
        let count = usize::from(read_u16(file, directory, true).expect("count"));
        (0..count)
            .map(|index| directory + 2 + index * 12)
            .find(|&entry| read_u16(file, entry, true) == Some(tag.to_u16()))
            .expect("tag")
            + 8
    }

    fn encode<C: Encoded>(
        compression: Compression,
        predictor: Predictor,
        rows_per_strip: u32,
        sample: impl Fn(u32) -> C::Inner,
    ) -> Vec<u8>
    where
        [C::Inner]: TiffValue,
    {
        let channels = u32::try_from(C::BITS_PER_SAMPLE.len()).expect("channels");
        let samples: Vec<C::Inner> = (0..WIDTH * HEIGHT * channels).map(sample).collect();
        let mut file = Cursor::new(Vec::new());
        let mut encoder = TiffEncoder::new(&mut file)
            .expect("encoder")
            .with_compression(compression)
            .with_predictor(predictor);
        let mut image = encoder.new_image::<C>(WIDTH, HEIGHT).expect("image");
        image.rows_per_strip(rows_per_strip).expect("strips");
        image.write_data(&samples).expect("write");
        file.into_inner()
    }

    fn rgb8(compression: Compression, rows_per_strip: u32) -> Vec<u8> {
        encode::<RGB8>(compression, Predictor::None, rows_per_strip, |index| {
            // Runs and noise, so that every codec has something to do.
            ((index / 97) ^ (index.wrapping_mul(0x9E37_79B1) >> 30)).to_le_bytes()[0]
        })
    }

    fn open(file: &[u8]) -> Decoder<Cursor<&[u8]>> {
        let decoder = Decoder::new(Cursor::new(file)).expect("open");
        decoder.with_limits(tiff_limits(limits()))
    }

    fn strips(file: &[u8], depth_bits: u8) -> Option<StripLayout> {
        let mut decoder = open(file);
        let layout = decoder.image_buffer_layout().expect("layout");
        StripLayout::new(&mut decoder, &layout, depth_bits)
    }

    fn pixels(file: &[u8]) -> Result<PixelData, DecodeError> {
        decode(file, limits(), None).map(|raw| raw.pixels)
    }

    #[test]
    fn tiff_bytes_are_found_like_tiff_reads_them() {
        const TAG: u16 = 700;
        let mut found = 0;
        for (le, bigtiff) in [(true, false), (false, false), (true, true), (false, true)] {
            let number = |value: usize, bytes: usize| {
                let mut number = (value as u64).to_le_bytes()[..bytes].to_vec();
                if !le {
                    number.reverse();
                }
                number
            };
            let size = if bigtiff { 8 } else { 4 };
            let entry = |tag: u16, kind: u16, count: usize, value: &[u8]| {
                let mut value = value.to_vec();
                value.resize(size, 0);
                let numbers = [tag, kind].map(|value| number(value.into(), 2)).concat();
                [numbers, number(count, size), value].concat()
            };
            let file = |tags: &[Vec<u8>]| {
                let mut file = if le { b"II".to_vec() } else { b"MM".to_vec() };
                file.extend(number(if bigtiff { 43 } else { 42 }, 2));
                if bigtiff {
                    file.extend([number(8, 2), number(0, 2)].concat());
                }
                file.extend(number(file.len() + size, size));
                let required = [(256, 1), (257, 1), (262, 1), (273, 0), (279, 0)]
                    .map(|(tag, value)| entry(tag, 3, 1, &number(value, 2)));
                let count = required.len() + tags.len();
                file.extend(number(count, if bigtiff { 8 } else { 2 }));
                file.extend([required.concat(), tags.concat()].concat());
                file.resize(file.len() + size, 0);
                file
            };
            let mut check = |name: &str, file: &[u8]| {
                let mut decoder = Decoder::new(Cursor::new(file)).expect(name);
                let mut expected = decoder.get_tag_u8_vec(Tag::Unknown(TAG)).ok();
                // Without a value, `tiff` does not look at the type.
                let entry = decoder.image_ifd().find_entry(Tag::Unknown(TAG));
                let kind = entry.map(|entry| entry.field_type());
                if !matches!(kind, Some(Type::BYTE | Type::ASCII | Type::UNDEFINED)) {
                    expected = None;
                }
                assert_eq!(find_bytes(file, TAG), expected.as_deref(), "{name}");
                found += usize::from(expected.is_some());
            };
            for kind in (0..20).filter(|&kind| Type::from_u16(kind).is_some()) {
                for count in (0..=9).chain([600]) {
                    let name = format!("{le} {bigtiff}: type {kind}, {count} values");
                    check(&name, &file(&[entry(TAG, kind, count, b"abcdefgh")]));
                    for offset in [20, 5_000, usize::MAX] {
                        let value = number(offset, size);
                        check(&name, &file(&[entry(TAG, kind, count, &value)]));
                    }
                }
            }
            let [first, second] = [b"a", b"b"].map(|value| entry(TAG, 7, 1, value));
            let unknown = entry(TAG, 99, 1, b"c");
            check("twice", &file(&[first.clone(), second.clone()]));
            check("missing", &file(&[]));
            // `tiff` reads such an entry of a BigTIFF as shorter than it is.
            for tags in [[first, unknown.clone()], [unknown, second]] {
                let mut file = file(&tags);
                file.resize(file.len() + 100, 0);
                check("unknown type", &file);
            }
        }
        assert!(found > 40, "{found}");
    }

    /// A little-endian file with nothing but such entries of a tag, a type, and a count.
    fn directory(bigtiff: bool, entries: &[(u16, u16, u32)]) -> Vec<u8> {
        let mut file = if bigtiff {
            b"II\x2b\0\x08\0\0\0\x10\0\0\0\0\0\0\0".to_vec()
        } else {
            b"II\x2a\0\x08\0\0\0".to_vec()
        };
        let count = u16::try_from(entries.len()).expect("entries").to_le_bytes();
        file.extend(count);
        file.extend(vec![0; if bigtiff { 6 } else { 0 }]);
        for &(tag, kind, count) in entries {
            file.extend([tag, kind].map(u16::to_le_bytes).as_flattened());
            file.extend(count.to_le_bytes());
            file.extend(vec![0; if bigtiff { 12 } else { 4 }]);
        }
        file
    }

    #[test]
    fn tiff_precheck_counts_what_opening_a_file_reads() {
        const COUNT: u32 = 1 << 20;
        let fits = |file: &[u8], memory_ceiling_bytes| {
            let limits = DecodeLimits {
                memory_ceiling_bytes,
            };
            precheck_ifd0(file, limits).is_ok()
        };
        // The directory, and 40 bytes for each number while it is read.
        let assert_needs = |name: &str, file: &[u8], entries: usize, count: u32| {
            let required = 1_024 + entries * 64 + usize_from_u32(count) * 40;
            assert!(fits(file, required), "{name}");
            assert!(!fits(file, required - 1), "{name}");
        };
        for bigtiff in [false, true] {
            // Also numbers of which there can be only one, since `tiff` reads all of them first.
            for tag in [
                256, 257, 258, 259, 262, 273, 274, 277, 278, 284, 317, 322, 338, 339, 530,
            ] {
                for kind in [1, 3] {
                    let name = format!("tag {tag}, type {kind}");
                    let entry = (tag, kind, COUNT);
                    assert_needs(&name, &directory(bigtiff, &[entry]), 1, COUNT);
                    // The last entry of a tag counts.
                    let short = (tag, kind, 1);
                    assert_needs(&name, &directory(bigtiff, &[entry, short]), 2, 1);
                    assert_needs(&name, &directory(bigtiff, &[short, entry]), 2, COUNT);
                }
            }
            // `tiff` reads the tables of a JPEG only for that compression, which can be a
            // number of any type. The entry of a classic TIFF only has the offset of a large one.
            let large = if bigtiff { 1 } else { COUNT };
            for (kind, other) in [(1, 1), (7, 1), (3, 1), (4, 1), (16, large), (9, COUNT)] {
                for (compression, count) in [(7, COUNT), (5, other)] {
                    let mut tables = directory(bigtiff, &[(259, kind, 1), (347, 7, COUNT)]);
                    tables[if bigtiff { 16 + 8 + 12 } else { 8 + 2 + 8 }] = compression;
                    let name = format!("compression {compression}, type {kind}");
                    assert_needs(&name, &tables, 2, count);
                }
            }
        }

        // It keeps two bytes for each of these, also while it reads the rows of a strip.
        for tag in [258, 338, 339, 530] {
            let file = directory(false, &[(tag, 1, COUNT), (278, 1, 2 * COUNT)]);
            let required = 1_024 + 2 * 64 + usize_from_u32(COUNT) * (2 + 2 * 40);
            assert!(fits(&file, required), "{tag}");
            assert!(!fits(&file, required - 1), "{tag}");
        }

        // `tiff` skips only 12 bytes of an entry with an unknown type in a BigTIFF.
        let mut file = directory(true, &[(1, 99, 0), (1, 1, 1), (1, 1, 1)]);
        let hidden = 16 + 8 + 12;
        file[hidden..hidden + 2].copy_from_slice(&273_u16.to_le_bytes());
        file[hidden + 2..hidden + 4].copy_from_slice(&4_u16.to_le_bytes());
        file[hidden + 4..hidden + 12].copy_from_slice(&u64::from(COUNT).to_le_bytes());
        assert!(!fits(&file, 1 << 20));
    }

    #[test]
    fn strips_decode_like_the_whole_image() {
        let none = Predictor::None;
        let deflate = Compression::Deflate(DeflateLevel::Fast);
        let gray16 = |index: u32| u16::try_from(index % 65_521).expect("16-bit code");
        #[expect(clippy::cast_precision_loss)] // Any float will do.
        let float = |index: u32| index as f32 * 0.37;
        // The last strip is shorter than the others, or holds a single row.
        for (name, depth_bits, file) in [
            ("raw", 8, rgb8(Compression::Uncompressed, 16)),
            ("LZW", 8, rgb8(Compression::Lzw, 1)),
            ("PackBits", 8, rgb8(Compression::Packbits, 100)),
            ("Deflate", 8, rgb8(deflate, 900)),
            (
                "16-bit",
                16,
                encode::<Gray16>(Compression::Lzw, Predictor::Horizontal, 32, gray16),
            ),
            ("float", 32, encode::<RGB32Float>(deflate, none, 7, float)),
        ] {
            let mut actual = strips(&file, depth_bits)
                .expect(name)
                .decode(&file, limits())
                .expect(name);
            let expected = open(&file).read_image();
            let mut expected = expected.expect(name);
            // Not `assert_eq!`, which would print every pixel.
            assert!(
                actual.as_buffer(0).as_bytes() == expected.as_buffer(0).as_bytes(),
                "{name}"
            );
        }
    }

    #[test]
    fn broken_strips_give_the_error_of_the_whole_image() {
        let good = rgb8(Compression::Lzw, 16);
        assert!(pixels(&good).is_ok());
        let offsets = read_u32(&good, value_at(&good, Tag::StripOffsets), true).expect("table");
        let offsets = usize::try_from(offsets).expect("usize");
        let patched = |at: usize, value: u32| {
            let mut file = good.clone();
            file[at..at + 4].copy_from_slice(&value.to_le_bytes());
            file
        };
        let third = offsets + 8;
        for (name, file) in [
            ("past the end", patched(third, u32::MAX)),
            ("into the header", patched(third, 0)),
        ] {
            let layout = strips(&file, 8).expect(name);
            assert!(layout.decode(&file, limits()).is_none(), "{name}");
            let expected = open(&file).read_image().expect_err(name).to_string();
            for _ in 0..3 {
                let error = pixels(&file).err().expect(name).to_string();
                assert!(error.contains(&expected), "{name}: {error}, not {expected}");
            }
        }
        // `tiff` checks the number of strips before any of them is read.
        for rows in [0_u32, 1, 17, u32::MAX] {
            let mut file = good.clone();
            let at = value_at(&file, Tag::RowsPerStrip);
            file[at..at + 4].copy_from_slice(&rows.to_le_bytes());
            assert!(pixels(&file).is_err(), "{rows} rows per strip");
        }
    }

    #[test]
    fn strip_decoders_never_make_an_image_exceed_the_limit() {
        let file = rgb8(Compression::Lzw, 1);
        let with_limit = |bytes: u64| {
            let limits = DecodeLimits {
                memory_ceiling_bytes: usize::try_from(bytes).expect("usize"),
            };
            decode(&file, limits, None).map(|raw| raw.pixels)
        };
        let Err(DecodeError::OutputMemoryLimit { required, .. }) = with_limit(1 << 20) else {
            panic!("1 MiB is too little");
        };
        assert!(with_limit(required - 1).is_err());
        let PixelData::U8 { samples, .. } = with_limit(required).expect("one decoder fits") else {
            panic!("8-bit samples");
        };
        let PixelData::U8 {
            samples: expected, ..
        } = pixels(&file).expect("decode")
        else {
            panic!("8-bit samples");
        };
        assert!(samples == expected);

        // A decoder per thread holds the strip tables of the whole file.
        let directory_bytes = precheck_ifd0(&file, limits()).expect("directory");
        let layout = strips(&file, 8).expect("strips");
        assert_eq!(layout.count, usize_from_u32(HEIGHT));
        let threads = u64_from_usize(rayon::current_num_threads());
        assert!(directory_bytes >= u64::from(HEIGHT) * 16);
        assert_eq!(
            layout.decoders_bytes(directory_bytes),
            Some(
                threads
                    * (STRIP_CODEC_BYTES
                        + directory_bytes
                        + u64::from(HEIGHT) * 80
                        + u64::from(WIDTH) * 3)
            )
        );
        assert_eq!(layout.decoders_bytes(u64::MAX), None);

        // The strips are used only while all of that fits.
        let needed = layout.decoders_bytes(directory_bytes).expect("bytes");
        let check = |limit: u64| {
            move |bytes: u64| {
                if bytes <= limit {
                    Ok(())
                } else {
                    Err(DecodeError::SizeOverflow)
                }
            }
        };
        assert!(layout.fits(directory_bytes, check(needed)));
        assert!(!layout.fits(directory_bytes, check(needed - 1)));
        assert!(!layout.fits(u64::MAX, check(u64::MAX)));
        assert!(!layout.fits(0, check(u64::MAX)), "directory not measured");
    }

    /// Replaces a directory entry whose value fits into it.
    fn replace_entry(file: &mut [u8], old: Tag, new: Tag, field_type: Type, value: u16) {
        let entry = value_at(file, old) - 8;
        file[entry..entry + 2].copy_from_slice(&new.to_u16().to_le_bytes());
        file[entry + 2..entry + 4].copy_from_slice(&field_type.to_u16().to_le_bytes());
        file[entry + 4..entry + 8].copy_from_slice(&1_u32.to_le_bytes());
        file[entry + 8..entry + 12].copy_from_slice(&u32::from(value).to_le_bytes());
    }

    #[test]
    fn strips_with_uncounted_allocations_are_read_as_a_whole() {
        let raw = rgb8(Compression::Uncompressed, 16);
        assert!(strips(&raw, 8).is_some());

        // Each decoder would hold the list of formats at 40 times its size.
        let mut formats = raw.clone();
        let list = u32::try_from(formats.len()).expect("offset");
        let count = 100_000_u32;
        formats.resize(formats.len() + usize_from_u32(count), 1);
        let entry = value_at(&formats, Tag::SampleFormat) - 8;
        formats[entry + 2..entry + 4].copy_from_slice(&Type::BYTE.to_u16().to_le_bytes());
        formats[entry + 4..entry + 8].copy_from_slice(&count.to_le_bytes());
        formats[entry + 8..entry + 12].copy_from_slice(&list.to_le_bytes());
        assert!(strips(&formats, 8).is_none(), "long list of formats");
        assert!(pixels(&formats).is_ok());

        // Text ends at its first zero, so `tiff` accepts these as one number after
        // it has read them in full.
        for (tag, first) in [(Tag::BitsPerSample, 8), (Tag::ResolutionUnit, 1)] {
            let mut text = raw.clone();
            let list = u32::try_from(text.len()).expect("offset");
            text.extend([first, 1]);
            text.resize(text.len() + usize_from_u32(count), 0);
            let entry = value_at(&text, tag) - 8;
            if tag == Tag::ResolutionUnit {
                let new = Tag::ChromaSubsampling.to_u16();
                text[entry..entry + 2].copy_from_slice(&new.to_le_bytes());
            } else {
                text[usize_from_u32(list) + 1] = 0;
            }
            text[entry + 2..entry + 4].copy_from_slice(&Type::ASCII.to_u16().to_le_bytes());
            text[entry + 4..entry + 8].copy_from_slice(&count.to_le_bytes());
            text[entry + 8..entry + 12].copy_from_slice(&list.to_le_bytes());
            assert!(strips(&text, 8).is_none(), "{tag:?} as long text");
            assert!(pixels(&text).is_ok(), "{tag:?}");
        }

        // The same rows as three fourths of the pixels, with a dropped sample.
        let mut dropped = raw;
        let width = u16::try_from(WIDTH * 3 / 4).expect("width");
        let short = Type::SHORT;
        replace_entry(&mut dropped, Tag::ImageWidth, Tag::ImageWidth, short, width);
        replace_entry(
            &mut dropped,
            Tag::SamplesPerPixel,
            Tag::SamplesPerPixel,
            short,
            4,
        );
        replace_entry(
            &mut dropped,
            Tag::BitsPerSample,
            Tag::BitsPerSample,
            short,
            8,
        );
        replace_entry(
            &mut dropped,
            Tag::ResolutionUnit,
            Tag::ExtraSamples,
            short,
            0,
        );
        assert!(strips(&dropped, 8).is_none(), "dropped sample");
        assert!(pixels(&dropped).is_ok());
    }

    #[test]
    fn other_layouts_are_read_as_a_whole() {
        let raw = Compression::Uncompressed;
        assert!(strips(&rgb8(raw, 16), 8).is_some());
        assert!(strips(&rgb8(raw, HEIGHT), 8).is_none(), "a single strip");
        for depth_bits in [1, 2, 4] {
            assert!(strips(&rgb8(raw, 16), depth_bits).is_none(), "packed");
        }

        // These codecs hold a whole strip, or belong to no codec at all.
        let short = Type::SHORT;
        for codec in [4, 7, 50_000, 50_001, 12_345] {
            let mut file = rgb8(raw, 16);
            replace_entry(&mut file, Tag::Compression, Tag::Compression, short, codec);
            assert!(strips(&file, 8).is_none(), "codec {codec}");
        }

        // Nine strips of RGB are also three strips for each of three planes.
        let mut planar = rgb8(raw, 101);
        replace_entry(
            &mut planar,
            Tag::ResolutionUnit,
            Tag::PlanarConfiguration,
            short,
            2,
        );
        replace_entry(
            &mut planar,
            Tag::RowsPerStrip,
            Tag::RowsPerStrip,
            short,
            301,
        );
        // The last strip of a plane is longer than it was before.
        planar.resize(planar.len() + 50_000, 0);
        assert!(strips(&planar, 8).is_none(), "planes");
        assert!(pixels(&planar).is_ok());

        // Strips are also tiles of the image's width.
        let mut tiled = rgb8(raw, 16);
        let width = u16::try_from(WIDTH).expect("width");
        replace_entry(
            &mut tiled,
            Tag::ResolutionUnit,
            Tag::TileWidth,
            short,
            width,
        );
        replace_entry(&mut tiled, Tag::RowsPerStrip, Tag::TileLength, short, 16);
        for (strip, tile) in [
            (Tag::StripOffsets, Tag::TileOffsets),
            (Tag::StripByteCounts, Tag::TileByteCounts),
        ] {
            let entry = value_at(&tiled, strip) - 8;
            tiled[entry..entry + 2].copy_from_slice(&tile.to_u16().to_le_bytes());
        }
        // The last tile is as high as the others.
        tiled.resize(tiled.len() + 50_000, 0);
        assert!(strips(&tiled, 8).is_none(), "tiles");
        assert!(pixels(&tiled).is_ok());

        // A bilevel scan of more than 1 MiB, made from the bytes of 16-bit gray.
        let mut scan = encode::<Gray16>(raw, Predictor::None, 100, |_| 0xA5A5);
        let at = value_at(&scan, Tag::BitsPerSample);
        scan[at] = 1;
        let at = value_at(&scan, Tag::ImageWidth);
        scan[at..at + 4].copy_from_slice(&(WIDTH * 16).to_le_bytes());
        let PixelData::U8 { samples, .. } = pixels(&scan).expect("bilevel") else {
            panic!("8-bit samples");
        };
        assert_eq!(samples.len(), usize_from_u32(WIDTH * 16 * HEIGHT));
        assert_eq!(samples[..8], [255, 0, 255, 0, 0, 255, 0, 255]);
    }
}
