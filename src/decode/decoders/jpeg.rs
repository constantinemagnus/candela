//! JPEG decoder backend powered by `zune-jpeg`, with Ultra HDR / ISO 21496-1
//! and legacy Google/Adobe `hdrgm` XMP gain-map support.

use std::cell::RefCell;

use moxcms::{ColorProfile, DataColorSpace};
use quick_xml::Reader as XmlReader;
use quick_xml::escape::unescape;
use quick_xml::events::{BytesStart, Event as XmlEvent};
use zune_core::bytestream::ZByteReaderTrait;
use zune_core::colorspace::ColorSpace;
use zune_core::options::{DecoderOptions, JpegScale};
use zune_jpeg::JpegDecoder;
use zune_jpeg::errors::DecodeErrors;

use super::fit_dimensions;
use super::gain_map::{
    AlternateColor, GainMapCandidate, GainMapMetadata, GainMapPixels, local_name, parse_hdrgm_xmp,
    parse_iso21496_metadata,
};
use super::pipeline::{
    AlphaMode, ColorSpec, DecodeTarget, PREVIEW_OVERSAMPLING, PixelData, RawImage, allocate_vec,
    cmyk_scratch_bytes, coarse_dimensions, extract_exif_orientation, remaining_bytes,
    strip_exif_prefix, validate_ceiling, validate_image_memory,
};
use crate::decode::{DecodeError, DecodeLimits, GainMapSkipReason};
use crate::metadata::{parse_exif, parse_xmp_within, xmp_parser_bytes};
use crate::units::{u64_from_usize, usize_from_u32};

mod segments;

use segments::{IccProfile, SegmentReader, Segments};

const MAX_MPF_SECONDARY_ENTRIES: usize = 32;

pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    target: DecodeTarget,
) -> Result<RawImage<'_>, DecodeError> {
    let segments = RefCell::default();
    let mut decoder =
        read_headers(bytes, &segments).map_err(|error| DecodeError::Decoder(Box::new(error)))?;
    // What follows in the file is ignored.
    let segments = segments.take();

    let info = decoder.info().ok_or_else(|| {
        DecodeError::Decoder(Box::new(std::io::Error::other(
            "JPEG header did not yield image dimensions",
        )))
    })?;
    let mut width = u32::from(info.width);
    let mut height = u32::from(info.height);
    let input_cs = decoder.input_colorspace().unwrap_or(ColorSpace::YCbCr);
    // INVARIANT: this is the only copy of the profile, and it stays until the pixels are
    // converted (`jpeg_images_count_every_copy_of_a_profile`).
    let icc = segments
        .icc_profile()
        .map(|profile| {
            validate_ceiling(u64_from_usize(profile.len()), limits)?;
            profile.copy()
        })
        .transpose()?;

    // Only then does it matter, and reading a profile takes memory as well.
    let icc_is_cmyk = matches!(input_cs, ColorSpace::CMYK | ColorSpace::YCCK)
        && icc
            .as_deref()
            .and_then(|profile| ColorProfile::new_from_slice(profile).ok())
            .is_some_and(|profile| profile.color_space == DataColorSpace::Cmyk);

    let (out_cs, channels, is_cmyk, use_icc) = match input_cs {
        ColorSpace::Luma => (ColorSpace::Luma, 1_usize, false, icc.is_some()),
        ColorSpace::CMYK | ColorSpace::YCCK if icc_is_cmyk => (ColorSpace::CMYK, 4, true, true),
        // Without a CMYK ICC profile, let `zune-jpeg` convert Adobe CMYK/YCCK
        // directly to sRGB.
        ColorSpace::CMYK | ColorSpace::YCCK => (ColorSpace::RGB, 3, false, false),
        _ => (ColorSpace::RGB, 3, false, icc.is_some()),
    };

    let icc = icc.filter(|_| use_icc);
    let icc_bytes = u64_from_usize(icc.as_ref().map_or(0, Vec::len));

    let orientation = segments
        .exif
        .map_or_else(Default::default, extract_exif_orientation);
    let exif = segments
        .exif
        .map(|raw| parse_exif(strip_exif_prefix(raw), 0));
    let xmp = segments
        .xmp
        .and_then(|raw| parse_xmp_within(raw, remaining_bytes(limits, [icc_bytes])));

    let (out_w, out_h) = orientation.oriented_dimensions(width, height);
    let decode_samples = usize_from_u32(width)
        .checked_mul(usize_from_u32(height))
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or(DecodeError::SizeOverflow)?;
    // A preview is charged like the whole image, even if fewer pixels are made:
    // progressive files still hold the coefficients of every pixel.
    validate_image_memory(
        out_w,
        out_h,
        AlphaMode::Opaque.stored_channels(),
        u64_from_usize(decode_samples)
            .checked_add(icc_bytes)
            .and_then(|bytes| bytes.checked_add(cmyk_scratch_bytes(is_cmyk, out_w, out_h)))
            .ok_or(DecodeError::SizeOverflow)?,
        limits,
        target.maximum_retained_bytes(),
    )?;

    let mut options = decoder_options().jpeg_set_out_colorspace(out_cs);
    if let DecodeTarget::Preview { bounds } = target {
        // The bounds are for the turned image. Turning them undoes that.
        let bounds = orientation.oriented_dimensions(bounds.0, bounds.1);
        if let Some((scale, size)) = preview_scale(&decoder, (width, height), bounds) {
            options = options.jpeg_set_scale(scale);
            (width, height) = size;
        }
    }
    decoder.set_options(options);
    // At most the size that was checked above.
    let decode_samples = usize_from_u32(width) * usize_from_u32(height) * channels;

    let mut samples = allocate_vec::<u8>(decode_samples, false)?;
    decoder
        .decode_into(&mut samples)
        .map_err(|error| DecodeError::Decoder(Box::new(error)))?;
    // Its coefficients must not stay beside the gain map and the converted image.
    drop(decoder);

    if is_cmyk {
        // Adobe JPEG stores CMYK inverted (255 - ink). `zune-jpeg` gives YCCK in the
        // same way: it undoes only the YCbCr transform, which Adobe applies to the ink
        // itself (`ycck_jpegs_with_a_cmyk_profile_keep_their_colors`).
        for value in &mut samples {
            *value = 255 - *value;
        }
    }

    let room = remaining_bytes(limits, [u64_from_usize(samples.len()), icc_bytes]);
    let gain_map = extract_jpeg_gain_map(bytes, &segments, room);
    let color = icc.map_or_else(ColorSpec::srgb, ColorSpec::Icc);

    Ok(RawImage {
        svg: None,
        width,
        height,
        pixels: PixelData::U8 { samples, channels },
        alpha: AlphaMode::Opaque,
        is_cmyk,
        orientation,
        color,
        intensity_target: None,
        linear_unit: None,
        exif,
        xmp,
        sanitize_non_finite: false,
        clamp_to_nominal_range: true,
        gain_map,
    })
}

fn decoder_options() -> DecoderOptions {
    DecoderOptions::default()
        .set_max_width(1 << 24)
        .set_max_height(1 << 24)
}

/// Reads up to the pixels. The metadata goes to `segments`, and none of it to the decoder.
fn read_headers<'a, 's>(
    bytes: &'a [u8],
    segments: &'s RefCell<Segments<'a>>,
) -> Result<JpegDecoder<SegmentReader<'a, 's>>, DecodeErrors> {
    let reader = SegmentReader::new(bytes, segments);
    let mut decoder = JpegDecoder::new_with_options(reader, decoder_options());
    decoder.decode_headers()?;
    Ok(decoder)
}

/// The smallest scale that keeps [`PREVIEW_OVERSAMPLING`] and the thumbnail's
/// size, and the size it decodes to. `None` if only the full size does. The
/// scaled size is rounded up, which can shift the aspect ratio enough to make
/// the thumbnail a pixel larger or smaller.
fn preview_scale<T: ZByteReaderTrait>(
    decoder: &JpegDecoder<T>,
    (width, height): (u32, u32),
    bounds: (u32, u32),
) -> Option<(JpegScale, (u32, u32))> {
    let thumbnail = |width, height| {
        let (width, height) = coarse_dimensions(width, height);
        fit_dimensions(width, height, bounds)
    };
    let full = thumbnail(width, height);
    [JpegScale::Eighth, JpegScale::Quarter, JpegScale::Half]
        .into_iter()
        .find_map(|scale| {
            // Lossless files cannot be scaled.
            let (width, height) = decoder.scaled_dimensions(scale)?;
            let size = (u32::try_from(width).ok()?, u32::try_from(height).ok()?);
            // The preview can shrink a large image further.
            let preview = coarse_dimensions(size.0, size.1);
            (preview.0 >= full.0.saturating_mul(PREVIEW_OVERSAMPLING)
                && preview.1 >= full.1.saturating_mul(PREVIEW_OVERSAMPLING)
                && thumbnail(size.0, size.1) == full)
                .then_some((scale, size))
        })
}

/// `room` is what the pixels and the profile of the image leave of the memory limit.
fn extract_jpeg_gain_map<'a>(
    file_bytes: &'a [u8],
    segments: &Segments<'a>,
    room: usize,
) -> Option<GainMapCandidate<'a>> {
    let (xmp, large_xmp) = match segments.xmp {
        Some(xmp) if !xmp_fits(xmp, room) => (None, Some(xmp)),
        xmp => (xmp, None),
    };
    let gcontainer = xmp.and_then(parse_gcontainer_gain_map);
    let advertised = segments.iso_gain_map.is_some() || gcontainer.is_some();

    let mut secondary_slices: Vec<&'a [u8]> = Vec::new();
    let mut seen_ranges: Vec<(usize, usize)> = Vec::new();
    if let Some((origin, mpf)) = segments.images {
        for (offset, size) in parse_mpf_secondary_ranges(mpf, origin) {
            if secondary_slices.len() >= MAX_MPF_SECONDARY_ENTRIES {
                break;
            }
            if seen_ranges.contains(&(offset, size)) {
                continue;
            }
            if let Some(end) = offset.checked_add(size)
                && let Some(slice) = file_bytes.get(offset..end)
                && slice.starts_with(&[0xFF, 0xD8])
            {
                seen_ranges.push((offset, size));
                secondary_slices.push(slice);
            }
        }
    }
    if secondary_slices.is_empty()
        && let Some(slice) = gcontainer.and_then(|info| slice_gcontainer_gain_map(file_bytes, info))
    {
        secondary_slices.push(slice);
    }

    if secondary_slices.is_empty() {
        // It can be what tells of a gain map (`a_jpeg_gain_map_is_reported_if_its_xmp_does_not_fit`).
        if large_xmp.is_some_and(|xmp| mentions(xmp, b"Directory") && mentions(xmp, b"GainMap")) {
            return Some(GainMapCandidate::Skipped(GainMapSkipReason::TooLarge));
        }
        return advertised.then_some(GainMapCandidate::Skipped(GainMapSkipReason::Malformed));
    }

    // Pass 1: inspect every secondary image for its own ISO 21496-1 APP2 or
    // `hdrgm:*` XMP so an MPF thumbnail before the gain map is never chosen.
    let mut first_error: Option<GainMapSkipReason> = None;
    let mut fallback_candidate = None;
    for slice in secondary_slices {
        match inspect_secondary_gain_map_jpeg(slice, room) {
            Ok(SecondaryInspect::Metadata(metadata)) => {
                return Some(deferred_gain_map(metadata, slice));
            }
            Ok(SecondaryInspect::NoOwnMetadata {
                alternate_icc,
                has_unread_xmp,
            }) => {
                fallback_candidate.get_or_insert((slice, alternate_icc, has_unread_xmp));
            }
            // This is the gain map, and no other image can stand in for it
            // (`no_other_image_replaces_a_jpeg_gain_map_that_does_not_fit`).
            Err(reason @ (GainMapSkipReason::TooLarge | GainMapSkipReason::OutOfMemory)) => {
                return Some(GainMapCandidate::Skipped(reason));
            }
            Err(reason) => {
                first_error.get_or_insert(reason);
            }
        }
    }

    // Pass 2: if no secondary carried its own gain-map metadata, fall back to
    // primary non-stub ISO 21496-1 APP2 or primary `hdrgm:*` XMP on the first
    // valid secondary slice.
    if let Some((slice, alternate_icc, has_unread_xmp)) = fallback_candidate {
        match parse_primary_gain_map_fallback(segments, alternate_icc.as_ref(), room) {
            // It is another image if this XMP is broken
            // (`large_jpeg_xmp_does_not_change_what_the_metadata_of_the_image_applies_to`).
            Ok(Some(_)) if has_unread_xmp => {
                return Some(GainMapCandidate::Skipped(GainMapSkipReason::TooLarge));
            }
            Ok(Some(metadata)) => return Some(deferred_gain_map(metadata, slice)),
            Ok(None) => {}
            Err(reason) => {
                first_error.get_or_insert(reason);
            }
        }
    }

    if let Some(reason) = first_error {
        Some(GainMapCandidate::Skipped(reason))
    } else if advertised {
        Some(GainMapCandidate::Skipped(GainMapSkipReason::Malformed))
    } else {
        None
    }
}

fn deferred_gain_map(metadata: GainMapMetadata, slice: &[u8]) -> GainMapCandidate<'_> {
    let decode = Box::new(move |budget, limits| decode_gain_map_jpeg(slice, budget, limits));
    GainMapCandidate::Deferred { metadata, decode }
}

enum SecondaryInspect<'a> {
    Metadata(GainMapMetadata),
    NoOwnMetadata {
        alternate_icc: Option<IccProfile<'a>>,
        /// It has XMP that is too large to parse and does not describe a gain map.
        has_unread_xmp: bool,
    },
}

/// Whether what a parser takes for the text fits into `room`. That is at most as much as
/// [`xmp_parser_bytes`] also for the parsers that look for a gain map, since they keep only
/// short values (`jpeg_gain_map_xmp_counts_what_the_parser_takes`).
fn xmp_fits(xmp: &[u8], room: usize) -> bool {
    xmp_parser_bytes(xmp) <= u64_from_usize(room)
}

/// XMP that is too large to parse can only describe a gain map if it has the two names without
/// which [`parse_hdrgm_xmp`] fails, and XML has no other way to write a name. Text about gain maps
/// does not count (`large_xmp_of_a_thumbnail_does_not_hide_a_jpeg_gain_map`). A comment with both
/// names does, because the memory limit must never change which gain map applies.
fn parse_hdrgm_xmp_within(
    xmp: &[u8],
    room: usize,
) -> Result<Option<GainMapMetadata>, GainMapSkipReason> {
    if !xmp_fits(xmp, room) {
        return if mentions(xmp, b":GainMapMax") && mentions(xmp, b":HDRCapacityMax") {
            Err(GainMapSkipReason::TooLarge)
        } else {
            Ok(None)
        };
    }
    parse_hdrgm_xmp(xmp)
}

/// Whether XMP that is too large to parse has a name in it.
fn mentions(xmp: &[u8], name: &[u8]) -> bool {
    xmp.windows(name.len())
        .any(|text| text.eq_ignore_ascii_case(name))
}

/// Parses ISO 21496-1 metadata, and copies the profile of the alternate image if the gain map
/// applies in its colors.
///
/// INVARIANT: the copy stays beside the pixels and the profile of the image, which leave
/// `room` (`jpeg_gain_maps_count_beside_the_base_image`).
fn parse_iso_metadata(
    metadata: &[u8],
    alternate_icc: Option<&IccProfile<'_>>,
    room: usize,
) -> Result<GainMapMetadata, GainMapSkipReason> {
    let mut metadata = parse_iso21496_metadata(metadata, None)?;
    if !metadata.use_base_color_space
        && let Some(profile) = alternate_icc
    {
        if profile.len() > room {
            return Err(GainMapSkipReason::TooLarge);
        }
        let profile = profile.copy().map_err(|_| GainMapSkipReason::OutOfMemory)?;
        metadata.alternate_color = Some(AlternateColor::Icc(profile));
    }
    Ok(metadata)
}

fn inspect_secondary_gain_map_jpeg(
    jpeg_bytes: &[u8],
    room: usize,
) -> Result<SecondaryInspect<'_>, GainMapSkipReason> {
    let segments = RefCell::default();
    let decoder = read_headers(jpeg_bytes, &segments).map_err(|_| GainMapSkipReason::Malformed)?;
    decoder.info().ok_or(GainMapSkipReason::Malformed)?;
    drop(decoder);
    let segments = segments.take();
    let alternate_icc = segments.icc_profile();

    // 1. Prefer ISO 21496-1 APP2 metadata in the secondary gain-map JPEG.
    if let Some(metadata) = segments.iso_gain_map
        && !metadata.is_empty()
    {
        return parse_iso_metadata(metadata, alternate_icc.as_ref(), room)
            .map(SecondaryInspect::Metadata);
    }
    // 2. Legacy Google / Adobe `hdrgm:*` XMP in the secondary gain-map JPEG.
    if let Some(sec_xmp) = segments.xmp
        && let Some(meta) = parse_hdrgm_xmp_within(sec_xmp, room)?
    {
        return Ok(SecondaryInspect::Metadata(meta));
    }
    Ok(SecondaryInspect::NoOwnMetadata {
        alternate_icc,
        has_unread_xmp: segments.xmp.is_some_and(|xmp| !xmp_fits(xmp, room)),
    })
}

fn parse_primary_gain_map_fallback(
    primary: &Segments<'_>,
    alternate_icc: Option<&IccProfile<'_>>,
    room: usize,
) -> Result<Option<GainMapMetadata>, GainMapSkipReason> {
    if let Some(primary_iso) = primary.iso_gain_map
        && primary_iso.len() > 4
    {
        return parse_iso_metadata(primary_iso, alternate_icc, room).map(Some);
    }
    if let Some(prim_xmp) = primary.xmp
        && let Some(meta) = parse_hdrgm_xmp_within(prim_xmp, room)?
    {
        return Ok(Some(meta));
    }
    Ok(None)
}

/// `limits` is what the pixels and the profile of the base image leave. The 8-bit samples are
/// free before the conversion, so only the 16-bit ones count beside it, which leaves
/// `budget` (`jpeg_gain_maps_need_room_only_for_the_samples_that_stay`).
/// [`super::gain_map::prepare`] checks that as well, but only once they are decoded.
fn decode_gain_map_jpeg(
    jpeg_bytes: &[u8],
    budget: usize,
    limits: DecodeLimits,
) -> Result<GainMapPixels, GainMapSkipReason> {
    let segments = RefCell::default();
    let mut decoder =
        read_headers(jpeg_bytes, &segments).map_err(|_| GainMapSkipReason::Malformed)?;
    let info = decoder.info().ok_or(GainMapSkipReason::Malformed)?;
    let width = u32::from(info.width);
    let height = u32::from(info.height);
    if width == 0 || height == 0 {
        return Err(GainMapSkipReason::Malformed);
    }
    let input_cs = decoder.input_colorspace().unwrap_or(ColorSpace::Luma);
    let (out_cs, channels) = if input_cs == ColorSpace::Luma {
        (ColorSpace::Luma, 1_u8)
    } else {
        (ColorSpace::RGB, 3_u8)
    };
    let sample_count = usize_from_u32(width)
        .checked_mul(usize_from_u32(height))
        .and_then(|pixels| pixels.checked_mul(usize::from(channels)))
        .ok_or(GainMapSkipReason::TooLarge)?;
    let u16_bytes = sample_count
        .checked_mul(size_of::<u16>())
        .ok_or(GainMapSkipReason::TooLarge)?;
    let fits = u16_bytes <= budget
        && sample_count.saturating_add(u16_bytes) <= limits.memory_ceiling_bytes;
    if !fits {
        return Err(GainMapSkipReason::TooLarge);
    }

    decoder.set_options(decoder_options().jpeg_set_out_colorspace(out_cs));
    let mut raw_u8 = Vec::new();
    raw_u8
        .try_reserve_exact(sample_count)
        .map_err(|_| GainMapSkipReason::OutOfMemory)?;
    raw_u8.resize(sample_count, 0);
    decoder
        .decode_into(&mut raw_u8)
        .map_err(|_| GainMapSkipReason::Malformed)?;
    drop(decoder);
    GainMapPixels::from_u8(width, height, channels, &raw_u8)
}

/// Parses a CIPA DC-007 MPF TIFF IFD (`mpf_data` starts at the TIFF endianness
/// header `"MM\0*"` or `"II*\0"`) and returns `(file_offset, byte_size)` for
/// every non-primary image entry.
fn parse_mpf_secondary_ranges(mpf_data: &[u8], mpf_origin: u64) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    if mpf_data.len() < 8 {
        return ranges;
    }
    let big_endian = match &mpf_data[0..4] {
        b"MM\x00\x2a" => true,
        b"II\x2a\x00" => false,
        _ => return ranges,
    };
    let Some((table_offset, count)) = parse_mpf_ifd_table(mpf_data, big_endian) else {
        return ranges;
    };
    let read_u32 = |offset: usize| read_mpf_u32(mpf_data, offset, big_endian);
    for idx in 1..count {
        let Some(pos) = idx
            .checked_mul(16)
            .and_then(|off| table_offset.checked_add(off))
        else {
            break;
        };
        if pos.checked_add(16).is_none_or(|end| end > mpf_data.len()) {
            break;
        }
        let Some(size) = pos
            .checked_add(4)
            .and_then(read_u32)
            .and_then(|v| usize::try_from(v).ok())
        else {
            continue;
        };
        let Some(rel_offset) = pos.checked_add(8).and_then(read_u32) else {
            continue;
        };
        if size == 0 || rel_offset == 0 {
            continue;
        }
        let Some(abs_offset) = mpf_origin
            .checked_add(u64::from(rel_offset))
            .and_then(|v| usize::try_from(v).ok())
        else {
            continue;
        };
        ranges.push((abs_offset, size));
    }
    ranges
}

fn read_mpf_u16(mpf_data: &[u8], offset: usize, big_endian: bool) -> Option<u16> {
    let end = offset.checked_add(2)?;
    let bytes: [u8; 2] = mpf_data.get(offset..end)?.try_into().ok()?;
    Some(if big_endian {
        u16::from_be_bytes(bytes)
    } else {
        u16::from_le_bytes(bytes)
    })
}

fn read_mpf_u32(mpf_data: &[u8], offset: usize, big_endian: bool) -> Option<u32> {
    let end = offset.checked_add(4)?;
    let bytes: [u8; 4] = mpf_data.get(offset..end)?.try_into().ok()?;
    Some(if big_endian {
        u32::from_be_bytes(bytes)
    } else {
        u32::from_le_bytes(bytes)
    })
}

fn parse_mpf_ifd_table(mpf_data: &[u8], big_endian: bool) -> Option<(usize, usize)> {
    let ifd_offset = usize::try_from(read_mpf_u32(mpf_data, 4, big_endian)?).ok()?;
    let entry_count = usize::from(read_mpf_u16(mpf_data, ifd_offset, big_endian)?);

    let mut image_count: Option<usize> = None;
    let mut mp_entry_offset: Option<usize> = None;
    let mut mp_entry_bytes: usize = 0;

    for index in 0..entry_count {
        let entry_pos = ifd_offset
            .checked_add(2)
            .and_then(|base| index.checked_mul(12).and_then(|off| base.checked_add(off)))?;
        if entry_pos
            .checked_add(12)
            .is_none_or(|end| end > mpf_data.len())
        {
            break;
        }
        let tag = read_mpf_u16(mpf_data, entry_pos, big_endian)?;
        let Some(count) = entry_pos
            .checked_add(4)
            .and_then(|off| read_mpf_u32(mpf_data, off, big_endian))
            .and_then(|v| usize::try_from(v).ok())
        else {
            continue;
        };
        let Some(value_or_offset) = entry_pos
            .checked_add(8)
            .and_then(|off| read_mpf_u32(mpf_data, off, big_endian))
        else {
            continue;
        };
        match tag {
            0xB001 => image_count = usize::try_from(value_or_offset).ok(),
            0xB002 => {
                mp_entry_offset = usize::try_from(value_or_offset).ok();
                mp_entry_bytes = count;
            }
            _ => {}
        }
    }

    let table_offset = mp_entry_offset?;
    let max_entries = mp_entry_bytes / 16;
    let count = image_count
        .map_or(max_entries, |n| n.min(max_entries))
        .min(MAX_MPF_SECONDARY_ENTRIES + 1);
    Some((table_offset, count))
}

#[derive(Clone, Copy, Debug)]
struct GContainerGainMap {
    gain_map_length: usize,
    trailing_bytes_after: usize,
}

#[derive(Default)]
struct DirectoryItem {
    is_gain_map: Option<bool>,
    length: Option<usize>,
    padding: usize,
}

impl DirectoryItem {
    fn set_field(&mut self, field: &str, value: &str) {
        let value = value.trim();
        match field {
            "Semantic" => self.is_gain_map = Some(value.eq_ignore_ascii_case("GainMap")),
            "Length" => self.length = value.parse().ok(),
            "Padding" => {
                if let Ok(padding) = value.parse::<usize>() {
                    self.padding = padding;
                }
            }
            _ => {}
        }
    }

    fn collect_attrs(&mut self, event: &BytesStart<'_>) {
        for attr in event.attributes().flatten() {
            if let Ok(value) = unescape(&attr.value) {
                self.set_field(local_name(attr.key.as_ref()), &value);
            }
        }
    }

    /// Ends the item. Nothing else of the directory is kept than the first gain map and the
    /// size of all that follows it.
    fn flush(&mut self, directory: &mut Directory) {
        if self.is_gain_map.is_none() && self.length.is_none() {
            return;
        }
        let item = std::mem::take(self);
        let length = item.length.unwrap_or(0);
        if directory.gain_map_length.is_some() {
            directory.trailing_bytes = directory
                .trailing_bytes
                .and_then(|bytes| bytes.checked_add(length)?.checked_add(item.padding));
        } else if item.is_gain_map == Some(true) && length > 0 {
            directory.gain_map_length = Some(length);
            directory.trailing_bytes = Some(item.padding);
        }
    }
}

#[derive(Default)]
struct Directory {
    gain_map_length: Option<usize>,
    /// Behind the gain map. `None` if that is more than a number can hold.
    trailing_bytes: Option<usize>,
}

/// Parses XMP `Container:Directory` / `GContainer:Directory` entries to locate
/// a `GainMap` item appended after the primary JPEG when MPF is absent.
fn parse_gcontainer_gain_map(xmp_bytes: &[u8]) -> Option<GContainerGainMap> {
    let xml = std::str::from_utf8(xmp_bytes).ok()?;
    let mut reader = XmlReader::from_str(xml);
    reader.config_mut().trim_text(true);
    let mut in_directory = false;
    let mut directory = Directory::default();
    let mut item = DirectoryItem::default();
    let mut cur_item_open = false;
    let mut active_field: Option<&'static str> = None;

    loop {
        match reader.read_event() {
            Ok(XmlEvent::Start(event)) => {
                let name = event.name();
                let local = local_name(name.as_ref());
                if local == "Directory" {
                    in_directory = true;
                } else if in_directory {
                    if local == "Item" {
                        cur_item_open = true;
                        item.collect_attrs(&event);
                    } else if cur_item_open {
                        active_field = match local {
                            "Semantic" => Some("Semantic"),
                            "Length" => Some("Length"),
                            "Padding" => Some("Padding"),
                            _ => None,
                        };
                    }
                }
            }
            Ok(XmlEvent::Empty(event)) => {
                if in_directory && local_name(event.name().as_ref()) == "Item" {
                    item.collect_attrs(&event);
                    item.flush(&mut directory);
                }
            }
            Ok(XmlEvent::Text(event)) => {
                if let Some(field) = active_field
                    && let Ok(text) = unescape(&event)
                {
                    item.set_field(field, &text);
                }
            }
            Ok(XmlEvent::End(event)) => {
                let name = event.name();
                let local = local_name(name.as_ref());
                if local == "Directory" {
                    in_directory = false;
                } else if local == "Item" {
                    cur_item_open = false;
                    active_field = None;
                    item.flush(&mut directory);
                } else if matches!(local, "Semantic" | "Length" | "Padding") {
                    active_field = None;
                }
            }
            Ok(XmlEvent::Eof) | Err(_) => break,
            _ => {}
        }
    }

    Some(GContainerGainMap {
        gain_map_length: directory.gain_map_length?,
        trailing_bytes_after: directory.trailing_bytes?,
    })
}

fn slice_gcontainer_gain_map(file_bytes: &[u8], info: GContainerGainMap) -> Option<&[u8]> {
    let end = file_bytes.len().checked_sub(info.trailing_bytes_after)?;
    let start = end.checked_sub(info.gain_map_length)?;
    let slice = file_bytes.get(start..end)?;
    slice.starts_with(&[0xFF, 0xD8]).then_some(slice)
}

#[cfg(test)]
mod preview_tests {
    use zune_core::bytestream::ZCursor;

    use super::*;

    #[test]
    fn large_previews_keep_enough_pixels_after_they_shrink_again() {
        let mut jpeg = include_bytes!("../../../tests/fixtures/zone-plate.jpg").to_vec();
        let frame = jpeg
            .windows(2)
            .position(|marker| marker == [0xFF, 0xC0] || marker == [0xFF, 0xC2])
            .expect("frame header");
        let mut scaled_size = |width: u16, height: u16, bounds| {
            jpeg[frame + 5..frame + 7].copy_from_slice(&height.to_be_bytes());
            jpeg[frame + 7..frame + 9].copy_from_slice(&width.to_be_bytes());
            let mut decoder = JpegDecoder::new(ZCursor::new(jpeg.as_slice()));
            decoder.decode_headers().expect("headers");
            let size = (u32::from(width), u32::from(height));
            preview_scale(&decoder, size, bounds).map(|(_, size)| size)
        };
        // Half of it would shrink to 1500x750 again, too few for 472x236.
        assert_eq!(scaled_size(6_000, 3_000, (472, 336)), None);
        assert_eq!(scaled_size(6_000, 3_000, (236, 168)), Some((1_500, 750)));
    }
}
