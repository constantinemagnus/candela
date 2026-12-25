//! JPEG decoder backend powered by `zune-jpeg`, with Ultra HDR / ISO 21496-1
//! and legacy Google/Adobe `hdrgm` XMP gain-map support.

use moxcms::{ColorProfile, DataColorSpace};
use quick_xml::Reader as XmlReader;
use quick_xml::escape::unescape;
use quick_xml::events::{BytesStart, Event as XmlEvent};
use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::{DecoderOptions, JpegScale};
use zune_jpeg::JpegDecoder;

use super::fit_dimensions;
use super::gain_map::{
    AlternateColor, GainMapCandidate, GainMapMetadata, GainMapPixels, local_name, parse_hdrgm_xmp,
    parse_iso21496_metadata,
};
use super::pipeline::{
    AlphaMode, ColorSpec, DecodeTarget, PREVIEW_OVERSAMPLING, PixelData, RawImage, allocate_vec,
    coarse_dimensions, extract_exif_orientation, strip_exif_prefix, validate_image_memory,
};
use crate::color::SourceIntensityTarget;
use crate::decode::{DecodeError, DecodeLimits, GainMapSkipReason};
use crate::metadata::{parse_exif, parse_xmp};
use crate::units::{u64_from_usize, usize_from_u32};

const MAX_MPF_SECONDARY_ENTRIES: usize = 32;

#[expect(clippy::too_many_lines)] // Top-level orchestration of primary decode, metadata, and MPF gain map.
pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    target: DecodeTarget,
) -> Result<RawImage<'_>, DecodeError> {
    let base_options = DecoderOptions::default()
        .set_max_width(1 << 24)
        .set_max_height(1 << 24);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), base_options);
    decoder
        .decode_headers()
        .map_err(|error| DecodeError::Decoder(Box::new(error)))?;

    let info = decoder.info().ok_or_else(|| {
        DecodeError::Decoder(Box::new(std::io::Error::other(
            "JPEG header did not yield image dimensions",
        )))
    })?;
    let mut width = u32::from(info.width);
    let mut height = u32::from(info.height);
    let primary_mpf = info.multi_picture_information.clone();
    let primary_mpf_offset = info.multi_picture_information_offset;
    let primary_gain_map_app2 = info.gain_map_info.first().map(|gm| gm.data.clone());
    let has_primary_iso_marker = !info.gain_map_info.is_empty();
    let input_cs = decoder.input_colorspace().unwrap_or(ColorSpace::YCbCr);
    let icc = decoder.icc_profile();

    let icc_is_cmyk = icc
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

    let exif_raw = decoder.exif().cloned();
    let orientation = exif_raw
        .as_deref()
        .map_or_else(Default::default, extract_exif_orientation);
    let exif = exif_raw
        .as_deref()
        .map(|raw| parse_exif(strip_exif_prefix(raw), 0));
    let xmp_raw = decoder.xmp().cloned();
    let xmp = xmp_raw.as_deref().map(parse_xmp);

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
        u64_from_usize(decode_samples),
        limits,
        target.maximum_retained_bytes(),
    )?;

    let mut options = base_options.jpeg_set_out_colorspace(out_cs);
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

    if is_cmyk {
        // Adobe JPEG stores CMYK inverted (255 - ink). `zune-jpeg` leaves all
        // four channels inverted for `ColorSpace::CMYK` input, while for
        // `ColorSpace::YCCK` it already inverted C/M/Y and left K inverted.
        match input_cs {
            ColorSpace::CMYK => {
                for value in &mut samples {
                    *value = 255 - *value;
                }
            }
            ColorSpace::YCCK => {
                for pixel in samples.as_chunks_mut::<4>().0 {
                    pixel[3] = 255 - pixel[3];
                }
            }
            _ => {}
        }
    }

    let color = if use_icc {
        icc.map_or_else(ColorSpec::srgb, ColorSpec::Icc)
    } else {
        ColorSpec::srgb()
    };

    let gain_map = extract_jpeg_gain_map(
        bytes,
        primary_mpf.as_deref(),
        primary_mpf_offset,
        primary_gain_map_app2.as_deref(),
        has_primary_iso_marker,
        xmp_raw.as_deref(),
    );

    Ok(RawImage {
        svg: None,
        width,
        height,
        pixels: PixelData::U8 { samples, channels },
        alpha: AlphaMode::Opaque,
        is_cmyk,
        orientation,
        color,
        intensity_target: SourceIntensityTarget::REFERENCE_WHITE,
        linear_unit: None,
        exif,
        xmp,
        sanitize_non_finite: false,
        clamp_to_nominal_range: true,
        gain_map,
    })
}

/// The smallest scale that keeps [`PREVIEW_OVERSAMPLING`] and the thumbnail's
/// size, and the size it decodes to. `None` if only the full size does. The
/// scaled size is rounded up, which can shift the aspect ratio enough to make
/// the thumbnail a pixel larger or smaller.
fn preview_scale(
    decoder: &JpegDecoder<ZCursor<&[u8]>>,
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

fn extract_jpeg_gain_map<'a>(
    file_bytes: &'a [u8],
    mpf_data: Option<&[u8]>,
    mpf_offset: Option<u64>,
    primary_iso_app2: Option<&[u8]>,
    has_primary_iso_marker: bool,
    primary_xmp: Option<&[u8]>,
) -> Option<GainMapCandidate<'a>> {
    let gcontainer = primary_xmp.and_then(parse_gcontainer_gain_map);
    let advertised = has_primary_iso_marker || gcontainer.is_some();

    let mut secondary_slices: Vec<&'a [u8]> = Vec::new();
    let mut seen_ranges: Vec<(usize, usize)> = Vec::new();
    if let (Some(mpf), Some(origin)) = (mpf_data, mpf_offset) {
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
        return advertised.then_some(GainMapCandidate::Skipped(GainMapSkipReason::Malformed));
    }

    // Pass 1: inspect every secondary image for its own ISO 21496-1 APP2 or
    // `hdrgm:*` XMP so an MPF thumbnail before the gain map is never chosen.
    let mut first_error: Option<GainMapSkipReason> = None;
    let mut fallback_candidates: Vec<(&'a [u8], Option<AlternateColor>)> = Vec::new();
    for slice in secondary_slices {
        match inspect_secondary_gain_map_jpeg(slice) {
            Ok(SecondaryInspect::Metadata(metadata)) => {
                let decode = Box::new(move |budget: usize, _limits: DecodeLimits| {
                    decode_gain_map_jpeg(slice, budget)
                });
                return Some(GainMapCandidate::Deferred { metadata, decode });
            }
            Ok(SecondaryInspect::NoOwnMetadata { alternate_color }) => {
                fallback_candidates.push((slice, alternate_color));
            }
            Err(reason) => {
                first_error.get_or_insert(reason);
            }
        }
    }

    // Pass 2: if no secondary carried its own gain-map metadata, fall back to
    // primary non-stub ISO 21496-1 APP2 or primary `hdrgm:*` XMP on the first
    // valid secondary slice.
    if let Some((slice, alternate_color)) = fallback_candidates.into_iter().next() {
        match parse_primary_gain_map_fallback(primary_iso_app2, primary_xmp, alternate_color) {
            Ok(Some(metadata)) => {
                let decode = Box::new(move |budget: usize, _limits: DecodeLimits| {
                    decode_gain_map_jpeg(slice, budget)
                });
                return Some(GainMapCandidate::Deferred { metadata, decode });
            }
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

enum SecondaryInspect {
    Metadata(GainMapMetadata),
    NoOwnMetadata {
        alternate_color: Option<AlternateColor>,
    },
}

fn inspect_secondary_gain_map_jpeg(
    jpeg_bytes: &[u8],
) -> Result<SecondaryInspect, GainMapSkipReason> {
    let options = DecoderOptions::default()
        .set_max_width(1 << 24)
        .set_max_height(1 << 24);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(jpeg_bytes), options);
    decoder
        .decode_headers()
        .map_err(|_| GainMapSkipReason::Malformed)?;
    let info = decoder.info().ok_or(GainMapSkipReason::Malformed)?;
    let alternate_color = decoder.icc_profile().map(AlternateColor::Icc);

    // 1. Prefer ISO 21496-1 APP2 metadata in the secondary gain-map JPEG.
    if let Some(gm_info) = info.gain_map_info.first()
        && !gm_info.data.is_empty()
    {
        return parse_iso21496_metadata(&gm_info.data, alternate_color)
            .map(SecondaryInspect::Metadata);
    }
    // 2. Legacy Google / Adobe `hdrgm:*` XMP in the secondary gain-map JPEG.
    if let Some(sec_xmp) = decoder.xmp()
        && let Some(meta) = parse_hdrgm_xmp(sec_xmp)?
    {
        return Ok(SecondaryInspect::Metadata(meta));
    }
    Ok(SecondaryInspect::NoOwnMetadata { alternate_color })
}

fn parse_primary_gain_map_fallback(
    primary_iso_app2: Option<&[u8]>,
    primary_xmp: Option<&[u8]>,
    alternate_color: Option<AlternateColor>,
) -> Result<Option<GainMapMetadata>, GainMapSkipReason> {
    if let Some(primary_iso) = primary_iso_app2
        && primary_iso.len() > 4
    {
        return parse_iso21496_metadata(primary_iso, alternate_color).map(Some);
    }
    if let Some(prim_xmp) = primary_xmp
        && let Some(meta) = parse_hdrgm_xmp(prim_xmp)?
    {
        return Ok(Some(meta));
    }
    Ok(None)
}

fn decode_gain_map_jpeg(
    jpeg_bytes: &[u8],
    budget: usize,
) -> Result<GainMapPixels, GainMapSkipReason> {
    if jpeg_bytes.len() > budget {
        return Err(GainMapSkipReason::TooLarge);
    }
    let options = DecoderOptions::default()
        .set_max_width(1 << 24)
        .set_max_height(1 << 24);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(jpeg_bytes), options);
    decoder
        .decode_headers()
        .map_err(|_| GainMapSkipReason::Malformed)?;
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
    if sample_count.saturating_add(u16_bytes) > budget {
        return Err(GainMapSkipReason::TooLarge);
    }

    decoder.set_options(options.jpeg_set_out_colorspace(out_cs));
    let mut raw_u8 = Vec::new();
    raw_u8
        .try_reserve(sample_count)
        .map_err(|_| GainMapSkipReason::OutOfMemory)?;
    raw_u8.resize(sample_count, 0);
    decoder
        .decode_into(&mut raw_u8)
        .map_err(|_| GainMapSkipReason::Malformed)?;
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
    semantic: Option<String>,
    length: Option<usize>,
    padding: usize,
}

impl DirectoryItem {
    fn set_field(&mut self, field: &str, value: &str) {
        let value = value.trim();
        match field {
            "Semantic" => self.semantic = Some(value.to_owned()),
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

    fn flush(&mut self, items: &mut Vec<Self>) {
        if self.semantic.is_some() || self.length.is_some() {
            items.push(std::mem::take(self));
        }
    }
}

/// Parses XMP `Container:Directory` / `GContainer:Directory` entries to locate
/// a `GainMap` item appended after the primary JPEG when MPF is absent.
fn parse_gcontainer_gain_map(xmp_bytes: &[u8]) -> Option<GContainerGainMap> {
    let xml = std::str::from_utf8(xmp_bytes).ok()?;
    let mut reader = XmlReader::from_str(xml);
    reader.config_mut().trim_text(true);
    let mut in_directory = false;
    let mut items = Vec::new();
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
                    item.flush(&mut items);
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
                    item.flush(&mut items);
                } else if matches!(local, "Semantic" | "Length" | "Padding") {
                    active_field = None;
                }
            }
            Ok(XmlEvent::Eof) | Err(_) => break,
            _ => {}
        }
    }

    let gm_index = items.iter().position(|item| {
        item.semantic
            .as_deref()
            .is_some_and(|s| s.eq_ignore_ascii_case("GainMap"))
            && item.length.is_some_and(|length| length > 0)
    })?;
    let gain_map_length = items[gm_index].length?;
    let mut trailing_bytes_after = items[gm_index].padding;
    for item in items.iter().skip(gm_index + 1) {
        trailing_bytes_after = trailing_bytes_after
            .checked_add(item.length.unwrap_or(0))?
            .checked_add(item.padding)?;
    }
    Some(GContainerGainMap {
        gain_map_length,
        trailing_bytes_after,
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
