//! TIFF decoder backend powered by `tiff`, decoding the first IFD (page),
//! respecting `Tag::Orientation` and `Tag::ExtraSamples` (associated vs.
//! unassociated alpha), integer and float samples, grayscale, RGB(A), CMYK(A),
//! palette images, embedded ICC profiles (tag 34675), EXIF, and XMP (tag 700).

use std::io::Cursor;

use moxcms::{ColorProfile, DataColorSpace};
use tiff::decoder::{Decoder, DecodingResult, Limits};
use tiff::tags::Tag;
use tiff::{ColorType, TiffError};

use super::pipeline::{
    AlphaMode, ColorSpec, Orientation, PixelData, RawImage, allocate_vec, validate_image_memory,
};
use crate::color::{HDR_REFERENCE_WHITE_NITS, SourceIntensityTarget};
use crate::decode::{DecodeError, DecodeLimits, LinearUnit};
use crate::metadata::{MAX_METADATA_BYTES, parse_exif, parse_xmp};
use crate::units::{u64_from_usize, usize_from_u32};

const TAG_XMP: u16 = 700;
const TAG_ICC_PROFILE: u16 = 34_675;

pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    let mut tiff_limits = Limits::default();
    tiff_limits.decoding_buffer_size = limits.memory_ceiling_bytes;
    tiff_limits.ifd_value_size = limits.memory_ceiling_bytes.min(MAX_METADATA_BYTES);
    tiff_limits.intermediate_buffer_size = limits.memory_ceiling_bytes;

    // `Decoder::new` opens IFD 0 (first page on multi-page TIFF).
    let mut decoder = Decoder::new(Cursor::new(bytes))
        .map_err(|error| tiff_error(error, limits))?
        .with_limits(tiff_limits);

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

    let extra_samples = decoder.get_tag_u32_vec(Tag::ExtraSamples).ok();
    let alpha_kind = match extra_samples.as_deref().and_then(|values| values.first()) {
        // TIFF 6.0 §18: 1 = Associated alpha (premultiplied), 2 = Unassociated alpha.
        Some(1) => AlphaMode::Associated,
        _ => AlphaMode::Straight,
    };

    let icc = decoder.get_tag_u8_vec(Tag::Unknown(TAG_ICC_PROFILE)).ok();
    let xmp = decoder
        .get_tag_u8_vec(Tag::Unknown(TAG_XMP))
        .ok()
        .map(|raw| parse_xmp(&raw));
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
    let sample_bytes = usize::from(depth_bits).div_ceil(8).max(1);
    let estimated_decode_bytes = usize_from_u32(width)
        .checked_mul(usize_from_u32(height))
        .and_then(|pixels| pixels.checked_mul(channels))
        .and_then(|samples| samples.checked_mul(sample_bytes))
        .ok_or(DecodeError::SizeOverflow)?;
    validate_image_memory(
        out_w,
        out_h,
        u64_from_usize(estimated_decode_bytes),
        limits,
        maximum_retained_bytes,
    )?;

    let palette = if matches!(color_type, ColorType::Palette(_)) {
        Some(
            decoder
                .get_tag_u16_vec(Tag::ColorMap)
                .map_err(|error| tiff_error(error, limits))?,
        )
    } else {
        None
    };

    let result = decoder
        .read_image()
        .map_err(|error| tiff_error(error, limits))?;

    let (pixels, is_float) = if let Some(color_map) = palette {
        (expand_palette(&result, &color_map, width, height)?, false)
    } else {
        convert_decoding_result(result, channels)?
    };

    let color = resolve_tiff_color(icc, is_cmyk, is_float);
    let linear_unit = is_float
        .then_some(LinearUnit {
            nits: HDR_REFERENCE_WHITE_NITS,
            assumed: true,
        })
        .filter(|_| !matches!(color, ColorSpec::Icc(_)));

    Ok(RawImage {
        width,
        height,
        pixels,
        alpha,
        is_cmyk,
        orientation,
        color,
        intensity_target: SourceIntensityTarget::REFERENCE_WHITE,
        linear_unit,
        exif,
        xmp,
        sanitize_non_finite: is_float,
        clamp_to_nominal_range: !is_float,
        gain_map: None,
    })
}

fn resolve_tiff_color(icc: Option<Vec<u8>>, is_cmyk: bool, is_float: bool) -> ColorSpec {
    if let Some(bytes) = icc {
        let valid_cmyk_match = !is_cmyk
            || ColorProfile::new_from_slice(&bytes)
                .is_ok_and(|profile| profile.color_space == DataColorSpace::Cmyk);
        if valid_cmyk_match {
            return ColorSpec::Icc(bytes);
        }
    }
    if is_float && !is_cmyk {
        ColorSpec::linear_rec709()
    } else {
        ColorSpec::srgb()
    }
}

#[expect(clippy::cast_possible_truncation)]
fn convert_decoding_result(
    result: DecodingResult,
    channels: usize,
) -> Result<(PixelData, bool), DecodeError> {
    match result {
        DecodingResult::U8(samples) => Ok((PixelData::U8 { samples, channels }, false)),
        DecodingResult::U16(samples) => Ok((PixelData::U16 { samples, channels }, false)),
        DecodingResult::U32(raw) => {
            let mut samples = allocate_vec::<f32>(raw.len(), false)?;
            for (dst, src) in samples.iter_mut().zip(raw) {
                *dst = (f64::from(src) / f64::from(u32::MAX)) as f32;
            }
            Ok((PixelData::F32 { samples, channels }, false))
        }
        DecodingResult::F16(raw) => {
            let mut samples = allocate_vec::<f32>(raw.len(), false)?;
            for (dst, src) in samples.iter_mut().zip(raw) {
                *dst = src.to_f32();
            }
            Ok((PixelData::F32 { samples, channels }, true))
        }
        DecodingResult::F32(samples) => Ok((PixelData::F32 { samples, channels }, true)),
        DecodingResult::F64(raw) => {
            let mut samples = allocate_vec::<f32>(raw.len(), false)?;
            for (dst, src) in samples.iter_mut().zip(raw) {
                *dst = src as f32;
            }
            Ok((PixelData::F32 { samples, channels }, true))
        }
        _ => Err(DecodeError::Decoder(Box::new(std::io::Error::other(
            "unsupported TIFF sample format",
        )))),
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
        pixel_count.checked_mul(3).ok_or(DecodeError::SizeOverflow)?,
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
            for (dst, &index) in samples.as_chunks_mut::<3>().0.iter_mut().zip(indices.iter()) {
                lookup(usize::from(index), dst);
            }
        }
        DecodingResult::U16(indices) => {
            for (dst, &index) in samples.as_chunks_mut::<3>().0.iter_mut().zip(indices.iter()) {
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
