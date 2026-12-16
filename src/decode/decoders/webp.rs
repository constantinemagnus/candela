//! WebP decoder backend powered by `image-webp`.

use std::io::Cursor;

use image_webp::{DecodingError, WebPDecoder};

use super::pipeline::{
    AlphaMode, ColorSpec, PixelData, RawImage, allocate_vec, extract_exif_orientation,
    strip_exif_prefix, validate_image_memory,
};
use crate::color::SourceIntensityTarget;
use crate::decode::{DecodeError, DecodeLimits};
use crate::metadata::{parse_exif, parse_xmp};
use crate::units::u64_from_usize;

pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    let mut decoder =
        WebPDecoder::new(Cursor::new(bytes)).map_err(|error| webp_error(error, limits))?;
    decoder.set_memory_limit(limits.memory_ceiling_bytes);

    let (width, height) = decoder.dimensions();
    let icc = decoder
        .icc_profile()
        .map_err(|error| webp_error(error, limits))?;
    let exif_raw = decoder
        .exif_metadata()
        .map_err(|error| webp_error(error, limits))?;
    let xmp_raw = decoder
        .xmp_metadata()
        .map_err(|error| webp_error(error, limits))?;

    let orientation = exif_raw
        .as_deref()
        .map_or_else(Default::default, extract_exif_orientation);
    let exif = exif_raw
        .as_deref()
        .map(|raw| parse_exif(strip_exif_prefix(raw), 0));
    let xmp = xmp_raw.as_deref().map(parse_xmp);

    let (out_w, out_h) = orientation.oriented_dimensions(width, height);
    let out_bytes = decoder
        .output_buffer_size()
        .ok_or(DecodeError::SizeOverflow)?;
    validate_image_memory(
        out_w,
        out_h,
        u64_from_usize(out_bytes),
        limits,
        maximum_retained_bytes,
    )?;

    let mut samples = allocate_vec::<u8>(out_bytes, false)?;
    // For animated WebP, `read_image` decodes the first frame cleanly.
    decoder
        .read_image(&mut samples)
        .map_err(|error| webp_error(error, limits))?;

    let (channels, alpha) = if decoder.has_alpha() {
        (4, AlphaMode::Straight)
    } else {
        (3, AlphaMode::Opaque)
    };
    let color = icc.map_or_else(ColorSpec::srgb, ColorSpec::Icc);

    Ok(RawImage {
        width,
        height,
        pixels: PixelData::U8 { samples, channels },
        alpha,
        is_cmyk: false,
        orientation,
        color,
        intensity_target: SourceIntensityTarget::REFERENCE_WHITE,
        linear_unit: None,
        exif,
        xmp,
        sanitize_non_finite: false,
        clamp_to_nominal_range: true,
        gain_map: None,
    })
}

fn webp_error(error: DecodingError, limits: DecodeLimits) -> DecodeError {
    match error {
        DecodingError::MemoryLimitExceeded | DecodingError::ImageTooLarge => {
            DecodeError::DecoderMemoryLimit {
                limit: limits.memory_ceiling_bytes,
            }
        }
        other => DecodeError::Decoder(Box::new(other)),
    }
}
