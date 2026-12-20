//! QOI decoder backend powered by `qoi`.

use qoi::{Channels, ColorSpace};

use super::pipeline::{
    AlphaMode, ColorSpec, Orientation, PixelData, RawImage, allocate_vec, validate_image_memory,
};
use crate::color::{HDR_REFERENCE_WHITE_NITS, SourceIntensityTarget};
use crate::decode::{DecodeError, DecodeLimits, LinearUnit};
use crate::units::{u64_from_usize, usize_from_u32};

pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    let header =
        qoi::decode_header(bytes).map_err(|error| DecodeError::Decoder(Box::new(error)))?;
    let width = header.width;
    let height = header.height;
    let (channels, alpha) = match header.channels {
        Channels::Rgb => (3_usize, AlphaMode::Opaque),
        Channels::Rgba => (4_usize, AlphaMode::Straight),
    };
    let decode_bytes = usize_from_u32(width)
        .checked_mul(usize_from_u32(height))
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or(DecodeError::SizeOverflow)?;
    validate_image_memory(
        width,
        height,
        alpha.stored_channels(),
        u64_from_usize(decode_bytes),
        limits,
        maximum_retained_bytes,
    )?;

    let mut samples = allocate_vec::<u8>(decode_bytes, false)?;
    qoi::decode_to_buf(&mut samples, bytes)
        .map_err(|error| DecodeError::Decoder(Box::new(error)))?;

    let (color, linear_unit) = match header.colorspace {
        ColorSpace::Srgb => (ColorSpec::srgb(), None),
        ColorSpace::Linear => (
            ColorSpec::linear_rec709(),
            Some(LinearUnit {
                nits: HDR_REFERENCE_WHITE_NITS,
                assumed: true,
            }),
        ),
    };

    Ok(RawImage {
        svg: None,
        width,
        height,
        pixels: PixelData::U8 { samples, channels },
        alpha,
        is_cmyk: false,
        orientation: Orientation::Identity,
        color,
        intensity_target: SourceIntensityTarget::REFERENCE_WHITE,
        linear_unit,
        exif: None,
        xmp: None,
        sanitize_non_finite: false,
        clamp_to_nominal_range: true,
        gain_map: None,
    })
}
