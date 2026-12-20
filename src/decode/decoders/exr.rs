//! `OpenEXR` decoder backend powered by `exr`.
//!
//! Per the `OpenEXR` specification, alpha is associated (premultiplied), samples
//! are linear-light, and missing chromaticities default to Rec.709/D65.

use std::cell::Cell;
use std::io::Cursor;

use exr::meta::MetaData;
use exr::prelude::{ReadChannels, ReadLayers, ReadSpecificChannel, Vec2, read};

use super::pipeline::{
    AlphaMode, ColorSpec, Orientation, PixelData, Primaries, RawImage, allocate_vec,
    validate_image_memory,
};
use crate::color::{HDR_REFERENCE_WHITE_NITS, SourceIntensityTarget};
use crate::decode::{DecodeError, DecodeLimits, LinearUnit};
use crate::units::{u64_from_usize, usize_from_u32};

#[derive(Clone, Copy)]
enum ExrLayerChannels {
    Rgb { has_alpha: bool },
    Gray { has_alpha: bool },
}

pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    // Pass 1: inspect headers before allocating pixel buffers.
    let meta = MetaData::read_from_buffered(Cursor::new(bytes), false)
        .map_err(|error| DecodeError::Decoder(Box::new(error)))?;

    let (header, layer_kind) = select_first_displayable_layer(&meta)?;
    let width = u32::try_from(header.layer_size.width()).map_err(|_| DecodeError::SizeOverflow)?;
    let height =
        u32::try_from(header.layer_size.height()).map_err(|_| DecodeError::SizeOverflow)?;

    let (channels, alpha) = match layer_kind {
        ExrLayerChannels::Rgb { has_alpha: false } => (3_usize, AlphaMode::Opaque),
        ExrLayerChannels::Rgb { has_alpha: true } => (4_usize, AlphaMode::Associated),
        ExrLayerChannels::Gray { has_alpha: false } => (1_usize, AlphaMode::Opaque),
        ExrLayerChannels::Gray { has_alpha: true } => (2_usize, AlphaMode::Associated),
    };

    let sample_count = usize_from_u32(width)
        .checked_mul(usize_from_u32(height))
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or(DecodeError::SizeOverflow)?;
    let decode_bytes = sample_count
        .checked_mul(size_of::<f32>())
        .ok_or(DecodeError::SizeOverflow)?;
    validate_image_memory(
        width,
        height,
        alpha.stored_channels(),
        u64_from_usize(decode_bytes),
        limits,
        maximum_retained_bytes,
    )?;

    let color =
        header
            .shared_attributes
            .chromaticities
            .map_or_else(ColorSpec::linear_rec709, |c| {
                ColorSpec::linear_primaries(Primaries {
                    white: [f64::from(c.white.0), f64::from(c.white.1)],
                    red: [f64::from(c.red.0), f64::from(c.red.1)],
                    green: [f64::from(c.green.0), f64::from(c.green.1)],
                    blue: [f64::from(c.blue.0), f64::from(c.blue.1)],
                })
            });

    let linear_unit = match header.own_attributes.white_luminance {
        Some(nits) if nits.is_finite() && nits > 0.0 => LinearUnit {
            nits,
            assumed: false,
        },
        _ => LinearUnit {
            nits: HDR_REFERENCE_WHITE_NITS,
            assumed: true,
        },
    };

    // Pass 2: decode the selected layer into the pre-allocated f32 buffer.
    let samples = read_layer_samples(bytes, layer_kind, width, height, channels, sample_count)?;

    Ok(RawImage {
        svg: None,
        width,
        height,
        pixels: PixelData::F32 { samples, channels },
        alpha,
        is_cmyk: false,
        orientation: Orientation::Identity,
        color,
        intensity_target: SourceIntensityTarget::REFERENCE_WHITE,
        linear_unit: Some(linear_unit),
        exif: None,
        xmp: None,
        sanitize_non_finite: true,
        clamp_to_nominal_range: false,
        gain_map: None,
    })
}

fn read_layer_samples(
    bytes: &[u8],
    layer_kind: ExrLayerChannels,
    width: u32,
    height: u32,
    channels: usize,
    sample_count: usize,
) -> Result<Vec<f32>, DecodeError> {
    let preallocated = Cell::new(allocate_vec::<f32>(sample_count, false)?);
    let width_usize = usize_from_u32(width);
    let height_usize = usize_from_u32(height);
    match layer_kind {
        ExrLayerChannels::Rgb { has_alpha } => {
            let image = read()
                .no_deep_data()
                .largest_resolution_level()
                .rgba_channels(
                    |_resolution, _channels| preallocated.take(),
                    move |buffer, Vec2(x, y), (r, g, b, a): (f32, f32, f32, f32)| {
                        if x < width_usize && y < height_usize {
                            let idx = (y * width_usize + x) * channels;
                            buffer[idx] = r;
                            buffer[idx + 1] = g;
                            buffer[idx + 2] = b;
                            if has_alpha {
                                buffer[idx + 3] = a;
                            }
                        }
                    },
                )
                .first_valid_layer()
                .all_attributes()
                .from_buffered(Cursor::new(bytes))
                .map_err(|error| DecodeError::Decoder(Box::new(error)))?;
            Ok(image.layer_data.channel_data.pixels)
        }
        ExrLayerChannels::Gray { has_alpha } => {
            let image = read()
                .no_deep_data()
                .largest_resolution_level()
                .specific_channels()
                .required("Y")
                .optional("A", 1.0_f32)
                .collect_pixels(
                    |_resolution, _channels| preallocated.take(),
                    move |buffer, Vec2(x, y), (luma, a): (f32, f32)| {
                        if x < width_usize && y < height_usize {
                            let idx = (y * width_usize + x) * channels;
                            buffer[idx] = luma;
                            if has_alpha {
                                buffer[idx + 1] = a;
                            }
                        }
                    },
                )
                .first_valid_layer()
                .all_attributes()
                .from_buffered(Cursor::new(bytes))
                .map_err(|error| DecodeError::Decoder(Box::new(error)))?;
            Ok(image.layer_data.channel_data.pixels)
        }
    }
}

fn select_first_displayable_layer(
    meta: &MetaData,
) -> Result<(&exr::meta::header::Header, ExrLayerChannels), DecodeError> {
    for header in &meta.headers {
        if header.deep {
            continue;
        }
        let has_channel = |name: &str| {
            header
                .channels
                .list
                .iter()
                .any(|channel| channel.name.as_slice() == name.as_bytes())
        };
        let has_alpha = has_channel("A");
        if has_channel("R") && has_channel("G") && has_channel("B") {
            return Ok((header, ExrLayerChannels::Rgb { has_alpha }));
        }
        if has_channel("Y") {
            return Ok((header, ExrLayerChannels::Gray { has_alpha }));
        }
    }
    Err(DecodeError::Decoder(Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        "OpenEXR file contains no flat RGB or luminance layer",
    ))))
}
