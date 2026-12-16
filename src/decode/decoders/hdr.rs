//! Radiance HDR (`.hdr`) decoder backend powered by `zune-hdr`.
//!
//! `zune-hdr` 0.5 does not apply `EXPOSURE`, `PRIMARIES`, or `32-bit_rle_xyze`
//! color conversion and overwrites duplicate header keys, so we scan the ASCII
//! header first to accumulate `EXPOSURE` multipliers, detect `PRIMARIES` /
//! `FORMAT=32-bit_rle_xyze`, and note orientation before decoding pixels.

use zune_core::bytestream::ZCursor;
use zune_core::options::DecoderOptions;
use zune_hdr::HdrDecoder;

use super::pipeline::{
    AlphaMode, ColorSpec, Orientation, PixelData, Primaries, RawImage, allocate_vec,
    validate_image_memory, white_point_label,
};
use crate::color::{HDR_REFERENCE_WHITE_NITS, SourceIntensityTarget};
use crate::decode::{DecodeError, DecodeLimits, LinearUnit};
use crate::units::{u64_from_usize, usize_from_u32};

const MAX_HEADER_SCAN_BYTES: usize = 64 * 1024;

struct RadianceHeader {
    /// Cumulative `EXPOSURE` multiplier (per Radiance spec, divide pixel values
    /// by this factor to recover original radiance).
    exposure: f64,
    primaries: Option<Primaries>,
    is_xyze: bool,
    unsupported_orientation: Option<(String, String)>,
}

pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    let header_meta = parse_radiance_header(bytes);
    if let Some((first, second)) = header_meta.unsupported_orientation {
        return Err(DecodeError::Decoder(Box::new(std::io::Error::new(
            std::io::ErrorKind::Unsupported,
            format!(
                "unsupported Radiance HDR orientation `{first} ... {second} ...` (only `-Y +X` is supported)"
            ),
        ))));
    }

    let options = DecoderOptions::default()
        .set_max_width(1 << 24)
        .set_max_height(1 << 24);
    let mut decoder = HdrDecoder::new_with_options(ZCursor::new(bytes), options);
    decoder
        .decode_headers()
        .map_err(|error| DecodeError::Decoder(Box::new(error)))?;

    let (w, h) = decoder.dimensions().ok_or_else(|| {
        DecodeError::Decoder(Box::new(std::io::Error::other(
            "Radiance HDR header did not yield image dimensions",
        )))
    })?;
    let width = u32::try_from(w).map_err(|_| DecodeError::SizeOverflow)?;
    let height = u32::try_from(h).map_err(|_| DecodeError::SizeOverflow)?;

    let sample_count = usize_from_u32(width)
        .checked_mul(usize_from_u32(height))
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or(DecodeError::SizeOverflow)?;
    let decode_bytes = sample_count
        .checked_mul(size_of::<f32>())
        .ok_or(DecodeError::SizeOverflow)?;
    validate_image_memory(
        width,
        height,
        u64_from_usize(decode_bytes),
        limits,
        maximum_retained_bytes,
    )?;

    let mut samples = allocate_vec::<f32>(sample_count, false)?;
    decoder
        .decode_into(&mut samples)
        .map_err(|error| DecodeError::Decoder(Box::new(error)))?;

    // `zune-hdr` decodes raw RGBE/XYZE floats without applying `EXPOSURE`.
    if (header_meta.exposure - 1.0).abs() > 1.0e-7 {
        #[expect(clippy::cast_possible_truncation)] // Exposure scale is applied to f32 pixels.
        let scale = (1.0 / header_meta.exposure) as f32;
        for sample in &mut samples {
            *sample *= scale;
        }
    }

    let color = if header_meta.is_xyze {
        let white = header_meta
            .primaries
            .map_or([1.0 / 3.0, 1.0 / 3.0], |primaries| primaries.white);
        ColorSpec::XyzLinear {
            white,
            white_point_label: white_point_label(white),
        }
    } else if let Some(primaries) = header_meta.primaries {
        ColorSpec::linear_primaries(primaries)
    } else {
        ColorSpec::linear_rec709()
    };

    Ok(RawImage {
        width,
        height,
        pixels: PixelData::F32 {
            samples,
            channels: 3,
        },
        alpha: AlphaMode::Opaque,
        is_cmyk: false,
        orientation: Orientation::Identity,
        color,
        intensity_target: SourceIntensityTarget::REFERENCE_WHITE,
        linear_unit: Some(LinearUnit {
            nits: HDR_REFERENCE_WHITE_NITS,
            assumed: true,
        }),
        exif: None,
        xmp: None,
        sanitize_non_finite: true,
        clamp_to_nominal_range: false,
        gain_map: None,
    })
}

fn parse_radiance_header(bytes: &[u8]) -> RadianceHeader {
    let mut header = RadianceHeader {
        exposure: 1.0,
        primaries: None,
        is_xyze: false,
        unsupported_orientation: None,
    };
    let scan = &bytes[..bytes.len().min(MAX_HEADER_SCAN_BYTES)];
    let mut lines = scan.split(|&byte| byte == b'\n');
    // Skip magic line (`#?RADIANCE` or `#?RGBE`).
    let _ = lines.next();
    for raw_line in lines.by_ref() {
        let line = raw_line.strip_suffix(b"\r").unwrap_or(raw_line);
        if line.is_empty() {
            break;
        }
        if line.starts_with(b"#") {
            continue;
        }
        let Ok(text) = std::str::from_utf8(line) else {
            continue;
        };
        let Some((key, value)) = text.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let value = value.trim();
        if key.eq_ignore_ascii_case("EXPOSURE") {
            if let Ok(factor) = value.parse::<f64>()
                && factor.is_finite()
                && factor > 0.0
            {
                let combined = header.exposure * factor;
                if combined.is_finite() && combined > 0.0 {
                    header.exposure = combined;
                }
            }
        } else if key.eq_ignore_ascii_case("FORMAT") {
            header.is_xyze = value.eq_ignore_ascii_case("32-bit_rle_xyze");
        } else if key.eq_ignore_ascii_case("PRIMARIES")
            && let Some(primaries) = parse_primaries(value)
        {
            header.primaries = Some(primaries);
        }
    }
    if let Some(raw_resolution) = lines.next() {
        let resolution = raw_resolution.strip_suffix(b"\r").unwrap_or(raw_resolution);
        if let Ok(text) = std::str::from_utf8(resolution) {
            let tokens: Vec<&str> = text.split_whitespace().collect();
            if tokens.len() >= 4 && (tokens[0] != "-Y" || tokens[2] != "+X") {
                header.unsupported_orientation =
                    Some((tokens[0].to_owned(), tokens[2].to_owned()));
            }
        }
    }
    header
}

fn parse_primaries(value: &str) -> Option<Primaries> {
    let values: Vec<f64> = value
        .split_whitespace()
        .map(str::parse::<f64>)
        .collect::<Result<Vec<_>, _>>()
        .ok()?;
    if values.len() != 8 || values.iter().any(|v| !v.is_finite()) {
        return None;
    }
    Some(Primaries {
        red: [values[0], values[1]],
        green: [values[2], values[3]],
        blue: [values[4], values[5]],
        white: [values[6], values[7]],
    })
}
