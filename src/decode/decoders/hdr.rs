//! Radiance RGBE and XYZE, including flat, legacy and planar RLE scanlines.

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
    width: u32,
    height: u32,
}

pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    let mut input = bytes;
    let header_meta = parse_radiance_header(&mut input)?;
    let width = header_meta.width;
    let height = header_meta.height;
    let stride = usize_from_u32(width);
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
        AlphaMode::Opaque.stored_channels(),
        u64_from_usize(
            decode_bytes
                .checked_add(stride.checked_mul(4).ok_or(DecodeError::SizeOverflow)?)
                .ok_or(DecodeError::SizeOverflow)?,
        ),
        limits,
        maximum_retained_bytes,
    )?;

    let mut samples = allocate_vec::<f32>(sample_count, false)?;
    let mut row = allocate_vec::<[u8; 4]>(stride, false)?;
    for output in samples.chunks_exact_mut(stride * 3) {
        read_scanline(&mut input, &mut row)?;
        for (rgb, &[r, g, b, e]) in output.as_chunks_mut::<3>().0.iter_mut().zip(&row) {
            // powi can overflow its reciprocal's denominator below 2^-127.
            let scale = match e {
                0 => 0.0,
                1..=8 => f32::from_bits(1 << (i32::from(e) + 13)),
                _ => 2.0_f32.powi(i32::from(e) - 136),
            };
            rgb.copy_from_slice(&[
                f32::from(r) * scale,
                f32::from(g) * scale,
                f32::from(b) * scale,
            ]);
        }
    }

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
        svg: None,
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

fn invalid(message: &'static str) -> DecodeError {
    DecodeError::Decoder(Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message,
    )))
}

fn byte(input: &mut &[u8]) -> Result<u8, DecodeError> {
    input
        .split_off_first()
        .copied()
        .ok_or_else(|| invalid("truncated Radiance scanline"))
}

fn read_scanline(input: &mut &[u8], row: &mut [[u8; 4]]) -> Result<(), DecodeError> {
    if (8..=32767).contains(&row.len())
        && let [2, 2, hi, lo, rest @ ..] = *input
        && *hi < 128
    {
        if usize::from(u16::from_be_bytes([*hi, *lo])) != row.len() {
            return Err(invalid("Radiance scanline width mismatch"));
        }
        *input = rest;
        for channel in 0..4 {
            let mut remaining = &mut *row;
            while !remaining.is_empty() {
                let code = byte(input)?;
                let count = usize::from(if code > 128 { code - 128 } else { code });
                if count == 0 || count > remaining.len() {
                    return Err(invalid("invalid Radiance packet length"));
                }
                let packet = remaining
                    .split_off_mut(..count)
                    .expect("validated packet length");
                if code > 128 {
                    let value = byte(input)?;
                    for pixel in packet {
                        pixel[channel] = value;
                    }
                } else {
                    for pixel in packet {
                        pixel[channel] = byte(input)?;
                    }
                }
            }
        }
        return Ok(());
    }

    let mut pos = 0;
    let mut shift = 0;
    while pos < row.len() {
        let pixel = [byte(input)?, byte(input)?, byte(input)?, byte(input)?];
        if let [1, 1, 1, count] = pixel {
            // Successive legacy markers encode little-endian bytes of a run.
            if pos == 0 || shift >= 32 {
                return Err(invalid("invalid Radiance repeat marker"));
            }
            let run = usize::from(count) << shift;
            if run > row.len() - pos {
                return Err(invalid("Radiance repeat exceeds scanline"));
            }
            let previous = row[pos - 1];
            row[pos..pos + run].fill(previous);
            pos += run;
            shift += 8;
        } else {
            row[pos] = pixel;
            pos += 1;
            shift = 0;
        }
    }
    Ok(())
}

fn parse_radiance_header(input: &mut &[u8]) -> Result<RadianceHeader, DecodeError> {
    let mut header = RadianceHeader {
        exposure: 1.0,
        primaries: None,
        is_xyze: false,
        width: 0,
        height: 0,
    };
    let scan = &input[..input.len().min(MAX_HEADER_SCAN_BYTES)];
    let mut consumed = 0;
    let mut line = || {
        let remaining = &scan[consumed..];
        let len = remaining
            .iter()
            .position(|&b| b == b'\n')
            .ok_or_else(|| invalid("truncated or oversized Radiance header"))?;
        consumed += len + 1;
        let raw = &remaining[..len];
        Ok::<_, DecodeError>(raw.strip_suffix(b"\r").unwrap_or(raw))
    };
    if !matches!(line()?, b"#?RADIANCE" | b"#?RGBE") {
        return Err(invalid("invalid Radiance signature"));
    }
    loop {
        let line = line()?;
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
            if !header.is_xyze && !value.eq_ignore_ascii_case("32-bit_rle_rgbe") {
                return Err(invalid("unsupported Radiance format"));
            }
        } else if key.eq_ignore_ascii_case("PRIMARIES")
            && let Some(primaries) = parse_primaries(value)
        {
            header.primaries = Some(primaries);
        }
    }
    let resolution =
        std::str::from_utf8(line()?).map_err(|_| invalid("invalid Radiance resolution"))?;
    let mut fields = resolution.split_ascii_whitespace();
    let (Some(first), Some(height), Some(second), Some(width), None) = (
        fields.next(),
        fields.next(),
        fields.next(),
        fields.next(),
        fields.next(),
    ) else {
        return Err(invalid("invalid Radiance resolution"));
    };
    if first != "-Y" || second != "+X" {
        return Err(invalid(
            "unsupported Radiance HDR orientation (only `-Y +X` is supported)",
        ));
    }
    header.width = width
        .parse::<u32>()
        .map_err(|_| invalid("invalid Radiance width"))?;
    header.height = height
        .parse::<u32>()
        .map_err(|_| invalid("invalid Radiance height"))?;
    *input = &input[consumed..];
    Ok(header)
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
