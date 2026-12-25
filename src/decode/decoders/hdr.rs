//! Radiance RGBE and XYZE, including flat, legacy and planar RLE scanlines.

use rayon::prelude::*;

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

/// Scanlines read before several threads convert them.
const BATCH_ROWS: usize = 64;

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
    let batch_rows = batch_rows(stride, usize_from_u32(height), |encoded_bytes| {
        validate_image_memory(
            width,
            height,
            AlphaMode::Opaque.stored_channels(),
            u64_from_usize(
                decode_bytes
                    .checked_add(encoded_bytes)
                    .ok_or(DecodeError::SizeOverflow)?,
            ),
            limits,
            maximum_retained_bytes,
        )
    })?;
    let encoded_pixels = stride * batch_rows;

    let mut samples = allocate_vec::<f32>(sample_count, false)?;
    let mut encoded = allocate_vec::<[u8; 4]>(encoded_pixels, false)?;
    let scales = exponent_scales();
    // Where a scanline starts is known only once the one before it is read.
    for output in samples.chunks_mut(encoded_pixels * 3) {
        let encoded = &mut encoded[..output.len() / 3];
        for row in encoded.chunks_exact_mut(stride) {
            read_scanline(&mut input, row)?;
        }
        output
            .par_chunks_exact_mut(stride * 3)
            .zip(encoded.par_chunks_exact(stride))
            .for_each(|(output, row)| {
                for (rgb, &[r, g, b, e]) in output.as_chunks_mut::<3>().0.iter_mut().zip(row) {
                    let scale = scales[usize::from(e)];
                    *rgb = [r, g, b].map(|mantissa| f32::from(mantissa) * scale);
                }
            });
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

/// How many encoded scanlines to hold at a time: [`BATCH_ROWS`], or just one
/// when `check_memory` rejects the bytes of that many.
fn batch_rows(
    stride: usize,
    height: usize,
    check_memory: impl Fn(usize) -> Result<(), DecodeError>,
) -> Result<usize, DecodeError> {
    let check = |rows: usize| {
        let encoded_bytes = stride
            .checked_mul(size_of::<[u8; 4]>())
            .and_then(|row_bytes| row_bytes.checked_mul(rows))
            .ok_or(DecodeError::SizeOverflow)?;
        check_memory(encoded_bytes).map(|()| rows)
    };
    check(height.min(BATCH_ROWS)).or_else(|_| check(1))
}

/// The factor for each shared exponent.
fn exponent_scales() -> [f32; 256] {
    let mut scales = [0.0; 256];
    for (scale, e) in scales.iter_mut().zip(0..=u8::MAX) {
        // powi can overflow its reciprocal's denominator below 2^-127.
        *scale = match e {
            0 => 0.0,
            1..=8 => f32::from_bits(1 << (i32::from(e) + 13)),
            _ => 2.0_f32.powi(i32::from(e) - 136),
        };
    }
    scales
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
                    let values = input
                        .split_off(..count)
                        .ok_or_else(|| invalid("truncated Radiance scanline"))?;
                    for (pixel, &value) in packet.iter_mut().zip(values) {
                        pixel[channel] = value;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batches_shrink_to_one_scanline_near_the_memory_limit() {
        // 1,000 pixels take 4,000 encoded bytes.
        let rows = |height, limit| {
            batch_rows(1_000, height, |bytes| {
                if bytes <= limit {
                    Ok(())
                } else {
                    Err(DecodeError::SizeOverflow)
                }
            })
        };
        assert_eq!(rows(900, 256_000).expect("64 rows"), 64);
        assert_eq!(rows(900, 255_999).expect("one row"), 1);
        assert_eq!(rows(10, 40_000).expect("whole image"), 10);
        assert_eq!(rows(900, 4_000).expect("one row"), 1);
        assert!(rows(900, 3_999).is_err());
        assert!(batch_rows(usize::MAX, 2, |_| Ok(())).is_err());
    }

    #[test]
    fn an_image_that_fits_with_one_encoded_scanline_decodes() {
        let mut file = b"#?RGBE\nFORMAT=32-bit_rle_rgbe\n\n-Y 200 +X 1000\n".to_vec();
        file.extend((0..800_000_u32).map(|index| (index % 251).to_le_bytes()[0]));
        let decode = |bytes: u64| {
            let limits = DecodeLimits {
                memory_ceiling_bytes: usize::try_from(bytes).expect("usize"),
            };
            super::decode(&file, limits, None).map(|raw| match raw.pixels {
                PixelData::F32 { samples, .. } => samples,
                _ => panic!("expected float RGB"),
            })
        };
        let Err(DecodeError::OutputMemoryLimit { required, .. }) = decode(1_000) else {
            panic!("1,000 bytes are too little");
        };
        // The float samples and one encoded scanline of 4,000 bytes.
        let limits = DecodeLimits {
            memory_ceiling_bytes: 1_000,
        };
        let channels = AlphaMode::Opaque.stored_channels();
        let expected = validate_image_memory(1_000, 200, channels, 2_404_000, limits, None);
        assert!(
            matches!(expected, Err(DecodeError::OutputMemoryLimit { required: bytes, .. }) if bytes == required)
        );
        assert!(decode(required - 1).is_err());
        let one_row = decode(required).expect("one encoded scanline fits");
        let whole_batch = decode(1 << 30).expect("a whole batch fits");
        // Not `assert_eq!`, which would print every pixel.
        let same = one_row == whole_batch;
        assert!(same);
    }
}
