//! PNG decoder backend powered by `png` 0.18, supporting cICP/mDCv/cLLi HDR,
//! iCCP, sRGB, gAMA+cHRM, eXIf, iTXt XMP, 16-bit samples, and APNG first-frame
//! decoding.

use std::io::{self, BufRead, Cursor, Read, Seek, SeekFrom};

use png::{BitDepth, ColorType, Decoder, Limits, Reader, Transformations};

use super::pipeline::{
    AlphaMode, ColorSpec, DecodeTarget, PixelData, Primaries, RawImage, TransferSpec, allocate_vec,
    extract_exif_orientation, resolve_hdr_intensity_target, stored_channels, strip_exif_prefix,
    white_point_label,
};
use crate::color::{HDR_REFERENCE_WHITE_NITS, SourceIntensityTarget};
use crate::decode::{DecodeError, DecodeLimits, LinearUnit};
use crate::metadata::{parse_exif, parse_xmp};
use crate::units::{u64_from_usize, usize_from_u32};

pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    target: DecodeTarget,
) -> Result<RawImage<'_>, DecodeError> {
    let mut reader = open_reader(Cursor::new(bytes), limits, limits.memory_ceiling_bytes)?;

    let PngHeaderMetadata {
        color,
        intensity_target,
        exif_raw,
        xmp_raw,
    } = extract_header_metadata(reader.info(), bytes, limits)?;
    let orientation = exif_raw
        .as_deref()
        .map_or_else(Default::default, extract_exif_orientation);

    let (header_w, header_h) = reader
        .info()
        .frame_control
        .map_or((reader.info().width, reader.info().height), |fc| {
            (fc.width, fc.height)
        });
    let (out_w, out_h) = orientation.oriented_dimensions(header_w, header_h);
    let frame_bytes = reader
        .output_buffer_size()
        .ok_or(DecodeError::SizeOverflow)?;
    // EXPAND turns tRNS into an alpha channel, which the output color type includes.
    let (color_type, bit_depth) = reader.output_color_type();
    let has_alpha = matches!(color_type, ColorType::GrayscaleAlpha | ColorType::Rgba);
    // `png` keeps up to six encoded rows in a buffer that grows to twice that, and
    // a copy of one. Interlaced images also need a decoded row of the full width.
    // Only extremely wide images have rows that matter.
    let row_bytes = u64_from_usize(reader.info().raw_row_length());
    let interlaced_row_bytes = if reader.info().interlaced {
        let row = reader.output_line_size(reader.info().width);
        u64_from_usize(row.ok_or(DecodeError::SizeOverflow)?)
    } else {
        0
    };
    let codec_bytes = row_bytes
        .saturating_mul(u64::from(header_h.min(6)) * 2 + 1)
        .saturating_add(interlaced_row_bytes);
    // `decode_pixel_buffer` copies 16-bit samples to change their byte order.
    let copied_bytes = if bit_depth == BitDepth::Sixteen {
        frame_bytes
    } else {
        0
    };
    target.validate_memory(
        out_w,
        out_h,
        stored_channels(has_alpha),
        u64_from_usize(frame_bytes),
        u64_from_usize(copied_bytes).max(codec_bytes),
        limits,
    )?;

    let mut buf = allocate_vec::<u8>(frame_bytes, false)?;
    // On APNG, `next_frame` decodes only the first frame.
    let output_info = reader
        .next_frame(&mut buf)
        .map_err(|error| map_png_error(error, limits))?;
    buf.truncate(output_info.buffer_size());

    let xmp_raw = xmp_raw.or_else(|| extract_xmp_chunk(reader.info()));
    // Its rows must not stay beside the copy of 16-bit samples.
    drop(reader);
    let exif = exif_raw
        .as_deref()
        .map(|raw| parse_exif(strip_exif_prefix(raw), 0));
    let xmp = xmp_raw.as_deref().map(parse_xmp);

    let (channels, alpha) = match output_info.color_type {
        ColorType::Grayscale => (1, AlphaMode::Opaque),
        ColorType::GrayscaleAlpha => (2, AlphaMode::Straight),
        ColorType::Rgb => (3, AlphaMode::Opaque),
        ColorType::Rgba => (4, AlphaMode::Straight),
        ColorType::Indexed => {
            return Err(DecodeError::Decoder(Box::new(std::io::Error::other(
                "indexed PNG was not expanded",
            ))));
        }
    };

    let pixels = decode_pixel_buffer(buf, output_info.bit_depth, channels)?;

    let linear_unit = assumed_linear_unit(&color);

    Ok(RawImage {
        svg: None,
        width: output_info.width,
        height: output_info.height,
        pixels,
        alpha,
        is_cmyk: false,
        orientation,
        color,
        intensity_target,
        linear_unit,
        exif,
        xmp,
        sanitize_non_finite: false,
        clamp_to_nominal_range: true,
        gain_map: None,
    })
}

/// Reads the header. `budget_bytes` limits what the `png` crate allocates, and
/// errors report the limit in `limits`.
pub(super) fn open_reader<R: BufRead + Seek>(
    input: R,
    limits: DecodeLimits,
    budget_bytes: usize,
) -> Result<Reader<R>, DecodeError> {
    let mut decoder = Decoder::new_with_limits(
        input,
        Limits {
            bytes: budget_bytes,
        },
    );
    // Expand sub-8-bit grayscale, palettes, and tRNS while keeping 16-bit intact.
    decoder.set_transformations(Transformations::EXPAND);
    decoder
        .read_info()
        .map_err(|error| map_png_error(error, limits))
}

/// Most chunks [`may_be_animated`] looks at before it leaves the answer to the
/// decoder.
pub(super) const MAX_PROBED_CHUNKS: usize = 1_024;

/// Whether a PNG can be animated, which takes an `acTL` chunk before `IDAT`.
/// Reads only chunk headers, so a static file is not read whole to find out.
/// A broken or very long chunk list counts as animated, and the decoder
/// decides. Restores the position of `input`.
pub(super) fn may_be_animated(input: &mut (impl Read + Seek)) -> io::Result<bool> {
    let saved_position = input.stream_position()?;
    let mut animated = true;
    let mut offset = 8_u64; // The signature.
    for _ in 0..MAX_PROBED_CHUNKS {
        let mut header = [0_u8; 8];
        if input.seek(SeekFrom::Start(offset)).is_err() || input.read_exact(&mut header).is_err() {
            break;
        }
        let [l0, l1, l2, l3, chunk_type @ ..] = header;
        match &chunk_type {
            b"acTL" => break,
            b"IDAT" => {
                animated = false;
                break;
            }
            _ => {}
        }
        // The length does not count itself, the type and the checksum. The
        // chunk cap keeps the sum far below overflow.
        offset += u64::from(u32::from_be_bytes([l0, l1, l2, l3])) + 12;
    }
    input.seek(SeekFrom::Start(saved_position))?;
    Ok(animated)
}

/// PNG does not calibrate linear samples, so 1.0 is taken as reference white.
pub(super) fn assumed_linear_unit(color: &ColorSpec) -> Option<LinearUnit> {
    matches!(
        color,
        ColorSpec::Enumerated {
            transfer: TransferSpec::Linear,
            ..
        } | ColorSpec::XyzLinear { .. }
    )
    .then_some(LinearUnit {
        nits: HDR_REFERENCE_WHITE_NITS,
        assumed: true,
    })
}

fn decode_pixel_buffer(
    buf: Vec<u8>,
    bit_depth: BitDepth,
    channels: usize,
) -> Result<PixelData, DecodeError> {
    match bit_depth {
        BitDepth::Eight => Ok(PixelData::U8 {
            samples: buf,
            channels,
        }),
        BitDepth::Sixteen => {
            if !buf.len().is_multiple_of(2) {
                return Err(DecodeError::Decoder(Box::new(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "16-bit PNG frame has an odd byte count",
                ))));
            }
            let sample_count = buf.len() / 2;
            let mut samples = allocate_vec::<u16>(sample_count, false)?;
            for (dst, chunk) in samples.iter_mut().zip(buf.as_chunks::<2>().0) {
                *dst = u16::from_be_bytes(*chunk);
            }
            Ok(PixelData::U16 { samples, channels })
        }
        other => Err(DecodeError::Decoder(Box::new(std::io::Error::other(
            format!("unexpected expanded PNG bit depth {other:?}"),
        )))),
    }
}

pub(super) struct PngHeaderMetadata {
    pub(super) color: ColorSpec,
    pub(super) intensity_target: Option<SourceIntensityTarget>,
    pub(super) exif_raw: Option<Vec<u8>>,
    pub(super) xmp_raw: Option<Vec<u8>>,
}

/// Color channels of the decoded pixels, where a palette has become RGB.
const fn color_channels(color_type: ColorType) -> usize {
    match color_type {
        ColorType::Grayscale | ColorType::GrayscaleAlpha => 1,
        ColorType::Rgb | ColorType::Rgba | ColorType::Indexed => 3,
    }
}

/// Resolves PNG color encoding using strict PNG 3rd Edition precedence:
/// `cICP` > `iCCP` > `sRGB` > `gAMA` + `cHRM` > default sRGB. An `iCCP` profile for
/// other color channels does not count.
pub(super) fn extract_header_metadata(
    info: &png::Info<'_>,
    bytes: &[u8],
    limits: DecodeLimits,
) -> Result<PngHeaderMetadata, DecodeError> {
    let exif_raw = png_exif(info, bytes, limits);
    let xmp_raw = extract_xmp_chunk(info);

    let mut cicp_error = None;
    if let Some(cicp) = info.coding_independent_code_points {
        match ColorSpec::from_cicp(
            cicp.color_primaries,
            cicp.transfer_function,
            cicp.matrix_coefficients,
            cicp.is_video_full_range_image,
        ) {
            Ok(color) => {
                return Ok(PngHeaderMetadata {
                    color,
                    intensity_target: png_intensity_target(info, cicp.transfer_function),
                    exif_raw,
                    xmp_raw,
                });
            }
            // A usable `iCCP` profile overrides an unsupported `cICP` tuple.
            Err(error) => cicp_error = Some(error),
        }
    }

    if let Some(icc) = &info.icc_profile {
        let (color, hdr_transfer) = ColorSpec::from_icc(icc.to_vec(), false)?;
        if !color.is_mismatched_icc(color_channels(info.color_type)) {
            return Ok(PngHeaderMetadata {
                color,
                intensity_target: hdr_transfer
                    .and_then(|transfer| png_intensity_target(info, transfer)),
                exif_raw,
                xmp_raw,
            });
        }
    }

    if let Some(error) = cicp_error {
        return Err(error);
    }

    let color = if info.srgb.is_some() {
        ColorSpec::srgb()
    } else if info.gama_chunk.is_some() || info.chrm_chunk.is_some() {
        gama_chrm_color(info)
    } else {
        ColorSpec::srgb()
    };

    Ok(PngHeaderMetadata {
        color,
        intensity_target: None,
        exif_raw,
        xmp_raw,
    })
}

fn gama_chrm_color(info: &png::Info<'_>) -> ColorSpec {
    let primaries = info.chrm_chunk.map_or(Primaries::BT709, |chrm| Primaries {
        white: [
            f64::from(chrm.white.0.into_value()),
            f64::from(chrm.white.1.into_value()),
        ],
        red: [
            f64::from(chrm.red.0.into_value()),
            f64::from(chrm.red.1.into_value()),
        ],
        green: [
            f64::from(chrm.green.0.into_value()),
            f64::from(chrm.green.1.into_value()),
        ],
        blue: [
            f64::from(chrm.blue.0.into_value()),
            f64::from(chrm.blue.1.into_value()),
        ],
    });
    let (transfer, transfer_label) = match info.gama_chunk {
        Some(gama) if gama.into_value() > 0.0 => {
            let display_gamma = 1.0 / gama.into_value();
            if (display_gamma - 1.0).abs() <= 1.0e-4 {
                (TransferSpec::Linear, "Linear".to_owned())
            } else {
                let formatted = format!("{display_gamma:.2}");
                let label = format!(
                    "Gamma {}",
                    formatted.trim_end_matches('0').trim_end_matches('.')
                );
                (TransferSpec::Gamma(display_gamma), label)
            }
        }
        _ => (TransferSpec::Srgb, "sRGB".to_owned()),
    };
    ColorSpec::Enumerated {
        primaries,
        transfer,
        primaries_label: primaries.label(),
        white_point_label: white_point_label(primaries.white),
        transfer_label,
        narrow_range: false,
    }
}

fn png_intensity_target(info: &png::Info<'_>, transfer: u8) -> Option<SourceIntensityTarget> {
    let mdcv_nits = info
        .mastering_display_color_volume
        .filter(|mdcv| mdcv.max_luminance > 0)
        .map(|mdcv| f64::from(mdcv.max_luminance) / 10_000.0);
    let clli_nits = info
        .content_light_level
        .filter(|clli| clli.max_content_light_level > 0)
        .map(|clli| f64::from(clli.max_content_light_level) / 10_000.0);
    resolve_hdr_intensity_target(transfer, mdcv_nits, clli_nits)
}

fn extract_xmp_chunk(info: &png::Info<'_>) -> Option<Vec<u8>> {
    for chunk in &info.utf8_text {
        if chunk.keyword == "XML:com.adobe.xmp"
            && let Ok(text) = chunk.get_text()
        {
            return Some(text.into_bytes());
        }
    }
    None
}

pub(super) fn map_png_error(error: png::DecodingError, limits: DecodeLimits) -> DecodeError {
    match error {
        png::DecodingError::LimitsExceeded => DecodeError::DecoderMemoryLimit {
            limit: limits.memory_ceiling_bytes,
        },
        other => DecodeError::Decoder(Box::new(other)),
    }
}

fn png_exif(info: &png::Info<'_>, bytes: &[u8], limits: DecodeLimits) -> Option<Vec<u8>> {
    let max_exif = limits
        .memory_ceiling_bytes
        .min(crate::metadata::MAX_METADATA_BYTES);
    info.exif_metadata
        .as_deref()
        .filter(|raw| raw.len() <= max_exif)
        .map(Vec::from)
        .or_else(|| find_png_exif_chunk(bytes, max_exif))
}

/// Scans PNG chunk framing for an `eXIf` chunk (including post-IDAT `eXIf`).
fn find_png_exif_chunk(bytes: &[u8], max_bytes: usize) -> Option<Vec<u8>> {
    if bytes.len() < 8 || !bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return None;
    }
    let mut pos = 8_usize;
    while pos.saturating_add(12) <= bytes.len() {
        let len = usize_from_u32(u32::from_be_bytes([
            bytes[pos],
            bytes[pos + 1],
            bytes[pos + 2],
            bytes[pos + 3],
        ]));
        let chunk_type = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start.checked_add(len)?;
        let next_pos = data_end.checked_add(4)?;
        if next_pos > bytes.len() {
            return None;
        }
        if chunk_type == b"eXIf" {
            if len > max_bytes {
                return None;
            }
            return Some(bytes[data_start..data_end].to_vec());
        }
        if chunk_type == b"IEND" {
            break;
        }
        pos = next_pos;
    }
    None
}

#[test]
fn trailing_exif_obeys_chunk_bounds_and_budget() {
    let png = b"\x89PNG\r\n\x1a\n\0\0\0\0IDAT\0\0\0\0\0\0\0\x04eXIfdata\0\0\0\0";
    assert_eq!(find_png_exif_chunk(png, 4), Some(b"data".to_vec()));
    assert_eq!(find_png_exif_chunk(png, 3), None);
    assert_eq!(find_png_exif_chunk(&png[..png.len() - 1], 4), None);
}
