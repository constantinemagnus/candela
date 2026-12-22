//! PNG decoder backend powered by `png` 0.18, supporting cICP/mDCv/cLLi HDR,
//! iCCP, sRGB, gAMA+cHRM, eXIf, iTXt XMP, 16-bit samples, and APNG first-frame
//! decoding.

use std::io::{Cursor, Read};

use flate2::read::ZlibDecoder;
use png::{BitDepth, ColorType, Decoder, Limits, Transformations};

use super::pipeline::{
    AlphaMode, ColorSpec, PixelData, Primaries, RawImage, TransferSpec, allocate_vec,
    extract_exif_orientation, resolve_hdr_intensity_target, stored_channels, strip_exif_prefix,
    validate_image_memory, white_point_label,
};
use crate::color::{HDR_REFERENCE_WHITE_NITS, SourceIntensityTarget};
use crate::decode::{DecodeError, DecodeLimits, LinearUnit};
use crate::metadata::{parse_exif, parse_xmp};
use crate::units::{u64_from_usize, usize_from_u32};

pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    validate_png_compressed_metadata(bytes, limits)?;
    let mut decoder = Decoder::new_with_limits(
        Cursor::new(bytes),
        Limits {
            bytes: limits.memory_ceiling_bytes,
        },
    );
    // Expand sub-8-bit grayscale, palettes, and tRNS while keeping 16-bit intact.
    decoder.set_transformations(Transformations::EXPAND);

    let mut reader = decoder
        .read_info()
        .map_err(|error| png_error(error, limits))?;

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
    let has_alpha = matches!(
        reader.output_color_type().0,
        ColorType::GrayscaleAlpha | ColorType::Rgba
    );
    validate_image_memory(
        out_w,
        out_h,
        stored_channels(has_alpha),
        u64_from_usize(frame_bytes),
        limits,
        maximum_retained_bytes,
    )?;

    let mut buf = allocate_vec::<u8>(frame_bytes, false)?;
    // On APNG, `next_frame` decodes only the first frame.
    let output_info = reader
        .next_frame(&mut buf)
        .map_err(|error| png_error(error, limits))?;
    buf.truncate(output_info.buffer_size());

    let xmp_raw = xmp_raw.or_else(|| extract_xmp_chunk(reader.info()));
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

    let linear_unit = matches!(
        color,
        ColorSpec::Enumerated {
            transfer: TransferSpec::Linear,
            ..
        } | ColorSpec::XyzLinear { .. }
    )
    .then_some(LinearUnit {
        nits: HDR_REFERENCE_WHITE_NITS,
        assumed: true,
    });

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
    pub(super) intensity_target: SourceIntensityTarget,
    pub(super) exif_raw: Option<Vec<u8>>,
    pub(super) xmp_raw: Option<Vec<u8>>,
}

/// Resolves PNG color encoding using strict PNG 3rd Edition precedence:
/// `cICP` > `iCCP` > `sRGB` > `gAMA` + `cHRM` > default sRGB.
/// Maximum total decompressed bytes permitted across PNG compressed metadata
/// chunks (`iCCP`, `zTXt`, compressed `iTXt`) before `png::Decoder::read_info`
/// allocates. Capped at `memory_ceiling_bytes / 4` so `fdeflate`'s doubling
/// `Vec` growth cannot push a bounded worker instance past its hard cap.
fn max_inflated_metadata_bytes(limits: DecodeLimits) -> usize {
    crate::metadata::MAX_METADATA_BYTES.min(limits.memory_ceiling_bytes / 4)
}

/// Pre-scans PNG chunks and streams-inflates `iCCP`, `zTXt`, and compressed
/// `iTXt` payloads into a fixed stack buffer to reject decompression bombs
/// before `png::Decoder::read_info` or `ITXtChunk::get_text` allocates.
pub(super) fn validate_png_compressed_metadata(
    bytes: &[u8],
    limits: DecodeLimits,
) -> Result<(), DecodeError> {
    const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    if !bytes.starts_with(&PNG_SIGNATURE) {
        return Ok(());
    }
    let max_inflated = max_inflated_metadata_bytes(limits);
    let mut total_inflated = 0_usize;
    let mut offset = 8_usize;
    let mut scratch = [0_u8; 8_192];

    while let Some(header) = bytes.get(offset..offset + 8) {
        let len = u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as usize;
        let kind = &header[4..8];
        let data_start = offset + 8;
        let Some(data_end) = data_start.checked_add(len) else {
            break;
        };
        let Some(next) = data_end.checked_add(4) else {
            break;
        };
        let Some(data) = bytes.get(data_start..data_end) else {
            break;
        };
        let compressed = match kind {
            b"iCCP" | b"zTXt" => compressed_after_keyword_and_method(data),
            b"iTXt" => compressed_itxt_payload(data),
            b"IEND" => break,
            _ => None,
        };
        if let Some(zlib_bytes) = compressed {
            let mut decoder = ZlibDecoder::new(zlib_bytes);
            loop {
                match decoder.read(&mut scratch) {
                    // EOF or malformed zlib (let `png::Decoder` surface malformed zlib consistently).
                    Ok(0) | Err(_) => break,
                    Ok(n) => {
                        total_inflated = total_inflated.saturating_add(n);
                        if total_inflated > max_inflated {
                            return Err(DecodeError::DecoderMemoryLimit {
                                limit: max_inflated,
                            });
                        }
                    }
                }
            }
        }
        offset = next;
    }
    Ok(())
}

fn compressed_after_keyword_and_method(data: &[u8]) -> Option<&[u8]> {
    let nul = data.iter().position(|&b| b == 0)?;
    // Skip keyword, NUL, and compression method byte.
    data.get(nul + 2..)
}

fn compressed_itxt_payload(data: &[u8]) -> Option<&[u8]> {
    let nul1 = data.iter().position(|&b| b == 0)?;
    let flag = *data.get(nul1 + 1)?;
    if flag != 1 {
        return None;
    }
    // Skip keyword\0, compression_flag, compression_method, language_tag\0, translated_keyword\0.
    let rest = data.get(nul1 + 3..)?;
    let nul2 = rest.iter().position(|&b| b == 0)?;
    let rest = rest.get(nul2 + 1..)?;
    let nul3 = rest.iter().position(|&b| b == 0)?;
    rest.get(nul3 + 1..)
}

fn copy_bounded_icc(icc: &[u8], limits: DecodeLimits) -> Result<Vec<u8>, DecodeError> {
    // INVARIANT: bound ICC duplication against both `MAX_METADATA_BYTES` and
    // `memory_ceiling_bytes / 4` so an inflated iCCP chunk plus its copied
    // buffer cannot exceed bounded worker linear memory.
    let max_icc = max_inflated_metadata_bytes(limits);
    if icc.len() > max_icc {
        return Err(DecodeError::DecoderMemoryLimit { limit: max_icc });
    }
    let mut owned = Vec::new();
    owned
        .try_reserve_exact(icc.len())
        .map_err(|source| DecodeError::ScratchAllocation {
            required: icc.len(),
            source,
        })?;
    owned.extend_from_slice(icc);
    Ok(owned)
}

pub(super) fn extract_header_metadata(
    info: &png::Info<'_>,
    bytes: &[u8],
    limits: DecodeLimits,
) -> Result<PngHeaderMetadata, DecodeError> {
    let exif_raw = png_exif(info, bytes, limits);
    let xmp_raw = extract_xmp_chunk(info);

    if let Some(cicp) = info.coding_independent_code_points {
        let color = ColorSpec::from_cicp(
            cicp.color_primaries,
            cicp.transfer_function,
            cicp.matrix_coefficients,
            cicp.is_video_full_range_image,
        );
        match color {
            Ok(color) => {
                return Ok(PngHeaderMetadata {
                    color,
                    intensity_target: png_intensity_target(info, cicp.transfer_function),
                    exif_raw,
                    xmp_raw,
                });
            }
            Err(error) if info.icc_profile.is_none() => return Err(error),
            Err(_) => {} // An unsupported cICP tuple cannot override iCCP.
        }
    }

    if let Some(icc) = &info.icc_profile {
        return Ok(PngHeaderMetadata {
            color: ColorSpec::Icc(copy_bounded_icc(icc, limits)?),
            intensity_target: SourceIntensityTarget::REFERENCE_WHITE,
            exif_raw,
            xmp_raw,
        });
    }

    if info.srgb.is_some() {
        return Ok(PngHeaderMetadata {
            color: ColorSpec::srgb(),
            intensity_target: SourceIntensityTarget::REFERENCE_WHITE,
            exif_raw,
            xmp_raw,
        });
    }

    if info.gama_chunk.is_some() || info.chrm_chunk.is_some() {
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
        let color = ColorSpec::Enumerated {
            primaries,
            transfer,
            primaries_label: primaries.label(),
            white_point_label: white_point_label(primaries.white),
            transfer_label,
            narrow_range: false,
        };
        return Ok(PngHeaderMetadata {
            color,
            intensity_target: SourceIntensityTarget::REFERENCE_WHITE,
            exif_raw,
            xmp_raw,
        });
    }

    Ok(PngHeaderMetadata {
        color: ColorSpec::srgb(),
        intensity_target: SourceIntensityTarget::REFERENCE_WHITE,
        exif_raw,
        xmp_raw,
    })
}

fn png_intensity_target(info: &png::Info<'_>, transfer: u8) -> SourceIntensityTarget {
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

fn png_error(error: png::DecodingError, limits: DecodeLimits) -> DecodeError {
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
