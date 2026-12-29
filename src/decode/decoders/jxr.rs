//! JPEG XR (`.jxr`, `.wdp`) decoder backend powered by the pure-Rust `jxr` crate.
//!
//! Floating-point (16-bit/32-bit float) and signed fixed-point JXR streams
//! follow Windows WIC / scRGB HDR conventions (linear BT.709 primaries where
//! `1.0 = 80 nits`, values `> 1.0` encode highlights, and negative values
//! represent wide-gamut colors outside BT.709). These flow through
//! `pipeline.rs` with `clamp_to_nominal_range = false` so the BT.709 -> BT.2020
//! matrix runs before any clamping, while `NaN`/`Inf`/overflow values are
//! sanitized within `[-MAX_FINITE_F16, MAX_FINITE_F16]`.
//!
//! 8-bit/16-bit unsigned integer JXR streams decode as SDR (honoring embedded
//! Annex-A ICC profiles when present, defaulting to sRGB otherwise).

use std::io;

use jxr::{
    AlphaMode as JxrAlphaMode, AnnexAPixelFamily, AnnexAPixelFormat, BackendRequest, ChannelLayout,
    ColorFormat, DecodeLimits as JxrDecodeLimits, DecodeRequest, DecodedSamples, JxrError,
    JxrErrorKind, JxrView, Orientation as JxrOrientation, PixelFormat, SampleFormat,
};

use super::pipeline::{
    AlphaMode, ColorSpec, Orientation, PixelData, RawImage, allocate_vec, cmyk_scratch_bytes,
    icc_is_mismatched, stored_channels, validate_image_memory,
};
use crate::color::HDR_REFERENCE_WHITE_NITS;
use crate::decode::{DecodeError, DecodeLimits, LinearUnit};
use crate::units::{u64_from_usize, usize_from_u32};

/// Windows scRGB linear reference white (`1.0` equals 80 nits).
const SCRGB_REFERENCE_WHITE_NITS: f32 = 80.0;

#[expect(clippy::too_many_lines)] // Top-level orchestration of the checks and the conversion.
pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    prevalidate_tile_directory(bytes, limits)?;
    let view = JxrView::parse(bytes).map_err(|error| map_jxr_error(error, limits))?;
    let info = view.info();
    let (width, height) = info.dimensions();
    let orientation = map_orientation(info.metadata.orientation);
    let (out_w, out_h) = orientation.oriented_dimensions(width, height);

    let plan = select_output_plan(&view)?;
    let decode_bytes = plan
        .pixel_format
        .row_bytes(width)
        .map_err(|error| map_jxr_error(error, limits))?
        .checked_mul(usize_from_u32(height))
        .ok_or(DecodeError::SizeOverflow)?;
    // It stays in the file. Images in linear light do not use it.
    let icc = view
        .icc_profile()
        .filter(|icc| !icc.is_empty() && !plan.is_linear());
    // INVARIANT: the only copy of the profile is made beside the pixels and stays until they
    // are converted (`jxr_images_count_the_copy_of_a_profile`).
    let icc_bytes = icc.map_or(0, ColorSpec::copied_icc_bytes);
    let extra_bytes = decode_bytes
        .checked_add(plan.conversion_extra_bytes(width, height)?)
        .and_then(|bytes| bytes.checked_add(icc_bytes))
        .ok_or(DecodeError::SizeOverflow)?;
    validate_image_memory(
        out_w,
        out_h,
        stored_channels(plan.has_alpha),
        u64_from_usize(extra_bytes)
            .checked_add(cmyk_scratch_bytes(
                plan.is_cmyk && icc.is_some_and(|icc| !icc_is_mismatched(icc, 4)),
                out_w,
                out_h,
            ))
            .ok_or(DecodeError::SizeOverflow)?,
        limits,
        maximum_retained_bytes,
    )?;

    let memory_limit = u64_from_usize(limits.memory_ceiling_bytes);
    let jxr_limits = JxrDecodeLimits {
        max_compressed_bytes: memory_limit,
        max_coefficient_bytes: memory_limit,
        max_host_allocation_bytes: memory_limit,
        ..JxrDecodeLimits::default()
    };
    let request = DecodeRequest::new(plan.pixel_format)
        .with_backend(BackendRequest::Cpu)
        .with_limits(jxr_limits);

    let decoded = view
        .decoder()
        .decode(&request)
        .map_err(|error| map_jxr_error(error, limits))?;

    let (mut pixels, is_hdr_linear, is_rgbe) = unpack_samples(
        decoded.samples,
        width,
        height,
        plan.channels,
        info.primary.sample_format,
    )?;

    let alpha = if plan.has_alpha {
        if info.premultiplied_alpha {
            AlphaMode::Associated
        } else {
            AlphaMode::Straight
        }
    } else {
        AlphaMode::Opaque
    };

    let (color, linear_unit, sanitize_non_finite, clamp_to_nominal_range) = if is_hdr_linear {
        let unit_nits = if is_rgbe {
            HDR_REFERENCE_WHITE_NITS
        } else {
            SCRGB_REFERENCE_WHITE_NITS
        };
        (
            ColorSpec::linear_rec709(),
            Some(LinearUnit {
                nits: unit_nits,
                assumed: true,
            }),
            true,
            false,
        )
    } else {
        let color = icc.map_or_else(|| Ok(ColorSpec::srgb()), ColorSpec::from_borrowed_icc)?;
        if color.is_narrow_range()
            && info.primary.sample_format == (SampleFormat::Unsigned { bits: 10 })
        {
            shift_narrow_10_bit_codes(&mut pixels, plan.has_alpha);
        }
        (color, None, false, true)
    };

    Ok(RawImage {
        svg: None,
        width,
        height,
        pixels,
        alpha,
        is_cmyk: plan.is_cmyk,
        orientation,
        color,
        intensity_target: None,
        linear_unit,
        exif: None,
        xmp: None,
        sanitize_non_finite,
        clamp_to_nominal_range,
        gain_map: None,
    })
}

struct OutputPlan {
    pixel_format: PixelFormat,
    channels: usize,
    has_alpha: bool,
    is_cmyk: bool,
}

impl OutputPlan {
    /// Whether [`unpack_samples`] gives linear light.
    const fn is_linear(&self) -> bool {
        matches!(
            self.pixel_format,
            PixelFormat::F16(_)
                | PixelFormat::F32(_)
                | PixelFormat::I16(_)
                | PixelFormat::I32(_)
                | PixelFormat::Rgbe
        )
    }

    fn conversion_extra_bytes(&self, width: u32, height: u32) -> Result<usize, DecodeError> {
        let pixels = usize_from_u32(width)
            .checked_mul(usize_from_u32(height))
            .ok_or(DecodeError::SizeOverflow)?;
        let extra_element_bytes = match self.pixel_format {
            // F16/I16/I32/Rgbe convert into an owned Vec<f32>.
            PixelFormat::F16(_) | PixelFormat::I16(_) | PixelFormat::I32(_) | PixelFormat::Rgbe => {
                size_of::<f32>()
            }
            // BitPacked/Rgb555/Rgb565 unpack into Vec<u8>; Rgb101010 unpacks into Vec<u16>.
            PixelFormat::BitPacked(_) | PixelFormat::Rgb555 | PixelFormat::Rgb565 => {
                size_of::<u8>()
            }
            PixelFormat::Rgb101010 => size_of::<u16>(),
            // U8/U16/F32 transfer directly without an intermediate copy.
            PixelFormat::U8(_) | PixelFormat::U16(_) | PixelFormat::F32(_) => 0,
        };
        pixels
            .checked_mul(self.channels)
            .and_then(|samples| samples.checked_mul(extra_element_bytes))
            .ok_or(DecodeError::SizeOverflow)
    }
}

fn select_output_plan(view: &JxrView<'_>) -> Result<OutputPlan, DecodeError> {
    let info = view.info();
    let has_alpha = info.alpha_mode != JxrAlphaMode::None;

    // Resolve the output color format from the T.832 `IMAGE_HEADER` byte 11
    // high nibble (`OUTPUT_CLR_FMT`, verified against `jxr-native`'s
    // `header/image.rs`), because `info.primary.color_format` reports
    // `INTERNAL_CLR_FMT` while `jxr-native` validates requests against
    // `OUTPUT_CLR_FMT`.
    let (layout, is_cmyk) = match view.codestream().get(11).map(|byte| byte >> 4) {
        Some(0) => (
            if has_alpha {
                ChannelLayout::LumaAlpha
            } else {
                ChannelLayout::Luma
            },
            false,
        ),
        Some(1..=3) => return Err(unsupported_jxr("unsupported YUV output JPEG XR image")),
        Some(4 | 5) => (
            if has_alpha {
                ChannelLayout::Cmyka
            } else {
                ChannelLayout::Cmyk
            },
            true,
        ),
        Some(6) => return Err(unsupported_jxr("unsupported N-component JPEG XR image")),
        Some(7) => (
            if has_alpha {
                ChannelLayout::Rgba
            } else {
                ChannelLayout::Rgb
            },
            false,
        ),
        Some(8) => {
            return Ok(OutputPlan {
                pixel_format: PixelFormat::Rgbe,
                channels: 3,
                has_alpha: false,
                is_cmyk: false,
            });
        }
        _ => fallback_output_layout(info, has_alpha)?,
    };

    let pixel_format = match info.primary.sample_format {
        SampleFormat::Bit1 => {
            if layout != ChannelLayout::Luma {
                return Err(unsupported_jxr("unsupported 1-bit JPEG XR channel layout"));
            }
            PixelFormat::BitPacked(ChannelLayout::Luma)
        }
        SampleFormat::Unsigned { bits: 5 } if layout == ChannelLayout::Rgb => PixelFormat::Rgb555,
        SampleFormat::Unsigned { bits: 6 } if layout == ChannelLayout::Rgb => PixelFormat::Rgb565,
        SampleFormat::Unsigned { bits: 8 } => PixelFormat::U8(layout),
        SampleFormat::Unsigned { bits: 10 } if layout == ChannelLayout::Rgb => {
            PixelFormat::Rgb101010
        }
        SampleFormat::Unsigned { bits: 10 | 16 } => PixelFormat::U16(layout),
        SampleFormat::Signed { bits: 16 } | SampleFormat::FixedPoint { bits: 16, .. } => {
            PixelFormat::I16(layout)
        }
        SampleFormat::Signed { bits: 32 } | SampleFormat::FixedPoint { bits: 32, .. } => {
            PixelFormat::I32(layout)
        }
        SampleFormat::Float16 => PixelFormat::F16(layout),
        SampleFormat::Float32 => PixelFormat::F32(layout),
        other => {
            return Err(unsupported_jxr(&format!(
                "unsupported JPEG XR sample format {other:?}"
            )));
        }
    };

    let channels = usize::from(pixel_format.channel_count());
    Ok(OutputPlan {
        pixel_format,
        channels,
        has_alpha,
        is_cmyk,
    })
}

fn fallback_output_layout(
    info: &jxr::ImageInfo,
    has_alpha: bool,
) -> Result<(ChannelLayout, bool), DecodeError> {
    if let Some(AnnexAPixelFormat::Known(desc)) = info.metadata.annex_a_pixel_format {
        return match desc.family {
            AnnexAPixelFamily::Luma => Ok((
                if has_alpha {
                    ChannelLayout::LumaAlpha
                } else {
                    ChannelLayout::Luma
                },
                false,
            )),
            AnnexAPixelFamily::Rgb => Ok((
                if has_alpha {
                    ChannelLayout::Rgba
                } else {
                    ChannelLayout::Rgb
                },
                false,
            )),
            AnnexAPixelFamily::Cmyk { .. } => Ok((
                if has_alpha {
                    ChannelLayout::Cmyka
                } else {
                    ChannelLayout::Cmyk
                },
                true,
            )),
            AnnexAPixelFamily::Rgbe | AnnexAPixelFamily::Yuv(_) | AnnexAPixelFamily::NComponent => {
                Err(unsupported_jxr("unsupported JPEG XR pixel family"))
            }
        };
    }
    match info.primary.color_format {
        ColorFormat::Luma => Ok((
            if has_alpha {
                ChannelLayout::LumaAlpha
            } else {
                ChannelLayout::Luma
            },
            false,
        )),
        ColorFormat::Rgb | ColorFormat::Yuv(_) => Ok((
            if has_alpha {
                ChannelLayout::Rgba
            } else {
                ChannelLayout::Rgb
            },
            false,
        )),
        ColorFormat::Cmyk | ColorFormat::CmykDirect | ColorFormat::YuvK => Ok((
            if has_alpha {
                ChannelLayout::Cmyka
            } else {
                ChannelLayout::Cmyk
            },
            true,
        )),
        ColorFormat::Rgbe | ColorFormat::NComponent(_) => {
            Err(unsupported_jxr("unsupported JPEG XR color format"))
        }
    }
}

fn unpack_samples(
    samples: DecodedSamples,
    width: u32,
    height: u32,
    channels: usize,
    sample_format: SampleFormat,
) -> Result<(PixelData, bool, bool), DecodeError> {
    let pixel_count = usize_from_u32(width)
        .checked_mul(usize_from_u32(height))
        .ok_or(DecodeError::SizeOverflow)?;
    match samples {
        DecodedSamples::U8(values) => Ok((
            PixelData::U8 {
                samples: values,
                channels,
            },
            false,
            false,
        )),
        DecodedSamples::U16(mut values) => {
            if sample_format == (SampleFormat::Unsigned { bits: 10 }) {
                for sample in &mut values {
                    let v = (*sample).min(1023);
                    *sample = (v << 6) | (v >> 4);
                }
            }
            Ok((
                PixelData::U16 {
                    samples: values,
                    channels,
                },
                false,
                false,
            ))
        }
        DecodedSamples::BitPacked(bytes) => Ok((
            unpack_bitpacked(&bytes, width, height, pixel_count)?,
            false,
            false,
        )),
        DecodedSamples::Rgb555(words) => Ok((unpack_rgb555(&words, pixel_count)?, false, false)),
        DecodedSamples::Rgb565(words) => Ok((unpack_rgb565(&words, pixel_count)?, false, false)),
        DecodedSamples::Rgb101010(words) => {
            Ok((unpack_rgb101010(&words, pixel_count)?, false, false))
        }
        DecodedSamples::F16(bits) => {
            let mut out = allocate_vec::<f32>(bits.len(), false)?;
            for (dst, &raw) in out.iter_mut().zip(&bits) {
                *dst = half::f16::from_bits(raw).to_f32();
            }
            Ok((
                PixelData::F32 {
                    samples: out,
                    channels,
                },
                true,
                false,
            ))
        }
        DecodedSamples::F32(values) => Ok((
            PixelData::F32 {
                samples: values,
                channels,
            },
            true,
            false,
        )),
        DecodedSamples::I16(values) => {
            // T.832 / WIC 16-bit fixed-point scRGB uses S2.13 (1.0 = 8192).
            let scale = fixed_point_scale(sample_format, 13);
            let mut out = allocate_vec::<f32>(values.len(), false)?;
            for (dst, &sample) in out.iter_mut().zip(&values) {
                *dst = f32::from(sample) * scale;
            }
            Ok((
                PixelData::F32 {
                    samples: out,
                    channels,
                },
                true,
                false,
            ))
        }
        DecodedSamples::I32(values) => {
            // T.832 / WIC 32-bit fixed-point scRGB uses S7.24 (1.0 = 1 << 24).
            let scale = fixed_point_scale(sample_format, 24);
            let mut out = allocate_vec::<f32>(values.len(), false)?;
            for (dst, &sample) in out.iter_mut().zip(&values) {
                #[expect(clippy::cast_precision_loss)]
                // Converting 32-bit fixed-point sample to f32.
                let float = (sample as f32) * scale;
                *dst = float;
            }
            Ok((
                PixelData::F32 {
                    samples: out,
                    channels,
                },
                true,
                false,
            ))
        }
        DecodedSamples::Rgbe(words) => Ok((unpack_rgbe(&words, pixel_count)?, true, true)),
    }
}

/// Turns 10-bit codes that [`unpack_samples`] stretched to 16 bits into shifted
/// ones, as `PixelData::narrow_range_params` needs them. Alpha has a full range.
fn shift_narrow_10_bit_codes(pixels: &mut PixelData, has_alpha: bool) {
    let PixelData::U16 { samples, channels } = pixels else {
        return;
    };
    let colors = *channels - usize::from(has_alpha);
    for pixel in samples.chunks_exact_mut(*channels) {
        for sample in &mut pixel[..colors] {
            *sample &= !0x3f;
        }
    }
}

fn unpack_bitpacked(
    bytes: &[u8],
    width: u32,
    height: u32,
    pixel_count: usize,
) -> Result<PixelData, DecodeError> {
    let width_usize = usize_from_u32(width);
    let height_usize = usize_from_u32(height);
    let row_bytes = width_usize.div_ceil(8);
    let mut out = allocate_vec::<u8>(pixel_count, false)?;
    for y in 0..height_usize {
        let row_start = y * row_bytes;
        for x in 0..width_usize {
            let byte = bytes.get(row_start + x / 8).copied().unwrap_or(0);
            let bit = (byte & (0x80 >> (x % 8))) != 0;
            out[y * width_usize + x] = if bit { 255 } else { 0 };
        }
    }
    Ok(PixelData::U8 {
        samples: out,
        channels: 1,
    })
}

fn unpack_rgb555(words: &[u16], pixel_count: usize) -> Result<PixelData, DecodeError> {
    let mut out = allocate_vec::<u8>(
        pixel_count
            .checked_mul(3)
            .ok_or(DecodeError::SizeOverflow)?,
        false,
    )?;
    for (dst, &word) in out.as_chunks_mut::<3>().0.iter_mut().zip(words) {
        let r = ((word >> 10) & 0x1f) as u8;
        let g = ((word >> 5) & 0x1f) as u8;
        let b = (word & 0x1f) as u8;
        dst[0] = (r << 3) | (r >> 2);
        dst[1] = (g << 3) | (g >> 2);
        dst[2] = (b << 3) | (b >> 2);
    }
    Ok(PixelData::U8 {
        samples: out,
        channels: 3,
    })
}

fn unpack_rgb565(words: &[u16], pixel_count: usize) -> Result<PixelData, DecodeError> {
    let mut out = allocate_vec::<u8>(
        pixel_count
            .checked_mul(3)
            .ok_or(DecodeError::SizeOverflow)?,
        false,
    )?;
    for (dst, &word) in out.as_chunks_mut::<3>().0.iter_mut().zip(words) {
        let r = ((word >> 11) & 0x1f) as u8;
        let g = ((word >> 5) & 0x3f) as u8;
        let b = (word & 0x1f) as u8;
        dst[0] = (r << 3) | (r >> 2);
        dst[1] = (g << 2) | (g >> 4);
        dst[2] = (b << 3) | (b >> 2);
    }
    Ok(PixelData::U8 {
        samples: out,
        channels: 3,
    })
}

fn unpack_rgb101010(words: &[u32], pixel_count: usize) -> Result<PixelData, DecodeError> {
    let mut out = allocate_vec::<u16>(
        pixel_count
            .checked_mul(3)
            .ok_or(DecodeError::SizeOverflow)?,
        false,
    )?;
    for (dst, &word) in out.as_chunks_mut::<3>().0.iter_mut().zip(words) {
        let expand10 = |v: u32| {
            let v10 = (v & 0x3ff) as u16;
            (v10 << 6) | (v10 >> 4)
        };
        dst[0] = expand10(word >> 20);
        dst[1] = expand10(word >> 10);
        dst[2] = expand10(word);
    }
    Ok(PixelData::U16 {
        samples: out,
        channels: 3,
    })
}

fn unpack_rgbe(words: &[u32], pixel_count: usize) -> Result<PixelData, DecodeError> {
    let mut out = allocate_vec::<f32>(
        pixel_count
            .checked_mul(3)
            .ok_or(DecodeError::SizeOverflow)?,
        false,
    )?;
    for (dst, &word) in out.as_chunks_mut::<3>().0.iter_mut().zip(words) {
        let [r, g, b, e] = word.to_le_bytes();
        if e == 0 {
            dst.fill(0.0);
        } else {
            let factor = f32::from(i16::from(e) - 136).exp2();
            dst[0] = if r == 0 {
                0.0
            } else {
                (f32::from(r) + 0.5) * factor
            };
            dst[1] = if g == 0 {
                0.0
            } else {
                (f32::from(g) + 0.5) * factor
            };
            dst[2] = if b == 0 {
                0.0
            } else {
                (f32::from(b) + 0.5) * factor
            };
        }
    }
    Ok(PixelData::F32 {
        samples: out,
        channels: 3,
    })
}

fn fixed_point_scale(format: SampleFormat, default_fractional_bits: u8) -> f32 {
    let frac = match format {
        SampleFormat::FixedPoint {
            fractional_bits, ..
        } => fractional_bits,
        _ => default_fractional_bits,
    };
    (-f32::from(frac)).exp2()
}

const fn map_orientation(orientation: JxrOrientation) -> Orientation {
    match orientation {
        JxrOrientation::Identity => Orientation::Identity,
        JxrOrientation::MirrorHorizontal => Orientation::FlipHorizontal,
        JxrOrientation::Rotate180 => Orientation::Rotate180,
        JxrOrientation::MirrorVertical => Orientation::FlipVertical,
        JxrOrientation::Transpose => Orientation::Transpose,
        JxrOrientation::Rotate90 => Orientation::Rotate90,
        JxrOrientation::Transverse => Orientation::Transverse,
        JxrOrientation::Rotate270 => Orientation::Rotate270,
    }
}

fn map_jxr_error(error: JxrError, limits: DecodeLimits) -> DecodeError {
    match error.kind {
        JxrErrorKind::LimitExceeded { .. } => DecodeError::DecoderMemoryLimit {
            limit: limits.memory_ceiling_bytes,
        },
        JxrErrorKind::ArithmeticOverflow => DecodeError::SizeOverflow,
        _ => DecodeError::Decoder(Box::new(error)),
    }
}

fn unsupported_jxr(message: &str) -> DecodeError {
    DecodeError::Decoder(Box::new(io::Error::new(
        io::ErrorKind::Unsupported,
        message.to_owned(),
    )))
}

fn invalid_jxr(message: &str) -> DecodeError {
    DecodeError::Decoder(Box::new(io::Error::new(
        io::ErrorKind::InvalidData,
        message.to_owned(),
    )))
}

/// Pre-validates the Annex-A IFD and T.832 tile-packet offset table count and
/// bounds *before* `JxrView::parse`, because `jxr-native 0.5.3` calls
/// `Vec::with_capacity(count)` in `tail.rs::parse_index` before verifying that
/// the index table fits in the input slice or within `DecodeLimits`.
pub(super) fn prevalidate_tile_directory(
    bytes: &[u8],
    limits: DecodeLimits,
) -> Result<(), DecodeError> {
    if bytes.starts_with(b"WMPHOTO\0") {
        return validate_codestream_tiles(bytes, limits);
    }
    if bytes.len() < 8 || bytes[..4] != [b'I', b'I', 0xBC, 0x01] {
        // Let `JxrView::parse` return its standard signature/truncation error.
        return Ok(());
    }
    let ifd_offset = usize_from_u32(u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]));
    if !ifd_offset.is_multiple_of(2) {
        return Ok(());
    }
    let Some(count_bytes) = bytes.get(ifd_offset..ifd_offset.saturating_add(2)) else {
        return Ok(());
    };
    let count = usize::from(u16::from_le_bytes([count_bytes[0], count_bytes[1]]));
    if count == 0 {
        return Ok(());
    }
    let table_start = ifd_offset.saturating_add(2);
    let table_bytes = count.checked_mul(12).ok_or(DecodeError::SizeOverflow)?;
    let Some(table_end) = table_start.checked_add(table_bytes) else {
        return Ok(());
    };
    if table_end > bytes.len() {
        return Ok(());
    }
    // `jxr-native::annex_a::parse_directory` allocates `Vec<DirectoryEntry>` (16 B each).
    if count.saturating_mul(16) > limits.memory_ceiling_bytes {
        return Err(DecodeError::DecoderMemoryLimit {
            limit: limits.memory_ceiling_bytes,
        });
    }

    let mut image_offset = None;
    let mut image_count = None;
    let mut alpha_offset = None;
    let mut alpha_count = None;
    for i in 0..count {
        let off = table_start + i * 12;
        let tag = u16::from_le_bytes([bytes[off], bytes[off + 1]]);
        let elem_type = u16::from_le_bytes([bytes[off + 2], bytes[off + 3]]);
        let elem_count = u32::from_le_bytes([
            bytes[off + 4],
            bytes[off + 5],
            bytes[off + 6],
            bytes[off + 7],
        ]);
        let value = u32::from_le_bytes([
            bytes[off + 8],
            bytes[off + 9],
            bytes[off + 10],
            bytes[off + 11],
        ]);
        let scalar = || {
            if elem_count != 1 {
                return None;
            }
            match elem_type {
                1 => Some(value & 0xFF),
                3 => Some(value & 0xFFFF),
                4 => Some(value),
                _ => None,
            }
        };
        match tag {
            0xBCC0 => image_offset = scalar(),
            0xBCC1 => image_count = scalar(),
            0xBCC2 => alpha_offset = scalar(),
            0xBCC3 => alpha_count = scalar(),
            _ => {}
        }
    }

    if let (Some(off), Some(cnt)) = (image_offset, image_count) {
        let off = usize_from_u32(off);
        let cnt = usize_from_u32(cnt);
        let len = if cnt == 0 {
            bytes.len().saturating_sub(off)
        } else {
            cnt
        };
        if let Some(cs) = checked_annex_a_slice(bytes, off, len) {
            validate_codestream_tiles(cs, limits)?;
        }
    }
    if let (Some(off), Some(cnt)) = (alpha_offset, alpha_count)
        && !(off == 0 && cnt == 0)
    {
        let off = usize_from_u32(off);
        let cnt = usize_from_u32(cnt);
        let len = if cnt == bytes.len() && off > 0 && off < cnt {
            cnt - off
        } else {
            cnt
        };
        if let Some(cs) = checked_annex_a_slice(bytes, off, len) {
            validate_codestream_tiles(cs, limits)?;
        }
    }
    Ok(())
}

fn checked_annex_a_slice(bytes: &[u8], offset: usize, length: usize) -> Option<&[u8]> {
    if let Some(end) = offset.checked_add(length)
        && end <= bytes.len()
    {
        return Some(&bytes[offset..end]);
    }
    // Mirror `jxr-native`'s odd-length even-rounded Annex-A codestream tolerance.
    if length.is_multiple_of(2)
        && bytes
            .len()
            .checked_sub(offset)
            .and_then(|avail| avail.checked_add(1))
            == Some(length)
    {
        return Some(&bytes[offset..]);
    }
    None
}

fn validate_codestream_tiles(cs: &[u8], limits: DecodeLimits) -> Result<(), DecodeError> {
    if cs.len() < 12 || !cs.starts_with(b"WMPHOTO\0") {
        return Ok(());
    }
    // `RESERVED_B` must be 1; otherwise `jxr-native` rejects before allocating.
    if (cs[8] >> 4) != 1 {
        return Ok(());
    }
    let tiling = (cs[9] & 0x80) != 0;
    let frequency_mode = (cs[9] & 0x40) != 0;
    let index_table_present = (cs[9] & 0x04) != 0;
    let short_header = (cs[10] & 0x80) != 0;
    let windowing = (cs[10] & 0x20) != 0;

    let mut pos = 12_usize + if short_header { 4 } else { 8 };
    if pos > cs.len() {
        return Ok(());
    }

    let (columns_minus_one, rows_minus_one) = if tiling {
        let Some(tile_hdr) = cs.get(pos..pos + 3) else {
            return Ok(());
        };
        let cols = (usize::from(tile_hdr[0]) << 4) | (usize::from(tile_hdr[1]) >> 4);
        let rows = (usize::from(tile_hdr[1] & 0x0F) << 8) | usize::from(tile_hdr[2]);
        let tile_vec_bytes = cols
            .saturating_add(rows)
            .checked_mul(size_of::<u16>())
            .ok_or(DecodeError::SizeOverflow)?;
        if tile_vec_bytes > limits.memory_ceiling_bytes {
            return Err(DecodeError::DecoderMemoryLimit {
                limit: limits.memory_ceiling_bytes,
            });
        }
        pos += 3;
        let entry_bytes = if short_header { 1 } else { 2 };
        let tile_sizes_bytes = cols.saturating_add(rows).saturating_mul(entry_bytes);
        let Some(next) = pos.checked_add(tile_sizes_bytes) else {
            return Ok(());
        };
        if next > cs.len() {
            return Ok(());
        }
        pos = next;
        (cols, rows)
    } else {
        (0, 0)
    };

    if windowing {
        let Some(next) = pos.checked_add(3) else {
            return Ok(());
        };
        if next > cs.len() {
            return Ok(());
        }
        pos = next;
    }

    if !index_table_present {
        return Ok(());
    }

    // First byte of `IMAGE_PLANE_HEADER` is right after the byte-aligned `IMAGE_HEADER`.
    let Some(&plane_byte) = cs.get(pos) else {
        return Ok(());
    };
    let bands_per_tile = if frequency_mode {
        match plane_byte & 0x0F {
            0 => 4_usize, // All
            1 => 3,       // NoFlexbits
            2 => 2,       // NoHighPass
            3 => 1,       // DcOnly
            _ => return Ok(()),
        }
    } else {
        1
    };

    let tile_count = (columns_minus_one + 1)
        .checked_mul(rows_minus_one + 1)
        .ok_or(DecodeError::SizeOverflow)?;
    let entry_count = tile_count
        .checked_mul(bands_per_tile)
        .ok_or(DecodeError::SizeOverflow)?;

    // At least 1 byte of plane header + 2-byte `INDEX_TABLE_STARTCODE` + >=1 byte per VLW entry.
    let min_index_bytes = entry_count
        .checked_add(3)
        .ok_or(DecodeError::SizeOverflow)?;
    if min_index_bytes > cs.len().saturating_sub(pos) {
        return Err(invalid_jxr(
            "JPEG XR tile packet index table exceeds input bounds",
        ));
    }

    let table_alloc_bytes = entry_count
        .checked_mul(size_of::<u64>())
        .ok_or(DecodeError::SizeOverflow)?;
    if table_alloc_bytes > limits.memory_ceiling_bytes {
        return Err(DecodeError::DecoderMemoryLimit {
            limit: limits.memory_ceiling_bytes,
        });
    }
    Ok(())
}
