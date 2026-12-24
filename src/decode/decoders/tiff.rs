//! TIFF decoder backend powered by `tiff`, decoding the first IFD (page),
//! respecting `Tag::Orientation` and `Tag::ExtraSamples` (associated vs.
//! unassociated alpha), integer and float samples, grayscale, RGB(A), CMYK(A),
//! palette images, embedded ICC profiles (tag 34675), EXIF, and XMP (tag 700).

use std::io::Cursor;
use std::num::NonZeroUsize;

use moxcms::{ColorProfile, DataColorSpace};
use tiff::decoder::{BufferLayoutPreference, Decoder, DecodingResult, Limits};
use tiff::tags::{SampleFormat, Tag, Type};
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
// Conservative in-memory size of one parsed `tiff` IFD directory entry.
const IFD_ENTRY_MEM_BYTES: u64 = 32;

#[expect(clippy::too_many_lines)]
pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    // `tiff 0.11.3` has no limits-first constructor: `Decoder::new` eagerly
    // parses IFD 0 under default limits before `.with_limits()` runs.
    precheck_ifd0(bytes, limits)?;
    let mut decoder = Decoder::new(Cursor::new(bytes))
        .map_err(|error| tiff_error(error, limits))?
        .with_limits(tiff_limits(limits));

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
    let color_type = grayscale_alpha_layout(color_type, extra_samples.as_deref(), &mut decoder);
    let alpha_kind = if matches!(extra_samples.as_deref(), Some([1, ..])) {
        AlphaMode::Associated
    } else {
        AlphaMode::Straight
    };
    let meta_limit = limits.memory_ceiling_bytes.min(MAX_METADATA_BYTES);
    let icc = read_bounded_u8_tag(&mut decoder, Tag::Unknown(TAG_ICC_PROFILE), meta_limit);
    let xmp_limit = meta_limit.saturating_sub(icc.as_ref().map_or(0, Vec::len));
    let xmp = read_bounded_u8_tag(&mut decoder, Tag::Unknown(TAG_XMP), xmp_limit)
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
    let layout = decoder
        .image_buffer_layout()
        .map_err(|error| tiff_error(error, limits))?;
    let is_packed_gray = matches!(color_type, ColorType::Gray(1 | 2 | 4));
    if depth_bits < 8 && !is_packed_gray {
        return Err(unsupported_tiff(format!(
            "unsupported packed TIFF bit depth {depth_bits} for {color_type:?}"
        )));
    }
    if layout.planes > 1 && depth_bits < 8 {
        return Err(unsupported_tiff(format!(
            "unsupported planar sub-byte TIFF bit depth {depth_bits}"
        )));
    }
    if layout.planes > 1 && layout.planes != channels {
        return Err(unsupported_tiff(format!(
            "unsupported planar TIFF plane count {} for {channels} channels",
            layout.planes
        )));
    }

    let pixel_count = usize_from_u32(width)
        .checked_mul(usize_from_u32(height))
        .ok_or(DecodeError::SizeOverflow)?;
    let sample_count = pixel_count
        .checked_mul(channels)
        .ok_or(DecodeError::SizeOverflow)?;
    let sample_bytes = usize::from(depth_bits).div_ceil(8).max(1);
    let raw_decode_bytes = layout.complete_len;
    let is_palette = matches!(color_type, ColorType::Palette(_));
    let is_f32_conversion = matches!(
        (layout.sample_format, depth_bits),
        (SampleFormat::Uint, 32) | (SampleFormat::IEEEFP, 16 | 64)
    );
    // Planar interleaving and format conversion run sequentially; each holds
    // both its input and output buffer simultaneously.
    let interleave_extra = if layout.planes > 1 {
        sample_count
            .checked_mul(sample_bytes)
            .ok_or(DecodeError::SizeOverflow)?
    } else {
        0
    };
    let convert_extra = if is_palette {
        pixel_count
            .checked_mul(3)
            .and_then(|n| n.checked_mul(size_of::<u16>()))
            .ok_or(DecodeError::SizeOverflow)?
    } else if is_packed_gray {
        pixel_count
    } else if is_f32_conversion {
        sample_count
            .checked_mul(size_of::<f32>())
            .ok_or(DecodeError::SizeOverflow)?
    } else {
        0
    };
    let estimated_decode_bytes = raw_decode_bytes
        .checked_add(interleave_extra.max(convert_extra))
        .ok_or(DecodeError::SizeOverflow)?;
    validate_image_memory(
        out_w,
        out_h,
        alpha.stored_channels(),
        u64_from_usize(estimated_decode_bytes),
        limits,
        maximum_retained_bytes,
    )?;

    let palette = if is_palette {
        Some(
            decoder
                .get_tag_u16_vec(Tag::ColorMap)
                .map_err(|error| tiff_error(error, limits))?,
        )
    } else {
        None
    };

    let mut result = DecodingResult::U8(Vec::new());
    let actual_layout = decoder
        .read_image_to_buffer(&mut result)
        .map_err(|error| tiff_error(error, limits))?;
    if result.as_buffer(0).as_bytes().len() < actual_layout.complete_len {
        return Err(DecodeError::DecoderMemoryLimit {
            limit: limits.memory_ceiling_bytes,
        });
    }
    if actual_layout.planes > 1 {
        if actual_layout.planes != channels {
            return Err(unsupported_tiff(format!(
                "unsupported planar TIFF plane count {} for {channels} channels",
                actual_layout.planes
            )));
        }
        result = interleave_decoding_result(result, &actual_layout, width, height, channels)?;
    }

    let (pixels, is_float) = if let Some(color_map) = palette {
        (expand_palette(&result, &color_map, width, height)?, false)
    } else if is_packed_gray {
        (
            unpack_subbyte_gray(&result, &actual_layout, width, height, depth_bits)?,
            false,
        )
    } else {
        convert_decoding_result(result, channels, limits)?
    };

    let color = resolve_tiff_color(icc, is_cmyk, is_float);
    let linear_unit = is_float
        .then_some(LinearUnit {
            nits: HDR_REFERENCE_WHITE_NITS,
            assumed: true,
        })
        .filter(|_| !matches!(color, ColorSpec::Icc(_)));

    Ok(RawImage {
        svg: None,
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

// The TIFF decoder reports two-sample gray as Multiband even with explicit alpha.
fn grayscale_alpha_layout(
    color: ColorType,
    extra: Option<&[u32]>,
    decoder: &mut Decoder<Cursor<&[u8]>>,
) -> ColorType {
    if let ColorType::Multiband {
        bit_depth,
        num_samples: 2,
    } = color
        && matches!(extra, Some([1 | 2]))
        && matches!(
            decoder.get_tag_u32(Tag::PhotometricInterpretation),
            Ok(0 | 1)
        )
    {
        ColorType::GrayA(bit_depth)
    } else {
        color
    }
}

fn tiff_limits(limits: DecodeLimits) -> Limits {
    let mut tiff = Limits::default();
    tiff.decoding_buffer_size = limits.memory_ceiling_bytes;
    tiff.ifd_value_size = limits.memory_ceiling_bytes.min(MAX_METADATA_BYTES);
    tiff.intermediate_buffer_size = limits.memory_ceiling_bytes;
    tiff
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

fn precheck_ifd0(bytes: &[u8], limits: DecodeLimits) -> Result<(), DecodeError> {
    let le = match bytes.get(0..2) {
        Some(b"II") => true,
        Some(b"MM") => false,
        // Let `Decoder::new` produce its standard format error.
        _ => return Ok(()),
    };
    let Some(magic) = read_u16(bytes, 2, le) else {
        return Ok(());
    };
    let (bigtiff, ifd_offset) = match magic {
        42 => {
            let Some(off) = read_u32(bytes, 4, le) else {
                return Ok(());
            };
            (false, u64::from(off))
        }
        43 => {
            if read_u16(bytes, 4, le) != Some(8) || read_u16(bytes, 6, le) != Some(0) {
                return Ok(());
            }
            let Some(off) = read_u64(bytes, 8, le) else {
                return Ok(());
            };
            (true, off)
        }
        _ => return Ok(()),
    };
    let Ok(offset) = usize::try_from(ifd_offset) else {
        return Ok(());
    };
    let (entry_count, entries_start, raw_entry_bytes) = if bigtiff {
        let Some(count) = read_u64(bytes, offset, le) else {
            return Ok(());
        };
        let Some(start) = offset.checked_add(8) else {
            return Ok(());
        };
        (count, start, 20_usize)
    } else {
        let Some(count) = read_u16(bytes, offset, le) else {
            return Ok(());
        };
        let Some(start) = offset.checked_add(2) else {
            return Ok(());
        };
        (u64::from(count), start, 12_usize)
    };

    let ceiling = u64_from_usize(limits.memory_ceiling_bytes);
    let over_limit = || DecodeError::DecoderMemoryLimit {
        limit: limits.memory_ceiling_bytes,
    };
    let mut total_mem = entry_count
        .checked_mul(IFD_ENTRY_MEM_BYTES)
        .ok_or_else(over_limit)?;
    if total_mem > ceiling {
        return Err(over_limit());
    }

    let Ok(count_usize) = usize::try_from(entry_count) else {
        return Err(over_limit());
    };
    let Some(table_bytes) = count_usize.checked_mul(raw_entry_bytes) else {
        return Ok(());
    };
    let Some(table) = entries_start
        .checked_add(table_bytes)
        .and_then(|end| bytes.get(entries_start..end))
    else {
        return Ok(());
    };

    for entry in table.chunks_exact(raw_entry_bytes) {
        let tag = read_u16(entry, 0, le).unwrap_or(0);
        let field_type = read_u16(entry, 2, le).unwrap_or(0);
        let count = if bigtiff {
            read_u64(entry, 4, le).unwrap_or(0)
        } else {
            u64::from(read_u32(entry, 4, le).unwrap_or(0))
        };
        // Tags eagerly materialized into `Vec`s by `tiff`'s `Image::from_reader`.
        let elem_bytes = match tag {
            // StripOffsets, StripByteCounts, TileOffsets, TileByteCounts -> `Vec<u64>`.
            273 | 279 | 324 | 325 => raw_type_byte_size(field_type).max(8),
            // BitsPerSample, ExtraSamples, SampleFormat, JPEGTables, ChromaSubsampling.
            258 | 338 | 339 | 347 | 530 => raw_type_byte_size(field_type),
            _ => 0,
        };
        if elem_bytes > 0 {
            let tag_bytes = count.checked_mul(elem_bytes).ok_or_else(over_limit)?;
            total_mem = total_mem.checked_add(tag_bytes).ok_or_else(over_limit)?;
            if total_mem > ceiling {
                return Err(over_limit());
            }
        }
    }
    Ok(())
}

fn read_u16(bytes: &[u8], offset: usize, le: bool) -> Option<u16> {
    let slice: [u8; 2] = bytes.get(offset..offset.checked_add(2)?)?.try_into().ok()?;
    Some(if le {
        u16::from_le_bytes(slice)
    } else {
        u16::from_be_bytes(slice)
    })
}

fn read_u32(bytes: &[u8], offset: usize, le: bool) -> Option<u32> {
    let slice: [u8; 4] = bytes.get(offset..offset.checked_add(4)?)?.try_into().ok()?;
    Some(if le {
        u32::from_le_bytes(slice)
    } else {
        u32::from_be_bytes(slice)
    })
}

fn read_u64(bytes: &[u8], offset: usize, le: bool) -> Option<u64> {
    let slice: [u8; 8] = bytes.get(offset..offset.checked_add(8)?)?.try_into().ok()?;
    Some(if le {
        u64::from_le_bytes(slice)
    } else {
        u64::from_be_bytes(slice)
    })
}

const fn raw_type_byte_size(field_type: u16) -> u64 {
    match field_type {
        1 | 2 | 6 | 7 => 1,
        3 | 8 => 2,
        4 | 9 | 11 | 13 => 4,
        5 | 10 | 12 | 16..=18 => 8,
        _ => 0,
    }
}

const fn tiff_type_byte_size(field_type: Type) -> Option<u64> {
    match field_type {
        Type::BYTE | Type::ASCII | Type::SBYTE | Type::UNDEFINED => Some(1),
        Type::SHORT | Type::SSHORT => Some(2),
        Type::LONG | Type::SLONG | Type::FLOAT | Type::IFD => Some(4),
        Type::RATIONAL
        | Type::SRATIONAL
        | Type::DOUBLE
        | Type::LONG8
        | Type::SLONG8
        | Type::IFD8 => Some(8),
        _ => None,
    }
}

fn read_bounded_u8_tag(
    decoder: &mut Decoder<Cursor<&[u8]>>,
    tag: Tag,
    max_bytes: usize,
) -> Option<Vec<u8>> {
    // `tiff 0.11.3` validates tag value reads against `decoding_buffer_size`
    // rather than `ifd_value_size`, so check field type and byte length first.
    let entry = decoder.image_ifd().find_entry(tag)?;
    let field_type = entry.field_type();
    if !matches!(field_type, Type::BYTE | Type::UNDEFINED | Type::ASCII) {
        return None;
    }
    let byte_len = entry
        .count()
        .checked_mul(tiff_type_byte_size(field_type)?)?;
    if byte_len > u64_from_usize(max_bytes) {
        return None;
    }
    decoder.get_tag_u8_vec(tag).ok()
}

fn interleave_decoding_result(
    result: DecodingResult,
    layout: &BufferLayoutPreference,
    width: u32,
    height: u32,
    planes: usize,
) -> Result<DecodingResult, DecodeError> {
    let w = usize_from_u32(width);
    let h = usize_from_u32(height);
    let plane_stride_bytes = layout.plane_stride.map_or(layout.len, NonZeroUsize::get);
    let row_stride_bytes = layout.row_stride.map(NonZeroUsize::get);
    match result {
        DecodingResult::U8(src) => Ok(DecodingResult::U8(interleave_planes(
            &src,
            plane_stride_bytes,
            row_stride_bytes,
            w,
            h,
            planes,
        )?)),
        DecodingResult::U16(src) => Ok(DecodingResult::U16(interleave_planes(
            &src,
            plane_stride_bytes,
            row_stride_bytes,
            w,
            h,
            planes,
        )?)),
        DecodingResult::U32(src) => Ok(DecodingResult::U32(interleave_planes(
            &src,
            plane_stride_bytes,
            row_stride_bytes,
            w,
            h,
            planes,
        )?)),
        DecodingResult::F16(src) => Ok(DecodingResult::F16(interleave_planes(
            &src,
            plane_stride_bytes,
            row_stride_bytes,
            w,
            h,
            planes,
        )?)),
        DecodingResult::F32(src) => Ok(DecodingResult::F32(interleave_planes(
            &src,
            plane_stride_bytes,
            row_stride_bytes,
            w,
            h,
            planes,
        )?)),
        DecodingResult::F64(src) => Ok(DecodingResult::F64(interleave_planes(
            &src,
            plane_stride_bytes,
            row_stride_bytes,
            w,
            h,
            planes,
        )?)),
        _ => Err(unsupported_tiff("unsupported planar TIFF sample format")),
    }
}

fn interleave_planes<T: Copy + Default + Send>(
    src: &[T],
    plane_stride_bytes: usize,
    row_stride_bytes: Option<usize>,
    width: usize,
    height: usize,
    planes: usize,
) -> Result<Vec<T>, DecodeError> {
    let elem = size_of::<T>();
    if !plane_stride_bytes.is_multiple_of(elem) {
        return Err(invalid_tiff("unaligned planar TIFF plane stride"));
    }
    let plane_stride = plane_stride_bytes / elem;
    let row_stride = match row_stride_bytes {
        Some(bytes) => {
            if !bytes.is_multiple_of(elem) {
                return Err(invalid_tiff("unaligned planar TIFF row stride"));
            }
            bytes / elem
        }
        None => width,
    };
    if row_stride < width || plane_stride < row_stride.saturating_mul(height) {
        return Err(invalid_tiff("invalid planar TIFF stride"));
    }
    let total_samples = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(planes))
        .ok_or(DecodeError::SizeOverflow)?;
    let mut dst = allocate_vec::<T>(total_samples, false)?;
    for plane in 0..planes {
        let plane_base = plane
            .checked_mul(plane_stride)
            .ok_or(DecodeError::SizeOverflow)?;
        for y in 0..height {
            let row_base = plane_base
                .checked_add(y * row_stride)
                .ok_or(DecodeError::SizeOverflow)?;
            let src_row = src
                .get(row_base..row_base + width)
                .ok_or_else(|| invalid_tiff("truncated planar TIFF plane data"))?;
            let dst_row_base = y * width * planes + plane;
            for (x, &sample) in src_row.iter().enumerate() {
                dst[dst_row_base + x * planes] = sample;
            }
        }
    }
    Ok(dst)
}

fn unpack_subbyte_gray(
    result: &DecodingResult,
    layout: &BufferLayoutPreference,
    width: u32,
    height: u32,
    bits: u8,
) -> Result<PixelData, DecodeError> {
    let DecodingResult::U8(packed) = result else {
        return Err(unsupported_tiff(
            "unsupported sample format for packed grayscale TIFF",
        ));
    };
    let w = usize_from_u32(width);
    let h = usize_from_u32(height);
    let bits_usize = usize::from(bits);
    let min_row_bytes = w
        .checked_mul(bits_usize)
        .ok_or(DecodeError::SizeOverflow)?
        .div_ceil(8);
    let row_stride = layout
        .row_stride
        .map_or(min_row_bytes, NonZeroUsize::get)
        .max(min_row_bytes);
    let pixel_count = w.checked_mul(h).ok_or(DecodeError::SizeOverflow)?;
    let mut samples = allocate_vec::<u8>(pixel_count, false)?;
    let pixels_per_byte = 8 / bits_usize;
    let mask = (1_u8 << bits) - 1;
    let scale = match bits {
        1 => 255_u8,
        2 => 85_u8,
        4 => 17_u8,
        _ => return Err(unsupported_tiff("unsupported packed grayscale TIFF depth")),
    };
    for y in 0..h {
        let row_start = y.checked_mul(row_stride).ok_or(DecodeError::SizeOverflow)?;
        let src_row = packed
            .get(row_start..row_start + min_row_bytes)
            .ok_or_else(|| invalid_tiff("truncated packed grayscale TIFF scanline"))?;
        let dst_row = &mut samples[y * w..(y + 1) * w];
        for (x, dst) in dst_row.iter_mut().enumerate() {
            let byte = src_row[x / pixels_per_byte];
            let shift = 8 - bits_usize * ((x % pixels_per_byte) + 1);
            *dst = ((byte >> shift) & mask) * scale;
        }
    }
    Ok(PixelData::U8 {
        samples,
        channels: 1,
    })
}

fn check_dual_buffer_limit(
    raw_bytes: usize,
    converted_bytes: usize,
    limits: DecodeLimits,
) -> Result<(), DecodeError> {
    let required = raw_bytes
        .checked_add(converted_bytes)
        .ok_or(DecodeError::SizeOverflow)?;
    if required > limits.memory_ceiling_bytes {
        return Err(DecodeError::OutputMemoryLimit {
            required: u64_from_usize(required),
            limit: u64_from_usize(limits.memory_ceiling_bytes),
        });
    }
    Ok(())
}

#[expect(clippy::cast_possible_truncation)]
fn convert_decoding_result(
    result: DecodingResult,
    channels: usize,
    limits: DecodeLimits,
) -> Result<(PixelData, bool), DecodeError> {
    match result {
        DecodingResult::U8(samples) => Ok((PixelData::U8 { samples, channels }, false)),
        DecodingResult::U16(samples) => Ok((PixelData::U16 { samples, channels }, false)),
        DecodingResult::U32(raw) => {
            check_dual_buffer_limit(
                raw.len().saturating_mul(size_of::<u32>()),
                raw.len().saturating_mul(size_of::<f32>()),
                limits,
            )?;
            let mut samples = allocate_vec::<f32>(raw.len(), false)?;
            for (dst, src) in samples.iter_mut().zip(raw) {
                *dst = (f64::from(src) / f64::from(u32::MAX)) as f32;
            }
            Ok((PixelData::F32 { samples, channels }, false))
        }
        DecodingResult::F16(raw) => {
            check_dual_buffer_limit(
                raw.len().saturating_mul(size_of::<u16>()),
                raw.len().saturating_mul(size_of::<f32>()),
                limits,
            )?;
            let mut samples = allocate_vec::<f32>(raw.len(), false)?;
            for (dst, src) in samples.iter_mut().zip(raw) {
                *dst = src.to_f32();
            }
            Ok((PixelData::F32 { samples, channels }, true))
        }
        DecodingResult::F32(samples) => Ok((PixelData::F32 { samples, channels }, true)),
        DecodingResult::F64(raw) => {
            check_dual_buffer_limit(
                raw.len().saturating_mul(size_of::<f64>()),
                raw.len().saturating_mul(size_of::<f32>()),
                limits,
            )?;
            let mut samples = allocate_vec::<f32>(raw.len(), false)?;
            for (dst, src) in samples.iter_mut().zip(raw) {
                *dst = src as f32;
            }
            Ok((PixelData::F32 { samples, channels }, true))
        }
        _ => Err(unsupported_tiff("unsupported TIFF sample format")),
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
        pixel_count
            .checked_mul(3)
            .ok_or(DecodeError::SizeOverflow)?,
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
            for (dst, &index) in samples
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(indices.iter())
            {
                lookup(usize::from(index), dst);
            }
        }
        DecodingResult::U16(indices) => {
            for (dst, &index) in samples
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(indices.iter())
            {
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

fn unsupported_tiff(message: impl Into<String>) -> DecodeError {
    DecodeError::Decoder(Box::new(std::io::Error::other(message.into())))
}

fn invalid_tiff(message: &'static str) -> DecodeError {
    DecodeError::Decoder(Box::new(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message,
    )))
}
