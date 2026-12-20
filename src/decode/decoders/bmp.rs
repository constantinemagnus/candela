//! Pure-Rust BMP (`.bmp`) and ICO DIB decoder backend.
//!
//! Handles `BITMAPCOREHEADER` (12-byte) through `BITMAPV5HEADER` (124-byte),
//! 1/4/8/16/24/32-bit depths, top-down and bottom-up row orders, `BI_RGB`,
//! `BI_RLE8`, `BI_RLE4`, `BI_BITFIELDS`, `BI_ALPHABITFIELDS`, and embedded V5
//! ICC profiles with strict pre-allocation `DecodeLimits` checks.

use std::io;
use std::ops::Range;

use super::pipeline::{
    AlphaMode, ColorSpec, Orientation, PixelData, RawImage, allocate_vec, stored_channels,
    validate_image_memory,
};
use crate::color::SourceIntensityTarget;
use crate::decode::{DecodeError, DecodeLimits};
use crate::units::{u64_from_usize, usize_from_u32};

const FILE_HEADER_LEN: usize = 14;
const BI_RGB: u32 = 0;
const BI_RLE8: u32 = 1;
const BI_RLE4: u32 = 2;
const BI_BITFIELDS: u32 = 3;
const BI_ALPHABITFIELDS: u32 = 6;
/// `LCS_PROFILE_EMBEDDED` (`"MBED"` in little-endian).
const LCS_PROFILE_EMBEDDED: u32 = 0x4D42_4544;

struct DibHeader {
    width: u32,
    height: u32,
    top_down: bool,
    bpp: u16,
    compression: u32,
    header_size: usize,
    colors_used: u32,
    masks: [u32; 4],
    has_explicit_alpha_mask: bool,
    palette_entry_size: usize,
    palette_offset: usize,
    icc_profile_range: Option<Range<usize>>,
}

#[derive(Clone, Copy)]
struct BitMask {
    mask: u32,
    shift: u32,
    max_val: u32,
}

impl BitMask {
    fn from_mask(mask: u32) -> Result<Self, DecodeError> {
        if mask == 0 {
            return Ok(Self {
                mask: 0,
                shift: 0,
                max_val: 0,
            });
        }
        let shift = mask.trailing_zeros();
        let max_val = mask >> shift;
        // BMP bitfield masks must be a single contiguous run of 1-bits.
        if (u64::from(max_val) & (u64::from(max_val) + 1)) != 0 {
            return Err(invalid_bmp("non-contiguous BMP bitfield mask"));
        }
        Ok(Self {
            mask,
            shift,
            max_val,
        })
    }

    #[inline]
    #[expect(clippy::cast_possible_truncation)] // Result is normalized into 0..=255.
    fn extract_u8(self, pixel: u32) -> u8 {
        if self.max_val == 0 {
            return 0;
        }
        let raw = (pixel & self.mask) >> self.shift;
        if self.max_val == 255 {
            raw as u8
        } else {
            ((u64::from(raw) * 255 + u64::from(self.max_val) / 2) / u64::from(self.max_val)) as u8
        }
    }
}

pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    if bytes.len() < FILE_HEADER_LEN || &bytes[0..2] != b"BM" {
        return Err(invalid_bmp("invalid BMP file signature"));
    }
    let pixel_offset = usize_from_u32(read_u32_le(bytes, 10)?);
    if pixel_offset < FILE_HEADER_LEN || pixel_offset > bytes.len() {
        return Err(invalid_bmp("BMP pixel data offset is out of bounds"));
    }

    let dib = &bytes[FILE_HEADER_LEN..];
    let header = parse_dib_header(dib, false, limits)?;
    let pixel_data = &bytes[pixel_offset..];
    let palette_end = pixel_offset.saturating_sub(FILE_HEADER_LEN).min(dib.len());
    let palette_bytes = dib.get(header.palette_offset..palette_end).unwrap_or(&[]);

    let decoded_bytes = rgba_byte_len(header.width, header.height)?;
    let icc_bytes = header
        .icc_profile_range
        .as_ref()
        .map_or(0_usize, Range::len);
    let extra_bytes = decoded_bytes
        .checked_add(icc_bytes)
        .ok_or(DecodeError::SizeOverflow)?;
    validate_image_memory(
        header.width,
        header.height,
        stored_channels(may_have_alpha(&header)),
        u64_from_usize(extra_bytes),
        limits,
        maximum_retained_bytes,
    )?;

    let mut rgba = allocate_vec::<u8>(decoded_bytes, false)?;
    let alpha_mode = decode_dib_pixels(&header, palette_bytes, pixel_data, &mut rgba, false)?;

    let color = if let Some(range) = header.icc_profile_range {
        let slice = dib
            .get(range)
            .ok_or_else(|| invalid_bmp("BMP ICC profile range out of bounds"))?;
        let mut icc = Vec::new();
        icc.try_reserve_exact(slice.len())
            .map_err(|source| DecodeError::ScratchAllocation {
                required: slice.len(),
                source,
            })?;
        icc.extend_from_slice(slice);
        ColorSpec::Icc(icc)
    } else {
        ColorSpec::srgb()
    };

    Ok(RawImage {
        svg: None,
        width: header.width,
        height: header.height,
        pixels: PixelData::U8 {
            samples: rgba,
            channels: 4,
        },
        alpha: alpha_mode,
        is_cmyk: false,
        orientation: Orientation::Identity,
        color,
        intensity_target: SourceIntensityTarget::REFERENCE_WHITE,
        linear_unit: None,
        exif: None,
        xmp: None,
        sanitize_non_finite: false,
        clamp_to_nominal_range: true,
        gain_map: None,
    })
}

/// Peeks the true `(width, height, bpp)` of an ICO-embedded DIB header without
/// allocating pixel buffers.
pub(super) fn peek_ico_dib_info(dib: &[u8]) -> Option<(u32, u32, u16)> {
    let header_size = usize_from_u32(read_u32_le(dib, 0).ok()?);
    if header_size < 40 || header_size > dib.len() {
        return None;
    }
    let raw_w = read_i32_le(dib, 4).ok()?;
    let raw_h = read_i32_le(dib, 8).ok()?;
    let bpp = read_u16_le(dib, 14).ok()?;
    if raw_w <= 0 || raw_h == 0 || raw_h == i32::MIN {
        return None;
    }
    let width = raw_w.unsigned_abs();
    let abs_h = raw_h.unsigned_abs();
    // ICO DIB headers double the height to account for XOR + AND masks.
    let height = if abs_h >= 2 && abs_h.is_multiple_of(2) {
        abs_h / 2
    } else {
        abs_h
    };
    Some((width, height, bpp))
}

/// Decodes an ICO-embedded DIB (XOR color bitmap + 1-bpp AND transparency mask).
pub(super) fn decode_ico_dib(
    dib: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    let header = parse_dib_header(dib, true, limits)?;
    let decoded_bytes = rgba_byte_len(header.width, header.height)?;
    // ICO entries always keep alpha, from the XOR bitmap or the AND mask.
    validate_image_memory(
        header.width,
        header.height,
        AlphaMode::Straight.stored_channels(),
        u64_from_usize(decoded_bytes),
        limits,
        maximum_retained_bytes,
    )?;

    let palette_entries = ico_palette_count(&header)?;
    let palette_len = palette_entries
        .checked_mul(header.palette_entry_size)
        .ok_or(DecodeError::SizeOverflow)?;
    let pixel_offset = header
        .palette_offset
        .checked_add(palette_len)
        .ok_or(DecodeError::SizeOverflow)?;
    if pixel_offset > dib.len() {
        return Err(invalid_bmp("ICO DIB palette exceeds entry bounds"));
    }
    let palette_bytes = &dib[header.palette_offset..pixel_offset];
    let pixel_and_mask = &dib[pixel_offset..];

    let mut rgba = allocate_vec::<u8>(decoded_bytes, false)?;
    let xor_alpha = decode_dib_pixels(&header, palette_bytes, pixel_and_mask, &mut rgba, true)?;

    // Apply the 1-bpp AND mask unless the 32-bit XOR bitmap already carries a
    // non-zero alpha channel.
    let has_xor_alpha = xor_alpha == AlphaMode::Straight;
    if !has_xor_alpha {
        for pixel in rgba.as_chunks_mut::<4>().0 {
            pixel[3] = 255;
        }
        let xor_row_bytes = aligned_row_bytes(header.width, header.bpp)?;
        let xor_size = xor_row_bytes
            .checked_mul(usize_from_u32(header.height))
            .ok_or(DecodeError::SizeOverflow)?;
        if let Some(and_mask) = pixel_and_mask.get(xor_size..) {
            apply_ico_and_mask(
                &mut rgba,
                header.width,
                header.height,
                header.top_down,
                and_mask,
            )?;
        }
    }

    Ok(RawImage {
        svg: None,
        width: header.width,
        height: header.height,
        pixels: PixelData::U8 {
            samples: rgba,
            channels: 4,
        },
        alpha: AlphaMode::Straight,
        is_cmyk: false,
        orientation: Orientation::Identity,
        color: ColorSpec::srgb(),
        intensity_target: SourceIntensityTarget::REFERENCE_WHITE,
        linear_unit: None,
        exif: None,
        xmp: None,
        sanitize_non_finite: false,
        clamp_to_nominal_range: true,
        gain_map: None,
    })
}

fn parse_dib_header(
    dib: &[u8],
    is_ico: bool,
    limits: DecodeLimits,
) -> Result<DibHeader, DecodeError> {
    if dib.len() < 12 {
        return Err(invalid_bmp("truncated BMP DIB header"));
    }
    let header_size = usize_from_u32(read_u32_le(dib, 0)?);
    if header_size > dib.len() {
        return Err(invalid_bmp("BMP DIB header exceeds file length"));
    }

    if header_size == 12 {
        let width = u32::from(read_u16_le(dib, 4)?);
        let raw_h = u32::from(read_u16_le(dib, 6)?);
        let height = if is_ico && raw_h >= 2 && raw_h.is_multiple_of(2) {
            raw_h / 2
        } else {
            raw_h
        };
        let bpp = read_u16_le(dib, 10)?;
        if width == 0 || height == 0 {
            return Err(invalid_bmp("BMP dimensions must be non-zero"));
        }
        return Ok(DibHeader {
            width,
            height,
            top_down: false,
            bpp,
            compression: BI_RGB,
            header_size,
            colors_used: 0,
            masks: default_masks(bpp),
            has_explicit_alpha_mask: false,
            palette_entry_size: 3,
            palette_offset: 12,
            icc_profile_range: None,
        });
    }

    if !matches!(header_size, 16 | 40 | 52 | 56 | 64 | 108 | 124) {
        return Err(invalid_bmp(&format!(
            "unsupported BMP DIB header size {header_size}"
        )));
    }

    let raw_w = read_i32_le(dib, 4)?;
    let raw_h = read_i32_le(dib, 8)?;
    if raw_w <= 0 || raw_h == 0 || raw_h == i32::MIN {
        return Err(invalid_bmp("invalid BMP dimensions"));
    }
    let width = raw_w.unsigned_abs();
    let abs_h = raw_h.unsigned_abs();
    let height = if is_ico && abs_h >= 2 && abs_h.is_multiple_of(2) {
        abs_h / 2
    } else {
        abs_h
    };
    let top_down = raw_h < 0;
    let bpp = read_u16_le(dib, 14)?;
    let compression = if header_size >= 20 {
        read_u32_le(dib, 16)?
    } else {
        BI_RGB
    };
    let colors_used = if header_size >= 36 {
        read_u32_le(dib, 32)?
    } else {
        0
    };

    let (masks, has_explicit_alpha_mask, palette_offset) =
        parse_dib_masks(dib, header_size, bpp, compression)?;
    let icc_profile_range = parse_dib_v5_icc_range(dib, header_size, is_ico, limits)?;

    Ok(DibHeader {
        width,
        height,
        top_down,
        bpp,
        compression,
        header_size,
        colors_used,
        masks,
        has_explicit_alpha_mask,
        palette_entry_size: 4,
        palette_offset,
        icc_profile_range,
    })
}

fn parse_dib_masks(
    dib: &[u8],
    header_size: usize,
    bpp: u16,
    compression: u32,
) -> Result<([u32; 4], bool, usize), DecodeError> {
    let mut masks = default_masks(bpp);
    let mut has_explicit_alpha_mask = false;
    let mut palette_offset = header_size;

    // Only Windows V2/V3/V4/V5 headers (52/56/108/124) embed bitfield masks at
    // offsets 40..56; 64-byte OS/2 BITMAPINFOHEADER2 stores unrelated metadata there.
    if matches!(header_size, 52 | 56 | 108 | 124) {
        let r = read_u32_le(dib, 40)?;
        let g = read_u32_le(dib, 44)?;
        let b = read_u32_le(dib, 48)?;
        let a = if header_size >= 56 {
            read_u32_le(dib, 52)?
        } else if header_size == 52 && compression == BI_ALPHABITFIELDS {
            if dib.len() < 56 {
                return Err(invalid_bmp("truncated BMP BI_ALPHABITFIELDS alpha mask"));
            }
            palette_offset = 56;
            read_u32_le(dib, 52)?
        } else {
            0
        };
        if compression != BI_RGB || [r, g, b] != [0, 0, 0] {
            masks[0] = r;
            masks[1] = g;
            masks[2] = b;
            masks[3] = a;
            has_explicit_alpha_mask = a != 0;
        } else if a != 0 {
            masks[3] = a;
            has_explicit_alpha_mask = true;
        }
    } else if header_size == 40 && compression == BI_BITFIELDS {
        if dib.len() < 52 {
            return Err(invalid_bmp("truncated BMP BI_BITFIELDS masks"));
        }
        masks[0] = read_u32_le(dib, 40)?;
        masks[1] = read_u32_le(dib, 44)?;
        masks[2] = read_u32_le(dib, 48)?;
        masks[3] = 0;
        palette_offset = 52;
    } else if header_size == 40 && compression == BI_ALPHABITFIELDS {
        if dib.len() < 56 {
            return Err(invalid_bmp("truncated BMP BI_ALPHABITFIELDS masks"));
        }
        masks[0] = read_u32_le(dib, 40)?;
        masks[1] = read_u32_le(dib, 44)?;
        masks[2] = read_u32_le(dib, 48)?;
        masks[3] = read_u32_le(dib, 52)?;
        has_explicit_alpha_mask = masks[3] != 0;
        palette_offset = 56;
    }

    Ok((masks, has_explicit_alpha_mask, palette_offset))
}

fn parse_dib_v5_icc_range(
    dib: &[u8],
    header_size: usize,
    is_ico: bool,
    limits: DecodeLimits,
) -> Result<Option<Range<usize>>, DecodeError> {
    if is_ico || header_size < 124 {
        return Ok(None);
    }
    let cs_type = read_u32_le(dib, 56)?;
    if cs_type != LCS_PROFILE_EMBEDDED {
        return Ok(None);
    }
    let offset = usize_from_u32(read_u32_le(dib, 112)?);
    let size = usize_from_u32(read_u32_le(dib, 116)?);
    if size == 0 || size > limits.memory_ceiling_bytes {
        return Ok(None);
    }
    Ok(offset
        .checked_add(size)
        .filter(|&end| end <= dib.len())
        .map(|end| offset..end))
}

fn default_masks(bpp: u16) -> [u32; 4] {
    match bpp {
        16 => [0x7C00, 0x03E0, 0x001F, 0],
        32 => [0x00FF_0000, 0x0000_FF00, 0x0000_00FF, 0xFF00_0000],
        _ => [0; 4],
    }
}

fn ico_palette_count(header: &DibHeader) -> Result<usize, DecodeError> {
    if header.bpp > 8 {
        return Ok(0);
    }
    let max_entries = 1_usize
        .checked_shl(u32::from(header.bpp))
        .ok_or_else(|| invalid_bmp("invalid BMP palette bit depth"))?;
    let used = usize_from_u32(header.colors_used);
    if used == 0 || used > max_entries {
        Ok(max_entries)
    } else {
        Ok(used)
    }
}

/// Whether the pixels can carry alpha, known before they are decoded. It is an
/// upper bound: 32-bit `BI_RGB` pixels only keep alpha when one is non-zero.
fn may_have_alpha(header: &DibHeader) -> bool {
    header.has_explicit_alpha_mask || (header.compression == BI_RGB && header.bpp == 32)
}

fn decode_dib_pixels(
    header: &DibHeader,
    palette_bytes: &[u8],
    pixel_data: &[u8],
    rgba: &mut [u8],
    is_ico: bool,
) -> Result<AlphaMode, DecodeError> {
    match header.compression {
        BI_RGB => match header.bpp {
            1 | 4 | 8 => {
                let palette = parse_palette(header, palette_bytes)?;
                decode_indexed(header, &palette, pixel_data, rgba)?;
                Ok(AlphaMode::Opaque)
            }
            16 => {
                let masks = build_bit_masks(header.masks)?;
                let has_alpha = header.has_explicit_alpha_mask;
                decode_16bpp(header, masks, has_alpha, pixel_data, rgba)?;
                Ok(if has_alpha {
                    AlphaMode::Straight
                } else {
                    AlphaMode::Opaque
                })
            }
            24 => {
                decode_24bpp(header, pixel_data, rgba)?;
                Ok(AlphaMode::Opaque)
            }
            32 => {
                let use_explicit_alpha = header.has_explicit_alpha_mask;
                let masks = if matches!(header.header_size, 52 | 56 | 108 | 124)
                    && header.masks[..3] != [0, 0, 0]
                {
                    build_bit_masks(header.masks)?
                } else {
                    build_bit_masks(default_masks(32))?
                };
                let any_nonzero_alpha =
                    decode_32bpp(header, masks, use_explicit_alpha, is_ico, pixel_data, rgba)?;
                if use_explicit_alpha || any_nonzero_alpha {
                    Ok(AlphaMode::Straight)
                } else {
                    for pixel in rgba.as_chunks_mut::<4>().0 {
                        pixel[3] = 255;
                    }
                    Ok(AlphaMode::Opaque)
                }
            }
            other => Err(invalid_bmp(&format!("unsupported BMP bit depth {other}"))),
        },
        BI_BITFIELDS | BI_ALPHABITFIELDS => match header.bpp {
            16 => {
                let masks = build_bit_masks(header.masks)?;
                let has_alpha = header.has_explicit_alpha_mask;
                decode_16bpp(header, masks, has_alpha, pixel_data, rgba)?;
                Ok(if has_alpha {
                    AlphaMode::Straight
                } else {
                    AlphaMode::Opaque
                })
            }
            32 => {
                let masks = build_bit_masks(header.masks)?;
                let has_alpha = header.has_explicit_alpha_mask;
                let _ = decode_32bpp(header, masks, has_alpha, false, pixel_data, rgba)?;
                Ok(if has_alpha {
                    AlphaMode::Straight
                } else {
                    AlphaMode::Opaque
                })
            }
            other => Err(invalid_bmp(&format!(
                "BI_BITFIELDS is only valid for 16-bit and 32-bit BMPs (got {other})"
            ))),
        },
        BI_RLE8 => {
            if header.bpp != 8 {
                return Err(invalid_bmp("BI_RLE8 requires 8-bit BMP"));
            }
            let palette = parse_palette(header, palette_bytes)?;
            decode_rle8(header, &palette, pixel_data, rgba)?;
            Ok(AlphaMode::Opaque)
        }
        BI_RLE4 => {
            if header.bpp != 4 {
                return Err(invalid_bmp("BI_RLE4 requires 4-bit BMP"));
            }
            let palette = parse_palette(header, palette_bytes)?;
            decode_rle4(header, &palette, pixel_data, rgba)?;
            Ok(AlphaMode::Opaque)
        }
        other => Err(invalid_bmp(&format!("unsupported BMP compression {other}"))),
    }
}

fn build_bit_masks(raw: [u32; 4]) -> Result<[BitMask; 4], DecodeError> {
    Ok([
        BitMask::from_mask(raw[0])?,
        BitMask::from_mask(raw[1])?,
        BitMask::from_mask(raw[2])?,
        BitMask::from_mask(raw[3])?,
    ])
}

fn parse_palette(header: &DibHeader, palette_bytes: &[u8]) -> Result<[[u8; 3]; 256], DecodeError> {
    let max_entries = 1_usize
        .checked_shl(u32::from(header.bpp))
        .ok_or_else(|| invalid_bmp("invalid BMP palette bit depth"))?;
    let declared = usize_from_u32(header.colors_used);
    let count = if declared == 0 {
        max_entries
    } else {
        declared.min(max_entries)
    };
    let mut palette = [[0_u8; 3]; 256];
    let available = palette_bytes.len() / header.palette_entry_size;
    let to_read = count.min(available);
    if to_read == 0 && header.bpp == 8 {
        // Grayscale 8-bit BMP without an explicit palette table.
        for (i, entry) in palette.iter_mut().enumerate() {
            #[expect(clippy::cast_possible_truncation)] // i is in 0..256.
            let v = i as u8;
            *entry = [v, v, v];
        }
        return Ok(palette);
    }
    for (idx, chunk) in palette_bytes
        .chunks_exact(header.palette_entry_size)
        .take(to_read)
        .enumerate()
    {
        palette[idx] = [chunk[2], chunk[1], chunk[0]];
    }
    Ok(palette)
}

fn decode_indexed(
    header: &DibHeader,
    palette: &[[u8; 3]; 256],
    pixel_data: &[u8],
    rgba: &mut [u8],
) -> Result<(), DecodeError> {
    let width = usize_from_u32(header.width);
    let height = usize_from_u32(header.height);
    let row_bytes = aligned_row_bytes(header.width, header.bpp)?;
    let required = row_bytes
        .checked_mul(height)
        .ok_or(DecodeError::SizeOverflow)?;
    if pixel_data.len() < required {
        return Err(invalid_bmp("truncated indexed BMP pixel data"));
    }

    for src_y in 0..height {
        let dst_y = if header.top_down {
            src_y
        } else {
            height - 1 - src_y
        };
        let src_row = &pixel_data[src_y * row_bytes..(src_y + 1) * row_bytes];
        let dst_row = &mut rgba[dst_y * width * 4..(dst_y + 1) * width * 4];
        match header.bpp {
            1 => {
                for x in 0..width {
                    let idx = usize::from((src_row[x / 8] >> (7 - (x % 8))) & 1);
                    let [r, g, b] = palette[idx];
                    let dst = x * 4;
                    dst_row[dst..dst + 4].copy_from_slice(&[r, g, b, 255]);
                }
            }
            4 => {
                for x in 0..width {
                    let byte = src_row[x / 2];
                    let idx = usize::from(if x % 2 == 0 { byte >> 4 } else { byte & 0x0F });
                    let [r, g, b] = palette[idx];
                    let dst = x * 4;
                    dst_row[dst..dst + 4].copy_from_slice(&[r, g, b, 255]);
                }
            }
            8 => {
                for (x, &idx) in src_row[..width].iter().enumerate() {
                    let [r, g, b] = palette[usize::from(idx)];
                    let dst = x * 4;
                    dst_row[dst..dst + 4].copy_from_slice(&[r, g, b, 255]);
                }
            }
            _ => unreachable!("indexed BMP only handles 1, 4, or 8 bpp"),
        }
    }
    Ok(())
}

fn decode_16bpp(
    header: &DibHeader,
    masks: [BitMask; 4],
    has_alpha: bool,
    pixel_data: &[u8],
    rgba: &mut [u8],
) -> Result<(), DecodeError> {
    let width = usize_from_u32(header.width);
    let height = usize_from_u32(header.height);
    let row_bytes = aligned_row_bytes(header.width, 16)?;
    let required = row_bytes
        .checked_mul(height)
        .ok_or(DecodeError::SizeOverflow)?;
    if pixel_data.len() < required {
        return Err(invalid_bmp("truncated 16-bit BMP pixel data"));
    }

    for src_y in 0..height {
        let dst_y = if header.top_down {
            src_y
        } else {
            height - 1 - src_y
        };
        let src_row = &pixel_data[src_y * row_bytes..src_y * row_bytes + width * 2];
        let dst_row = &mut rgba[dst_y * width * 4..(dst_y + 1) * width * 4];
        for (dst, &chunk) in dst_row
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src_row.as_chunks::<2>().0)
        {
            let word = u32::from(u16::from_le_bytes(chunk));
            dst[0] = masks[0].extract_u8(word);
            dst[1] = masks[1].extract_u8(word);
            dst[2] = masks[2].extract_u8(word);
            dst[3] = if has_alpha {
                masks[3].extract_u8(word)
            } else {
                255
            };
        }
    }
    Ok(())
}

fn decode_24bpp(header: &DibHeader, pixel_data: &[u8], rgba: &mut [u8]) -> Result<(), DecodeError> {
    let width = usize_from_u32(header.width);
    let height = usize_from_u32(header.height);
    let row_bytes = aligned_row_bytes(header.width, 24)?;
    let required = row_bytes
        .checked_mul(height)
        .ok_or(DecodeError::SizeOverflow)?;
    if pixel_data.len() < required {
        return Err(invalid_bmp("truncated 24-bit BMP pixel data"));
    }

    for src_y in 0..height {
        let dst_y = if header.top_down {
            src_y
        } else {
            height - 1 - src_y
        };
        let src_row = &pixel_data[src_y * row_bytes..src_y * row_bytes + width * 3];
        let dst_row = &mut rgba[dst_y * width * 4..(dst_y + 1) * width * 4];
        for (dst, &bgr) in dst_row
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src_row.as_chunks::<3>().0)
        {
            dst[0] = bgr[2];
            dst[1] = bgr[1];
            dst[2] = bgr[0];
            dst[3] = 255;
        }
    }
    Ok(())
}

fn decode_32bpp(
    header: &DibHeader,
    masks: [BitMask; 4],
    use_explicit_alpha: bool,
    is_ico: bool,
    pixel_data: &[u8],
    rgba: &mut [u8],
) -> Result<bool, DecodeError> {
    let width = usize_from_u32(header.width);
    let height = usize_from_u32(header.height);
    let row_bytes = aligned_row_bytes(header.width, 32)?;
    let required = row_bytes
        .checked_mul(height)
        .ok_or(DecodeError::SizeOverflow)?;
    if pixel_data.len() < required {
        return Err(invalid_bmp("truncated 32-bit BMP pixel data"));
    }

    let read_alpha = use_explicit_alpha || header.compression == BI_RGB || is_ico;
    let mut any_nonzero_alpha = false;
    for src_y in 0..height {
        let dst_y = if header.top_down {
            src_y
        } else {
            height - 1 - src_y
        };
        let src_row = &pixel_data[src_y * row_bytes..src_y * row_bytes + width * 4];
        let dst_row = &mut rgba[dst_y * width * 4..(dst_y + 1) * width * 4];
        for (dst, &chunk) in dst_row
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(src_row.as_chunks::<4>().0)
        {
            let word = u32::from_le_bytes(chunk);
            dst[0] = masks[0].extract_u8(word);
            dst[1] = masks[1].extract_u8(word);
            dst[2] = masks[2].extract_u8(word);
            let alpha = if read_alpha {
                masks[3].extract_u8(word)
            } else {
                255
            };
            if alpha != 0 {
                any_nonzero_alpha = true;
            }
            dst[3] = alpha;
        }
    }
    Ok(any_nonzero_alpha)
}

fn decode_rle8(
    header: &DibHeader,
    palette: &[[u8; 3]; 256],
    pixel_data: &[u8],
    rgba: &mut [u8],
) -> Result<(), DecodeError> {
    let width = usize_from_u32(header.width);
    let height = usize_from_u32(header.height);
    // Pre-fill opaque black so delta jumps leave defined opaque pixels.
    for pixel in rgba.as_chunks_mut::<4>().0 {
        pixel[3] = 255;
    }
    let mut pos = 0_usize;
    let mut col = 0_usize;
    let mut row = 0_usize;
    let mut terminated = false;

    while pos + 1 < pixel_data.len() {
        let count = usize::from(pixel_data[pos]);
        let second = pixel_data[pos + 1];
        pos += 2;
        if count > 0 {
            let rgb = palette[usize::from(second)];
            for _ in 0..count {
                if col < width && row < height {
                    let dst_y = if header.top_down {
                        row
                    } else {
                        height - 1 - row
                    };
                    let dst = (dst_y * width + col) * 4;
                    rgba[dst..dst + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                }
                col = col.saturating_add(1);
            }
        } else {
            match second {
                0 => {
                    // End of line.
                    col = 0;
                    row = row.saturating_add(1);
                }
                1 => {
                    // End of bitmap.
                    terminated = true;
                    break;
                }
                2 => {
                    // Delta escape.
                    if pos + 1 >= pixel_data.len() {
                        return Err(invalid_bmp("truncated RLE8 delta escape"));
                    }
                    col = col.saturating_add(usize::from(pixel_data[pos]));
                    row = row.saturating_add(usize::from(pixel_data[pos + 1]));
                    pos += 2;
                }
                literal_count => {
                    let run_len = usize::from(literal_count);
                    let padded = run_len + (run_len & 1);
                    if pos
                        .checked_add(padded)
                        .is_none_or(|end| end > pixel_data.len())
                    {
                        return Err(invalid_bmp("truncated RLE8 absolute run"));
                    }
                    for &idx in &pixel_data[pos..pos + run_len] {
                        if col < width && row < height {
                            let rgb = palette[usize::from(idx)];
                            let dst_y = if header.top_down {
                                row
                            } else {
                                height - 1 - row
                            };
                            let dst = (dst_y * width + col) * 4;
                            rgba[dst..dst + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                        }
                        col = col.saturating_add(1);
                    }
                    pos += padded;
                }
            }
        }
    }
    if !terminated {
        return Err(invalid_bmp("truncated RLE8 stream: missing end-of-bitmap"));
    }
    Ok(())
}

fn decode_rle4(
    header: &DibHeader,
    palette: &[[u8; 3]; 256],
    pixel_data: &[u8],
    rgba: &mut [u8],
) -> Result<(), DecodeError> {
    let width = usize_from_u32(header.width);
    let height = usize_from_u32(header.height);
    for pixel in rgba.as_chunks_mut::<4>().0 {
        pixel[3] = 255;
    }
    let mut pos = 0_usize;
    let mut col = 0_usize;
    let mut row = 0_usize;
    let mut terminated = false;

    while pos + 1 < pixel_data.len() {
        let count = usize::from(pixel_data[pos]);
        let second = pixel_data[pos + 1];
        pos += 2;
        if count > 0 {
            let hi = palette[usize::from(second >> 4)];
            let lo = palette[usize::from(second & 0x0F)];
            for i in 0..count {
                if col < width && row < height {
                    let rgb = if i % 2 == 0 { hi } else { lo };
                    let dst_y = if header.top_down {
                        row
                    } else {
                        height - 1 - row
                    };
                    let dst = (dst_y * width + col) * 4;
                    rgba[dst..dst + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                }
                col = col.saturating_add(1);
            }
        } else {
            match second {
                0 => {
                    col = 0;
                    row = row.saturating_add(1);
                }
                1 => {
                    terminated = true;
                    break;
                }
                2 => {
                    if pos + 1 >= pixel_data.len() {
                        return Err(invalid_bmp("truncated RLE4 delta escape"));
                    }
                    col = col.saturating_add(usize::from(pixel_data[pos]));
                    row = row.saturating_add(usize::from(pixel_data[pos + 1]));
                    pos += 2;
                }
                literal_count => {
                    let run_len = usize::from(literal_count);
                    let data_bytes = run_len.div_ceil(2);
                    let padded = data_bytes + (data_bytes & 1);
                    if pos
                        .checked_add(padded)
                        .is_none_or(|end| end > pixel_data.len())
                    {
                        return Err(invalid_bmp("truncated RLE4 absolute run"));
                    }
                    for i in 0..run_len {
                        let byte = pixel_data[pos + i / 2];
                        let nibble = if i % 2 == 0 { byte >> 4 } else { byte & 0x0F };
                        if col < width && row < height {
                            let rgb = palette[usize::from(nibble)];
                            let dst_y = if header.top_down {
                                row
                            } else {
                                height - 1 - row
                            };
                            let dst = (dst_y * width + col) * 4;
                            rgba[dst..dst + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
                        }
                        col = col.saturating_add(1);
                    }
                    pos += padded;
                }
            }
        }
    }
    if !terminated {
        return Err(invalid_bmp("truncated RLE4 stream: missing end-of-bitmap"));
    }
    Ok(())
}

fn apply_ico_and_mask(
    rgba: &mut [u8],
    width: u32,
    height: u32,
    top_down: bool,
    and_mask: &[u8],
) -> Result<(), DecodeError> {
    let w = usize_from_u32(width);
    let h = usize_from_u32(height);
    let mask_row_bytes = aligned_row_bytes(width, 1)?;
    let required = mask_row_bytes
        .checked_mul(h)
        .ok_or(DecodeError::SizeOverflow)?;
    if and_mask.len() < required {
        // Some legacy ICOs omit or truncate the trailing AND mask; keep opaque.
        return Ok(());
    }
    for src_y in 0..h {
        let dst_y = if top_down { src_y } else { h - 1 - src_y };
        let mask_row = &and_mask[src_y * mask_row_bytes..(src_y + 1) * mask_row_bytes];
        for x in 0..w {
            let transparent = (mask_row[x / 8] & (0x80 >> (x % 8))) != 0;
            if transparent {
                let dst = (dst_y * w + x) * 4;
                rgba[dst + 3] = 0;
            }
        }
    }
    Ok(())
}

fn aligned_row_bytes(width: u32, bpp: u16) -> Result<usize, DecodeError> {
    let bits = u64::from(width)
        .checked_mul(u64::from(bpp))
        .ok_or(DecodeError::SizeOverflow)?;
    let padded_dwords = bits.checked_add(31).ok_or(DecodeError::SizeOverflow)? / 32;
    let bytes = padded_dwords
        .checked_mul(4)
        .ok_or(DecodeError::SizeOverflow)?;
    usize::try_from(bytes).map_err(|_| DecodeError::SizeOverflow)
}

fn rgba_byte_len(width: u32, height: u32) -> Result<usize, DecodeError> {
    usize_from_u32(width)
        .checked_mul(usize_from_u32(height))
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(DecodeError::SizeOverflow)
}

fn read_u16_le(bytes: &[u8], offset: usize) -> Result<u16, DecodeError> {
    let slice = bytes
        .get(offset..offset + 2)
        .ok_or_else(|| invalid_bmp("unexpected end of BMP header"))?;
    Ok(u16::from_le_bytes([slice[0], slice[1]]))
}

fn read_u32_le(bytes: &[u8], offset: usize) -> Result<u32, DecodeError> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| invalid_bmp("unexpected end of BMP header"))?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn read_i32_le(bytes: &[u8], offset: usize) -> Result<i32, DecodeError> {
    let slice = bytes
        .get(offset..offset + 4)
        .ok_or_else(|| invalid_bmp("unexpected end of BMP header"))?;
    Ok(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn invalid_bmp(message: &str) -> DecodeError {
    DecodeError::Decoder(Box::new(io::Error::new(
        io::ErrorKind::InvalidData,
        message.to_owned(),
    )))
}
