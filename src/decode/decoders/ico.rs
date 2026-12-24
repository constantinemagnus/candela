//! Pure-Rust ICO (`.ico`) decoder backend.
//!
//! Selects the highest-resolution (and highest-bit-depth on ties) entry in the
//! icon directory. Embedded PNG entries delegate directly to `super::png`
//! (zero-copy slice borrow with full `DecodeLimits` and PNG color management),
//! while DIB entries decode via `super::bmp::decode_ico_dib` with AND-mask
//! transparency support.

use std::io;

use super::bmp;
use super::pipeline::{DecodeTarget, RawImage};
use super::png;
use crate::decode::{DecodeError, DecodeLimits};
use crate::units::usize_from_u32;

const ICON_DIR_LEN: usize = 6;
const ICON_ENTRY_LEN: usize = 16;
const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";

struct SelectedEntry<'a> {
    data: &'a [u8],
    is_png: bool,
    score: (u64, u16, u8),
}

pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    if bytes.len() < ICON_DIR_LEN {
        return Err(invalid_ico("truncated ICO header"));
    }
    let reserved = u16::from_le_bytes([bytes[0], bytes[1]]);
    let resource_type = u16::from_le_bytes([bytes[2], bytes[3]]);
    let count = usize::from(u16::from_le_bytes([bytes[4], bytes[5]]));
    if reserved != 0 || (resource_type != 1 && resource_type != 2) || count == 0 {
        return Err(invalid_ico("invalid ICO directory header"));
    }

    let dir_end = ICON_DIR_LEN
        .checked_add(
            count
                .checked_mul(ICON_ENTRY_LEN)
                .ok_or(DecodeError::SizeOverflow)?,
        )
        .ok_or(DecodeError::SizeOverflow)?;
    if dir_end > bytes.len() {
        return Err(invalid_ico("truncated ICO directory entries"));
    }

    let mut best: Option<SelectedEntry<'_>> = None;
    for index in 0..count {
        let entry_offset = ICON_DIR_LEN + index * ICON_ENTRY_LEN;
        let entry = &bytes[entry_offset..entry_offset + ICON_ENTRY_LEN];
        let dir_w = if entry[0] == 0 {
            256_u32
        } else {
            u32::from(entry[0])
        };
        let dir_h = if entry[1] == 0 {
            256_u32
        } else {
            u32::from(entry[1])
        };
        let dir_bpp = if resource_type == 1 {
            u16::from_le_bytes([entry[6], entry[7]])
        } else {
            0
        };
        let data_size = usize_from_u32(u32::from_le_bytes([
            entry[8], entry[9], entry[10], entry[11],
        ]));
        let data_offset = usize_from_u32(u32::from_le_bytes([
            entry[12], entry[13], entry[14], entry[15],
        ]));

        let Some(end) = data_offset.checked_add(data_size) else {
            continue;
        };
        let Some(data) = bytes.get(data_offset..end) else {
            continue;
        };
        if data.is_empty() {
            continue;
        }

        let is_png = data.starts_with(PNG_SIGNATURE);
        let (width, height, bpp) = if is_png {
            if let Some((w, h, png_bpp)) = peek_png_ihdr(data) {
                (w, h, dir_bpp.max(png_bpp))
            } else {
                (dir_w, dir_h, dir_bpp.max(32))
            }
        } else if let Some((w, h, dib_bpp)) = bmp::peek_ico_dib_info(data) {
            (w, h, if dir_bpp > 0 { dir_bpp } else { dib_bpp })
        } else {
            (dir_w, dir_h, dir_bpp)
        };

        let area = u64::from(width).saturating_mul(u64::from(height));
        let score = (area, bpp, u8::from(is_png));
        let replace = best.as_ref().is_none_or(|current| score > current.score);
        if replace {
            best = Some(SelectedEntry {
                data,
                is_png,
                score,
            });
        }
    }

    let selected = best.ok_or_else(|| invalid_ico("ICO contains no valid image entries"))?;
    if selected.is_png {
        let target = DecodeTarget::Image {
            maximum_retained_bytes,
        };
        png::decode(selected.data, limits, target)
    } else {
        bmp::decode_ico_dib(selected.data, limits, maximum_retained_bytes)
    }
}

fn peek_png_ihdr(data: &[u8]) -> Option<(u32, u32, u16)> {
    // 8-byte signature + 4-byte chunk length + 4-byte "IHDR" + 13-byte IHDR data.
    if data.len() < 29 || &data[12..16] != b"IHDR" {
        return None;
    }
    let width = u32::from_be_bytes([data[16], data[17], data[18], data[19]]);
    let height = u32::from_be_bytes([data[20], data[21], data[22], data[23]]);
    let bit_depth = u16::from(data[24]);
    let color_type = data[25];
    let channels: u16 = match color_type {
        0 | 3 => 1,
        2 => 3,
        4 => 2,
        _ => 4,
    };
    Some((width, height, bit_depth.saturating_mul(channels)))
}

fn invalid_ico(message: &str) -> DecodeError {
    DecodeError::Decoder(Box::new(io::Error::new(
        io::ErrorKind::InvalidData,
        message.to_owned(),
    )))
}
