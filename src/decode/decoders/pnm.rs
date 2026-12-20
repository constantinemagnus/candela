//! Zero-dependency Netpbm (`.pbm`, `.pgm`, `.ppm`, `.pam`) and Portable
//! `FloatMap` (`.pfm`) decoder backend.
//!
//! - `P1`/`P4` (PBM), `P2`/`P5` (PGM), `P3`/`P6` (PPM), `P7` (PAM): decoded as
//!   sRGB with strict pre-allocation `DecodeLimits` checks.
//! - `PF`/`Pf` (PFM): decoded as linear Rec.709 HDR (`SourceDynamicRange::Linear`),
//!   handling endianness from the scale sign (`< 0` little-endian, `> 0`
//!   big-endian) and flipping bottom-to-top rows to top-to-bottom order.

use std::io;

use super::pipeline::{
    AlphaMode, ColorSpec, Orientation, PixelData, RawImage, allocate_vec, validate_image_memory,
};
use crate::color::{HDR_REFERENCE_WHITE_NITS, SourceIntensityTarget};
use crate::decode::{DecodeError, DecodeLimits, LinearUnit};
use crate::units::{u64_from_usize, usize_from_u32};

pub(super) const MAX_HEADER_BYTES: usize = 64 * 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PnmProbe {
    Matched,
    /// The probe ended inside valid header whitespace/comments before reaching
    /// the first width token and has not yet hit `MAX_HEADER_BYTES`.
    Incomplete,
    Invalid,
}

/// Byte-level Netpbm/PFM header probe shared with format sniffing (never assumes UTF-8).
pub(super) fn probe_header(bytes: &[u8]) -> PnmProbe {
    if bytes.is_empty() {
        return PnmProbe::Invalid;
    }
    if bytes[0] != b'P' {
        return PnmProbe::Invalid;
    }
    if bytes.len() < 3 {
        return PnmProbe::Invalid;
    }
    let tag = bytes[1];
    let sep = bytes[2];
    match tag {
        b'7' => {
            // PAM header starts with `P7\n` or `P7\r\n`.
            if sep == b'\n' || (sep == b'\r' && bytes.get(3) == Some(&b'\n')) {
                PnmProbe::Matched
            } else {
                PnmProbe::Invalid
            }
        }
        b'1'..=b'6' | b'F' | b'f' => {
            let allow_comments = matches!(tag, b'1'..=b'6');
            if !(is_pnm_ws(sep) || (allow_comments && sep == b'#')) {
                return PnmProbe::Invalid;
            }
            // Verify the first header token after whitespace/comments starts with an ASCII digit
            // so arbitrary prose like `"P1 note"` is not misclassified as Netpbm.
            let mut cursor = HeaderCursor::new(bytes, 2);
            cursor.skip_ws_and_optional_comments(allow_comments);
            if cursor.pos < cursor.limit {
                if bytes[cursor.pos].is_ascii_digit() {
                    PnmProbe::Matched
                } else {
                    PnmProbe::Invalid
                }
            } else if bytes.len() < MAX_HEADER_BYTES {
                PnmProbe::Incomplete
            } else {
                PnmProbe::Invalid
            }
        }
        _ => PnmProbe::Invalid,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PnmMagic {
    P1,
    P2,
    P3,
    P4,
    P5,
    P6,
    P7,
    PfRgb,
    PfGray,
}

pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    if bytes.len() < 3 {
        return Err(invalid_pnm("truncated Netpbm/PFM header"));
    }
    let magic = match (&bytes[0..2], bytes[2]) {
        (b"P1", b) if is_pnm_ws(b) || b == b'#' => PnmMagic::P1,
        (b"P2", b) if is_pnm_ws(b) || b == b'#' => PnmMagic::P2,
        (b"P3", b) if is_pnm_ws(b) || b == b'#' => PnmMagic::P3,
        (b"P4", b) if is_pnm_ws(b) || b == b'#' => PnmMagic::P4,
        (b"P5", b) if is_pnm_ws(b) || b == b'#' => PnmMagic::P5,
        (b"P6", b) if is_pnm_ws(b) || b == b'#' => PnmMagic::P6,
        (b"P7", b) if is_pnm_ws(b) => PnmMagic::P7,
        (b"PF", b) if is_pnm_ws(b) => PnmMagic::PfRgb,
        (b"Pf", b) if is_pnm_ws(b) => PnmMagic::PfGray,
        _ => return Err(invalid_pnm("unrecognized Netpbm/PFM magic")),
    };

    match magic {
        PnmMagic::P7 => decode_pam(bytes, limits, maximum_retained_bytes),
        PnmMagic::PfRgb => decode_pfm(bytes, 3, limits, maximum_retained_bytes),
        PnmMagic::PfGray => decode_pfm(bytes, 1, limits, maximum_retained_bytes),
        _ => decode_classic_pnm(magic, bytes, limits, maximum_retained_bytes),
    }
}

fn decode_classic_pnm(
    magic: PnmMagic,
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    let mut cursor = HeaderCursor::new(bytes, 2);
    let width = cursor.next_u32()?;
    let height = cursor.next_u32()?;
    if width == 0 || height == 0 {
        return Err(invalid_pnm("Netpbm dimensions must be non-zero"));
    }
    let maxval = match magic {
        PnmMagic::P1 | PnmMagic::P4 => 1_u16,
        _ => {
            let v = cursor.next_u32()?;
            if v == 0 || v > 65_535 {
                return Err(invalid_pnm("Netpbm maxval must be in 1..=65535"));
            }
            u16::try_from(v).expect("maxval verified <= 65535")
        }
    };

    let channels: usize = match magic {
        PnmMagic::P1 | PnmMagic::P2 | PnmMagic::P4 | PnmMagic::P5 => 1,
        PnmMagic::P3 | PnmMagic::P6 => 3,
        _ => unreachable!(),
    };
    let is_u16 = maxval > 255;
    let sample_count = usize_from_u32(width)
        .checked_mul(usize_from_u32(height))
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or(DecodeError::SizeOverflow)?;
    let elem_bytes = if is_u16 { 2 } else { 1 };
    let decode_bytes = sample_count
        .checked_mul(elem_bytes)
        .ok_or(DecodeError::SizeOverflow)?;
    validate_image_memory(
        width,
        height,
        AlphaMode::Opaque.stored_channels(),
        u64_from_usize(decode_bytes),
        limits,
        maximum_retained_bytes,
    )?;

    let pixels = decode_classic_payload(
        magic,
        bytes,
        &mut cursor,
        width,
        height,
        channels,
        maxval,
        sample_count,
        decode_bytes,
    )?;

    Ok(RawImage {
        svg: None,
        width,
        height,
        pixels,
        alpha: AlphaMode::Opaque,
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

#[expect(clippy::too_many_arguments)]
fn decode_classic_payload(
    magic: PnmMagic,
    bytes: &[u8],
    cursor: &mut HeaderCursor<'_>,
    width: u32,
    height: u32,
    channels: usize,
    maxval: u16,
    sample_count: usize,
    decode_bytes: usize,
) -> Result<PixelData, DecodeError> {
    let is_u16 = maxval > 255;
    match magic {
        PnmMagic::P1 => {
            let mut out = allocate_vec::<u8>(sample_count, false)?;
            let mut pos = cursor.pos;
            for dst in &mut out {
                let bit = next_pbm_ascii_bit(bytes, &mut pos)?;
                // PBM: 0 = white (255), 1 = black (0).
                *dst = if bit == 0 { 255 } else { 0 };
            }
            Ok(PixelData::U8 {
                samples: out,
                channels: 1,
            })
        }
        PnmMagic::P4 => {
            let data = cursor.binary_payload(true)?;
            let w = usize_from_u32(width);
            let h = usize_from_u32(height);
            let row_bytes = w.div_ceil(8);
            let required = row_bytes.checked_mul(h).ok_or(DecodeError::SizeOverflow)?;
            if data.len() < required {
                return Err(invalid_pnm("truncated binary PBM payload"));
            }
            let mut out = allocate_vec::<u8>(sample_count, false)?;
            for y in 0..h {
                let row = &data[y * row_bytes..(y + 1) * row_bytes];
                for x in 0..w {
                    let is_black = (row[x / 8] & (0x80 >> (x % 8))) != 0;
                    out[y * w + x] = if is_black { 0 } else { 255 };
                }
            }
            Ok(PixelData::U8 {
                samples: out,
                channels: 1,
            })
        }
        PnmMagic::P2 | PnmMagic::P3 => {
            let mut pos = cursor.pos;
            if is_u16 {
                let mut out = allocate_vec::<u16>(sample_count, false)?;
                for dst in &mut out {
                    let v = next_ascii_u32(bytes, &mut pos)?;
                    *dst = scale_to_u16(v, maxval);
                }
                Ok(PixelData::U16 {
                    samples: out,
                    channels,
                })
            } else {
                let mut out = allocate_vec::<u8>(sample_count, false)?;
                for dst in &mut out {
                    let v = next_ascii_u32(bytes, &mut pos)?;
                    *dst = scale_to_u8(v, maxval);
                }
                Ok(PixelData::U8 {
                    samples: out,
                    channels,
                })
            }
        }
        PnmMagic::P5 | PnmMagic::P6 => {
            let data = cursor.binary_payload(true)?;
            if data.len() < decode_bytes {
                return Err(invalid_pnm("truncated binary Netpbm payload"));
            }
            decode_binary_samples(&data[..decode_bytes], sample_count, channels, maxval)
        }
        _ => unreachable!(),
    }
}

struct PamHeader {
    width: u32,
    height: u32,
    depth: usize,
    maxval: u16,
    alpha: AlphaMode,
    payload_offset: usize,
}

fn parse_pam_header(bytes: &[u8]) -> Result<PamHeader, DecodeError> {
    let mut width: Option<u32> = None;
    let mut height: Option<u32> = None;
    let mut depth: Option<usize> = None;
    let mut maxval: Option<u16> = None;
    let mut tupltype: Option<&[u8]> = None;

    let scan_end = bytes.len().min(MAX_HEADER_BYTES);
    let mut pos = 2_usize;
    while pos < scan_end && bytes[pos] != b'\n' {
        pos += 1;
    }
    if pos >= scan_end {
        return Err(invalid_pnm("truncated PAM header"));
    }
    pos += 1;

    let mut found_endhdr = false;
    while pos < scan_end {
        let line_start = pos;
        while pos < scan_end && bytes[pos] != b'\n' {
            pos += 1;
        }
        if pos >= scan_end {
            return Err(invalid_pnm("unterminated PAM header"));
        }
        let mut line = &bytes[line_start..pos];
        pos += 1;
        if let Some(stripped) = line.strip_suffix(b"\r") {
            line = stripped;
        }
        let line = trim_ascii(line);
        if line.is_empty() || line.starts_with(b"#") {
            continue;
        }
        if line == b"ENDHDR" {
            found_endhdr = true;
            break;
        }
        let Some(split_at) = line.iter().position(|&b| is_pnm_ws(b)) else {
            return Err(invalid_pnm("malformed PAM header field"));
        };
        let key = &line[..split_at];
        let val = trim_ascii(&line[split_at + 1..]);
        match key {
            b"WIDTH" => width = Some(parse_ascii_u32(val)?),
            b"HEIGHT" => height = Some(parse_ascii_u32(val)?),
            b"DEPTH" => depth = Some(usize_from_u32(parse_ascii_u32(val)?)),
            b"MAXVAL" => {
                let v = parse_ascii_u32(val)?;
                if v == 0 || v > 65_535 {
                    return Err(invalid_pnm("PAM MAXVAL must be in 1..=65535"));
                }
                maxval = Some(u16::try_from(v).expect("maxval verified <= 65535"));
            }
            b"TUPLTYPE" => tupltype = Some(val),
            _ => {}
        }
    }

    if !found_endhdr {
        return Err(invalid_pnm("missing PAM ENDHDR"));
    }

    let width = width
        .filter(|&w| w > 0)
        .ok_or_else(|| invalid_pnm("missing PAM WIDTH"))?;
    let height = height
        .filter(|&h| h > 0)
        .ok_or_else(|| invalid_pnm("missing PAM HEIGHT"))?;
    let depth = depth.ok_or_else(|| invalid_pnm("missing PAM DEPTH"))?;
    let maxval = maxval.ok_or_else(|| invalid_pnm("missing PAM MAXVAL"))?;
    let alpha = match (tupltype, depth) {
        (Some(b"BLACKANDWHITE" | b"GRAYSCALE"), 1) | (Some(b"RGB"), 3) | (None, 1 | 3) => {
            AlphaMode::Opaque
        }
        (Some(b"BLACKANDWHITE_ALPHA" | b"GRAYSCALE_ALPHA"), 2)
        | (Some(b"RGB_ALPHA"), 4)
        | (None, 2 | 4) => AlphaMode::Straight,
        _ => {
            return Err(invalid_pnm("unsupported PAM DEPTH/TUPLTYPE combination"));
        }
    };

    Ok(PamHeader {
        width,
        height,
        depth,
        maxval,
        alpha,
        payload_offset: pos,
    })
}

fn decode_pam(
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    let header = parse_pam_header(bytes)?;
    let sample_count = usize_from_u32(header.width)
        .checked_mul(usize_from_u32(header.height))
        .and_then(|pixels| pixels.checked_mul(header.depth))
        .ok_or(DecodeError::SizeOverflow)?;
    let elem_bytes = if header.maxval > 255 { 2 } else { 1 };
    let decode_bytes = sample_count
        .checked_mul(elem_bytes)
        .ok_or(DecodeError::SizeOverflow)?;
    validate_image_memory(
        header.width,
        header.height,
        header.alpha.stored_channels(),
        u64_from_usize(decode_bytes),
        limits,
        maximum_retained_bytes,
    )?;

    let end = header
        .payload_offset
        .checked_add(decode_bytes)
        .ok_or(DecodeError::SizeOverflow)?;
    let data = bytes
        .get(header.payload_offset..end)
        .ok_or_else(|| invalid_pnm("truncated PAM pixel payload"))?;
    let pixels = decode_binary_samples(data, sample_count, header.depth, header.maxval)?;

    Ok(RawImage {
        svg: None,
        width: header.width,
        height: header.height,
        pixels,
        alpha: header.alpha,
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

fn decode_pfm(
    bytes: &[u8],
    channels: usize,
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    let mut cursor = HeaderCursor::new(bytes, 2);
    let width = cursor.next_u32()?;
    let height = cursor.next_u32()?;
    if width == 0 || height == 0 {
        return Err(invalid_pnm("PFM dimensions must be non-zero"));
    }
    let scale_token = cursor.next_token()?;
    let scale_str =
        std::str::from_utf8(scale_token).map_err(|_| invalid_pnm("non-UTF-8 PFM scale token"))?;
    let scale: f32 = scale_str
        .parse()
        .map_err(|_| invalid_pnm("invalid PFM scale value"))?;
    if !scale.is_finite() || scale == 0.0 {
        return Err(invalid_pnm("PFM scale must be finite and non-zero"));
    }
    let little_endian = scale < 0.0;
    let scale_factor = scale.abs();

    let w = usize_from_u32(width);
    let h = usize_from_u32(height);
    let sample_count = w
        .checked_mul(h)
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or(DecodeError::SizeOverflow)?;
    let payload_bytes = sample_count
        .checked_mul(4)
        .ok_or(DecodeError::SizeOverflow)?;
    validate_image_memory(
        width,
        height,
        AlphaMode::Opaque.stored_channels(),
        u64_from_usize(payload_bytes),
        limits,
        maximum_retained_bytes,
    )?;

    let payload = cursor.binary_payload(false)?;
    if payload.len() < payload_bytes {
        return Err(invalid_pnm("truncated PFM float payload"));
    }

    let mut samples = allocate_vec::<f32>(sample_count, false)?;
    let row_floats = w * channels;
    let row_bytes = row_floats * 4;
    let apply_scale = (scale_factor - 1.0).abs() > 1.0e-6;

    // PFM stores scanlines bottom-to-top; flip vertically into top-to-bottom order.
    for src_y in 0..h {
        let dst_y = h - 1 - src_y;
        let src_row = &payload[src_y * row_bytes..(src_y + 1) * row_bytes];
        let dst_row = &mut samples[dst_y * row_floats..(dst_y + 1) * row_floats];
        for (dst, &raw) in dst_row.iter_mut().zip(src_row.as_chunks::<4>().0) {
            let value = if little_endian {
                f32::from_le_bytes(raw)
            } else {
                f32::from_be_bytes(raw)
            };
            *dst = if apply_scale {
                value * scale_factor
            } else {
                value
            };
        }
    }

    Ok(RawImage {
        svg: None,
        width,
        height,
        pixels: PixelData::F32 { samples, channels },
        alpha: AlphaMode::Opaque,
        is_cmyk: false,
        orientation: Orientation::Identity,
        color: ColorSpec::linear_rec709(),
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

fn decode_binary_samples(
    data: &[u8],
    sample_count: usize,
    channels: usize,
    maxval: u16,
) -> Result<PixelData, DecodeError> {
    if maxval > 255 {
        let mut out = allocate_vec::<u16>(sample_count, false)?;
        for (dst, &chunk) in out.iter_mut().zip(data.as_chunks::<2>().0) {
            let v = u16::from_be_bytes(chunk);
            *dst = if maxval == 65_535 {
                v
            } else {
                scale_to_u16(u32::from(v), maxval)
            };
        }
        Ok(PixelData::U16 {
            samples: out,
            channels,
        })
    } else {
        let mut out = allocate_vec::<u8>(sample_count, false)?;
        if maxval == 255 {
            out.copy_from_slice(&data[..sample_count]);
        } else {
            for (dst, &v) in out.iter_mut().zip(&data[..sample_count]) {
                *dst = scale_to_u8(u32::from(v), maxval);
            }
        }
        Ok(PixelData::U8 {
            samples: out,
            channels,
        })
    }
}

struct HeaderCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
    limit: usize,
}

impl<'a> HeaderCursor<'a> {
    fn new(bytes: &'a [u8], start: usize) -> Self {
        Self {
            bytes,
            pos: start,
            limit: bytes.len().min(MAX_HEADER_BYTES),
        }
    }

    fn skip_ws_and_comments(&mut self) {
        self.skip_ws_and_optional_comments(true);
    }

    fn skip_ws_and_optional_comments(&mut self, allow_comments: bool) {
        while self.pos < self.limit {
            let b = self.bytes[self.pos];
            if is_pnm_ws(b) {
                self.pos += 1;
            } else if allow_comments && b == b'#' {
                while self.pos < self.limit && self.bytes[self.pos] != b'\n' {
                    self.pos += 1;
                }
            } else {
                break;
            }
        }
    }

    fn next_token(&mut self) -> Result<&'a [u8], DecodeError> {
        self.skip_ws_and_comments();
        let start = self.pos;
        while self.pos < self.limit {
            let b = self.bytes[self.pos];
            if is_pnm_ws(b) || b == b'#' {
                break;
            }
            self.pos += 1;
        }
        if self.pos == start {
            return Err(invalid_pnm("unexpected end of Netpbm/PFM header"));
        }
        Ok(&self.bytes[start..self.pos])
    }

    fn next_u32(&mut self) -> Result<u32, DecodeError> {
        let token = self.next_token()?;
        parse_ascii_u32(token)
    }

    /// Consumes the single whitespace delimiter after the last header token
    /// (allowing `# ... \n` comments before the delimiter in Netpbm `P4`/`P5`/`P6`,
    /// and `\r\n` as a single line ending) and returns the binary payload.
    fn binary_payload(&mut self, allow_comments: bool) -> Result<&'a [u8], DecodeError> {
        if allow_comments && self.pos < self.limit && self.bytes[self.pos] == b'#' {
            while self.pos < self.limit && self.bytes[self.pos] != b'\n' {
                self.pos += 1;
            }
            if self.pos >= self.limit || self.bytes[self.pos] != b'\n' {
                return Err(invalid_pnm("unterminated comment before binary payload"));
            }
            self.pos += 1;
            return Ok(&self.bytes[self.pos..]);
        }
        if self.pos >= self.bytes.len() || !is_pnm_ws(self.bytes[self.pos]) {
            return Err(invalid_pnm(
                "missing whitespace separator before binary payload",
            ));
        }
        if self.bytes[self.pos] == b'\r' && self.bytes.get(self.pos + 1) == Some(&b'\n') {
            self.pos += 2;
        } else {
            self.pos += 1;
        }
        Ok(&self.bytes[self.pos..])
    }
}

fn next_pbm_ascii_bit(bytes: &[u8], pos: &mut usize) -> Result<u8, DecodeError> {
    while *pos < bytes.len() {
        let b = bytes[*pos];
        *pos += 1;
        match b {
            b'0' => return Ok(0),
            b'1' => return Ok(1),
            b'#' => {
                while *pos < bytes.len() && bytes[*pos] != b'\n' {
                    *pos += 1;
                }
            }
            w if is_pnm_ws(w) => {}
            _ => return Err(invalid_pnm("invalid character in ASCII PBM")),
        }
    }
    Err(invalid_pnm("truncated ASCII PBM pixel data"))
}

fn next_ascii_u32(bytes: &[u8], pos: &mut usize) -> Result<u32, DecodeError> {
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if is_pnm_ws(b) {
            *pos += 1;
        } else if b == b'#' {
            while *pos < bytes.len() && bytes[*pos] != b'\n' {
                *pos += 1;
            }
        } else {
            break;
        }
    }
    let start = *pos;
    let mut value = 0_u32;
    while *pos < bytes.len() && bytes[*pos].is_ascii_digit() {
        let digit = u32::from(bytes[*pos] - b'0');
        value = value
            .checked_mul(10)
            .and_then(|v| v.checked_add(digit))
            .ok_or_else(|| invalid_pnm("integer overflow in ASCII Netpbm sample"))?;
        *pos += 1;
    }
    if *pos == start {
        return Err(invalid_pnm("truncated or invalid ASCII Netpbm sample"));
    }
    Ok(value)
}

fn parse_ascii_u32(bytes: &[u8]) -> Result<u32, DecodeError> {
    if bytes.is_empty() || !bytes.iter().all(u8::is_ascii_digit) {
        return Err(invalid_pnm("invalid unsigned integer in Netpbm header"));
    }
    let mut value = 0_u32;
    for &b in bytes {
        value = value
            .checked_mul(10)
            .and_then(|v| v.checked_add(u32::from(b - b'0')))
            .ok_or_else(|| invalid_pnm("integer overflow in Netpbm header"))?;
    }
    Ok(value)
}

#[inline]
#[expect(clippy::cast_possible_truncation)] // Normalized into 0..=255.
fn scale_to_u8(value: u32, maxval: u16) -> u8 {
    let max = u32::from(maxval);
    let clamped = value.min(max);
    ((clamped * 255 + max / 2) / max) as u8
}

#[inline]
#[expect(clippy::cast_possible_truncation)] // Normalized into 0..=65535.
fn scale_to_u16(value: u32, maxval: u16) -> u16 {
    let max = u64::from(maxval);
    let clamped = u64::from(value).min(max);
    ((clamped * 65_535 + max / 2) / max) as u16
}

const fn is_pnm_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0B | 0x0C)
}

fn trim_ascii(mut slice: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = slice.split_first() {
        if is_pnm_ws(first) {
            slice = rest;
        } else {
            break;
        }
    }
    while let Some((&last, rest)) = slice.split_last() {
        if is_pnm_ws(last) {
            slice = rest;
        } else {
            break;
        }
    }
    slice
}

fn invalid_pnm(message: &str) -> DecodeError {
    DecodeError::Decoder(Box::new(io::Error::new(
        io::ErrorKind::InvalidData,
        message.to_owned(),
    )))
}
