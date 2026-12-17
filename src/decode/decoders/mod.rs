//! Multi-format image format detection and decoder dispatch.
//!
//! JPEG XL is forwarded directly to [`super::jxl`] with zero behavior change.
//! Non-JXL formats decode through focused backends and finalize through
//! [`pipeline::finalize`] into the same canonical linear BT.2020 RGBA16F
//! [`DecodedImage`] contract.

use std::collections::VecDeque;
use std::fs::{self, File, Metadata};
use std::io::{self, Read};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use super::{DecodeError, DecodeLimits, DecodeResult, ImageKey, Rendition};

pub use animation::{
    AnimationFrame, AnimationInfo, AnimationStream, LEGACY_FALLBACK_DELAY, LoopPolicy,
    MIN_FRAME_DELAY, can_path_animate, clamp_apng_delay, clamp_gif_delay_cs, clamp_jxl_delay_ms,
    clamp_webp_delay_ms,
};

mod animation;
mod avif;
mod bmp;
mod exr;
mod gain_map;
mod gif;
mod hdr;
#[cfg(feature = "heic")]
mod heic;
mod ico;
mod isobmff;
mod jpeg;
mod jxr;
mod pipeline;
mod png;
mod pnm;
mod qoi;
mod svg;
mod tiff;
mod webp;
mod yuv;

/// File extensions recognized for folder navigation, drag-and-drop, and the
/// file picker. Decoding itself dispatches by magic bytes first so misnamed
/// or extensionless files still open cleanly.
#[cfg(not(feature = "heic"))]
pub const SUPPORTED_EXTENSIONS: &[&str] = &[
    "jxl", "jpg", "jpeg", "png", "webp", "tif", "tiff", "qoi", "exr", "hdr", "avif", "avis",
    "jxr", "wdp", "gif", "bmp", "ico", "svg", "svgz", "ppm", "pgm", "pbm", "pam", "pfm",
];

/// File extensions recognized for folder navigation, drag-and-drop, and the
/// file picker (including HEIC/HEIF when built with `--features heic`).
#[cfg(feature = "heic")]
pub const SUPPORTED_EXTENSIONS: &[&str] = &[
    "jxl", "jpg", "jpeg", "png", "webp", "tif", "tiff", "qoi", "exr", "hdr", "avif", "avis",
    "heic", "heif", "jxr", "wdp", "gif", "bmp", "ico", "svg", "svgz", "ppm", "pgm", "pbm", "pam",
    "pfm",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ImageFormat {
    Jxl,
    Jpeg,
    Png,
    WebP,
    Tiff,
    Qoi,
    OpenExr,
    RadianceHdr,
    Avif,
    Heic,
    Jxr,
    Gif,
    Bmp,
    Ico,
    Svg,
    Pnm,
}

/// Maximum number of leading header bytes inspected for non-ISOBMFF magic bytes.
const MAGIC_PROBE_BYTES: usize = 512;
/// Upper bound on `ftyp` box bytes read during header probing so large brand
/// lists cannot let HEIC hijack AVIF files.
const MAX_FTYP_PROBE_BYTES: usize = 1_024;

/// Identifies an image format from its leading bytes, with an optional path
/// extension fallback for edge cases.
pub(super) fn detect_format(header: &[u8], path_hint: Option<&Path>) -> Option<ImageFormat> {
    if let Some(format) = detect_magic(header) {
        return Some(format);
    }
    let extension = path_hint?.extension()?.to_str()?;
    detect_extension(extension)
}

fn detect_magic(bytes: &[u8]) -> Option<ImageFormat> {
    // JPEG XL: bare codestream (FF 0A) or ISOBMFF container signature box.
    if bytes.starts_with(&[0xFF, 0x0A])
        || bytes.starts_with(b"\0\0\0\x0cJXL \r\n\x87\n")
    {
        return Some(ImageFormat::Jxl);
    }
    // PNG: 8-byte signature.
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return Some(ImageFormat::Png);
    }
    // JPEG: SOI marker (FF D8 FF).
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Some(ImageFormat::Jpeg);
    }
    // WebP: RIFF....WEBP.
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Some(ImageFormat::WebP);
    }
    // TIFF / BigTIFF: II 42/43 or MM 42/43.
    if bytes.starts_with(b"II\x2a\x00")
        || bytes.starts_with(b"MM\x00\x2a")
        || bytes.starts_with(b"II\x2b\x00")
        || bytes.starts_with(b"MM\x00\x2b")
    {
        return Some(ImageFormat::Tiff);
    }
    // JPEG XR: Annex-A container (`II\xbc\x01`) or bare T.832 codestream (`WMPHOTO\0`).
    if bytes.starts_with(b"II\xbc\x01") || bytes.starts_with(b"WMPHOTO\0") {
        return Some(ImageFormat::Jxr);
    }
    // QOI: "qoif".
    if bytes.starts_with(b"qoif") {
        return Some(ImageFormat::Qoi);
    }
    // OpenEXR: 0x76 0x2f 0x31 0x01.
    if bytes.starts_with(&[0x76, 0x2F, 0x31, 0x01]) {
        return Some(ImageFormat::OpenExr);
    }
    // Radiance HDR: "#?RADIANCE" or "#?RGBE".
    if bytes.starts_with(b"#?RADIANCE") || bytes.starts_with(b"#?RGBE") {
        return Some(ImageFormat::RadianceHdr);
    }
    // GIF: GIF87a or GIF89a.
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return Some(ImageFormat::Gif);
    }
    // BMP: "BM" plus a valid DIB header size at offset 14.
    if looks_like_bmp(bytes) {
        return Some(ImageFormat::Bmp);
    }
    // ISOBMFF containers: AVIF always takes precedence over HEIC. Checked
    // before ICO because a 256-byte big-endian `ftyp` box starts with `00 00 01 00`.
    if let Some(kind) = isobmff::sniff_isobmff_brand(bytes) {
        return Some(match kind {
            isobmff::IsobmffKind::Avif => ImageFormat::Avif,
            isobmff::IsobmffKind::Heic => ImageFormat::Heic,
        });
    }
    // ICO: reserved = 0, type = 1, count >= 1, and at least one directory entry.
    if bytes.len() >= 22
        && bytes[0..4] == [0x00, 0x00, 0x01, 0x00]
        && u16::from_le_bytes([bytes[4], bytes[5]]) >= 1
    {
        return Some(ImageFormat::Ico);
    }
    // Gzipped SVG (`.svgz`): gzip magic with deflate method byte.
    if bytes.starts_with(&[0x1F, 0x8B, 0x08]) {
        return Some(ImageFormat::Svg);
    }
    // Text-based headers checked strictly last so binary formats are never misidentified.
    if looks_like_pnm(bytes) {
        return Some(ImageFormat::Pnm);
    }
    if looks_like_svg(bytes) {
        return Some(ImageFormat::Svg);
    }
    None
}

fn looks_like_bmp(bytes: &[u8]) -> bool {
    if bytes.len() < 18 || &bytes[0..2] != b"BM" {
        return false;
    }
    let dib_size = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
    matches!(dib_size, 12 | 16 | 40 | 52 | 56 | 64 | 108 | 124)
}

/// Byte-level Netpbm/PFM header sniffer (never assumes UTF-8).
fn looks_like_pnm(bytes: &[u8]) -> bool {
    if bytes.len() < 3 || bytes[0] != b'P' {
        return false;
    }
    let tag = bytes[1];
    let sep = bytes[2];
    match tag {
        b'7' => {
            // PAM header starts with `P7\n` or `P7\r\n`.
            sep == b'\n' || (sep == b'\r' && bytes.get(3) == Some(&b'\n'))
        }
        b'1'..=b'6' | b'F' | b'f' => {
            if !(is_ascii_ws(sep) || (matches!(tag, b'1'..=b'6') && sep == b'#')) {
                return false;
            }
            // Verify the first header token after whitespace/comments starts with an ASCII digit
            // so arbitrary prose like `"P1 note"` is not misclassified as Netpbm.
            let scan = &bytes[..bytes.len().min(MAGIC_PROBE_BYTES)];
            let mut pos = 2;
            while pos < scan.len() {
                let b = scan[pos];
                if is_ascii_ws(b) {
                    pos += 1;
                } else if b == b'#' && matches!(tag, b'1'..=b'6') {
                    while pos < scan.len() && scan[pos] != b'\n' {
                        pos += 1;
                    }
                } else {
                    return b.is_ascii_digit();
                }
            }
            false
        }
        _ => false,
    }
}

/// Byte-level SVG XML sniffer (never assumes UTF-8 and rejects binary control bytes).
fn looks_like_svg(bytes: &[u8]) -> bool {
    let probe = &bytes[..bytes.len().min(MAGIC_PROBE_BYTES)];
    let probe = probe.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(probe);
    // Reject NUL or non-whitespace ASCII control bytes so binary data never matches.
    if probe
        .iter()
        .any(|&b| b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r'))
    {
        return false;
    }
    let start = probe
        .iter()
        .position(|&b| !is_ascii_ws(b))
        .unwrap_or(probe.len());
    let trimmed = &probe[start..];
    if !trimmed.starts_with(b"<") {
        return false;
    }
    if starts_with_svg_tag(trimmed) {
        return true;
    }
    if starts_with_ignore_ascii_case(trimmed, b"<?xml")
        || trimmed.starts_with(b"<!--")
        || starts_with_ignore_ascii_case(trimmed, b"<!doctype")
    {
        for i in 0..trimmed.len() {
            if trimmed[i] == b'<' && starts_with_svg_tag(&trimmed[i..]) {
                return true;
            }
            if starts_with_ignore_ascii_case(&trimmed[i..], b"<!doctype")
                && contains_ignore_ascii_case(&trimmed[i..], b"svg")
            {
                return true;
            }
        }
    }
    false
}

fn starts_with_svg_tag(bytes: &[u8]) -> bool {
    if bytes.len() < 4 || !starts_with_ignore_ascii_case(bytes, b"<svg") {
        return false;
    }
    bytes
        .get(4)
        .is_none_or(|&next| is_ascii_ws(next) || next == b'>' || next == b'/')
}

fn starts_with_ignore_ascii_case(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.len() >= needle.len() && haystack[..needle.len()].eq_ignore_ascii_case(needle)
}

fn contains_ignore_ascii_case(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty()
        && haystack
            .windows(needle.len())
            .any(|window| window.eq_ignore_ascii_case(needle))
}

const fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0B | 0x0C)
}

fn detect_extension(extension: &str) -> Option<ImageFormat> {
    if extension.eq_ignore_ascii_case("jxl") {
        Some(ImageFormat::Jxl)
    } else if extension.eq_ignore_ascii_case("jpg") || extension.eq_ignore_ascii_case("jpeg") {
        Some(ImageFormat::Jpeg)
    } else if extension.eq_ignore_ascii_case("png") {
        Some(ImageFormat::Png)
    } else if extension.eq_ignore_ascii_case("webp") {
        Some(ImageFormat::WebP)
    } else if extension.eq_ignore_ascii_case("tif") || extension.eq_ignore_ascii_case("tiff") {
        Some(ImageFormat::Tiff)
    } else if extension.eq_ignore_ascii_case("qoi") {
        Some(ImageFormat::Qoi)
    } else if extension.eq_ignore_ascii_case("exr") {
        Some(ImageFormat::OpenExr)
    } else if extension.eq_ignore_ascii_case("hdr") {
        Some(ImageFormat::RadianceHdr)
    } else if extension.eq_ignore_ascii_case("avif") || extension.eq_ignore_ascii_case("avis") {
        Some(ImageFormat::Avif)
    } else if extension.eq_ignore_ascii_case("heic") || extension.eq_ignore_ascii_case("heif") {
        Some(ImageFormat::Heic)
    } else if extension.eq_ignore_ascii_case("jxr") || extension.eq_ignore_ascii_case("wdp") {
        Some(ImageFormat::Jxr)
    } else if extension.eq_ignore_ascii_case("gif") {
        Some(ImageFormat::Gif)
    } else if extension.eq_ignore_ascii_case("bmp") {
        Some(ImageFormat::Bmp)
    } else if extension.eq_ignore_ascii_case("ico") {
        Some(ImageFormat::Ico)
    } else if extension.eq_ignore_ascii_case("svg") || extension.eq_ignore_ascii_case("svgz") {
        Some(ImageFormat::Svg)
    } else if extension.eq_ignore_ascii_case("ppm")
        || extension.eq_ignore_ascii_case("pgm")
        || extension.eq_ignore_ascii_case("pbm")
        || extension.eq_ignore_ascii_case("pam")
        || extension.eq_ignore_ascii_case("pfm")
    {
        Some(ImageFormat::Pnm)
    } else {
        None
    }
}

/// Decodes a filesystem source within the supplied limits. Gain map files
/// decode as their HDR rendition.
///
/// # Errors
/// Returns a typed error for I/O, malformed input, unsupported content, or a
/// configured resource limit.
pub fn decode_file(path: &Path, limits: DecodeLimits) -> DecodeResult {
    let format = probe_file_format(path)?;
    if format == ImageFormat::Jxl {
        return super::jxl::decode_file(path, limits);
    }
    let bytes = read_file_bounded(path, limits)?;
    decode_non_jxl(format, &bytes, limits, None, &|| Rendition::Hdr)
}

/// Decodes an in-memory image source within the supplied limits. Gain map
/// files decode as their HDR rendition.
///
/// # Errors
/// Returns a typed error for malformed input, unsupported content, or a
/// configured resource limit.
pub fn decode_memory(bytes: &[u8], limits: DecodeLimits) -> DecodeResult {
    let format = detect_format(bytes, None).ok_or_else(unsupported_format_error)?;
    if format == ImageFormat::Jxl {
        return super::jxl::decode_memory(bytes, limits);
    }
    decode_non_jxl(format, bytes, limits, None, &|| Rendition::Hdr)
}

/// Decodes an in-memory image source as the requested rendition.
///
/// # Errors
/// Returns a typed error for malformed input, unsupported content, or a
/// configured resource limit.
pub fn decode_memory_with_rendition(
    bytes: &[u8],
    limits: DecodeLimits,
    rendition: Rendition,
) -> DecodeResult {
    let format = detect_format(bytes, None).ok_or_else(unsupported_format_error)?;
    if format == ImageFormat::Jxl {
        return super::jxl::decode_memory_with_rendition(bytes, limits, rendition);
    }
    decode_non_jxl(format, bytes, limits, None, &|| rendition)
}

pub(super) fn decode_file_for_key(
    key: &ImageKey,
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
    rendition: &dyn Fn() -> Rendition,
) -> DecodeResult {
    let mut file = open_file(&key.normalized_path)?;
    let metadata_error = |source| DecodeError::SourceMetadata {
        path: key.normalized_path.clone(),
        source,
    };
    verify_source_identity(key, &file.metadata().map_err(metadata_error)?)?;
    let header = read_header_bytes(&mut file, &key.normalized_path)?;
    let format = detect_format(&header, Some(&key.normalized_path))
        .ok_or_else(unsupported_format_error)?;
    if format == ImageFormat::Jxl {
        record_animatable_format(key, true);
        drop(file);
        return super::jxl::decode_file_for_key(key, limits, maximum_retained_bytes, rendition);
    }
    let mut bytes = read_remaining_bounded(file, header, &key.normalized_path, limits)?;
    let after = fs::metadata(&key.normalized_path).map_err(metadata_error)?;
    verify_source_identity(key, &after)?;
    let animatable = if format == ImageFormat::Avif {
        isobmff::has_moov_box(&bytes)
    } else {
        is_animatable_format(format)
    };
    record_animatable_format(key, animatable);
    let decoded = decode_non_jxl(format, &bytes, limits, maximum_retained_bytes, rendition);
    bytes.clear();
    decoded
}

fn decode_non_jxl(
    format: ImageFormat,
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
    rendition: &dyn Fn() -> Rendition,
) -> DecodeResult {
    let raw = match format {
        ImageFormat::Jxl => unreachable!("JXL is handled directly by super::jxl"),
        ImageFormat::Jpeg => jpeg::decode(bytes, limits, maximum_retained_bytes)?,
        ImageFormat::Png => png::decode(bytes, limits, maximum_retained_bytes)?,
        ImageFormat::WebP => webp::decode(bytes, limits, maximum_retained_bytes)?,
        ImageFormat::Tiff => tiff::decode(bytes, limits, maximum_retained_bytes)?,
        ImageFormat::Qoi => qoi::decode(bytes, limits, maximum_retained_bytes)?,
        ImageFormat::OpenExr => exr::decode(bytes, limits, maximum_retained_bytes)?,
        ImageFormat::RadianceHdr => hdr::decode(bytes, limits, maximum_retained_bytes)?,
        ImageFormat::Avif => avif::decode(bytes, limits, maximum_retained_bytes)?,
        #[cfg(feature = "heic")]
        ImageFormat::Heic => heic::decode(bytes, limits, maximum_retained_bytes)?,
        #[cfg(not(feature = "heic"))]
        ImageFormat::Heic => return Err(heic_feature_disabled_error()),
        ImageFormat::Jxr => jxr::decode(bytes, limits, maximum_retained_bytes)?,
        ImageFormat::Gif => gif::decode(bytes, limits, maximum_retained_bytes)?,
        ImageFormat::Bmp => bmp::decode(bytes, limits, maximum_retained_bytes)?,
        ImageFormat::Ico => ico::decode(bytes, limits, maximum_retained_bytes)?,
        ImageFormat::Svg => svg::decode(bytes, limits, maximum_retained_bytes)?,
        ImageFormat::Pnm => pnm::decode(bytes, limits, maximum_retained_bytes)?,
    };
    pipeline::finalize(raw, limits, maximum_retained_bytes, rendition)
}

fn probe_file_format(path: &Path) -> Result<ImageFormat, DecodeError> {
    let mut file = open_file(path)?;
    let header = read_header_bytes(&mut file, path)?;
    detect_format(&header, Some(path)).ok_or_else(unsupported_format_error)
}

/// Returns whether `path` is a readable regular file whose leading magic bytes
/// (or extension fallback) match a supported image format.
#[must_use]
pub fn is_supported_image_file(path: &Path) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    if !file.metadata().is_ok_and(|meta| meta.is_file()) {
        return false;
    }
    let Ok(header) = read_header_bytes(&mut file, path) else {
        return false;
    };
    detect_format(&header, Some(path)).is_some()
}

fn open_file(path: &Path) -> Result<File, DecodeError> {
    File::open(path).map_err(|source| DecodeError::Read {
        path: path.to_owned(),
        source,
    })
}

fn read_header_bytes(file: &mut File, path: &Path) -> Result<Vec<u8>, DecodeError> {
    let mut header = read_exact_or_eof(file, MAGIC_PROBE_BYTES, path)?;
    if header.len() >= 12 && &header[4..8] == b"ftyp" {
        let size32 = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        let declared = if size32 == 1 {
            if header.len() >= 16 {
                let large = u64::from_be_bytes(
                    header[8..16].try_into().expect("8-byte ISOBMFF largesize"),
                );
                usize::try_from(large).unwrap_or(MAX_FTYP_PROBE_BYTES)
            } else {
                MAGIC_PROBE_BYTES
            }
        } else if size32 == 0 {
            MAX_FTYP_PROBE_BYTES
        } else {
            size32 as usize
        };
        let target = declared.min(MAX_FTYP_PROBE_BYTES);
        if target > header.len() {
            let extra = read_exact_or_eof(file, target - header.len(), path)?;
            header.extend_from_slice(&extra);
        }
    }
    Ok(header)
}

fn read_exact_or_eof(file: &mut File, count: usize, path: &Path) -> Result<Vec<u8>, DecodeError> {
    let mut buf = vec![0_u8; count];
    let mut read = 0;
    while read < buf.len() {
        match file.read(&mut buf[read..]) {
            Ok(0) => break,
            Ok(n) => read += n,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(source) => {
                return Err(DecodeError::Read {
                    path: path.to_owned(),
                    source,
                });
            }
        }
    }
    buf.truncate(read);
    Ok(buf)
}

fn read_file_bounded(path: &Path, limits: DecodeLimits) -> Result<Vec<u8>, DecodeError> {
    let file = open_file(path)?;
    read_remaining_bounded(file, Vec::new(), path, limits)
}

fn read_remaining_bounded(
    mut file: File,
    mut buffer: Vec<u8>,
    path: &Path,
    limits: DecodeLimits,
) -> Result<Vec<u8>, DecodeError> {
    let max_bytes = limits.memory_ceiling_bytes;
    if let Ok(meta) = file.metadata() {
        let len = meta.len();
        if len > max_bytes as u64 {
            return Err(DecodeError::DecoderMemoryLimit { limit: max_bytes });
        }
        if let Ok(len_usize) = usize::try_from(len) {
            let additional = len_usize.saturating_sub(buffer.len());
            buffer
                .try_reserve(additional)
                .map_err(|source| DecodeError::ScratchAllocation {
                    required: len_usize,
                    source,
                })?;
        }
    }
    let mut chunk = [0_u8; 8_192];
    loop {
        match file.read(&mut chunk) {
            Ok(0) => return Ok(buffer),
            Ok(count) => {
                if buffer.len().saturating_add(count) > max_bytes {
                    return Err(DecodeError::DecoderMemoryLimit { limit: max_bytes });
                }
                buffer
                    .try_reserve(count)
                    .map_err(|source| DecodeError::ScratchAllocation {
                        required: buffer.len() + count,
                        source,
                    })?;
                buffer.extend_from_slice(&chunk[..count]);
            }
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(source) => {
                return Err(DecodeError::Read {
                    path: path.to_owned(),
                    source,
                });
            }
        }
    }
}

fn verify_source_identity(key: &ImageKey, metadata: &Metadata) -> Result<(), DecodeError> {
    let modified = metadata
        .modified()
        .map_err(|source| DecodeError::SourceMetadata {
            path: key.normalized_path.clone(),
            source,
        })?;
    if metadata.len() == key.source_len && modified == key.source_modified {
        Ok(())
    } else {
        Err(DecodeError::SourceChanged {
            path: key.normalized_path.clone(),
        })
    }
}

fn unsupported_format_error() -> DecodeError {
    DecodeError::Decoder(Box::new(io::Error::new(
        io::ErrorKind::InvalidData,
        "unrecognized or unsupported image format",
    )))
}

#[cfg(not(feature = "heic"))]
fn heic_feature_disabled_error() -> DecodeError {
    DecodeError::Decoder(Box::new(io::Error::new(
        io::ErrorKind::Unsupported,
        "HEIC/HEIF support requires building with `--features heic`",
    )))
}

const MAX_RECORDED_FORMAT_KEYS: usize = 64;

fn recorded_animatable_formats() -> &'static Mutex<VecDeque<(ImageKey, bool)>> {
    static RECORDED: OnceLock<Mutex<VecDeque<(ImageKey, bool)>>> = OnceLock::new();
    RECORDED.get_or_init(|| Mutex::new(VecDeque::with_capacity(MAX_RECORDED_FORMAT_KEYS)))
}

const fn is_animatable_format(format: ImageFormat) -> bool {
    matches!(
        format,
        ImageFormat::Gif
            | ImageFormat::Png
            | ImageFormat::WebP
            | ImageFormat::Jxl
            | ImageFormat::Avif
    )
}

fn record_animatable_format(key: &ImageKey, animatable: bool) {
    let mut cache = recorded_animatable_formats()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(entry) = cache.iter_mut().find(|(existing, _)| existing == key) {
        entry.1 = animatable;
        return;
    }
    if cache.len() >= MAX_RECORDED_FORMAT_KEYS {
        cache.pop_front();
    }
    cache.push_back((key.clone(), animatable));
}

/// Returns whether a statically decoded image identified by `key` can animate,
/// using the format already detected by [`decode_file_for_key`] (so misnamed
/// animated files like a GIF named `.jpg` still animate while true static
/// JPEGs/EXRs incur zero extra I/O). Falls back to [`can_path_animate`] when
/// `key` was not decoded through `decode_file_for_key`.
#[must_use]
pub fn can_image_animate(key: &ImageKey, path: &Path) -> bool {
    let cache = recorded_animatable_formats()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(&(_, animatable)) = cache.iter().rev().find(|(existing, _)| existing == key) {
        return animatable;
    }
    drop(cache);
    can_path_animate(path)
}

#[cfg(test)]
mod tests;
