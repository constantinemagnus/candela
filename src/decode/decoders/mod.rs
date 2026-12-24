//! Multi-format image format detection and decoder dispatch.
//!
//! JPEG XL is forwarded directly to [`super::jxl`] with zero behavior change.
//! Non-JXL formats finalize into the same canonical linear BT.2020 RGB(A)16F
//! [`DecodedImage`](super::DecodedImage) contract via [`pipeline::finalize`]
//! (or direct HALF finalization in [`exr`] / [`pipeline`]).

#![cfg_attr(not(test), warn(clippy::unwrap_used))]

use std::borrow::Cow;
use std::collections::VecDeque;
use std::fs::{self, File, Metadata};
use std::io::{self, Read};
use std::path::Path;
use std::sync::{Mutex, OnceLock};

use super::{DecodeError, DecodeLimits, DecodeResult, DecodedPreview, ImageKey, Rendition};
use pipeline::{DecodeTarget, RawImage};

pub use animation::{
    AnimationFrame, AnimationInfo, AnimationStream, LEGACY_FALLBACK_DELAY, LoopPolicy,
    MIN_FRAME_DELAY, clamp_apng_delay, clamp_gif_delay_cs, clamp_jxl_delay_ms, clamp_webp_delay_ms,
};

pub use svg::{SvgSource, SvgViewportRenderError};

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
    "jxl", "jpg", "jpeg", "png", "webp", "tif", "tiff", "qoi", "exr", "hdr", "avif", "avis", "jxr",
    "wdp", "gif", "bmp", "ico", "svg", "svgz", "ppm", "pgm", "pbm", "pam", "pfm",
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
/// Shared cap for file, animation, and in-memory brand probes.
const MAX_FTYP_EXTENDED_PROBE_BYTES: usize = crate::metadata::MAX_METADATA_BYTES;
/// Chunk size for text-prologue probes.
const PROBE_READ_CHUNK_BYTES: usize = 8_192;
/// Chunk size for reading whole files. Large files read about 15% slower in
/// 8 KiB chunks, and chunks above 64 KiB gain nothing.
const FILE_READ_CHUNK_BYTES: usize = 65_536;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MagicProbe {
    Matched(ImageFormat),
    /// The probe reached the end of the currently buffered prefix while still
    /// inside an incomplete `ftyp`, PNM header, or SVG XML prologue.
    Incomplete,
    Unmatched,
}

/// Identifies an image format from its leading bytes, with an optional path
/// extension fallback for edge cases.
pub(super) fn detect_format(header: &[u8], path_hint: Option<&Path>) -> Option<ImageFormat> {
    if let MagicProbe::Matched(format) = probe_magic(header, false) {
        return Some(format);
    }
    let extension = path_hint?.extension()?.to_str()?;
    detect_extension(extension)
}

fn probe_magic(bytes: &[u8], has_more: bool) -> MagicProbe {
    // JPEG XL: bare codestream (FF 0A) or ISOBMFF container signature box.
    if bytes.starts_with(&[0xFF, 0x0A]) || bytes.starts_with(b"\0\0\0\x0cJXL \r\n\x87\n") {
        return MagicProbe::Matched(ImageFormat::Jxl);
    }
    // PNG: 8-byte signature.
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return MagicProbe::Matched(ImageFormat::Png);
    }
    // JPEG: SOI marker (FF D8 FF).
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return MagicProbe::Matched(ImageFormat::Jpeg);
    }
    // WebP: RIFF....WEBP.
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return MagicProbe::Matched(ImageFormat::WebP);
    }
    // TIFF / BigTIFF: II 42/43 or MM 42/43.
    if bytes.starts_with(b"II\x2a\x00")
        || bytes.starts_with(b"MM\x00\x2a")
        || bytes.starts_with(b"II\x2b\x00")
        || bytes.starts_with(b"MM\x00\x2b")
    {
        return MagicProbe::Matched(ImageFormat::Tiff);
    }
    // JPEG XR: Annex-A container (`II\xbc\x01`) or bare T.832 codestream (`WMPHOTO\0`).
    if bytes.starts_with(b"II\xbc\x01") || bytes.starts_with(b"WMPHOTO\0") {
        return MagicProbe::Matched(ImageFormat::Jxr);
    }
    // QOI: "qoif".
    if bytes.starts_with(b"qoif") {
        return MagicProbe::Matched(ImageFormat::Qoi);
    }
    // OpenEXR: 0x76 0x2f 0x31 0x01.
    if bytes.starts_with(&[0x76, 0x2F, 0x31, 0x01]) {
        return MagicProbe::Matched(ImageFormat::OpenExr);
    }
    // Radiance HDR: "#?RADIANCE" or "#?RGBE".
    if bytes.starts_with(b"#?RADIANCE") || bytes.starts_with(b"#?RGBE") {
        return MagicProbe::Matched(ImageFormat::RadianceHdr);
    }
    // GIF: GIF87a or GIF89a.
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return MagicProbe::Matched(ImageFormat::Gif);
    }
    // BMP: "BM" plus a valid DIB header size at offset 14.
    if looks_like_bmp(bytes) {
        return MagicProbe::Matched(ImageFormat::Bmp);
    }
    // ISOBMFF containers: AVIF always takes precedence over HEIC. Checked
    // before ICO because a 256-byte big-endian `ftyp` box starts with `00 00 01 00`.
    match isobmff::probe_isobmff_brand(bytes, has_more) {
        isobmff::IsobmffProbe::Avif => return MagicProbe::Matched(ImageFormat::Avif),
        isobmff::IsobmffProbe::Heic => return MagicProbe::Matched(ImageFormat::Heic),
        isobmff::IsobmffProbe::Incomplete => return MagicProbe::Incomplete,
        isobmff::IsobmffProbe::NotIsobmff => {}
    }
    // ICO: reserved = 0, type = 1, count >= 1, and at least one directory entry.
    if bytes.len() >= 22
        && bytes[0..4] == [0x00, 0x00, 0x01, 0x00]
        && u16::from_le_bytes([bytes[4], bytes[5]]) >= 1
    {
        return MagicProbe::Matched(ImageFormat::Ico);
    }
    // Gzipped SVG (`.svgz`): gzip magic with deflate method byte.
    if bytes.starts_with(&[0x1F, 0x8B, 0x08]) {
        return MagicProbe::Matched(ImageFormat::Svg);
    }
    // Text-based headers checked strictly last so binary formats are never misidentified.
    match pnm::probe_header(bytes) {
        pnm::PnmProbe::Matched => return MagicProbe::Matched(ImageFormat::Pnm),
        pnm::PnmProbe::Incomplete if has_more => return MagicProbe::Incomplete,
        pnm::PnmProbe::Incomplete | pnm::PnmProbe::Invalid => {}
    }
    match svg::probe_xml_prologue(bytes) {
        svg::SvgProbe::Matched => return MagicProbe::Matched(ImageFormat::Svg),
        svg::SvgProbe::Incomplete if has_more => return MagicProbe::Incomplete,
        svg::SvgProbe::Incomplete | svg::SvgProbe::Invalid => {}
    }
    MagicProbe::Unmatched
}

fn looks_like_bmp(bytes: &[u8]) -> bool {
    if bytes.len() < 18 || &bytes[0..2] != b"BM" {
        return false;
    }
    let dib_size = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
    matches!(dib_size, 12 | 16 | 40 | 52 | 56 | 64 | 108 | 124)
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
    let mut file = open_file(path)?;
    let (header, format) =
        probe_file_and_detect(&mut file, path, limits.memory_ceiling_bytes, true)?;
    let format = format.ok_or_else(unsupported_format_error)?;
    if format == ImageFormat::Jxl {
        drop(file);
        return super::jxl::decode_file(path, limits);
    }
    let bytes = read_remaining_bounded(file, header, path, limits)?;
    decode_non_jxl(format, bytes, limits, None, &|| Rendition::Hdr)
}

/// Decodes a filesystem source as the requested rendition.
///
/// # Errors
/// Returns a typed error for I/O, malformed input, unsupported content, or a
/// configured resource limit.
pub fn decode_file_with_rendition(
    path: &Path,
    limits: DecodeLimits,
    rendition: Rendition,
) -> DecodeResult {
    let mut file = open_file(path)?;
    let (header, format) =
        probe_file_and_detect(&mut file, path, limits.memory_ceiling_bytes, true)?;
    let format = format.ok_or_else(unsupported_format_error)?;
    if format == ImageFormat::Jxl {
        drop(file);
        let key = ImageKey::from_path(path)?;
        return super::jxl::decode_file_for_key(&key, limits, None, &|| rendition);
    }
    let bytes = read_remaining_bounded(file, header, path, limits)?;
    decode_non_jxl(format, bytes, limits, None, &|| rendition)
}

/// Decodes the SDR rendition of a filesystem source for a thumbnail that fits
/// `bounds`. The preview is not shrunk to them, but a large JPEG is decoded at a
/// reduced size that still has several pixels per thumbnail pixel. Its fine
/// detail then differs slightly from the full decode. Every other preview is
/// exactly that of the full decode. The canonical image is never made, except
/// for JPEG XL and `OpenEXR`.
///
/// # Errors
/// Returns a typed error for I/O, malformed input, unsupported content, or a
/// configured resource limit.
pub fn decode_file_preview(
    path: &Path,
    limits: DecodeLimits,
    bounds: (u32, u32),
) -> Result<DecodedPreview, DecodeError> {
    let mut file = open_file(path)?;
    let (header, format) =
        probe_file_and_detect(&mut file, path, limits.memory_ceiling_bytes, true)?;
    let format = format.ok_or_else(unsupported_format_error)?;
    if matches!(format, ImageFormat::Jxl | ImageFormat::OpenExr) {
        drop(file);
        return decode_file_with_rendition(path, limits, Rendition::Sdr)
            .map(DecodedPreview::from_image);
    }
    let bytes = read_remaining_bounded(file, header, path, limits)?;
    decode_raw(
        format,
        bytes.into(),
        limits,
        DecodeTarget::Preview { bounds },
        |raw| pipeline::finalize_preview(raw, limits),
    )
}

/// Size of an image shrunk to fit `bounds`. It is never enlarged.
#[must_use]
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // At most the source size.
pub fn fit_dimensions(width: u32, height: u32, (max_w, max_h): (u32, u32)) -> (u32, u32) {
    let scale = (f64::from(max_w) / f64::from(width))
        .min(f64::from(max_h) / f64::from(height))
        .min(1.0);
    let fit = |length: u32| (f64::from(length) * scale).round().max(1.0) as u32;
    (fit(width), fit(height))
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
    let (header, format) = probe_file_and_detect(
        &mut file,
        &key.normalized_path,
        limits.memory_ceiling_bytes,
        true,
    )?;
    let format = format.ok_or_else(unsupported_format_error)?;
    if format == ImageFormat::Jxl {
        record_animatable_format(key, true);
        drop(file);
        return super::jxl::decode_file_for_key(key, limits, maximum_retained_bytes, rendition);
    }
    let bytes = read_remaining_bounded(file, header, &key.normalized_path, limits)?;
    let after = fs::metadata(&key.normalized_path).map_err(metadata_error)?;
    verify_source_identity(key, &after)?;
    let animatable = match format {
        ImageFormat::Avif => isobmff::has_moov_box(&bytes),
        ImageFormat::Png => png::may_be_animated(&mut io::Cursor::new(&bytes)).unwrap_or(true),
        ImageFormat::WebP => webp::may_be_animated(&bytes),
        _ => is_animatable_format(format),
    };
    record_animatable_format(key, animatable);
    decode_non_jxl(format, bytes, limits, maximum_retained_bytes, rendition)
}

fn decode_non_jxl<'a>(
    format: ImageFormat,
    bytes: impl Into<Cow<'a, [u8]>>,
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
    rendition: &dyn Fn() -> Rendition,
) -> DecodeResult {
    let bytes = bytes.into();
    if format == ImageFormat::OpenExr {
        return exr::decode_image(&bytes, limits, maximum_retained_bytes, rendition);
    }
    let target = DecodeTarget::Image {
        maximum_retained_bytes,
    };
    decode_raw(format, bytes, limits, target, |raw| {
        pipeline::finalize(raw, limits, maximum_retained_bytes, rendition)
    })
}

/// Decodes the pixels and hands them to `finalize`. Owned bytes are freed as
/// soon as the decoder no longer needs them.
fn decode_raw<T>(
    format: ImageFormat,
    file_bytes: Cow<'_, [u8]>,
    limits: DecodeLimits,
    target: DecodeTarget,
    finalize: impl FnOnce(RawImage<'_>) -> Result<T, DecodeError>,
) -> Result<T, DecodeError> {
    let bytes = file_bytes.as_ref();
    let maximum_retained_bytes = target.maximum_retained_bytes();
    let raw = match format {
        ImageFormat::Jxl | ImageFormat::OpenExr => {
            unreachable!("JXL and OpenEXR are handled before generic raw decoding")
        }
        ImageFormat::Jpeg => jpeg::decode(bytes, limits, target)?,
        ImageFormat::Png => png::decode(bytes, limits, target)?,
        ImageFormat::WebP => webp::decode(bytes, limits, target)?,
        ImageFormat::Tiff => tiff::decode(bytes, limits, maximum_retained_bytes)?,
        ImageFormat::Qoi => qoi::decode(bytes, limits, maximum_retained_bytes)?,
        ImageFormat::RadianceHdr => hdr::decode(bytes, limits, maximum_retained_bytes)?,
        ImageFormat::Avif => avif::decode(bytes, limits, target)?,
        #[cfg(feature = "heic")]
        ImageFormat::Heic => heic::decode(bytes, limits, target)?,
        #[cfg(not(feature = "heic"))]
        ImageFormat::Heic => return Err(heic_feature_disabled_error()),
        ImageFormat::Jxr => jxr::decode(bytes, limits, maximum_retained_bytes)?,
        ImageFormat::Gif => gif::decode(bytes, limits, maximum_retained_bytes)?,
        ImageFormat::Bmp => bmp::decode(bytes, limits, maximum_retained_bytes)?,
        ImageFormat::Ico => ico::decode(bytes, limits, maximum_retained_bytes)?,
        ImageFormat::Svg => svg::decode(bytes, limits, maximum_retained_bytes)?,
        ImageFormat::Pnm => pnm::decode(bytes, limits, maximum_retained_bytes)?,
    };
    let raw = match raw.into_owned() {
        Ok(raw) => raw,
        Err(raw) => return finalize(raw),
    };
    // Memory use peaks in `finalize`, which allocates the converted image.
    drop(file_bytes);
    finalize(raw)
}

#[cfg(test)]
fn probe_file_format(path: &Path) -> Result<ImageFormat, DecodeError> {
    let mut file = open_file(path)?;
    let (_, format) = probe_file_and_detect(&mut file, path, MAX_FTYP_EXTENDED_PROBE_BYTES, false)?;
    format.ok_or_else(unsupported_format_error)
}

/// Returns whether `path` is a readable regular file whose leading magic bytes
/// (or extension fallback) match a supported image format.
#[must_use]
pub fn is_supported_image_file(path: &Path) -> bool {
    // Opening a FIFO can block even before we get a handle to inspect.
    if !path.is_file() {
        return false;
    }
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    if !file.metadata().is_ok_and(|meta| meta.is_file()) {
        return false;
    }
    probe_file_and_detect(&mut file, path, MAX_FTYP_EXTENDED_PROBE_BYTES, false)
        .is_ok_and(|(_, format)| format.is_some())
}

fn open_file(path: &Path) -> Result<File, DecodeError> {
    File::open(path).map_err(|source| DecodeError::Read {
        path: path.to_owned(),
        source,
    })
}

/// Reads the minimal leading prefix needed to classify `file` consistently with
/// in-memory probing, extending beyond 512 B for long `ftyp` brand lists, PNM
/// comment headers, and SVG XML prologues up to bounded caps.
fn probe_file_and_detect(
    file: &mut File,
    path: &Path,
    max_ftyp_bytes: usize,
    enforce_ftyp_limit: bool,
) -> Result<(Vec<u8>, Option<ImageFormat>), DecodeError> {
    let max_ftyp_bytes = max_ftyp_bytes.min(MAX_FTYP_EXTENDED_PROBE_BYTES);
    let mut header = read_exact_or_eof(file, MAGIC_PROBE_BYTES, path)?;
    let mut eof = header.len() < MAGIC_PROBE_BYTES;
    let max_prologue_bytes = pnm::MAX_HEADER_BYTES.max(svg::MAX_PROLOGUE_PROBE_BYTES);

    loop {
        if let Some(declared_ftyp) = declared_ftyp_size(&header) {
            match isobmff::probe_isobmff_brand(&header, !eof) {
                isobmff::IsobmffProbe::Avif => return Ok((header, Some(ImageFormat::Avif))),
                isobmff::IsobmffProbe::Heic => return Ok((header, Some(ImageFormat::Heic))),
                isobmff::IsobmffProbe::NotIsobmff => {}
                isobmff::IsobmffProbe::Incomplete => {
                    let cap = declared_ftyp.min(max_ftyp_bytes);
                    if header.len() >= cap {
                        if enforce_ftyp_limit && declared_ftyp > max_ftyp_bytes {
                            return Err(DecodeError::DecoderMemoryLimit {
                                limit: max_ftyp_bytes,
                            });
                        }
                        return Ok((header, None));
                    }
                    // Geometric growth bounds all prefix rescans to linear work.
                    let next_target = header.len().saturating_mul(2).min(cap);
                    let extra = read_exact_or_eof(file, next_target - header.len(), path)?;
                    if extra.is_empty() {
                        eof = true;
                    } else {
                        if extra.len() < next_target - header.len() {
                            eof = true;
                        }
                        header.extend_from_slice(&extra);
                    }
                    continue;
                }
            }
        }

        match probe_magic(&header, !eof) {
            MagicProbe::Matched(format) => return Ok((header, Some(format))),
            MagicProbe::Unmatched => break,
            MagicProbe::Incomplete => {
                if eof || header.len() >= max_prologue_bytes {
                    break;
                }
                let want = (max_prologue_bytes - header.len()).min(PROBE_READ_CHUNK_BYTES);
                let extra = read_exact_or_eof(file, want, path)?;
                if extra.is_empty() {
                    eof = true;
                } else {
                    if extra.len() < want {
                        eof = true;
                    }
                    header.extend_from_slice(&extra);
                }
            }
        }
    }

    let format = detect_format(&header, Some(path));
    Ok((header, format))
}

fn declared_ftyp_size(header: &[u8]) -> Option<usize> {
    if header.len() < 12 || &header[4..8] != b"ftyp" {
        return None;
    }
    let size32 = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
    if size32 == 1 {
        if header.len() >= 16 {
            let large =
                u64::from_be_bytes(header[8..16].try_into().expect("8-byte ISOBMFF largesize"));
            Some(usize::try_from(large).unwrap_or(usize::MAX))
        } else {
            Some(MAGIC_PROBE_BYTES)
        }
    } else if size32 == 0 {
        Some(usize::MAX)
    } else {
        Some(size32 as usize)
    }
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
    // On the heap, to keep worker thread stacks small.
    let mut chunk = pipeline::allocate_vec::<u8>(FILE_READ_CHUNK_BYTES, false)?;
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
    remember_format(&mut cache, key, animatable);
}

fn remember_format(cache: &mut VecDeque<(ImageKey, bool)>, key: &ImageKey, animatable: bool) {
    if let Some(entry) = cache.iter_mut().find(|(existing, _)| existing == key) {
        entry.1 = animatable;
        return;
    }
    if cache.len() >= MAX_RECORDED_FORMAT_KEYS {
        cache.pop_front();
    }
    cache.push_back((key.clone(), animatable));
}

/// Skip the worker only for a known static format. A decoded image can outlive
/// its FIFO entry, and its extension may disagree with the file contents.
#[must_use]
pub fn can_image_animate(key: &ImageKey) -> bool {
    let cache = recorded_animatable_formats()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    cache
        .iter()
        .rev()
        .find(|(existing, _)| existing == key)
        .is_none_or(|(_, animatable)| *animatable)
}

#[cfg(test)]
mod tests;
