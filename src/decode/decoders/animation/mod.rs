//! Streaming multi-frame animation decoders for GIF, APNG, animated WebP,
//! animated JPEG XL, and animated AVIF (`.avis` / `msf1`).
//!
//! Each backend decodes frames sequentially into a bounded single-canvas
//! workspace and outputs tightly packed premultiplied linear-light BT.2020
//! RGBA16F pixels (`8` bytes/pixel) ready for direct in-place GPU upload.

use std::ffi::OsStr;
use std::fs;
use std::path::Path;
use std::time::Duration;

use super::{
    ImageFormat, detect_format, open_file, probe_file_and_detect, read_remaining_bounded,
    verify_source_identity,
};
use crate::decode::{DecodeError, DecodeLimits, ImageKey};
use crate::units::u64_from_usize;

mod apng;
#[cfg(not(target_arch = "wasm32"))]
mod avis;
mod gif;
mod jxl;
mod webp;

#[cfg(not(target_arch = "wasm32"))]
pub(super) use avis::decode_avis_first_frame_planes;

pub(super) fn check_memory_budget(required: usize, limit: usize) -> Result<(), DecodeError> {
    if required > limit {
        Err(DecodeError::OutputMemoryLimit {
            required: u64_from_usize(required),
            limit: u64_from_usize(limit),
        })
    } else {
        Ok(())
    }
}

/// Peak simultaneous bytes held while converting a `src_bytes` canonical frame
/// into a serialized `dst_bytes` RGBA16F byte vector (with optional downscale).
pub(super) fn conversion_peak_bytes(
    src_bytes: usize,
    dst_bytes: usize,
    scaling: bool,
) -> Result<usize, DecodeError> {
    let serialized_peak = dst_bytes.checked_mul(2).ok_or(DecodeError::SizeOverflow)?;
    if scaling {
        let downscale_peak = src_bytes
            .checked_add(dst_bytes)
            .ok_or(DecodeError::SizeOverflow)?;
        Ok(downscale_peak.max(serialized_peak))
    } else {
        Ok(src_bytes.checked_mul(2).ok_or(DecodeError::SizeOverflow)?)
    }
}

/// Minimum frame duration floor (`10 ms`, i.e. 100 fps cap) for non-zero tiny delays.
pub const MIN_FRAME_DELAY: Duration = Duration::from_millis(10);
/// Browser-standard fallback duration (`100 ms`) for legacy 0 ms / tiny GIF, WebP, and APNG delays.
pub const LEGACY_FALLBACK_DELAY: Duration = Duration::from_millis(100);
const MAX_JXL_DELAY_SECS: f64 = 600.0;

/// Normalized animation loop count across all animated formats.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LoopPolicy {
    /// Loop indefinitely.
    Infinite,
    /// Play the full animation sequence `count` times (at least 1), then stop on the last frame.
    TotalPlays(u32),
}

/// Static header properties of an opened animation stream.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AnimationInfo {
    /// Oriented logical width of the source image.
    pub source_width: u32,
    /// Oriented logical height of the source image.
    pub source_height: u32,
    /// Total number of visible frames if known from container metadata.
    pub frame_count: Option<u32>,
    pub loop_policy: LoopPolicy,
    /// True when the static single-frame decoder displayed a non-animation
    /// fallback image (such as an APNG `IDAT` without a preceding `fcTL`), so
    /// animation frame 0 should replace it immediately.
    pub first_frame_differs_from_static: bool,
}

/// One composited, color-managed animation frame ready for GPU upload.
#[derive(Clone, Debug)]
pub struct AnimationFrame {
    /// Zero-based index within the current pass.
    pub index: u32,
    /// Uploaded pixel width (may be downscaled to fit GPU limits).
    pub width: u32,
    /// Uploaded pixel height (may be downscaled to fit GPU limits).
    pub height: u32,
    /// Display duration for this frame after delay clamping.
    pub delay: Duration,
    /// Measured peak luminance of this frame in nits (reference white for SDR).
    pub source_peak_nits: f32,
    /// Tightly packed little-endian premultiplied linear BT.2020 RGBA16F bytes.
    pub pixels: Vec<u8>,
}

impl AnimationFrame {
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.pixels.len()
    }
}

/// Fast path check so non-animatable formats (JPEG, EXR, TIFF, BMP, SVG, etc.)
/// incur zero extra disk I/O after static decode.
#[must_use]
pub fn can_path_animate(path: &Path) -> bool {
    let Some(ext) = path.extension().and_then(OsStr::to_str) else {
        // Extensionless files may still be animated; inspect magic bytes.
        return true;
    };
    if ext.eq_ignore_ascii_case("gif")
        || ext.eq_ignore_ascii_case("png")
        || ext.eq_ignore_ascii_case("webp")
        || ext.eq_ignore_ascii_case("jxl")
        || ext.eq_ignore_ascii_case("avif")
        || ext.eq_ignore_ascii_case("avis")
    {
        return true;
    }
    // Known non-animatable formats skip animation probing completely.
    let known_static = ext.eq_ignore_ascii_case("jpg")
        || ext.eq_ignore_ascii_case("jpeg")
        || ext.eq_ignore_ascii_case("tif")
        || ext.eq_ignore_ascii_case("tiff")
        || ext.eq_ignore_ascii_case("qoi")
        || ext.eq_ignore_ascii_case("exr")
        || ext.eq_ignore_ascii_case("hdr")
        || ext.eq_ignore_ascii_case("heic")
        || ext.eq_ignore_ascii_case("heif")
        || ext.eq_ignore_ascii_case("jxr")
        || ext.eq_ignore_ascii_case("wdp")
        || ext.eq_ignore_ascii_case("bmp")
        || ext.eq_ignore_ascii_case("ico")
        || ext.eq_ignore_ascii_case("svg")
        || ext.eq_ignore_ascii_case("svgz")
        || ext.eq_ignore_ascii_case("ppm")
        || ext.eq_ignore_ascii_case("pgm")
        || ext.eq_ignore_ascii_case("pbm")
        || ext.eq_ignore_ascii_case("pam")
        || ext.eq_ignore_ascii_case("pfm");
    !known_static
}

/// Clamps GIF frame delay (in centiseconds): `<= 1` (`<= 10 ms`) becomes `100 ms`.
#[must_use]
pub const fn clamp_gif_delay_cs(delay_cs: u16) -> Duration {
    if delay_cs <= 1 {
        LEGACY_FALLBACK_DELAY
    } else {
        Duration::from_millis((delay_cs as u64) * 10)
    }
}

/// Clamps APNG rational delay (`delay_num / delay_den` seconds):
/// `delay_den == 0` means `100`, `delay_num == 0` becomes `100 ms`,
/// and positive delays below `10 ms` clamp up to `10 ms`.
#[must_use]
pub fn clamp_apng_delay(delay_num: u16, delay_den: u16) -> Duration {
    if delay_num == 0 {
        return LEGACY_FALLBACK_DELAY;
    }
    let den = if delay_den == 0 {
        100_u128
    } else {
        u128::from(delay_den)
    };
    let nanos = (u128::from(delay_num) * 1_000_000_000 + den / 2) / den;
    let nanos_u64 = u64::try_from(nanos).unwrap_or(u64::MAX);
    Duration::from_nanos(nanos_u64).max(MIN_FRAME_DELAY)
}

/// Clamps WebP frame duration (in milliseconds): `<= 10 ms` becomes `100 ms`.
#[must_use]
pub const fn clamp_webp_delay_ms(duration_ms: u32) -> Duration {
    if duration_ms <= 10 {
        LEGACY_FALLBACK_DELAY
    } else {
        Duration::from_millis(duration_ms as u64)
    }
}

/// Clamps JXL frame duration (in milliseconds): floors at `10 ms` while
/// preserving high-frame-rate HDR animations.
#[must_use]
pub fn clamp_jxl_delay_ms(duration_ms: f64) -> Duration {
    if !duration_ms.is_finite() || duration_ms <= 0.0 {
        return MIN_FRAME_DELAY;
    }
    let secs = (duration_ms / 1_000.0).clamp(0.010, MAX_JXL_DELAY_SECS);
    Duration::from_secs_f64(secs)
}

enum AnimationBackend {
    Gif(Box<gif::GifAnimation>),
    Apng(Box<apng::ApngAnimation>),
    Webp(Box<webp::WebpAnimation>),
    Jxl(Box<jxl::JxlAnimationStream>),
    #[cfg(not(target_arch = "wasm32"))]
    Avis(Box<avis::AvisAnimation>),
}

/// Streaming multi-frame animation decoder.
pub struct AnimationStream {
    info: AnimationInfo,
    target_width: u32,
    target_height: u32,
    backend: AnimationBackend,
}

impl AnimationStream {
    /// Opens an animation stream for a previously identified [`ImageKey`],
    /// verifying source identity before and after reading so a replaced file or
    /// retargeted symlink cannot overwrite the installed static image.
    ///
    /// # Errors
    /// Returns a [`DecodeError`] on I/O, source change, malformed stream, or limit violations.
    pub fn open_for_key(key: &ImageKey, limits: DecodeLimits) -> Result<Option<Self>, DecodeError> {
        let path = &key.normalized_path;
        let metadata_error = |source| DecodeError::SourceMetadata {
            path: path.clone(),
            source,
        };
        let mut file = open_file(path)?;
        verify_source_identity(key, &file.metadata().map_err(metadata_error)?)?;
        let (header, Some(format)) =
            probe_file_and_detect(&mut file, path, limits.memory_ceiling_bytes, true)?
        else {
            return Ok(None);
        };
        if !matches!(
            format,
            ImageFormat::Gif
                | ImageFormat::Png
                | ImageFormat::WebP
                | ImageFormat::Jxl
                | ImageFormat::Avif
        ) {
            return Ok(None);
        }
        // Static single-frame `.avif` files have no top-level `moov` box; check
        // top-level box headers via seek so probing skips reading `mdat`.
        if format == ImageFormat::Avif && !super::isobmff::file_has_moov_box(&mut file, path)? {
            return Ok(None);
        }
        let bytes = read_remaining_bounded(file, header, path, limits)?;
        let after = fs::metadata(path).map_err(metadata_error)?;
        verify_source_identity(key, &after)?;
        Self::open_format_memory(format, bytes, limits)
    }

    /// Opens an animation stream from disk if the file is an animated GIF,
    /// APNG, WebP, or JXL. Returns `Ok(None)` for static or non-animatable files.
    ///
    /// # Errors
    /// Returns a [`DecodeError`] on I/O, malformed stream, or limit violations.
    pub fn open_file(path: &Path, limits: DecodeLimits) -> Result<Option<Self>, DecodeError> {
        let mut file = open_file(path)?;
        let (header, Some(format)) =
            probe_file_and_detect(&mut file, path, limits.memory_ceiling_bytes, true)?
        else {
            return Ok(None);
        };
        if !matches!(
            format,
            ImageFormat::Gif
                | ImageFormat::Png
                | ImageFormat::WebP
                | ImageFormat::Jxl
                | ImageFormat::Avif
        ) {
            return Ok(None);
        }
        // Static single-frame `.avif` files have no top-level `moov` box; check
        // top-level box headers via seek so probing skips reading `mdat`.
        if format == ImageFormat::Avif && !super::isobmff::file_has_moov_box(&mut file, path)? {
            return Ok(None);
        }
        let bytes = read_remaining_bounded(file, header, path, limits)?;
        Self::open_format_memory(format, bytes, limits)
    }

    /// Opens an animation stream from in-memory bytes if the payload is an
    /// animated GIF, APNG, WebP, or JXL. Returns `Ok(None)` for static images.
    ///
    /// # Errors
    /// Returns a [`DecodeError`] on malformed data or memory-limit violations.
    pub fn open_memory(bytes: Vec<u8>, limits: DecodeLimits) -> Result<Option<Self>, DecodeError> {
        let Some(format) = detect_format(&bytes, None) else {
            return Ok(None);
        };
        Self::open_format_memory(format, bytes, limits)
    }

    fn open_format_memory(
        format: ImageFormat,
        bytes: Vec<u8>,
        limits: DecodeLimits,
    ) -> Result<Option<Self>, DecodeError> {
        let opened = match format {
            ImageFormat::Gif => gif::GifAnimation::open(bytes, limits)?
                .map(|(info, decoder)| (info, AnimationBackend::Gif(Box::new(decoder)))),
            ImageFormat::Png => apng::ApngAnimation::open(bytes, limits)?
                .map(|(info, decoder)| (info, AnimationBackend::Apng(Box::new(decoder)))),
            ImageFormat::WebP => webp::WebpAnimation::open(bytes, limits)?
                .map(|(info, decoder)| (info, AnimationBackend::Webp(Box::new(decoder)))),
            ImageFormat::Jxl => jxl::JxlAnimationStream::open(bytes, limits)?
                .map(|(info, decoder)| (info, AnimationBackend::Jxl(Box::new(decoder)))),
            #[cfg(not(target_arch = "wasm32"))]
            ImageFormat::Avif => avis::AvisAnimation::open(bytes, limits)?
                .map(|(info, decoder)| (info, AnimationBackend::Avis(Box::new(decoder)))),
            _ => None,
        };
        Ok(opened.map(|(info, backend)| Self {
            target_width: info.source_width,
            target_height: info.source_height,
            info,
            backend,
        }))
    }

    #[must_use]
    pub const fn info(&self) -> AnimationInfo {
        self.info
    }

    /// Updates the upload target dimensions (as computed by the GPU to respect
    /// `max_texture_dimension_2d` and `gpu_memory_limit_bytes`).
    pub fn set_target_dimensions(&mut self, width: u32, height: u32) {
        self.target_width = width.max(1);
        self.target_height = height.max(1);
    }

    /// Decodes the next frame in the current pass. Returns `Ok(None)` at the
    /// end of the pass; call [`Self::rewind`] to start another loop iteration.
    ///
    /// # Errors
    /// Returns a [`DecodeError`] if decoding or conversion fails.
    pub fn next_frame(&mut self) -> Result<Option<AnimationFrame>, DecodeError> {
        let (target_w, target_h) = (self.target_width, self.target_height);
        match &mut self.backend {
            AnimationBackend::Gif(decoder) => decoder.next_frame(target_w, target_h),
            AnimationBackend::Apng(decoder) => decoder.next_frame(target_w, target_h),
            AnimationBackend::Webp(decoder) => decoder.next_frame(target_w, target_h),
            AnimationBackend::Jxl(decoder) => decoder.next_frame(target_w, target_h),
            #[cfg(not(target_arch = "wasm32"))]
            AnimationBackend::Avis(decoder) => decoder.next_frame(target_w, target_h),
        }
    }

    /// Resets the decoder and compositing canvas back to frame 0.
    ///
    /// # Errors
    /// Returns a [`DecodeError`] if reinitializing the stream fails.
    pub fn rewind(&mut self) -> Result<(), DecodeError> {
        match &mut self.backend {
            AnimationBackend::Gif(decoder) => decoder.rewind(),
            AnimationBackend::Apng(decoder) => decoder.rewind(),
            AnimationBackend::Webp(decoder) => {
                decoder.rewind();
                Ok(())
            }
            AnimationBackend::Jxl(decoder) => decoder.rewind(),
            #[cfg(not(target_arch = "wasm32"))]
            AnimationBackend::Avis(decoder) => {
                decoder.rewind();
                Ok(())
            }
        }
    }

    /// Returns the exact total frame count if known (including counts
    /// discovered after completing the first pass of a streaming GIF, JXL, or AVIS).
    #[must_use]
    pub fn discovered_frame_count(&self) -> Option<u32> {
        match &self.backend {
            AnimationBackend::Gif(decoder) => decoder.discovered_frame_count(),
            AnimationBackend::Apng(decoder) => Some(decoder.frame_count()),
            AnimationBackend::Webp(decoder) => Some(decoder.frame_count()),
            AnimationBackend::Jxl(decoder) => decoder.discovered_frame_count(),
            #[cfg(not(target_arch = "wasm32"))]
            AnimationBackend::Avis(decoder) => decoder.discovered_frame_count(),
        }
    }
}

#[cfg(test)]
mod tests;
