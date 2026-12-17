//! Streaming animated WebP decoder powered by `image-webp 0.2`.
//!
//! `WebPDecoder::read_frame` performs WebP canvas compositing (sub-frame
//! offsets, alpha blending, and background disposal) internally; this module
//! streams each composited frame through [`FrameColorConverter`] into linear
//! BT.2020 RGBA16F.

use std::io::Cursor;

use image_webp::{DecodingError, LoopCount, WebPDecoder};

use super::{AnimationFrame, AnimationInfo, LoopPolicy, clamp_webp_delay_ms};
use crate::color::SourceIntensityTarget;
use crate::decode::decoders::pipeline::{
    AlphaMode, ColorSpec, FrameColorConverter, PixelSlice, allocate_vec, checked_pixel_count,
    extract_exif_orientation, validate_dimensions,
};
use crate::decode::{CANONICAL_BYTES_PER_PIXEL, DecodeError, DecodeLimits};
use crate::units::u64_from_usize;

pub(super) struct WebpAnimation {
    decoder: WebPDecoder<Cursor<Vec<u8>>>,
    limits: DecodeLimits,
    width: u32,
    height: u32,
    channels: usize,
    num_frames: u32,
    next_index: u32,
    frame_buf: Vec<u8>,
    converter: FrameColorConverter,
}

impl WebpAnimation {
    pub(super) fn open(
        bytes: Vec<u8>,
        limits: DecodeLimits,
    ) -> Result<Option<(AnimationInfo, Self)>, DecodeError> {
        let mut decoder = WebPDecoder::new(Cursor::new(bytes))
            .map_err(|error| map_webp_error(error, limits))?;
        decoder.set_memory_limit(limits.memory_ceiling_bytes);

        if !decoder.is_animated() || decoder.num_frames() <= 1 {
            return Ok(None);
        }

        let (width, height) = decoder.dimensions();
        validate_dimensions(width, height)?;
        checked_webp_canvas_bytes(width, height)?;
        let num_frames = decoder.num_frames();
        let loop_policy = match decoder.loop_count() {
            LoopCount::Forever => LoopPolicy::Infinite,
            LoopCount::Times(times) => LoopPolicy::TotalPlays(u32::from(times.get())),
        };

        let icc = decoder
            .icc_profile()
            .map_err(|error| map_webp_error(error, limits))?;
        let exif_raw = decoder
            .exif_metadata()
            .map_err(|error| map_webp_error(error, limits))?;
        let orientation = exif_raw
            .as_deref()
            .map_or_else(Default::default, extract_exif_orientation);
        let (channels, alpha) = if decoder.has_alpha() {
            (4, AlphaMode::Straight)
        } else {
            (3, AlphaMode::Opaque)
        };
        let color = icc.map_or_else(ColorSpec::srgb, ColorSpec::Icc);
        let converter = FrameColorConverter::new(
            color,
            alpha,
            orientation,
            SourceIntensityTarget::REFERENCE_WHITE,
            None,
            3,
            true,
        )?;
        let (out_w, out_h) = converter.oriented_dimensions(width, height);
        validate_dimensions(out_w, out_h)?;

        let out_bytes = decoder
            .output_buffer_size()
            .ok_or(DecodeError::SizeOverflow)?;
        // `image-webp 0.2.5` infallibly allocates an internal RGBA canvas (4 Bpp)
        // plus a per-frame buffer (up to 4 Bpp) inside `read_frame` without
        // checking `memory_limit`; account for those 8 Bpp plus canonical output.
        let webp_internal_bytes = checked_pixel_count(width, height)?
            .checked_mul(8)
            .ok_or(DecodeError::SizeOverflow)?;
        let canonical_bytes = checked_pixel_count(out_w, out_h)?
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)?;
        let required = out_bytes
            .checked_add(webp_internal_bytes)
            .and_then(|bytes| bytes.checked_add(canonical_bytes.saturating_mul(2)))
            .ok_or(DecodeError::SizeOverflow)?;
        if required > limits.memory_ceiling_bytes {
            return Err(DecodeError::OutputMemoryLimit {
                required: u64_from_usize(required),
                limit: u64_from_usize(limits.memory_ceiling_bytes),
            });
        }
        let frame_buf = allocate_vec::<u8>(out_bytes, false)?;

        let info = AnimationInfo {
            source_width: out_w,
            source_height: out_h,
            frame_count: Some(num_frames),
            loop_policy,
            first_frame_differs_from_static: false,
        };
        Ok(Some((
            info,
            Self {
                decoder,
                limits,
                width,
                height,
                channels,
                num_frames,
                next_index: 0,
                frame_buf,
                converter,
            },
        )))
    }

    pub(super) fn next_frame(
        &mut self,
        target_w: u32,
        target_h: u32,
    ) -> Result<Option<AnimationFrame>, DecodeError> {
        checked_webp_canvas_bytes(self.width, self.height)?;
        let duration_ms = match self.decoder.read_frame(&mut self.frame_buf) {
            Ok(duration) => duration,
            Err(DecodingError::NoMoreFrames) => return Ok(None),
            Err(error) => return Err(map_webp_error(error, self.limits)),
        };

        let (pixels, source_peak_nits) = self.converter.convert_frame(
            PixelSlice::U8 {
                samples: &self.frame_buf,
                channels: self.channels,
            },
            self.width,
            self.height,
            target_w,
            target_h,
            self.limits,
        )?;

        let index = self.next_index;
        self.next_index = self.next_index.saturating_add(1);
        Ok(Some(AnimationFrame {
            index,
            width: target_w,
            height: target_h,
            delay: clamp_webp_delay_ms(duration_ms),
            source_peak_nits,
            pixels,
        }))
    }

    pub(super) fn rewind(&mut self) {
        self.decoder.reset_animation();
        self.next_index = 0;
    }

    pub(super) const fn frame_count(&self) -> u32 {
        self.num_frames
    }
}

/// `image-webp 0.2.5` computes its internal canvas allocation as `width * height * 4`
/// in `u32`; reject dimensions that overflow `u32` before calling `read_frame`.
pub(super) fn checked_webp_canvas_bytes(width: u32, height: u32) -> Result<u32, DecodeError> {
    width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(DecodeError::SizeOverflow)
}

fn map_webp_error(error: DecodingError, limits: DecodeLimits) -> DecodeError {
    match error {
        DecodingError::MemoryLimitExceeded | DecodingError::ImageTooLarge => {
            DecodeError::DecoderMemoryLimit {
                limit: limits.memory_ceiling_bytes,
            }
        }
        other => DecodeError::Decoder(Box::new(other)),
    }
}
