//! Streaming animated WebP decoder powered by `image-webp 0.2`.
//!
//! `WebPDecoder::read_frame` performs WebP canvas compositing (sub-frame
//! offsets, alpha blending, and background disposal) internally; this module
//! streams each composited frame through [`FrameColorConverter`] into linear
//! BT.2020 RGBA16F.

use std::io::Cursor;

use image_webp::{DecodingError, LoopCount, WebPDecoder};

use super::super::webp::{checked_webp_canvas_bytes, read_metadata, webp_error};
use super::{AnimationFrame, AnimationInfo, LoopPolicy, check_memory_budget, clamp_webp_delay_ms};
use crate::decode::decoders::pipeline::{
    AlphaMode, ColorSpec, FrameColorConverter, PixelSlice, allocate_vec, checked_pixel_count,
    copy_bytes, extract_exif_orientation, validate_dimensions,
};
use crate::decode::{CANONICAL_BYTES_PER_PIXEL, DecodeError, DecodeLimits};
use crate::units::usize_from_u32;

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
        let metadata = read_metadata(&bytes, limits)?;
        let orientation = metadata
            .exif
            .map_or_else(Default::default, extract_exif_orientation);
        // Nothing else is in memory yet, and `read_metadata` limits its size.
        let icc = metadata.icc.map(copy_bytes).transpose()?;
        let mut decoder =
            WebPDecoder::new(Cursor::new(bytes)).map_err(|error| webp_error(error, limits))?;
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

        let (channels, alpha) = if decoder.has_alpha() {
            (4, AlphaMode::Straight)
        } else {
            (3, AlphaMode::Opaque)
        };
        let color = icc.map_or_else(ColorSpec::srgb, ColorSpec::Icc);
        let converter = FrameColorConverter::new(color, alpha, orientation, None, None, 3, true)?;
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
            .and_then(|bytes| bytes.checked_add(canonical_bytes.checked_mul(2)?))
            .ok_or(DecodeError::SizeOverflow)?;
        check_memory_budget(required, limits.memory_ceiling_bytes)?;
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
        let canvas_bytes = usize_from_u32(checked_webp_canvas_bytes(self.width, self.height)?);
        let duration_ms = match self.decoder.read_frame(&mut self.frame_buf) {
            Ok(duration) => duration,
            Err(DecodingError::NoMoreFrames) => return Ok(None),
            Err(error) => return Err(webp_error(error, self.limits)),
        };

        // INVARIANT: the frame and the canvas that `image-webp` keeps count beside
        // the conversion (`webp_conversion_fits_beside_the_frame_and_its_canvas`).
        let remaining_limits = DecodeLimits {
            memory_ceiling_bytes: self
                .limits
                .memory_ceiling_bytes
                .saturating_sub(self.frame_buf.len())
                .saturating_sub(canvas_bytes),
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
            remaining_limits,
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
