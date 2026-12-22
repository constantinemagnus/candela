//! Streaming APNG decoder powered by `png 0.18` with full `DisposeOp`/`BlendOp`
//! compositing, 8/16-bit HDR (`cICP`/`mDCv`/`cLLi`/ICC) preservation, and
//! non-animation `IDAT` fallback skipping.

use std::io::{self, Cursor};
use std::sync::Arc;

use png::{BitDepth, BlendOp, ColorType, Decoder, DisposeOp, Limits, Reader, Transformations};

use super::{
    AnimationFrame, AnimationInfo, LoopPolicy, check_memory_budget, clamp_apng_delay,
    conversion_peak_bytes,
};
use crate::color::HDR_REFERENCE_WHITE_NITS;
use crate::decode::decoders::pipeline::{
    AlphaMode, ColorSpec, FrameColorConverter, Orientation, PixelSlice, PixelStats, TransferSpec,
    allocate_vec, canonical_to_rgba16f_bytes, checked_pixel_count, downscale_canonical_rgba16f,
    extract_exif_orientation, pack_already_premultiplied, validate_dimensions,
};
use crate::decode::decoders::png::{
    PngHeaderMetadata, extract_header_metadata, validate_png_compressed_metadata,
};
use crate::decode::{CANONICAL_BYTES_PER_PIXEL, DecodeError, DecodeLimits, LinearUnit};
use crate::units::usize_from_u32;

#[derive(Clone, Copy)]
struct PendingDisposal {
    op: DisposeOp,
    left: usize,
    top: usize,
    width: usize,
    height: usize,
}

pub(super) struct ApngAnimation {
    bytes: Arc<[u8]>,
    limits: DecodeLimits,
    reader_budget: usize,
    reader: Reader<Cursor<Arc<[u8]>>>,
    canvas_w: u32,
    canvas_h: u32,
    orientation: Orientation,
    // Both buffers contain premultiplied linear BT.2020, including during Previous disposal.
    canvas: Vec<[f32; 4]>,
    backup: Vec<[f32; 4]>,
    frame_buf: Vec<u8>,
    pending_disposal: Option<PendingDisposal>,
    idat_is_fallback: bool,
    num_frames: u32,
    next_index: u32,
    converter: FrameColorConverter,
}

impl ApngAnimation {
    #[expect(clippy::too_many_lines)]
    pub(super) fn open(
        bytes: Vec<u8>,
        limits: DecodeLimits,
    ) -> Result<Option<(AnimationInfo, Self)>, DecodeError> {
        let bytes: Arc<[u8]> = Arc::from(bytes);
        validate_png_compressed_metadata(&bytes, limits)?;
        let reader = create_png_reader(Arc::clone(&bytes), limits, limits.memory_ceiling_bytes)?;
        let Some(actl) = reader.info().animation_control() else {
            return Ok(None);
        };
        if actl.num_frames <= 1 {
            return Ok(None);
        }
        let num_frames = actl.num_frames;
        let loop_policy = if actl.num_plays == 0 {
            LoopPolicy::Infinite
        } else {
            LoopPolicy::TotalPlays(actl.num_plays)
        };
        let idat_is_fallback = reader.info().frame_control.is_none();

        let canvas_w = reader.info().width;
        let canvas_h = reader.info().height;
        validate_dimensions(canvas_w, canvas_h)?;

        let PngHeaderMetadata {
            color,
            intensity_target,
            exif_raw,
            ..
        } = extract_header_metadata(reader.info(), &bytes, limits)?;
        let orientation = exif_raw
            .as_deref()
            .map_or_else(Default::default, extract_exif_orientation);

        let (color_type, bit_depth) = reader.output_color_type();
        let is_gray = matches!(color_type, ColorType::Grayscale | ColorType::GrayscaleAlpha);
        let color_channels = if is_gray { 1 } else { 3 };
        let alpha = if matches!(color_type, ColorType::GrayscaleAlpha | ColorType::Rgba) {
            AlphaMode::Straight
        } else {
            AlphaMode::Opaque
        };
        let count = checked_pixel_count(canvas_w, canvas_h)?;
        let canvas_bytes = count
            .checked_mul(size_of::<[f32; 4]>())
            .ok_or(DecodeError::SizeOverflow)?;
        let frame_bpp = color_type
            .samples()
            .checked_mul(if bit_depth == BitDepth::Sixteen { 2 } else { 1 })
            .ok_or(DecodeError::SizeOverflow)?;
        let max_frame_bytes = count
            .checked_mul(frame_bpp)
            .ok_or(DecodeError::SizeOverflow)?;
        let canonical_bytes = count
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)?;
        // Canvas, Previous backup, decoded frame, canonical pixels, and serialized RGBA16F.
        let canvas_and_output = canvas_bytes
            .checked_mul(2)
            .and_then(|b| b.checked_add(canonical_bytes.checked_mul(2)?))
            .ok_or(DecodeError::SizeOverflow)?;
        let required = canvas_and_output
            .checked_add(max_frame_bytes)
            .ok_or(DecodeError::SizeOverflow)?;
        check_memory_budget(required, limits.memory_ceiling_bytes)?;
        let reader_budget = limits
            .memory_ceiling_bytes
            .saturating_sub(canvas_and_output);

        let linear_unit = matches!(
            color,
            ColorSpec::Enumerated {
                transfer: TransferSpec::Linear,
                ..
            } | ColorSpec::XyzLinear { .. }
        )
        .then_some(LinearUnit {
            nits: HDR_REFERENCE_WHITE_NITS,
            assumed: true,
        });

        let converter = FrameColorConverter::new(
            color,
            alpha,
            Orientation::Identity,
            intensity_target,
            linear_unit,
            color_channels,
            true,
        )?;
        let (out_w, out_h) = orientation.oriented_dimensions(canvas_w, canvas_h);
        validate_dimensions(out_w, out_h)?;

        let info = AnimationInfo {
            source_width: out_w,
            source_height: out_h,
            frame_count: Some(num_frames),
            loop_policy,
            first_frame_differs_from_static: idat_is_fallback,
        };
        Ok(Some((
            info,
            Self {
                bytes,
                limits,
                reader_budget,
                reader,
                canvas_w,
                canvas_h,
                orientation,
                canvas: allocate_vec(count, false)?,
                backup: Vec::new(),
                frame_buf: Vec::new(),
                pending_disposal: None,
                idat_is_fallback,
                num_frames,
                next_index: 0,
                converter,
            },
        )))
    }

    #[expect(clippy::too_many_lines)]
    pub(super) fn next_frame(
        &mut self,
        target_w: u32,
        target_h: u32,
    ) -> Result<Option<AnimationFrame>, DecodeError> {
        if self.next_index >= self.num_frames {
            return Ok(None);
        }

        let (fc, output_info, required_buf) = self.read_next_encoded_frame()?;
        self.apply_disposal();
        let interlaced = self.reader.info().interlaced;
        // In `png 0.18.1`, interlaced Adam7 expansion writes rows using the
        // full IHDR canvas stride (`canvas_w`) into `frame_buf[..required_buf]`,
        // even when `fcTL.width < IHDR.width`.
        let (frame_slice, src_stride_pixels) = if interlaced {
            (
                &self.frame_buf[..required_buf],
                usize_from_u32(self.canvas_w),
            )
        } else {
            (
                &self.frame_buf[..output_info.buffer_size()],
                usize_from_u32(output_info.width),
            )
        };

        let rect = clipped_rect(
            usize_from_u32(fc.x_offset),
            usize_from_u32(fc.y_offset),
            usize_from_u32(output_info.width),
            usize_from_u32(output_info.height),
            usize_from_u32(self.canvas_w),
            usize_from_u32(self.canvas_h),
        );

        // Per APNG spec, `DisposeOp::Previous` on frame 0 is treated as `Background`.
        let effective_dispose = if self.next_index == 0 && fc.dispose_op == DisposeOp::Previous {
            DisposeOp::Background
        } else {
            fc.dispose_op
        };
        if effective_dispose == DisposeOp::Previous {
            let rect_pixels = rect
                .width
                .checked_mul(rect.height)
                .ok_or(DecodeError::SizeOverflow)?;
            if self.backup.len() < rect_pixels {
                let backup_after = rect_pixels
                    .max(self.backup.capacity())
                    .checked_mul(size_of::<[f32; 4]>())
                    .ok_or(DecodeError::SizeOverflow)?;
                let canvas_bytes = self
                    .canvas
                    .len()
                    .checked_mul(size_of::<[f32; 4]>())
                    .ok_or(DecodeError::SizeOverflow)?;
                let canonical_bytes = self
                    .canvas
                    .len()
                    .checked_mul(CANONICAL_BYTES_PER_PIXEL)
                    .ok_or(DecodeError::SizeOverflow)?;
                let target_bytes = checked_pixel_count(target_w, target_h)?
                    .checked_mul(CANONICAL_BYTES_PER_PIXEL)
                    .ok_or(DecodeError::SizeOverflow)?;
                let (out_w, out_h) = self
                    .orientation
                    .oriented_dimensions(self.canvas_w, self.canvas_h);
                let conversion_peak = conversion_peak_bytes(
                    canonical_bytes,
                    target_bytes,
                    (out_w, out_h) != (target_w, target_h),
                )?;
                let peak = canvas_bytes
                    .checked_add(backup_after)
                    .and_then(|b| b.checked_add(self.frame_buf.capacity()))
                    .and_then(|b| b.checked_add(conversion_peak))
                    .ok_or(DecodeError::SizeOverflow)?;
                check_memory_budget(peak, self.limits.memory_ceiling_bytes)?;
                self.backup = allocate_vec(rect_pixels, false)?;
            }
        }
        let channels = output_info.color_type.samples();
        let wide = output_info.bit_depth == BitDepth::Sixteen;
        let mut words = allocate_vec::<u16>(if wide { rect.width * channels } else { 0 }, false)?;
        let mut linear = allocate_vec::<[f32; 4]>(rect.width, false)?;
        let sample_bytes = if wide { 2 } else { 1 };
        for y in 0..rect.height {
            let offset = y * src_stride_pixels * channels * sample_bytes;
            let encoded = &frame_slice[offset..offset + rect.width * channels * sample_bytes];
            let pixels = if wide {
                for (word, pair) in words.iter_mut().zip(encoded.as_chunks::<2>().0) {
                    *word = u16::from_be_bytes(*pair);
                }
                PixelSlice::U16 {
                    samples: &words,
                    channels,
                }
            } else {
                PixelSlice::U8 {
                    samples: encoded,
                    channels,
                }
            };
            self.converter.linear_row(pixels, &mut linear)?;
            let start = (rect.top + y) * usize_from_u32(self.canvas_w) + rect.left;
            let dst = &mut self.canvas[start..start + rect.width];
            if effective_dispose == DisposeOp::Previous {
                self.backup[y * rect.width..(y + 1) * rect.width].copy_from_slice(dst);
            }
            match fc.blend_op {
                BlendOp::Source => dst.copy_from_slice(&linear),
                BlendOp::Over => {
                    for (background, foreground) in dst.iter_mut().zip(&linear) {
                        let remaining = 1.0 - foreground[3];
                        for (d, s) in background.iter_mut().zip(foreground) {
                            *d = s + *d * remaining;
                        }
                    }
                }
            }
        }

        self.pending_disposal = Some(PendingDisposal {
            op: effective_dispose,
            left: rect.left,
            top: rect.top,
            width: rect.width,
            height: rect.height,
        });

        let (pixels, source_peak_nits) = self.render_canvas(target_w, target_h)?;
        let index = self.next_index;
        self.next_index = self.next_index.saturating_add(1);
        Ok(Some(AnimationFrame {
            index,
            width: target_w,
            height: target_h,
            delay: clamp_apng_delay(fc.delay_num, fc.delay_den),
            source_peak_nits,
            pixels,
        }))
    }

    fn apply_disposal(&mut self) {
        // Apply the previous frame's disposal before compositing this frame.
        if let Some(disposal) = self.pending_disposal.take() {
            let stride = usize_from_u32(self.canvas_w);
            for y in 0..disposal.height {
                let start = (disposal.top + y) * stride + disposal.left;
                let dst = &mut self.canvas[start..start + disposal.width];
                match disposal.op {
                    DisposeOp::None => break,
                    DisposeOp::Background => dst.fill([0.0; 4]),
                    DisposeOp::Previous => {
                        let offset = y * disposal.width;
                        dst.copy_from_slice(&self.backup[offset..offset + disposal.width]);
                    }
                }
            }
        }
    }

    fn render_canvas(&self, target_w: u32, target_h: u32) -> Result<(Vec<u8>, f32), DecodeError> {
        let (out_w, out_h) = self
            .orientation
            .oriented_dimensions(self.canvas_w, self.canvas_h);
        let retained = self
            .canvas
            .len()
            .checked_add(self.backup.capacity())
            .and_then(|n| n.checked_mul(size_of::<[f32; 4]>()))
            .and_then(|b| b.checked_add(self.frame_buf.capacity()))
            .ok_or(DecodeError::SizeOverflow)?;
        let canonical_bytes = self
            .canvas
            .len()
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)?;
        let target_bytes = checked_pixel_count(target_w, target_h)?
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)?;
        let scaling = (out_w, out_h) != (target_w, target_h);
        let conversion_peak = conversion_peak_bytes(canonical_bytes, target_bytes, scaling)?;
        let peak = retained
            .checked_add(conversion_peak)
            .ok_or(DecodeError::SizeOverflow)?;
        check_memory_budget(peak, self.limits.memory_ceiling_bytes)?;
        let remaining_limits = DecodeLimits {
            memory_ceiling_bytes: self.limits.memory_ceiling_bytes.saturating_sub(retained),
        };

        let width = usize_from_u32(out_w);
        let mut canonical = allocate_vec(self.canvas.len(), true)?;
        let mut stats = PixelStats::EMPTY;
        for (i, pixel) in canonical.iter_mut().enumerate() {
            let (x, y) =
                self.orientation
                    .source_coords(i % width, i / width, width, usize_from_u32(out_h));
            let [red, green, blue, alpha] = self.canvas[y * usize_from_u32(self.canvas_w) + x];
            if alpha > 0.0 {
                stats.add(&[red / alpha, green / alpha, blue / alpha]);
            }
            *pixel = pack_already_premultiplied(&[red, green, blue], alpha)?;
        }
        let source_peak_nits = self.converter.frame_peak(&stats);
        if scaling {
            canonical = downscale_canonical_rgba16f(
                &canonical,
                out_w,
                out_h,
                target_w,
                target_h,
                remaining_limits,
            )?;
        }
        let pixels = canonical_to_rgba16f_bytes(&canonical, remaining_limits)?;

        Ok((pixels, source_peak_nits))
    }

    pub(super) fn rewind(&mut self) -> Result<(), DecodeError> {
        self.reader = create_png_reader(Arc::clone(&self.bytes), self.limits, self.reader_budget)?;
        self.canvas.fill([0.0; 4]);
        self.pending_disposal = None;
        self.next_index = 0;
        Ok(())
    }

    pub(super) const fn frame_count(&self) -> u32 {
        self.num_frames
    }

    fn read_next_encoded_frame(
        &mut self,
    ) -> Result<(png::FrameControl, png::OutputInfo, usize), DecodeError> {
        // Advance `png` reader to this frame's `fcTL` + `IDAT`/`fdAT`:
        // - Frame 0 with `fcTL` before `IDAT`: `read_info()` already loaded it.
        // - Frame 0 with fallback `IDAT`: `next_frame_info()` skips `IDAT` and loads frame 0's `fcTL`.
        // - Frame `i >= 1`: `next_frame_info()` loads frame `i`'s `fcTL`.
        let fc = if self.next_index == 0 && !self.idat_is_fallback {
            self.reader
                .info()
                .frame_control
                .ok_or_else(|| apng_err("APNG frame 0 missing frame_control"))?
        } else {
            *self
                .reader
                .next_frame_info()
                .map_err(|error| map_png_error(error, self.limits))?
        };
        let required_buf = self
            .reader
            .output_buffer_size()
            .ok_or(DecodeError::SizeOverflow)?;
        let canvas_and_backup = self
            .canvas
            .len()
            .checked_add(self.backup.capacity())
            .and_then(|n| n.checked_mul(size_of::<[f32; 4]>()))
            .ok_or(DecodeError::SizeOverflow)?;
        let frame_after = self.frame_buf.capacity().max(required_buf);
        let canonical_bytes = self
            .canvas
            .len()
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)?;
        let total = canvas_and_backup
            .checked_add(frame_after)
            .and_then(|b| b.checked_add(canonical_bytes.checked_mul(2)?))
            .ok_or(DecodeError::SizeOverflow)?;
        check_memory_budget(total, self.limits.memory_ceiling_bytes)?;
        if self.frame_buf.len() < required_buf {
            self.frame_buf
                .try_reserve(required_buf - self.frame_buf.len())
                .map_err(|source| DecodeError::ScratchAllocation {
                    required: required_buf,
                    source,
                })?;
            self.frame_buf.resize(required_buf, 0);
        }
        let output_info = self
            .reader
            .next_frame(&mut self.frame_buf[..required_buf])
            .map_err(|error| map_png_error(error, self.limits))?;
        Ok((fc, output_info, required_buf))
    }
}

#[derive(Clone, Copy)]
struct ClippedRect {
    left: usize,
    top: usize,
    width: usize,
    height: usize,
}

fn clipped_rect(
    left: usize,
    top: usize,
    width: usize,
    height: usize,
    canvas_w: usize,
    canvas_h: usize,
) -> ClippedRect {
    if left >= canvas_w || top >= canvas_h || width == 0 || height == 0 {
        return ClippedRect {
            left: 0,
            top: 0,
            width: 0,
            height: 0,
        };
    }
    ClippedRect {
        left,
        top,
        width: width.min(canvas_w - left),
        height: height.min(canvas_h - top),
    }
}

fn create_png_reader(
    bytes: Arc<[u8]>,
    limits: DecodeLimits,
    budget_bytes: usize,
) -> Result<Reader<Cursor<Arc<[u8]>>>, DecodeError> {
    let mut decoder = Decoder::new_with_limits(
        Cursor::new(bytes),
        Limits {
            bytes: budget_bytes.max(1),
        },
    );
    decoder.set_transformations(Transformations::EXPAND);
    decoder
        .read_info()
        .map_err(|error| map_png_error(error, limits))
}

fn map_png_error(error: png::DecodingError, limits: DecodeLimits) -> DecodeError {
    match error {
        png::DecodingError::LimitsExceeded => DecodeError::DecoderMemoryLimit {
            limit: limits.memory_ceiling_bytes,
        },
        other => DecodeError::Decoder(Box::new(other)),
    }
}

fn apng_err(message: &'static str) -> DecodeError {
    DecodeError::Decoder(Box::new(io::Error::new(
        io::ErrorKind::InvalidData,
        message,
    )))
}
