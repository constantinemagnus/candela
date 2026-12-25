//! Streaming APNG decoder powered by `png 0.18` with full `DisposeOp`/`BlendOp`
//! compositing, 8/16-bit HDR (`cICP`/`mDCv`/`cLLi`/ICC) preservation, and
//! non-animation `IDAT` fallback skipping.

use std::io::{self, Cursor};

use png::{BitDepth, BlendOp, ColorType, DisposeOp, Reader};
use rayon::prelude::*;

use super::{
    AnimationFrame, AnimationInfo, ClippedRect, LoopPolicy, SharedBytes, check_memory_budget,
    clamp_apng_delay, clipped_rect,
};
use crate::decode::decoders::pipeline::{
    AlphaMode, CHUNK_PIXELS, FrameColorConverter, Orientation, PixelSlice, allocate_vec,
    checked_pixel_count, extract_exif_orientation, pack_premultiplied_canvas_rgba16f,
    validate_dimensions,
};
use crate::decode::decoders::png::{
    PngHeaderMetadata, assumed_linear_unit, extract_header_metadata, map_png_error, open_reader,
};
use crate::decode::{CANONICAL_BYTES_PER_PIXEL, DecodeError, DecodeLimits};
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
    bytes: SharedBytes,
    limits: DecodeLimits,
    reader_budget: usize,
    reader: Reader<Cursor<SharedBytes>>,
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
    pub(super) fn open(
        bytes: Vec<u8>,
        limits: DecodeLimits,
    ) -> Result<Option<(AnimationInfo, Self)>, DecodeError> {
        let bytes = SharedBytes::new(bytes);
        let reader = create_png_reader(bytes.clone(), limits, limits.memory_ceiling_bytes)?;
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
        } = extract_header_metadata(reader.info(), bytes.as_ref(), limits)?;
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

        let linear_unit = assumed_linear_unit(&color);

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
        let interlaced = self.reader.info().interlaced;
        // In `png 0.18.1`, interlaced Adam7 expansion writes rows using the
        // full IHDR canvas stride (`canvas_w`) into `frame_buf[..required_buf]`,
        // even when `fcTL.width < IHDR.width`.
        let (frame_slice_len, src_stride_pixels) = if interlaced {
            (required_buf, usize_from_u32(self.canvas_w))
        } else {
            (output_info.buffer_size(), usize_from_u32(output_info.width))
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
        let skip_disposal = fc.blend_op == BlendOp::Source
            && effective_dispose != DisposeOp::Previous
            && self.pending_disposal.is_some_and(|d| {
                rect.left <= d.left
                    && rect.top <= d.top
                    && rect.left + rect.width >= d.left + d.width
                    && rect.top + rect.height >= d.top + d.height
            });
        if skip_disposal {
            self.pending_disposal = None;
        } else {
            self.apply_disposal();
        }

        if effective_dispose == DisposeOp::Previous {
            let rect_pixels = rect
                .width
                .checked_mul(rect.height)
                .ok_or(DecodeError::SizeOverflow)?;
            if self.backup.len() < rect_pixels {
                let conversion_peak = self.render_peak_bytes(target_w, target_h)?;
                self.check_live_budget(
                    rect_pixels.max(self.backup.capacity()),
                    self.frame_buf.capacity(),
                    conversion_peak,
                )?;
                self.backup = allocate_vec(rect_pixels, false)?;
            }
        }

        if rect.width > 0 && rect.height > 0 {
            let channels = output_info.color_type.samples();
            let wide = output_info.bit_depth == BitDepth::Sixteen;
            let frame_slice = &self.frame_buf[..frame_slice_len];
            let rect_pixels = rect
                .width
                .checked_mul(rect.height)
                .ok_or(DecodeError::SizeOverflow)?;
            let u16_table = if wide {
                self.converter.direct_u16_table(rect_pixels)?
            } else {
                None
            };
            let canvas_w = usize_from_u32(self.canvas_w);
            let canvas_rect_rows =
                &mut self.canvas[rect.top * canvas_w..(rect.top + rect.height) * canvas_w];
            let workers = composite_workers(rect_pixels, rect.height, rayon::current_num_threads());
            if workers <= 1 {
                let backup_rows = (effective_dispose == DisposeOp::Previous)
                    .then(|| &mut self.backup[..rect.height * rect.width]);
                composite_apng_band(
                    &self.converter,
                    canvas_w,
                    0,
                    canvas_rect_rows,
                    backup_rows,
                    frame_slice,
                    src_stride_pixels,
                    rect,
                    channels,
                    wide,
                    fc.blend_op,
                    u16_table,
                )?;
            } else {
                let rows_per_band = rect.height.div_ceil(workers).max(1);
                let canvas_band_len = rows_per_band * canvas_w;
                if effective_dispose == DisposeOp::Previous {
                    let backup_band_len = rows_per_band * rect.width;
                    let backup_rect_rows = &mut self.backup[..rect.height * rect.width];
                    canvas_rect_rows
                        .par_chunks_mut(canvas_band_len)
                        .zip(backup_rect_rows.par_chunks_mut(backup_band_len))
                        .enumerate()
                        .try_for_each(|(band_idx, (canvas_band, backup_band))| {
                            composite_apng_band(
                                &self.converter,
                                canvas_w,
                                band_idx * rows_per_band,
                                canvas_band,
                                Some(backup_band),
                                frame_slice,
                                src_stride_pixels,
                                rect,
                                channels,
                                wide,
                                fc.blend_op,
                                u16_table,
                            )
                        })?;
                } else {
                    canvas_rect_rows
                        .par_chunks_mut(canvas_band_len)
                        .enumerate()
                        .try_for_each(|(band_idx, canvas_band)| {
                            composite_apng_band(
                                &self.converter,
                                canvas_w,
                                band_idx * rows_per_band,
                                canvas_band,
                                None,
                                frame_slice,
                                src_stride_pixels,
                                rect,
                                channels,
                                wide,
                                fc.blend_op,
                                u16_table,
                            )
                        })?;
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
            if disposal.op == DisposeOp::Background
                && disposal.left == 0
                && disposal.width == stride
            {
                let start = disposal.top * stride;
                let end = (disposal.top + disposal.height) * stride;
                self.canvas[start..end].fill([0.0; 4]);
                return;
            }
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

    fn render_peak_bytes(&self, target_w: u32, target_h: u32) -> Result<usize, DecodeError> {
        let (out_w, out_h) = self
            .orientation
            .oriented_dimensions(self.canvas_w, self.canvas_h);
        let canonical_bytes = self
            .canvas
            .len()
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)?;
        if (out_w, out_h) == (target_w, target_h) {
            Ok(canonical_bytes)
        } else {
            let target_bytes = checked_pixel_count(target_w, target_h)?
                .checked_mul(CANONICAL_BYTES_PER_PIXEL)
                .ok_or(DecodeError::SizeOverflow)?;
            canonical_bytes
                .checked_add(target_bytes)
                .ok_or(DecodeError::SizeOverflow)
        }
    }

    fn check_live_budget(
        &self,
        backup_pixels: usize,
        frame_buf_bytes: usize,
        conversion_bytes: usize,
    ) -> Result<usize, DecodeError> {
        let retained = self
            .canvas
            .len()
            .checked_add(backup_pixels)
            .and_then(|n| n.checked_mul(size_of::<[f32; 4]>()))
            .and_then(|b| b.checked_add(frame_buf_bytes))
            .ok_or(DecodeError::SizeOverflow)?;
        let peak = retained
            .checked_add(conversion_bytes)
            .ok_or(DecodeError::SizeOverflow)?;
        check_memory_budget(peak, self.limits.memory_ceiling_bytes)?;
        Ok(retained)
    }

    fn render_canvas(&self, target_w: u32, target_h: u32) -> Result<(Vec<u8>, f32), DecodeError> {
        let conversion_peak = self.render_peak_bytes(target_w, target_h)?;
        let retained = self.check_live_budget(
            self.backup.capacity(),
            self.frame_buf.capacity(),
            conversion_peak,
        )?;
        let remaining_limits = DecodeLimits {
            memory_ceiling_bytes: self.limits.memory_ceiling_bytes.saturating_sub(retained),
        };
        pack_premultiplied_canvas_rgba16f(
            &self.canvas,
            self.canvas_w,
            self.canvas_h,
            self.orientation,
            target_w,
            target_h,
            &self.converter,
            remaining_limits,
        )
    }

    pub(super) fn rewind(&mut self) -> Result<(), DecodeError> {
        self.reader = create_png_reader(self.bytes.clone(), self.limits, self.reader_budget)?;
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
        let frame_after = self.frame_buf.capacity().max(required_buf);
        let worst_conversion = self
            .canvas
            .len()
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .and_then(|b| b.checked_mul(2))
            .ok_or(DecodeError::SizeOverflow)?;
        self.check_live_budget(self.backup.capacity(), frame_after, worst_conversion)?;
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

/// Rows that each worker of [`composite_workers`] has at least.
const MIN_ROWS_PER_WORKER: usize = 8;

/// How many threads composite a frame of `pixels` pixels in `rows` rows.
///
/// INVARIANT: each worker holds row buffers of up to 56 bytes per column, which
/// the memory checks don't count. With at least 8 rows per worker they fit into
/// the 8 bytes per pixel that the checks count for the output, which doesn't
/// exist yet (`row_buffers_fit_the_output_that_is_not_allocated_yet`).
fn composite_workers(pixels: usize, rows: usize, threads: usize) -> usize {
    threads
        .min(pixels.div_ceil(CHUNK_PIXELS))
        .min(rows / MIN_ROWS_PER_WORKER)
        .max(1)
}

#[expect(clippy::too_many_arguments)]
fn composite_apng_band(
    converter: &FrameColorConverter,
    canvas_w: usize,
    band_start_y: usize,
    canvas_band: &mut [[f32; 4]],
    mut backup_band: Option<&mut [[f32; 4]]>,
    frame_slice: &[u8],
    src_stride_pixels: usize,
    rect: ClippedRect,
    channels: usize,
    wide: bool,
    blend_op: BlendOp,
    u16_table: Option<&[f32]>,
) -> Result<(), DecodeError> {
    let mut scratch = converter.new_linear_row_scratch(rect.width)?;
    let mut words = if wide {
        allocate_vec::<u16>(rect.width * channels, false)?
    } else {
        Vec::new()
    };
    let mut linear = if blend_op == BlendOp::Over {
        allocate_vec::<[f32; 4]>(rect.width, false)?
    } else {
        Vec::new()
    };
    let sample_bytes = if wide { 2 } else { 1 };
    let src_row_bytes = rect.width * channels * sample_bytes;
    let src_stride_bytes = src_stride_pixels * channels * sample_bytes;

    for (local_y, canvas_row) in canvas_band.chunks_exact_mut(canvas_w).enumerate() {
        let y = band_start_y + local_y;
        let offset = y * src_stride_bytes;
        let encoded = &frame_slice[offset..offset + src_row_bytes];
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
        let dst = &mut canvas_row[rect.left..rect.left + rect.width];
        if let Some(backup) = backup_band.as_deref_mut() {
            backup[local_y * rect.width..(local_y + 1) * rect.width].copy_from_slice(dst);
        }
        match blend_op {
            BlendOp::Source => {
                converter.convert_linear_row(pixels, dst, &mut scratch, u16_table)?;
            }
            BlendOp::Over => {
                converter.convert_linear_row(pixels, &mut linear, &mut scratch, u16_table)?;
                for (background, foreground) in dst.iter_mut().zip(&linear) {
                    let remaining = 1.0 - foreground[3];
                    for (d, s) in background.iter_mut().zip(foreground) {
                        *d = s + *d * remaining;
                    }
                }
            }
        }
    }
    Ok(())
}

fn create_png_reader(
    bytes: SharedBytes,
    limits: DecodeLimits,
    budget_bytes: usize,
) -> Result<Reader<Cursor<SharedBytes>>, DecodeError> {
    open_reader(Cursor::new(bytes), limits, budget_bytes.max(1))
}

fn apng_err(message: &'static str) -> DecodeError {
    DecodeError::Decoder(Box::new(io::Error::new(
        io::ErrorKind::InvalidData,
        message,
    )))
}

#[cfg(test)]
mod tests {
    use super::{CANONICAL_BYTES_PER_PIXEL, composite_workers};

    #[test]
    fn row_buffers_fit_the_output_that_is_not_allocated_yet() {
        // 16-bit RGBA samples, CMS input, RGB, alpha and linear RGBA.
        let row_buffers = 4 * size_of::<u16>()
            + 4 * size_of::<f32>()
            + size_of::<[f32; 3]>()
            + size_of::<f32>()
            + size_of::<[f32; 4]>();
        for width in [1, 1_920, 65_536, 1_000_000] {
            for rows in [8, 9, 12, 100, 1_080] {
                for threads in [1, 12, 256] {
                    let workers = composite_workers(width * rows, rows, threads);
                    assert!(
                        workers * row_buffers <= rows * CANONICAL_BYTES_PER_PIXEL,
                        "{workers} workers for {width}x{rows}"
                    );
                }
            }
        }
        assert_eq!(composite_workers(1_920 * 1_080, 1_080, 12), 12);
        assert_eq!(composite_workers(1_000_000, 1, 12), 1);
    }
}
