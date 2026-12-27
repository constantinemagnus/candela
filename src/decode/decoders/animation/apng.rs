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
    AlphaMode, CHUNK_PIXELS, FrameColorConverter, Orientation, PixelSlice, U16_TABLE_BYTES,
    allocate_vec, canvas_worker_bytes, checked_pixel_count, extract_exif_orientation,
    pack_premultiplied_canvas_rgba16f, validate_dimensions,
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
    /// Kept for later frames while [`Self::check_live_budget`] finds room for it.
    u16_table: Option<Vec<f32>>,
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
                u16_table: None,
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
                // The old one, already restored, must not stay beside the new one.
                self.backup = Vec::new();
                self.backup = allocate_vec(rect_pixels, false)?;
            }
        }

        if rect.width > 0 && rect.height > 0 {
            let channels = output_info.color_type.samples();
            let wide = output_info.bit_depth == BitDepth::Sixteen;
            let rect_pixels = rect
                .width
                .checked_mul(rect.height)
                .ok_or(DecodeError::SizeOverflow)?;
            let workers = composite_workers(rect_pixels, rect.height, rayon::current_num_threads());
            let row_buffers =
                row_buffer_bytes(&self.converter, rect.width, channels, wide, fc.blend_op)
                    .checked_mul(workers)
                    .ok_or(DecodeError::SizeOverflow)?;
            let held = self.held_bytes(self.backup.capacity(), self.frame_buf.capacity())?;
            self.check_beside(held, row_buffers, row_buffers)?;
            if wide && self.u16_table.is_none() {
                let (_, conversion) = self.conversion_step(self.worst_conversion_bytes()?)?;
                let room = self.table_room(held, conversion.max(row_buffers));
                self.u16_table = self.converter.u16_table(rect_pixels, room)?;
            }
            let frame_slice = &self.frame_buf[..frame_slice_len];
            let u16_table = self.u16_table.as_deref();
            let canvas_w = usize_from_u32(self.canvas_w);
            let canvas_rect_rows =
                &mut self.canvas[rect.top * canvas_w..(rect.top + rect.height) * canvas_w];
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

    /// The canvas, its backup and the encoded frame.
    fn held_bytes(
        &self,
        backup_pixels: usize,
        frame_buf_bytes: usize,
    ) -> Result<usize, DecodeError> {
        self.canvas
            .len()
            .checked_add(backup_pixels)
            .and_then(|n| n.checked_mul(size_of::<[f32; 4]>()))
            .and_then(|b| b.checked_add(frame_buf_bytes))
            .ok_or(DecodeError::SizeOverflow)
    }

    /// The most that [`Self::render_peak_bytes`] is for targets up to the size of
    /// the canvas.
    fn worst_conversion_bytes(&self) -> Result<usize, DecodeError> {
        self.canvas
            .len()
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .and_then(|b| b.checked_mul(2))
            .ok_or(DecodeError::SizeOverflow)
    }

    /// What is left for the transfer table when a step needs up to `step_bytes`.
    fn table_room(&self, held_bytes: usize, step_bytes: usize) -> usize {
        self.limits
            .memory_ceiling_bytes
            .saturating_sub(held_bytes)
            .saturating_sub(step_bytes)
    }

    /// Checks the memory for a step that needs `required_bytes`, and up to
    /// `step_bytes` if there is room. Frees the transfer table if it does not fit
    /// beside those, so it never makes a step fail. Returns what is held then.
    fn check_beside(
        &mut self,
        held_bytes: usize,
        required_bytes: usize,
        step_bytes: usize,
    ) -> Result<usize, DecodeError> {
        let peak = held_bytes
            .checked_add(required_bytes)
            .ok_or(DecodeError::SizeOverflow)?;
        check_memory_budget(peak, self.limits.memory_ceiling_bytes)?;
        if self.table_room(held_bytes, step_bytes) < U16_TABLE_BYTES {
            self.u16_table = None;
        }
        let table_bytes = self.u16_table.as_ref().map_or(0, |_| U16_TABLE_BYTES);
        Ok(held_bytes + table_bytes)
    }

    /// What a conversion with an output of `conversion_bytes` needs, and what it
    /// takes if there is room.
    ///
    /// INVARIANT: it needs the finished frame and what one thread allocates, which
    /// is more than the frame if the canvas is small and turned
    /// (`a_turned_apng_counts_the_pixels_gathered_beside_its_transfer_table`). More
    /// threads may take as much as the output, and `frame_workers` limits them to
    /// what is left.
    fn conversion_step(&self, conversion_bytes: usize) -> Result<(usize, usize), DecodeError> {
        let one_thread = self
            .canvas
            .len()
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)?
            .checked_add(canvas_worker_bytes(
                self.orientation,
                self.canvas_w,
                self.canvas_h,
            )?)
            .ok_or(DecodeError::SizeOverflow)?;
        let required = conversion_bytes.max(one_thread);
        Ok((required, conversion_bytes.saturating_mul(2).max(required)))
    }

    /// [`Self::check_beside`] for a conversion (see [`Self::conversion_step`]).
    fn check_live_budget(
        &mut self,
        backup_pixels: usize,
        frame_buf_bytes: usize,
        conversion_bytes: usize,
    ) -> Result<usize, DecodeError> {
        let held = self.held_bytes(backup_pixels, frame_buf_bytes)?;
        let (required, step) = self.conversion_step(conversion_bytes)?;
        self.check_beside(held, required, step)
    }

    fn render_canvas(
        &mut self,
        target_w: u32,
        target_h: u32,
    ) -> Result<(Vec<u8>, f32), DecodeError> {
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
        let worst_conversion = self.worst_conversion_bytes()?;
        self.check_live_budget(self.backup.capacity(), frame_after, worst_conversion)?;
        if self.frame_buf.len() < required_buf {
            self.frame_buf
                .try_reserve_exact(required_buf - self.frame_buf.len())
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
/// INVARIANT: each worker holds [`row_buffer_bytes`], up to 56 bytes per column.
/// With at least 8 rows per worker they fit into the 8 bytes per pixel that were
/// checked for the output, which doesn't exist yet
/// (`row_buffers_fit_the_output_that_is_not_allocated_yet`). One worker for fewer
/// rows can need more, so they are checked themselves
/// (`row_buffers_of_a_short_apng_count_beside_its_transfer_table`).
fn composite_workers(pixels: usize, rows: usize, threads: usize) -> usize {
    threads
        .min(pixels.div_ceil(CHUNK_PIXELS))
        .min(rows / MIN_ROWS_PER_WORKER)
        .max(1)
}

/// What each worker allocates in [`composite_apng_band`].
fn row_buffer_bytes(
    converter: &FrameColorConverter,
    width: usize,
    channels: usize,
    wide: bool,
    blend_op: BlendOp,
) -> usize {
    let words = if wide { channels * size_of::<u16>() } else { 0 };
    let linear = if blend_op == BlendOp::Over {
        size_of::<[f32; 4]>()
    } else {
        0
    };
    converter.linear_row_scratch_bytes(width) + width * (words + linear)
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
    use png::{BlendOp, DisposeOp};

    use super::{
        ApngAnimation, CANONICAL_BYTES_PER_PIXEL, DecodeError, DecodeLimits, U16_TABLE_BYTES,
        composite_workers,
    };

    /// One row is composited by one worker, whose buffers take more than what is
    /// checked for the output.
    #[test]
    fn row_buffers_of_a_short_apng_count_beside_its_transfer_table() {
        const WIDTH: u32 = 32_768;
        const PIXELS: usize = WIDTH as usize;
        let steps = [
            (DisposeOp::None, BlendOp::Source),
            (DisposeOp::Previous, BlendOp::Over),
            (DisposeOp::None, BlendOp::Over),
        ];
        let mut file = Vec::new();
        let mut encoder = png::Encoder::new(&mut file, WIDTH, 1);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Sixteen);
        encoder.set_animated(3, 0).expect("animated");
        let mut writer = encoder.write_header().expect("header");
        for (frame, (dispose, blend)) in steps.into_iter().enumerate() {
            writer.set_dispose_op(dispose).expect("dispose");
            writer.set_blend_op(blend).expect("blend");
            let samples: Vec<u8> = (0..PIXELS * 8)
                .map(|index| (index * (frame + 3) % 251).to_le_bytes()[0])
                .collect();
            writer.write_image_data(&samples).expect("frame");
        }
        writer.finish().expect("finish");

        // Encoded samples, blended row, and a batch of colors with alpha.
        let row_buffers = |blend| {
            let linear = if blend == BlendOp::Over { 16 } else { 0 };
            PIXELS * (8 + linear) + 1_024 * 16
        };
        // The pixels of each frame, and whether a table was beside them. Rendering
        // needs less than compositing here, so it frees no table.
        let play = |memory_ceiling_bytes: usize| {
            let limits = DecodeLimits {
                memory_ceiling_bytes,
            };
            let (_, mut stream) = ApngAnimation::open(file.clone(), limits)
                .expect("open")
                .expect("animated");
            let mut frames = Vec::new();
            let mut tables = Vec::new();
            for (_, blend) in steps {
                let frame = stream.next_frame(WIDTH, 1)?.expect("frame");
                let table = stream.u16_table.as_ref();
                let live = stream.canvas.capacity() * 16
                    + stream.backup.capacity() * 16
                    + stream.frame_buf.capacity()
                    + row_buffers(blend)
                    + table.map_or(0, |table| table.capacity() * size_of::<f32>());
                assert!(
                    live <= memory_ceiling_bytes,
                    "{live} of {memory_ceiling_bytes}"
                );
                frames.push(frame.pixels);
                tables.push(table.is_some());
            }
            Ok::<_, DecodeError>((frames, tables))
        };
        let (expected, tables) = play(1 << 26).expect("room for everything");
        assert_eq!(tables, [true; 3]);
        // The canvas, its backup, the encoded frame and the row buffers.
        let least = PIXELS * (16 + 16 + 8) + row_buffers(BlendOp::Over);
        for (ceiling, expected_tables) in [
            (least, [true, false, false]),
            (least + U16_TABLE_BYTES - 1, [true, false, false]),
            // Then the backup stays, and a conversion could need the space.
            (least + U16_TABLE_BYTES, [true, true, false]),
        ] {
            let (frames, tables) = play(ceiling).expect("enough memory");
            assert!(frames == expected, "{ceiling}");
            assert_eq!(tables, expected_tables, "{ceiling}");
        }
        assert!(matches!(
            play(least - 1),
            Err(DecodeError::OutputMemoryLimit { required, .. })
                if required == crate::units::u64_from_usize(least)
        ));
    }

    #[test]
    fn an_apng_gives_up_its_transfer_table_when_memory_is_short() {
        const WIDTH: u32 = 256;
        const HEIGHT: u32 = 128;
        const PIXELS: usize = (WIDTH * HEIGHT) as usize;
        let mut file = Vec::new();
        let mut encoder = png::Encoder::new(&mut file, WIDTH, HEIGHT);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Sixteen);
        encoder.set_animated(4, 0).expect("animated");
        encoder.set_blend_op(BlendOp::Source).expect("blend");
        let mut writer = encoder.write_header().expect("header");
        for (frame, dispose) in [
            DisposeOp::None,
            DisposeOp::None,
            DisposeOp::Previous,
            DisposeOp::None,
        ]
        .into_iter()
        .enumerate()
        {
            writer.set_dispose_op(dispose).expect("dispose");
            let samples: Vec<u8> = (0..PIXELS * 6)
                .map(|index| (index * (frame + 3) % 251).to_le_bytes()[0])
                .collect();
            writer.write_image_data(&samples).expect("frame");
        }
        writer.finish().expect("finish");

        // The canvas and the encoded frame, and twice the largest conversion.
        let without_backup = PIXELS * (16 + 6) + PIXELS * CANONICAL_BYTES_PER_PIXEL * 4;
        let backup = PIXELS * 16;
        // The pixels of each frame, and whether it leaves the stream with a table.
        let play = |memory_ceiling_bytes: usize| {
            let limits = DecodeLimits {
                memory_ceiling_bytes,
            };
            let (_, mut stream) = ApngAnimation::open(file.clone(), limits)
                .expect("open")
                .expect("animated");
            let mut frames = Vec::new();
            let mut tables = Vec::new();
            while let Some(frame) = stream.next_frame(WIDTH, HEIGHT).expect("frame") {
                let held = stream
                    .held_bytes(stream.backup.capacity(), stream.frame_buf.capacity())
                    .expect("size");
                let table = stream.u16_table.as_ref();
                let table_bytes = table.map_or(0, |table| table.capacity() * size_of::<f32>());
                assert!(held + table_bytes + frame.pixels.len() <= memory_ceiling_bytes);
                frames.push(frame.pixels);
                tables.push(table.is_some());
            }
            (frames, tables)
        };
        let (expected, tables) = play(1 << 26);
        assert_eq!(tables, [true; 4]);
        // Every ceiling plays all frames, and the backup of the third one, which
        // stays, can take the place of the table.
        for (ceiling, expected_tables) in [
            (without_backup, [false; 4]),
            (without_backup + U16_TABLE_BYTES - 1, [false; 4]),
            (without_backup + U16_TABLE_BYTES, [true, true, true, false]),
            (without_backup + backup + U16_TABLE_BYTES, [true; 4]),
        ] {
            let (frames, tables) = play(ceiling);
            assert!(frames == expected, "{ceiling}");
            assert_eq!(tables, expected_tables, "{ceiling}");
        }
    }

    /// One thread gathers the pixels of a turned canvas into twice the bytes of its
    /// output, if the image is small enough for a single batch.
    #[test]
    fn a_turned_apng_counts_the_pixels_gathered_beside_its_transfer_table() {
        use crate::decode::decoders::tests::build_exif_tiff;

        const WIDTH: u32 = 8;
        const HEIGHT: u32 = 4_096;
        const PIXELS: usize = (WIDTH * HEIGHT) as usize;
        const GATHERED: usize = PIXELS * 16;
        let mut file = Vec::new();
        let mut encoder = png::Encoder::new(&mut file, WIDTH, HEIGHT);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Sixteen);
        encoder.set_animated(3, 0).expect("animated");
        encoder.set_blend_op(BlendOp::Source).expect("blend");
        let mut writer = encoder.write_header().expect("header");
        writer
            .write_chunk(png::chunk::ChunkType(*b"eXIf"), &build_exif_tiff(6, ""))
            .expect("orientation");
        let disposals = [DisposeOp::None, DisposeOp::Previous, DisposeOp::None];
        for (frame, dispose) in disposals.into_iter().enumerate() {
            writer.set_dispose_op(dispose).expect("dispose");
            let samples: Vec<u8> = (0..PIXELS * 8)
                .map(|index| (index * (frame + 3) % 251).to_le_bytes()[0])
                .collect();
            writer.write_image_data(&samples).expect("frame");
        }
        writer.finish().expect("finish");

        // The canvas, its backup, the encoded frame, the output and the gathered pixels.
        let least = PIXELS * (16 + 16 + 8 + CANONICAL_BYTES_PER_PIXEL) + GATHERED;
        assert_eq!(least, 2_048 * 1_024);
        // Also scaled, where the gathered pixels are gone before the copy is made.
        for (target_w, target_h) in [(HEIGHT, WIDTH), (HEIGHT / 2, WIDTH / 2)] {
            // The pixels of each frame, and whether a table was beside them.
            let play = |memory_ceiling_bytes: usize| {
                let limits = DecodeLimits {
                    memory_ceiling_bytes,
                };
                let (info, mut stream) = ApngAnimation::open(file.clone(), limits)
                    .expect("open")
                    .expect("animated");
                assert_eq!((info.source_width, info.source_height), (HEIGHT, WIDTH));
                let mut frames = Vec::new();
                let mut tables = Vec::new();
                while let Some(frame) = stream.next_frame(target_w, target_h)? {
                    let table = stream.u16_table.as_ref();
                    let live = stream.canvas.capacity() * 16
                        + stream.backup.capacity() * 16
                        + stream.frame_buf.capacity()
                        + table.map_or(0, |table| table.capacity() * size_of::<f32>())
                        + PIXELS * CANONICAL_BYTES_PER_PIXEL
                        + GATHERED;
                    assert!(
                        live <= memory_ceiling_bytes,
                        "{live} of {memory_ceiling_bytes} in frame {}",
                        frame.index
                    );
                    frames.push(frame.pixels);
                    tables.push(table.is_some());
                }
                Ok::<_, DecodeError>((frames, tables))
            };
            let (expected, tables) = play(1 << 26).expect("room for everything");
            assert_eq!(tables, [true; 3]);
            for (ceiling, expected_tables) in [
                (least, [true, false, false]),
                (least + U16_TABLE_BYTES - 1, [true, false, false]),
                // Then the backup stays, and a larger copy could need the space.
                (least + U16_TABLE_BYTES, [true, true, false]),
            ] {
                let (frames, tables) = play(ceiling).expect("enough memory");
                assert!(frames == expected, "{ceiling}");
                assert_eq!(tables, expected_tables, "{ceiling}");
            }
            assert!(matches!(
                play(least - 1),
                Err(DecodeError::OutputMemoryLimit { required, .. })
                    if required == crate::units::u64_from_usize(least)
            ));
        }
    }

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
