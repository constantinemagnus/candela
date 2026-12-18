//! Streaming animated GIF decoder with full `GIF89a` disposal/blending and
//! precomputed sRGB -> linear BT.2020 RGBA16F LUT conversion.

use std::io::Cursor;
use std::num::NonZeroU64;
use std::sync::Arc;

use gif::{
    ColorOutput, DecodeOptions, Decoder, DecodingError, DisposalMethod, MemoryLimit, Repeat,
};

use super::{
    AnimationFrame, AnimationInfo, LoopPolicy, check_memory_budget, clamp_gif_delay_cs,
    conversion_peak_bytes,
};
use crate::color::HDR_REFERENCE_WHITE_NITS;
use crate::decode::decoders::pipeline::{
    AlphaMode, ColorSpec, FrameColorConverter, Orientation, PixelSlice, Primaries, allocate_vec,
    canonical_to_rgba16f_bytes, checked_pixel_count, downscale_canonical_rgba16f,
    pack_premultiplied, srgb_eotf_f32, validate_dimensions,
};
use crate::decode::{CANONICAL_BYTES_PER_PIXEL, CanonicalPixel, DecodeError, DecodeLimits};
use crate::units::{u64_from_usize, usize_from_u32};

#[derive(Clone, Copy)]
struct PendingDisposal {
    method: DisposalMethod,
    left: usize,
    top: usize,
    width: usize,
    height: usize,
}

pub(super) struct GifAnimation {
    bytes: Arc<[u8]>,
    limits: DecodeLimits,
    decoder_budget: usize,
    decoder: Decoder<Cursor<Arc<[u8]>>>,
    canvas_w: u32,
    canvas_h: u32,
    canvas: Vec<u8>,
    previous_backup: Vec<u8>,
    pending_disposal: Option<PendingDisposal>,
    next_index: u32,
    discovered_frame_count: Option<u32>,
    icc_converter: Option<FrameColorConverter>,
    srgb_to_bt2020_lut: SrgbToBt2020Lut,
}

impl GifAnimation {
    pub(super) fn open(
        bytes: Vec<u8>,
        limits: DecodeLimits,
    ) -> Result<Option<(AnimationInfo, Self)>, DecodeError> {
        let bytes: Arc<[u8]> = Arc::from(bytes);
        // Probe frame metadata without allocating full pixel buffers.
        let mut probe =
            create_gif_decoder(Arc::clone(&bytes), limits, limits.memory_ceiling_bytes)?;
        let screen_w = u32::from(probe.width());
        let screen_h = u32::from(probe.height());
        let Some(first) = probe
            .next_frame_info()
            .map_err(|error| map_gif_error(error, limits))?
        else {
            return Ok(None);
        };
        let canvas_w = if screen_w > 0 {
            screen_w
        } else {
            u32::from(first.width)
        };
        let canvas_h = if screen_h > 0 {
            screen_h
        } else {
            u32::from(first.height)
        };
        let has_second = probe
            .next_frame_info()
            .map_err(|error| map_gif_error(error, limits))?
            .is_some();
        if !has_second {
            return Ok(None);
        }
        let loop_policy = match probe.repeat() {
            Repeat::Infinite => LoopPolicy::Infinite,
            Repeat::Finite(repeats) => LoopPolicy::TotalPlays(u32::from(repeats).saturating_add(1)),
        };

        validate_dimensions(canvas_w, canvas_h)?;
        let canvas_bytes = checked_pixel_count(canvas_w, canvas_h)?
            .checked_mul(4)
            .ok_or(DecodeError::SizeOverflow)?;
        let canonical_bytes = checked_pixel_count(canvas_w, canvas_h)?
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)?;
        // Canvas + backup (worst case) + canonical + serialized output + crate-owned
        // decoded frame buffer can all be live simultaneously (28 Bpp baseline).
        let owned_reserved = canvas_bytes
            .checked_mul(2)
            .and_then(|bytes| bytes.checked_add(canonical_bytes.checked_mul(2)?))
            .ok_or(DecodeError::SizeOverflow)?;
        let required = owned_reserved
            .checked_add(canvas_bytes)
            .ok_or(DecodeError::SizeOverflow)?;
        check_memory_budget(required, limits.memory_ceiling_bytes)?;
        let decoder_budget = limits.memory_ceiling_bytes.saturating_sub(owned_reserved);

        let decoder = create_gif_decoder(Arc::clone(&bytes), limits, decoder_budget)?;
        let canvas = allocate_vec::<u8>(canvas_bytes, false)?;
        let srgb_to_bt2020_lut = SrgbToBt2020Lut::new()?;
        let icc_converter = decoder
            .icc_profile()
            .map(|icc| {
                FrameColorConverter::new(
                    ColorSpec::Icc(icc.to_vec()),
                    AlphaMode::Straight,
                    Orientation::Identity,
                    crate::color::SourceIntensityTarget::REFERENCE_WHITE,
                    None,
                    3,
                    true,
                )
            })
            .transpose()?;
        let info = AnimationInfo {
            source_width: canvas_w,
            source_height: canvas_h,
            frame_count: None,
            loop_policy,
            first_frame_differs_from_static: false,
        };
        Ok(Some((
            info,
            Self {
                bytes,
                limits,
                decoder_budget,
                decoder,
                canvas_w,
                canvas_h,
                canvas,
                previous_backup: Vec::new(),
                pending_disposal: None,
                next_index: 0,
                discovered_frame_count: None,
                icc_converter,
                srgb_to_bt2020_lut,
            },
        )))
    }

    #[expect(clippy::too_many_lines)]
    pub(super) fn next_frame(
        &mut self,
        target_w: u32,
        target_h: u32,
    ) -> Result<Option<AnimationFrame>, DecodeError> {
        let Some(frame) = self
            .decoder
            .read_next_frame()
            .map_err(|error| map_gif_error(error, self.limits))?
        else {
            if self.next_index > 0 {
                self.discovered_frame_count = Some(self.next_index);
            }
            return Ok(None);
        };

        // Apply the previous frame's disposal right before compositing this frame.
        if let Some(disposal) = self.pending_disposal.take() {
            apply_disposal(
                &mut self.canvas,
                usize_from_u32(self.canvas_w),
                disposal,
                &self.previous_backup,
            );
        }

        let rect = clipped_rect(
            usize::from(frame.left),
            usize::from(frame.top),
            usize::from(frame.width),
            usize::from(frame.height),
            usize_from_u32(self.canvas_w),
            usize_from_u32(self.canvas_h),
        );

        let frame_bytes = frame.buffer.len();
        let canonical_bytes = checked_pixel_count(self.canvas_w, self.canvas_h)?
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)?;
        let target_bytes = checked_pixel_count(target_w, target_h)?
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)?;
        let scaling = target_w != self.canvas_w || target_h != self.canvas_h;
        let conversion_peak = conversion_peak_bytes(canonical_bytes, target_bytes, scaling)?;

        // Save snapshot before blitting if this frame will dispose to Previous.
        if frame.dispose == DisposalMethod::Previous {
            let needed_backup = rect
                .width
                .checked_mul(rect.height)
                .and_then(|pixels| pixels.checked_mul(4))
                .ok_or(DecodeError::SizeOverflow)?;
            let backup_after = self.previous_backup.capacity().max(needed_backup);
            let peak = self
                .canvas
                .len()
                .checked_add(backup_after)
                .and_then(|b| b.checked_add(frame_bytes))
                .and_then(|b| b.checked_add(conversion_peak))
                .ok_or(DecodeError::SizeOverflow)?;
            check_memory_budget(peak, self.limits.memory_ceiling_bytes)?;
            save_rect(
                &self.canvas,
                usize_from_u32(self.canvas_w),
                rect,
                &mut self.previous_backup,
            )?;
        }

        composite_gif_frame(
            &mut self.canvas,
            usize_from_u32(self.canvas_w),
            rect,
            usize::from(frame.width),
            &frame.buffer,
        );

        self.pending_disposal = Some(PendingDisposal {
            method: frame.dispose,
            left: rect.left,
            top: rect.top,
            width: rect.width,
            height: rect.height,
        });

        let delay = clamp_gif_delay_cs(frame.delay);
        let index = self.next_index;
        self.next_index = self.next_index.saturating_add(1);

        let live_retained = self
            .canvas
            .len()
            .checked_add(self.previous_backup.capacity())
            .and_then(|b| b.checked_add(frame_bytes))
            .ok_or(DecodeError::SizeOverflow)?;
        let peak = live_retained
            .checked_add(conversion_peak)
            .ok_or(DecodeError::SizeOverflow)?;
        check_memory_budget(peak, self.limits.memory_ceiling_bytes)?;
        let remaining_limits = DecodeLimits {
            memory_ceiling_bytes: self
                .limits
                .memory_ceiling_bytes
                .saturating_sub(live_retained),
        };

        let pixels = if let Some(converter) = &self.icc_converter {
            converter
                .convert_frame(
                    PixelSlice::U8 {
                        samples: &self.canvas,
                        channels: 4,
                    },
                    self.canvas_w,
                    self.canvas_h,
                    target_w,
                    target_h,
                    remaining_limits,
                )?
                .0
        } else {
            let canonical = self.srgb_to_bt2020_lut.convert_canvas(
                &self.canvas,
                self.canvas_w,
                self.canvas_h,
                remaining_limits,
            )?;
            let final_pixels = if scaling {
                downscale_canonical_rgba16f(
                    &canonical,
                    self.canvas_w,
                    self.canvas_h,
                    target_w,
                    target_h,
                    remaining_limits,
                )?
            } else {
                canonical
            };
            canonical_to_rgba16f_bytes(&final_pixels, remaining_limits)?
        };
        Ok(Some(AnimationFrame {
            index,
            width: target_w,
            height: target_h,
            delay,
            source_peak_nits: HDR_REFERENCE_WHITE_NITS,
            pixels,
        }))
    }

    pub(super) fn rewind(&mut self) -> Result<(), DecodeError> {
        self.decoder =
            create_gif_decoder(Arc::clone(&self.bytes), self.limits, self.decoder_budget)?;
        self.canvas.fill(0);
        self.previous_backup.clear();
        self.pending_disposal = None;
        self.next_index = 0;
        Ok(())
    }

    pub(super) const fn discovered_frame_count(&self) -> Option<u32> {
        self.discovered_frame_count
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

fn save_rect(
    canvas: &[u8],
    canvas_w: usize,
    rect: ClippedRect,
    backup: &mut Vec<u8>,
) -> Result<(), DecodeError> {
    let needed = rect
        .width
        .checked_mul(rect.height)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(DecodeError::SizeOverflow)?;
    backup.clear();
    backup
        .try_reserve(needed)
        .map_err(|source| DecodeError::ScratchAllocation {
            required: needed,
            source,
        })?;
    let row_bytes = rect.width * 4;
    for row in 0..rect.height {
        let start = ((rect.top + row) * canvas_w + rect.left) * 4;
        backup.extend_from_slice(&canvas[start..start + row_bytes]);
    }
    Ok(())
}

fn apply_disposal(
    canvas: &mut [u8],
    canvas_w: usize,
    disposal: PendingDisposal,
    previous_backup: &[u8],
) {
    if disposal.width == 0 || disposal.height == 0 {
        return;
    }
    let row_bytes = disposal.width * 4;
    match disposal.method {
        DisposalMethod::Any | DisposalMethod::Keep => {}
        DisposalMethod::Background => {
            for row in 0..disposal.height {
                let start = ((disposal.top + row) * canvas_w + disposal.left) * 4;
                canvas[start..start + row_bytes].fill(0);
            }
        }
        DisposalMethod::Previous => {
            for row in 0..disposal.height {
                let src_start = row * row_bytes;
                let Some(src_row) = previous_backup.get(src_start..src_start + row_bytes) else {
                    break;
                };
                let dst_start = ((disposal.top + row) * canvas_w + disposal.left) * 4;
                canvas[dst_start..dst_start + row_bytes].copy_from_slice(src_row);
            }
        }
    }
}

/// Composites a GIF RGBA sub-rectangle using GIF binary transparency: opaque
/// source pixels overwrite the canvas while transparent pixels leave it intact.
fn composite_gif_frame(
    canvas: &mut [u8],
    canvas_w: usize,
    rect: ClippedRect,
    frame_w: usize,
    frame_rgba: &[u8],
) {
    if rect.width == 0 || rect.height == 0 {
        return;
    }
    let frame_row_bytes = frame_w * 4;
    let copy_row_bytes = rect.width * 4;
    for row in 0..rect.height {
        let src_start = row * frame_row_bytes;
        let Some(src_row) = frame_rgba.get(src_start..src_start.saturating_add(copy_row_bytes))
        else {
            break;
        };
        let dst_start = ((rect.top + row) * canvas_w + rect.left) * 4;
        let dst_row = &mut canvas[dst_start..dst_start + copy_row_bytes];
        for (src_px, dst_px) in src_row
            .as_chunks::<4>()
            .0
            .iter()
            .zip(dst_row.as_chunks_mut::<4>().0)
        {
            if src_px[3] != 0 {
                *dst_px = *src_px;
            }
        }
    }
}

struct SrgbToBt2020Lut {
    red: [[f32; 3]; 256],
    green: [[f32; 3]; 256],
    blue: [[f32; 3]; 256],
}

impl SrgbToBt2020Lut {
    fn new() -> Result<Self, DecodeError> {
        let matrix = Primaries::BT709
            .to_bt2020_matrix()?
            .expect("BT.709 primaries differ from BT.2020");
        let mut red = [[0.0_f32; 3]; 256];
        let mut green = [[0.0_f32; 3]; 256];
        let mut blue = [[0.0_f32; 3]; 256];
        for value in 0..256_u16 {
            let lin = srgb_eotf_f32(f32::from(value) / 255.0);
            let idx = usize::from(value);
            red[idx] = [matrix[0][0] * lin, matrix[1][0] * lin, matrix[2][0] * lin];
            green[idx] = [matrix[0][1] * lin, matrix[1][1] * lin, matrix[2][1] * lin];
            blue[idx] = [matrix[0][2] * lin, matrix[1][2] * lin, matrix[2][2] * lin];
        }
        Ok(Self { red, green, blue })
    }

    fn convert_canvas(
        &self,
        rgba: &[u8],
        width: u32,
        height: u32,
        limits: DecodeLimits,
    ) -> Result<Vec<CanonicalPixel>, DecodeError> {
        let count = checked_pixel_count(width, height)?;
        let out_bytes = count
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)?;
        if out_bytes > limits.memory_ceiling_bytes {
            return Err(DecodeError::OutputMemoryLimit {
                required: u64_from_usize(out_bytes),
                limit: u64_from_usize(limits.memory_ceiling_bytes),
            });
        }
        let mut output = allocate_vec::<CanonicalPixel>(count, true)?;
        let transparent = [0_u16; 4];
        for (src, dst) in rgba.as_chunks::<4>().0.iter().zip(output.iter_mut()) {
            if src[3] == 0 {
                *dst = transparent;
                continue;
            }
            let r = self.red[usize::from(src[0])];
            let g = self.green[usize::from(src[1])];
            let b = self.blue[usize::from(src[2])];
            let rgb = [r[0] + g[0] + b[0], r[1] + g[1] + b[1], r[2] + g[2] + b[2]];
            let alpha = f32::from(src[3]) / 255.0;
            *dst = pack_premultiplied(&rgb, alpha)?;
        }
        Ok(output)
    }
}

fn create_gif_decoder(
    bytes: Arc<[u8]>,
    limits: DecodeLimits,
    budget_bytes: usize,
) -> Result<Decoder<Cursor<Arc<[u8]>>>, DecodeError> {
    let mut options = DecodeOptions::new();
    options.set_color_output(ColorOutput::RGBA);
    let memory_limit = NonZeroU64::new(u64_from_usize(budget_bytes).max(1))
        .expect("memory limit is clamped to at least 1 byte");
    options.set_memory_limit(MemoryLimit::Bytes(memory_limit));
    options
        .read_info(Cursor::new(bytes))
        .map_err(|error| map_gif_error(error, limits))
}

fn map_gif_error(error: DecodingError, limits: DecodeLimits) -> DecodeError {
    match error {
        DecodingError::MemoryLimit | DecodingError::OutOfMemory => {
            DecodeError::DecoderMemoryLimit {
                limit: limits.memory_ceiling_bytes,
            }
        }
        other => DecodeError::Decoder(Box::new(other)),
    }
}
