//! Streaming animated GIF decoder with full `GIF89a` disposal/blending and
//! palette-level sRGB -> linear BT.2020 RGBA16F conversion.

use std::io::Cursor;
use std::sync::OnceLock;

use gif::{ColorOutput, Decoder, DisposalMethod, Repeat};
use rayon::prelude::*;

use super::{
    AnimationFrame, AnimationInfo, ClippedRect, LoopPolicy, SharedBytes, check_memory_budget,
    clamp_gif_delay_cs, clipped_rect, conversion_peak_bytes,
};
use crate::color::HDR_REFERENCE_WHITE_NITS;
use crate::decode::decoders::gif::{map_gif_error, open_decoder_with_output};
use crate::decode::decoders::pipeline::{
    AlphaMode, CHUNK_PIXELS, ColorSpec, FrameColorConverter, Orientation, PixelSlice, Primaries,
    allocate_vec, canonical_to_rgba16f_bytes, checked_pixel_count, downscale_canonical_rgba16f,
    pack_premultiplied, srgb_eotf_f32, validate_dimensions,
};
use crate::decode::{CANONICAL_BYTES_PER_PIXEL, CanonicalPixel, DecodeError, DecodeLimits};
use crate::units::usize_from_u32;

#[derive(Clone, Copy)]
struct PendingDisposal {
    method: DisposalMethod,
    left: usize,
    top: usize,
    width: usize,
    height: usize,
}

enum GifCanvas {
    /// Non-ICC GIFs convert each frame's <=256 palette entries once into
    /// canonical RGBA16F and composite directly onto the canonical canvas.
    Canonical {
        canvas: Vec<CanonicalPixel>,
        backup: Vec<CanonicalPixel>,
    },
    /// ICC GIFs composite RGBA8 and run `FrameColorConverter` over the full
    /// canvas in output-order `CHUNK_PIXELS` slices to preserve `moxcms`
    /// SIMD rounding parity with static GIF decoding.
    IccRgba {
        canvas: Vec<u8>,
        backup: Vec<u8>,
        converter: Box<FrameColorConverter>,
    },
}

pub(super) struct GifAnimation {
    bytes: SharedBytes,
    limits: DecodeLimits,
    decoder_budget: usize,
    decoder: Decoder<Cursor<SharedBytes>>,
    global_palette: Vec<u8>,
    canvas_w: u32,
    canvas_h: u32,
    canvas: GifCanvas,
    pending_disposal: Option<PendingDisposal>,
    next_index: u32,
    discovered_frame_count: Option<u32>,
}

impl GifAnimation {
    pub(super) fn open(
        bytes: Vec<u8>,
        limits: DecodeLimits,
    ) -> Result<Option<(AnimationInfo, Self)>, DecodeError> {
        let bytes = SharedBytes::new(bytes);
        let Some((canvas_w, canvas_h, loop_policy)) = probe_gif_header(&bytes, limits)? else {
            return Ok(None);
        };

        validate_dimensions(canvas_w, canvas_h)?;
        let pixel_count = checked_pixel_count(canvas_w, canvas_h)?;
        let rgba_bytes = pixel_count
            .checked_mul(4)
            .ok_or(DecodeError::SizeOverflow)?;
        let canonical_bytes = pixel_count
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)?;
        // Both non-ICC (canonical canvas 8 + backup 8 + output 8 = 24 Bpp) and
        // ICC (RGBA8 canvas 4 + backup 4 + worst-case downscale 16 = 24 Bpp)
        // reserve 24 Bpp for Candela-owned buffers plus 4 Bpp decoder headroom
        // (28 Bpp baseline).
        let owned_reserved = canonical_bytes
            .checked_mul(3)
            .ok_or(DecodeError::SizeOverflow)?;
        let required = owned_reserved
            .checked_add(rgba_bytes)
            .ok_or(DecodeError::SizeOverflow)?;
        check_memory_budget(required, limits.memory_ceiling_bytes)?;
        let decoder_budget = limits.memory_ceiling_bytes.saturating_sub(owned_reserved);

        let decoder = open_decoder_with_output(
            Cursor::new(bytes.clone()),
            limits,
            decoder_budget,
            ColorOutput::Indexed,
        )?;
        let global_palette = decoder.global_palette().map_or_default(<[u8]>::to_vec);
        let canvas = if let Some(icc) = decoder.icc_profile() {
            let converter = FrameColorConverter::new(
                ColorSpec::Icc(icc.to_vec()),
                AlphaMode::Straight,
                Orientation::Identity,
                None,
                None,
                3,
                true,
            )?;
            GifCanvas::IccRgba {
                canvas: allocate_vec::<u8>(rgba_bytes, false)?,
                backup: Vec::new(),
                converter: Box::new(converter),
            }
        } else {
            GifCanvas::Canonical {
                canvas: allocate_vec::<CanonicalPixel>(pixel_count, false)?,
                backup: Vec::new(),
            }
        };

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
                global_palette,
                canvas_w,
                canvas_h,
                canvas,
                pending_disposal: None,
                next_index: 0,
                discovered_frame_count: None,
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

        let rect = clipped_rect(
            usize::from(frame.left),
            usize::from(frame.top),
            usize::from(frame.width),
            usize::from(frame.height),
            usize_from_u32(self.canvas_w),
            usize_from_u32(self.canvas_h),
        );
        let palette = frame.palette.as_deref().unwrap_or(&self.global_palette);
        let all_indices_opaque = frame.transparent.is_none() && palette.len() / 3 >= 256;
        let skip_disposal = all_indices_opaque
            && frame.dispose != DisposalMethod::Previous
            && self.pending_disposal.is_some_and(|d| {
                rect.left <= d.left
                    && rect.top <= d.top
                    && rect.left + rect.width >= d.left + d.width
                    && rect.top + rect.height >= d.top + d.height
            });

        let frame_bytes = frame.buffer.len();
        let canvas_w = usize_from_u32(self.canvas_w);
        let canonical_bytes = checked_pixel_count(self.canvas_w, self.canvas_h)?
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)?;
        let target_bytes = checked_pixel_count(target_w, target_h)?
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)?;
        let scaling = target_w != self.canvas_w || target_h != self.canvas_h;
        let frame_w = usize::from(frame.width);
        let delay = clamp_gif_delay_cs(frame.delay);
        let dispose = frame.dispose;
        let transparent = frame.transparent;
        let indexed_buf = frame.buffer.as_ref();

        let index = self.next_index;
        let next_disposal = PendingDisposal {
            method: dispose,
            left: rect.left,
            top: rect.top,
            width: rect.width,
            height: rect.height,
        };
        // Both advance with the canvas, before the output can fail. Otherwise the
        // next frame would keep pixels that this one disposes of.
        let (pixels, source_peak_nits) = match &mut self.canvas {
            GifCanvas::Canonical { canvas, backup } => {
                if let Some(disposal) = self.pending_disposal.take()
                    && !skip_disposal
                {
                    apply_disposal_canonical(canvas, canvas_w, disposal, backup);
                }
                if dispose == DisposalMethod::Previous {
                    let needed_pixels = rect
                        .width
                        .checked_mul(rect.height)
                        .ok_or(DecodeError::SizeOverflow)?;
                    let backup_after = backup
                        .capacity()
                        .max(needed_pixels)
                        .checked_mul(CANONICAL_BYTES_PER_PIXEL)
                        .ok_or(DecodeError::SizeOverflow)?;
                    let peak = canonical_bytes
                        .checked_add(backup_after)
                        .and_then(|b| b.checked_add(frame_bytes))
                        .and_then(|b| b.checked_add(target_bytes))
                        .ok_or(DecodeError::SizeOverflow)?;
                    check_memory_budget(peak, self.limits.memory_ceiling_bytes)?;
                    save_rect_canonical(canvas, canvas_w, rect, backup)?;
                }

                let palette_canonical =
                    SrgbToBt2020Lut::shared().convert_palette(palette, transparent)?;
                composite_indexed_canonical(
                    canvas,
                    canvas_w,
                    rect,
                    frame_w,
                    indexed_buf,
                    &palette_canonical,
                    all_indices_opaque,
                );
                self.pending_disposal = Some(next_disposal);
                self.next_index = index.saturating_add(1);

                let live_retained = canonical_bytes
                    .checked_add(
                        backup
                            .capacity()
                            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
                            .ok_or(DecodeError::SizeOverflow)?,
                    )
                    .and_then(|b| b.checked_add(frame_bytes))
                    .ok_or(DecodeError::SizeOverflow)?;
                let peak = live_retained
                    .checked_add(target_bytes)
                    .ok_or(DecodeError::SizeOverflow)?;
                check_memory_budget(peak, self.limits.memory_ceiling_bytes)?;
                let remaining_limits = DecodeLimits {
                    memory_ceiling_bytes: self
                        .limits
                        .memory_ceiling_bytes
                        .saturating_sub(live_retained),
                };

                let pixels = if scaling {
                    downscale_canonical_rgba16f(
                        canvas,
                        self.canvas_w,
                        self.canvas_h,
                        target_w,
                        target_h,
                        remaining_limits,
                    )?
                } else {
                    canonical_to_rgba16f_bytes(canvas, remaining_limits)?
                };
                (pixels, HDR_REFERENCE_WHITE_NITS)
            }
            GifCanvas::IccRgba {
                canvas,
                backup,
                converter,
            } => {
                if let Some(disposal) = self.pending_disposal.take()
                    && !skip_disposal
                {
                    apply_disposal_rgba(canvas, canvas_w, disposal, backup);
                }
                let conversion_peak =
                    conversion_peak_bytes(canonical_bytes, target_bytes, scaling)?;
                if dispose == DisposalMethod::Previous {
                    let needed_backup = rect
                        .width
                        .checked_mul(rect.height)
                        .and_then(|pixels| pixels.checked_mul(4))
                        .ok_or(DecodeError::SizeOverflow)?;
                    let backup_after = backup.capacity().max(needed_backup);
                    let peak = canvas
                        .len()
                        .checked_add(backup_after)
                        .and_then(|b| b.checked_add(frame_bytes))
                        .and_then(|b| b.checked_add(conversion_peak))
                        .ok_or(DecodeError::SizeOverflow)?;
                    check_memory_budget(peak, self.limits.memory_ceiling_bytes)?;
                    save_rect_rgba(canvas, canvas_w, rect, backup)?;
                }

                let palette_rgba = build_rgba_palette(palette, transparent);
                composite_indexed_rgba(
                    canvas,
                    canvas_w,
                    rect,
                    frame_w,
                    indexed_buf,
                    &palette_rgba,
                    all_indices_opaque,
                );
                self.pending_disposal = Some(next_disposal);
                self.next_index = index.saturating_add(1);

                let live_retained = canvas
                    .len()
                    .checked_add(backup.capacity())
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

                converter.convert_frame(
                    PixelSlice::U8 {
                        samples: canvas,
                        channels: 4,
                    },
                    self.canvas_w,
                    self.canvas_h,
                    target_w,
                    target_h,
                    remaining_limits,
                )?
            }
        };

        Ok(Some(AnimationFrame {
            index,
            width: target_w,
            height: target_h,
            delay,
            source_peak_nits,
            pixels,
        }))
    }

    pub(super) fn rewind(&mut self) -> Result<(), DecodeError> {
        self.decoder = open_decoder_with_output(
            Cursor::new(self.bytes.clone()),
            self.limits,
            self.decoder_budget,
            ColorOutput::Indexed,
        )?;
        match &mut self.canvas {
            GifCanvas::Canonical { canvas, backup } => {
                canvas.fill([0_u16; 4]);
                backup.clear();
            }
            GifCanvas::IccRgba { canvas, backup, .. } => {
                canvas.fill(0);
                backup.clear();
            }
        }
        self.pending_disposal = None;
        self.next_index = 0;
        Ok(())
    }

    pub(super) const fn discovered_frame_count(&self) -> Option<u32> {
        self.discovered_frame_count
    }
}

fn probe_gif_header(
    bytes: &SharedBytes,
    limits: DecodeLimits,
) -> Result<Option<(u32, u32, LoopPolicy)>, DecodeError> {
    // Probe frame metadata without allocating full pixel buffers.
    let mut probe = open_decoder_with_output(
        Cursor::new(bytes.clone()),
        limits,
        limits.memory_ceiling_bytes,
        ColorOutput::Indexed,
    )?;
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
    Ok(Some((canvas_w, canvas_h, loop_policy)))
}

fn save_rect_canonical(
    canvas: &[CanonicalPixel],
    canvas_w: usize,
    rect: ClippedRect,
    backup: &mut Vec<CanonicalPixel>,
) -> Result<(), DecodeError> {
    let needed = rect
        .width
        .checked_mul(rect.height)
        .ok_or(DecodeError::SizeOverflow)?;
    // The memory check counts exactly this much, and never both buffers.
    if backup.capacity() < needed {
        *backup = Vec::new();
    }
    backup.clear();
    backup
        .try_reserve_exact(needed)
        .map_err(|source| DecodeError::ScratchAllocation {
            required: needed.saturating_mul(CANONICAL_BYTES_PER_PIXEL),
            source,
        })?;
    for row in 0..rect.height {
        let start = (rect.top + row) * canvas_w + rect.left;
        backup.extend_from_slice(&canvas[start..start + rect.width]);
    }
    Ok(())
}

fn apply_disposal_canonical(
    canvas: &mut [CanonicalPixel],
    canvas_w: usize,
    disposal: PendingDisposal,
    backup: &[CanonicalPixel],
) {
    if disposal.width == 0 || disposal.height == 0 {
        return;
    }
    match disposal.method {
        DisposalMethod::Any | DisposalMethod::Keep => {}
        DisposalMethod::Background => {
            if disposal.left == 0 && disposal.width == canvas_w {
                let start = disposal.top * canvas_w;
                let end = (disposal.top + disposal.height) * canvas_w;
                canvas[start..end].fill([0_u16; 4]);
                return;
            }
            for row in 0..disposal.height {
                let start = (disposal.top + row) * canvas_w + disposal.left;
                canvas[start..start + disposal.width].fill([0_u16; 4]);
            }
        }
        DisposalMethod::Previous => {
            for row in 0..disposal.height {
                let src_start = row * disposal.width;
                let Some(src_row) = backup.get(src_start..src_start + disposal.width) else {
                    break;
                };
                let dst_start = (disposal.top + row) * canvas_w + disposal.left;
                canvas[dst_start..dst_start + disposal.width].copy_from_slice(src_row);
            }
        }
    }
}

fn composite_indexed_canonical(
    canvas: &mut [CanonicalPixel],
    canvas_w: usize,
    rect: ClippedRect,
    frame_w: usize,
    indexed: &[u8],
    palette: &[CanonicalPixel; 256],
    all_indices_opaque: bool,
) {
    if rect.width == 0 || rect.height == 0 {
        return;
    }
    let composite_row = |(row, dst_canvas_row): (usize, &mut [CanonicalPixel])| {
        let src_start = row * frame_w;
        let Some(src_row) = indexed.get(src_start..src_start.saturating_add(rect.width)) else {
            return;
        };
        let dst_row = &mut dst_canvas_row[rect.left..rect.left + rect.width];
        if all_indices_opaque {
            for (&idx, dst) in src_row.iter().zip(dst_row.iter_mut()) {
                *dst = palette[usize::from(idx)];
            }
        } else {
            for (&idx, dst) in src_row.iter().zip(dst_row.iter_mut()) {
                let px = palette[usize::from(idx)];
                if px[3] != 0 {
                    *dst = px;
                }
            }
        }
    };
    let rect_rows = &mut canvas[rect.top * canvas_w..(rect.top + rect.height) * canvas_w];
    if rect.width.saturating_mul(rect.height) >= CHUNK_PIXELS && rect.height > 1 {
        rect_rows
            .par_chunks_exact_mut(canvas_w)
            .enumerate()
            .for_each(composite_row);
    } else {
        rect_rows
            .chunks_exact_mut(canvas_w)
            .enumerate()
            .for_each(composite_row);
    }
}

fn build_rgba_palette(palette: &[u8], transparent: Option<u8>) -> [[u8; 4]; 256] {
    let mut table = [[0_u8; 4]; 256];
    for (idx, &[r, g, b]) in palette.as_chunks::<3>().0.iter().take(256).enumerate() {
        let idx_u8 = u8::try_from(idx).expect("idx < 256");
        if transparent != Some(idx_u8) {
            table[idx] = [r, g, b, 255];
        }
    }
    table
}

fn save_rect_rgba(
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
    // The memory check counts exactly this much, and never both buffers.
    if backup.capacity() < needed {
        *backup = Vec::new();
    }
    backup.clear();
    backup
        .try_reserve_exact(needed)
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

fn apply_disposal_rgba(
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

fn composite_indexed_rgba(
    canvas: &mut [u8],
    canvas_w: usize,
    rect: ClippedRect,
    frame_w: usize,
    indexed: &[u8],
    palette: &[[u8; 4]; 256],
    all_indices_opaque: bool,
) {
    if rect.width == 0 || rect.height == 0 {
        return;
    }
    let canvas_row_bytes = canvas_w * 4;
    let copy_row_bytes = rect.width * 4;
    for row in 0..rect.height {
        let src_start = row * frame_w;
        let Some(src_row) = indexed.get(src_start..src_start.saturating_add(rect.width)) else {
            break;
        };
        let dst_start = (rect.top + row) * canvas_row_bytes + rect.left * 4;
        let dst_row = &mut canvas[dst_start..dst_start + copy_row_bytes];
        let dst_pixels = dst_row.as_chunks_mut::<4>().0;
        if all_indices_opaque {
            for (&idx, dst_px) in src_row.iter().zip(dst_pixels.iter_mut()) {
                *dst_px = palette[usize::from(idx)];
            }
        } else {
            for (&idx, dst_px) in src_row.iter().zip(dst_pixels.iter_mut()) {
                let px = palette[usize::from(idx)];
                if px[3] != 0 {
                    *dst_px = px;
                }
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
    fn shared() -> &'static Self {
        static LUT: OnceLock<SrgbToBt2020Lut> = OnceLock::new();
        LUT.get_or_init(|| {
            let matrix = Primaries::BT709
                .to_bt2020_matrix()
                .expect("BT.709 primaries form a valid RGB basis")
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
            Self { red, green, blue }
        })
    }

    fn convert_palette(
        &self,
        palette: &[u8],
        transparent: Option<u8>,
    ) -> Result<[CanonicalPixel; 256], DecodeError> {
        let mut table = [[0_u16; 4]; 256];
        for (idx, &[r_u8, g_u8, b_u8]) in palette.as_chunks::<3>().0.iter().take(256).enumerate() {
            let idx_u8 = u8::try_from(idx).expect("idx < 256");
            if transparent == Some(idx_u8) {
                continue;
            }
            let r = self.red[usize::from(r_u8)];
            let g = self.green[usize::from(g_u8)];
            let b = self.blue[usize::from(b_u8)];
            let rgb = [r[0] + g[0] + b[0], r[1] + g[1] + b[1], r[2] + g[2] + b[2]];
            table[idx] = pack_premultiplied(&rgb, 1.0)?;
        }
        Ok(table)
    }
}
