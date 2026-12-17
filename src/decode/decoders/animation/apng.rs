//! Streaming APNG decoder powered by `png 0.18` with full `DisposeOp`/`BlendOp`
//! compositing, 8/16-bit HDR (`cICP`/`mDCv`/`cLLi`/ICC) preservation, and
//! non-animation `IDAT` fallback skipping.

use std::io::{self, Cursor};
use std::sync::Arc;

use png::{BitDepth, BlendOp, ColorType, Decoder, DisposeOp, Limits, Reader, Transformations};

use super::{AnimationFrame, AnimationInfo, LoopPolicy, clamp_apng_delay};
use crate::color::HDR_REFERENCE_WHITE_NITS;
use crate::decode::decoders::pipeline::{
    AlphaMode, ColorSpec, FrameColorConverter, PixelSlice, TransferSpec, allocate_vec,
    checked_pixel_count, extract_exif_orientation, validate_dimensions,
};
use crate::decode::decoders::png::{PngHeaderMetadata, extract_header_metadata};
use crate::decode::{CANONICAL_BYTES_PER_PIXEL, DecodeError, DecodeLimits, LinearUnit};
use crate::units::{u64_from_usize, usize_from_u32};

#[derive(Clone, Copy)]
struct PendingDisposal {
    op: DisposeOp,
    left: usize,
    top: usize,
    width: usize,
    height: usize,
}

enum ApngCanvas {
    U8(Vec<u8>),
    U16(Vec<u16>),
}

enum ApngBackup {
    U8(Vec<u8>),
    U16(Vec<u16>),
}

pub(super) struct ApngAnimation {
    bytes: Arc<[u8]>,
    limits: DecodeLimits,
    reader: Reader<Cursor<Arc<[u8]>>>,
    canvas_w: u32,
    canvas_h: u32,
    canvas_channels: usize,
    canvas: ApngCanvas,
    backup: ApngBackup,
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
        let bytes: Arc<[u8]> = Arc::from(bytes);
        let reader = create_png_reader(Arc::clone(&bytes), limits)?;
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
        } = extract_header_metadata(reader.info())?;
        // Static PNG decoding re-reads `exif_metadata` after `IDAT` to honor
        // post-IDAT `eXIf` chunks; scan the chunk stream here if pre-IDAT EXIF
        // was absent so static and animated orientations always match.
        let exif_raw = exif_raw.or_else(|| find_png_exif_chunk(&bytes, limits.memory_ceiling_bytes));
        let orientation = exif_raw
            .as_deref()
            .map_or_else(Default::default, extract_exif_orientation);

        let (color_type, bit_depth) = reader.output_color_type();
        let is_gray = matches!(color_type, ColorType::Grayscale | ColorType::GrayscaleAlpha);
        let color_channels = if is_gray { 1 } else { 3 };
        let canvas_channels = color_channels + 1; // Always include straight alpha on canvas.
        let (canvas, backup) = allocate_apng_canvas(
            canvas_w,
            canvas_h,
            canvas_channels,
            bit_depth,
            limits,
        )?;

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
            AlphaMode::Straight,
            orientation,
            intensity_target,
            linear_unit,
            color_channels,
            true,
        )?;
        let (out_w, out_h) = converter.oriented_dimensions(canvas_w, canvas_h);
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
                reader,
                canvas_w,
                canvas_h,
                canvas_channels,
                canvas,
                backup,
                frame_buf: Vec::new(),
                pending_disposal: None,
                idat_is_fallback,
                num_frames,
                next_index: 0,
                converter,
            },
        )))
    }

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

        // Apply the previous frame's disposal before compositing this frame.
        if let Some(disposal) = self.pending_disposal.take() {
            apply_apng_disposal(
                &mut self.canvas,
                usize_from_u32(self.canvas_w),
                self.canvas_channels,
                disposal,
                &self.backup,
            );
        }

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
            save_apng_rect(
                &self.canvas,
                usize_from_u32(self.canvas_w),
                self.canvas_channels,
                rect,
                &mut self.backup,
            )?;
        }

        composite_apng_frame(
            &mut self.canvas,
            usize_from_u32(self.canvas_w),
            self.canvas_channels,
            rect,
            src_stride_pixels,
            output_info.color_type,
            output_info.bit_depth,
            fc.blend_op,
            frame_slice,
        )?;

        self.pending_disposal = Some(PendingDisposal {
            op: effective_dispose,
            left: rect.left,
            top: rect.top,
            width: rect.width,
            height: rect.height,
        });

        let pixel_slice = match &self.canvas {
            ApngCanvas::U8(samples) => PixelSlice::U8 {
                samples,
                channels: self.canvas_channels,
            },
            ApngCanvas::U16(samples) => PixelSlice::U16 {
                samples,
                channels: self.canvas_channels,
            },
        };
        let (pixels, source_peak_nits) = self.converter.convert_frame(
            pixel_slice,
            self.canvas_w,
            self.canvas_h,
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
            delay: clamp_apng_delay(fc.delay_num, fc.delay_den),
            source_peak_nits,
            pixels,
        }))
    }

    pub(super) fn rewind(&mut self) -> Result<(), DecodeError> {
        self.reader = create_png_reader(Arc::clone(&self.bytes), self.limits)?;
        match &mut self.canvas {
            ApngCanvas::U8(buf) => buf.fill(0),
            ApngCanvas::U16(buf) => buf.fill(0),
        }
        match &mut self.backup {
            ApngBackup::U8(buf) => buf.clear(),
            ApngBackup::U16(buf) => buf.clear(),
        }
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
        if required_buf > self.limits.memory_ceiling_bytes {
            return Err(DecodeError::OutputMemoryLimit {
                required: u64_from_usize(required_buf),
                limit: u64_from_usize(self.limits.memory_ceiling_bytes),
            });
        }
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

fn allocate_apng_canvas(
    canvas_w: u32,
    canvas_h: u32,
    canvas_channels: usize,
    bit_depth: BitDepth,
    limits: DecodeLimits,
) -> Result<(ApngCanvas, ApngBackup), DecodeError> {
    let sample_bytes = match bit_depth {
        BitDepth::Eight => 1_usize,
        BitDepth::Sixteen => 2_usize,
        other => {
            return Err(DecodeError::Decoder(Box::new(io::Error::other(format!(
                "unexpected expanded APNG bit depth {other:?}"
            )))));
        }
    };
    let canvas_samples = checked_pixel_count(canvas_w, canvas_h)?
        .checked_mul(canvas_channels)
        .ok_or(DecodeError::SizeOverflow)?;
    let canvas_bytes = canvas_samples
        .checked_mul(sample_bytes)
        .ok_or(DecodeError::SizeOverflow)?;
    let canonical_bytes = checked_pixel_count(canvas_w, canvas_h)?
        .checked_mul(CANONICAL_BYTES_PER_PIXEL)
        .ok_or(DecodeError::SizeOverflow)?;
    let required = canvas_bytes
        .saturating_mul(2)
        .saturating_add(canonical_bytes);
    if required > limits.memory_ceiling_bytes {
        return Err(DecodeError::OutputMemoryLimit {
            required: u64_from_usize(required),
            limit: u64_from_usize(limits.memory_ceiling_bytes),
        });
    }
    match bit_depth {
        BitDepth::Eight => Ok((
            ApngCanvas::U8(allocate_vec::<u8>(canvas_samples, false)?),
            ApngBackup::U8(Vec::new()),
        )),
        BitDepth::Sixteen => Ok((
            ApngCanvas::U16(allocate_vec::<u16>(canvas_samples, false)?),
            ApngBackup::U16(Vec::new()),
        )),
        _ => unreachable!("validated bit depth above"),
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

fn save_apng_rect(
    canvas: &ApngCanvas,
    canvas_w: usize,
    channels: usize,
    rect: ClippedRect,
    backup: &mut ApngBackup,
) -> Result<(), DecodeError> {
    let needed = rect
        .width
        .checked_mul(rect.height)
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or(DecodeError::SizeOverflow)?;
    let row_samples = rect.width * channels;
    match (canvas, backup) {
        (ApngCanvas::U8(src), ApngBackup::U8(dst)) => {
            dst.clear();
            dst.try_reserve(needed)
                .map_err(|source| DecodeError::ScratchAllocation {
                    required: needed,
                    source,
                })?;
            for row in 0..rect.height {
                let start = ((rect.top + row) * canvas_w + rect.left) * channels;
                dst.extend_from_slice(&src[start..start + row_samples]);
            }
        }
        (ApngCanvas::U16(src), ApngBackup::U16(dst)) => {
            dst.clear();
            dst.try_reserve(needed)
                .map_err(|source| DecodeError::ScratchAllocation {
                    required: needed.saturating_mul(2),
                    source,
                })?;
            for row in 0..rect.height {
                let start = ((rect.top + row) * canvas_w + rect.left) * channels;
                dst.extend_from_slice(&src[start..start + row_samples]);
            }
        }
        _ => unreachable!("APNG canvas and backup share bit depth"),
    }
    Ok(())
}

fn apply_apng_disposal(
    canvas: &mut ApngCanvas,
    canvas_w: usize,
    channels: usize,
    disposal: PendingDisposal,
    backup: &ApngBackup,
) {
    if disposal.width == 0 || disposal.height == 0 {
        return;
    }
    let row_samples = disposal.width * channels;
    match disposal.op {
        DisposeOp::None => {}
        DisposeOp::Background => match canvas {
            ApngCanvas::U8(buf) => {
                for row in 0..disposal.height {
                    let start = ((disposal.top + row) * canvas_w + disposal.left) * channels;
                    buf[start..start + row_samples].fill(0);
                }
            }
            ApngCanvas::U16(buf) => {
                for row in 0..disposal.height {
                    let start = ((disposal.top + row) * canvas_w + disposal.left) * channels;
                    buf[start..start + row_samples].fill(0);
                }
            }
        },
        DisposeOp::Previous => match (canvas, backup) {
            (ApngCanvas::U8(dst), ApngBackup::U8(src)) => {
                for row in 0..disposal.height {
                    let src_start = row * row_samples;
                    let Some(src_row) = src.get(src_start..src_start + row_samples) else {
                        break;
                    };
                    let dst_start = ((disposal.top + row) * canvas_w + disposal.left) * channels;
                    dst[dst_start..dst_start + row_samples].copy_from_slice(src_row);
                }
            }
            (ApngCanvas::U16(dst), ApngBackup::U16(src)) => {
                for row in 0..disposal.height {
                    let src_start = row * row_samples;
                    let Some(src_row) = src.get(src_start..src_start + row_samples) else {
                        break;
                    };
                    let dst_start = ((disposal.top + row) * canvas_w + disposal.left) * channels;
                    dst[dst_start..dst_start + row_samples].copy_from_slice(src_row);
                }
            }
            _ => unreachable!("APNG canvas and backup share bit depth"),
        },
    }
}

#[expect(clippy::too_many_arguments)]
fn composite_apng_frame(
    canvas: &mut ApngCanvas,
    canvas_w: usize,
    canvas_channels: usize,
    rect: ClippedRect,
    src_stride_pixels: usize,
    color_type: ColorType,
    bit_depth: BitDepth,
    blend_op: BlendOp,
    src_bytes: &[u8],
) -> Result<(), DecodeError> {
    if rect.width == 0 || rect.height == 0 {
        return Ok(());
    }
    let (src_channels, src_has_alpha) = match color_type {
        ColorType::Grayscale => (1, false),
        ColorType::GrayscaleAlpha => (2, true),
        ColorType::Rgb => (3, false),
        ColorType::Rgba => (4, true),
        ColorType::Indexed => return Err(apng_err("indexed APNG frame was not expanded")),
    };
    let color_channels = canvas_channels - 1;
    match (canvas, bit_depth) {
        (ApngCanvas::U8(dst), BitDepth::Eight) => {
            let src_row_bytes = src_stride_pixels * src_channels;
            let needed_row_bytes = rect.width * src_channels;
            for row in 0..rect.height {
                let src_row_start = row * src_row_bytes;
                if src_row_start.saturating_add(needed_row_bytes) > src_bytes.len() {
                    return Err(apng_err("APNG frame buffer shorter than expected stride"));
                }
                let dst_row_start = ((rect.top + row) * canvas_w + rect.left) * canvas_channels;
                for col in 0..rect.width {
                    let s = src_row_start + col * src_channels;
                    let d = dst_row_start + col * canvas_channels;
                    let mut src_px = [0_u8; 4];
                    src_px[..color_channels]
                        .copy_from_slice(&src_bytes[s..s + color_channels]);
                    src_px[color_channels] = if src_has_alpha {
                        src_bytes[s + color_channels]
                    } else {
                        u8::MAX
                    };
                    match blend_op {
                        BlendOp::Source => {
                            dst[d..d + canvas_channels]
                                .copy_from_slice(&src_px[..canvas_channels]);
                        }
                        BlendOp::Over => {
                            blend_over_u8(&mut dst[d..d + canvas_channels], &src_px[..canvas_channels]);
                        }
                    }
                }
            }
            Ok(())
        }
        (ApngCanvas::U16(dst), BitDepth::Sixteen) => {
            let src_row_bytes = src_stride_pixels * src_channels * 2;
            let needed_row_bytes = rect.width * src_channels * 2;
            for row in 0..rect.height {
                let src_row_start = row * src_row_bytes;
                if src_row_start.saturating_add(needed_row_bytes) > src_bytes.len() {
                    return Err(apng_err("APNG frame buffer shorter than expected stride"));
                }
                let dst_row_start = ((rect.top + row) * canvas_w + rect.left) * canvas_channels;
                for col in 0..rect.width {
                    let s = src_row_start + col * src_channels * 2;
                    let d = dst_row_start + col * canvas_channels;
                    let mut src_px = [0_u16; 4];
                    for (c, channel) in src_px.iter_mut().enumerate().take(color_channels) {
                        let off = s + c * 2;
                        *channel = u16::from_be_bytes([src_bytes[off], src_bytes[off + 1]]);
                    }
                    src_px[color_channels] = if src_has_alpha {
                        let off = s + color_channels * 2;
                        u16::from_be_bytes([src_bytes[off], src_bytes[off + 1]])
                    } else {
                        u16::MAX
                    };
                    match blend_op {
                        BlendOp::Source => {
                            dst[d..d + canvas_channels]
                                .copy_from_slice(&src_px[..canvas_channels]);
                        }
                        BlendOp::Over => {
                            blend_over_u16(&mut dst[d..d + canvas_channels], &src_px[..canvas_channels]);
                        }
                    }
                }
            }
            Ok(())
        }
        _ => Err(apng_err("APNG frame bit depth does not match header")),
    }
}

/// Scans PNG chunk framing for an `eXIf` chunk (including post-IDAT `eXIf`).
fn find_png_exif_chunk(bytes: &[u8], max_bytes: usize) -> Option<Vec<u8>> {
    if bytes.len() < 8 || !bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return None;
    }
    let mut pos = 8_usize;
    while pos.saturating_add(12) <= bytes.len() {
        let len = usize_from_u32(u32::from_be_bytes([
            bytes[pos],
            bytes[pos + 1],
            bytes[pos + 2],
            bytes[pos + 3],
        ]));
        let chunk_type = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start.checked_add(len)?;
        let next_pos = data_end.checked_add(4)?;
        if next_pos > bytes.len() {
            return None;
        }
        if chunk_type == b"eXIf" {
            if len > max_bytes {
                return None;
            }
            return Some(bytes[data_start..data_end].to_vec());
        }
        if chunk_type == b"IEND" {
            break;
        }
        pos = next_pos;
    }
    None
}

/// Porter-Duff source-over in `f64` for 8-bit straight-alpha APNG pixels.
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // Clamped to [0.0, 255.0].
fn blend_over_u8(dst: &mut [u8], src: &[u8]) {
    let alpha_idx = src.len() - 1;
    let sa = src[alpha_idx];
    if sa == 0 {
        return;
    }
    if sa == u8::MAX || dst[alpha_idx] == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let src_a = f64::from(sa) / 255.0;
    let dst_a = f64::from(dst[alpha_idx]) / 255.0;
    let out_a = src_a + dst_a * (1.0 - src_a);
    if out_a <= 0.0 {
        dst.fill(0);
        return;
    }
    let dst_weight = dst_a * (1.0 - src_a);
    for c in 0..alpha_idx {
        let sc = f64::from(src[c]) / 255.0;
        let dc = f64::from(dst[c]) / 255.0;
        let out_c = (sc * src_a + dc * dst_weight) / out_a;
        dst[c] = (out_c.clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    dst[alpha_idx] = (out_a.clamp(0.0, 1.0) * 255.0).round() as u8;
}

/// Porter-Duff source-over in `f64` for 16-bit straight-alpha APNG pixels,
/// avoiding `u16` arithmetic overflow on 16-bit HDR streams.
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // Clamped to [0.0, 65535.0].
fn blend_over_u16(dst: &mut [u16], src: &[u16]) {
    let alpha_idx = src.len() - 1;
    let sa = src[alpha_idx];
    if sa == 0 {
        return;
    }
    if sa == u16::MAX || dst[alpha_idx] == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let src_a = f64::from(sa) / 65_535.0;
    let dst_a = f64::from(dst[alpha_idx]) / 65_535.0;
    let out_a = src_a + dst_a * (1.0 - src_a);
    if out_a <= 0.0 {
        dst.fill(0);
        return;
    }
    let dst_weight = dst_a * (1.0 - src_a);
    for c in 0..alpha_idx {
        let sc = f64::from(src[c]) / 65_535.0;
        let dc = f64::from(dst[c]) / 65_535.0;
        let out_c = (sc * src_a + dc * dst_weight) / out_a;
        dst[c] = (out_c.clamp(0.0, 1.0) * 65_535.0).round() as u16;
    }
    dst[alpha_idx] = (out_a.clamp(0.0, 1.0) * 65_535.0).round() as u16;
}

fn create_png_reader(
    bytes: Arc<[u8]>,
    limits: DecodeLimits,
) -> Result<Reader<Cursor<Arc<[u8]>>>, DecodeError> {
    let mut decoder = Decoder::new_with_limits(
        Cursor::new(bytes),
        Limits {
            bytes: limits.memory_ceiling_bytes,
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
    DecodeError::Decoder(Box::new(io::Error::new(io::ErrorKind::InvalidData, message)))
}
