//! GIF (`.gif`) decoder backend powered by `gif`.
//!
//! Composites the first frame onto the logical screen canvas, preserving frame
//! offsets smaller than the logical screen as well as palette transparency.

use std::io::{self, Cursor, Read};
use std::num::NonZeroU64;

use gif::{ColorOutput, DecodeOptions, Decoder, DecodingError, MemoryLimit};

use super::pipeline::{
    AlphaMode, ColorSpec, Orientation, PixelData, RawImage, allocate_vec, rgba_byte_len,
    validate_image_memory,
};
use crate::color::SourceIntensityTarget;
use crate::decode::{DecodeError, DecodeLimits};
use crate::units::{u64_from_usize, usize_from_u32};

pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    let mut decoder = open_decoder(Cursor::new(bytes), limits, limits.memory_ceiling_bytes)?;

    let screen_w = u32::from(decoder.width());
    let screen_h = u32::from(decoder.height());
    if screen_w > 0 && screen_h > 0 {
        let screen_bytes = rgba_byte_len(screen_w, screen_h)?;
        validate_image_memory(
            screen_w,
            screen_h,
            AlphaMode::Straight.stored_channels(),
            u64_from_usize(screen_bytes),
            limits,
            maximum_retained_bytes,
        )?;
    }

    let frame = decoder
        .read_next_frame()
        .map_err(|error| map_gif_error(error, limits))?
        .ok_or_else(|| {
            DecodeError::Decoder(Box::new(io::Error::new(
                io::ErrorKind::InvalidData,
                "GIF stream contains no image frames",
            )))
        })?;

    let canvas_w = if screen_w > 0 {
        screen_w
    } else {
        u32::from(frame.width)
    };
    let canvas_h = if screen_h > 0 {
        screen_h
    } else {
        u32::from(frame.height)
    };
    let canvas_bytes = rgba_byte_len(canvas_w, canvas_h)?;
    let extra_bytes = canvas_bytes
        .checked_add(frame.buffer.len())
        .ok_or(DecodeError::SizeOverflow)?;
    validate_image_memory(
        canvas_w,
        canvas_h,
        AlphaMode::Straight.stored_channels(),
        u64_from_usize(extra_bytes),
        limits,
        maximum_retained_bytes,
    )?;

    // Start with a fully transparent logical screen canvas and blit frame 1
    // into its `(left, top)` rectangle, clipping safely to canvas bounds.
    let mut canvas = allocate_vec::<u8>(canvas_bytes, false)?;
    blit_frame(&mut canvas, canvas_w, canvas_h, frame);

    Ok(RawImage {
        svg: None,
        width: canvas_w,
        height: canvas_h,
        pixels: PixelData::U8 {
            samples: canvas,
            channels: 4,
        },
        alpha: AlphaMode::Straight,
        is_cmyk: false,
        orientation: Orientation::Identity,
        color: decoder
            .icc_profile()
            .map_or_else(ColorSpec::srgb, |icc| ColorSpec::Icc(icc.to_vec())),
        intensity_target: SourceIntensityTarget::REFERENCE_WHITE,
        linear_unit: None,
        exif: None,
        xmp: None,
        sanitize_non_finite: false,
        clamp_to_nominal_range: true,
        gain_map: None,
    })
}

/// Reads the header. `budget_bytes` limits what the `gif` crate allocates, and
/// errors report the limit in `limits`.
pub(super) fn open_decoder<R: Read>(
    input: R,
    limits: DecodeLimits,
    budget_bytes: usize,
) -> Result<Decoder<R>, DecodeError> {
    open_decoder_with_output(input, limits, budget_bytes, ColorOutput::RGBA)
}

pub(super) fn open_decoder_with_output<R: Read>(
    input: R,
    limits: DecodeLimits,
    budget_bytes: usize,
    color_output: ColorOutput,
) -> Result<Decoder<R>, DecodeError> {
    let mut options = DecodeOptions::new();
    options.set_color_output(color_output);
    let memory_limit = NonZeroU64::new(u64_from_usize(budget_bytes).max(1))
        .expect("memory limit is clamped to at least 1 byte");
    options.set_memory_limit(MemoryLimit::Bytes(memory_limit));
    options
        .read_info(input)
        .map_err(|error| map_gif_error(error, limits))
}

fn blit_frame(canvas: &mut [u8], canvas_w: u32, canvas_h: u32, frame: &gif::Frame<'_>) {
    let canvas_w = usize_from_u32(canvas_w);
    let canvas_h = usize_from_u32(canvas_h);
    let frame_w = usize::from(frame.width);
    let frame_h = usize::from(frame.height);
    let left = usize::from(frame.left);
    let top = usize::from(frame.top);

    if frame_w == 0 || frame_h == 0 || left >= canvas_w || top >= canvas_h {
        return;
    }

    let copy_w = frame_w.min(canvas_w - left);
    let copy_h = frame_h.min(canvas_h - top);
    let frame_row_bytes = frame_w * 4;
    let copy_row_bytes = copy_w * 4;

    for row in 0..copy_h {
        let src_start = row * frame_row_bytes;
        let Some(src_row) = frame
            .buffer
            .get(src_start..src_start.saturating_add(copy_row_bytes))
        else {
            break;
        };
        let dst_start = ((top + row) * canvas_w + left) * 4;
        canvas[dst_start..dst_start + copy_row_bytes].copy_from_slice(src_row);
    }
}

pub(super) fn map_gif_error(error: DecodingError, limits: DecodeLimits) -> DecodeError {
    match error {
        DecodingError::MemoryLimit | DecodingError::OutOfMemory => {
            DecodeError::DecoderMemoryLimit {
                limit: limits.memory_ceiling_bytes,
            }
        }
        other => DecodeError::Decoder(Box::new(other)),
    }
}
