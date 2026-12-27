//! GIF (`.gif`) decoder backend powered by `gif`.
//!
//! Composites the first frame onto the logical screen canvas, preserving frame
//! offsets smaller than the logical screen as well as palette transparency.

use std::io::{self, Read};
use std::num::NonZeroU64;
use std::ops::Range;

use gif::{ColorOutput, DecodeOptions, Decoder, DecodingError, MemoryLimit};

use super::pipeline::{
    AlphaMode, ColorSpec, Orientation, PixelData, RawImage, allocate_vec, rgba_byte_len,
    validate_image_memory,
};
use crate::decode::{DecodeError, DecodeLimits};
use crate::units::{u64_from_usize, usize_from_u32};

pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    let mut decoder = open_decoder(
        bytes,
        limits,
        limits.memory_ceiling_bytes,
        ColorOutput::RGBA,
    )?;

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
    // The profile takes the place of the frame.
    let icc = find_icc_profile(bytes);
    let icc_bytes = icc.map_or(0, |blocks| sub_blocks(blocks).map(<[u8]>::len).sum());
    let extra_bytes = canvas_bytes
        .checked_add(frame.buffer.len().max(icc_bytes))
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
    drop(decoder);
    let icc = read_icc_profile(bytes, limits)?;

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
        color: icc.map_or_else(ColorSpec::srgb, ColorSpec::Icc),
        intensity_target: None,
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
pub(super) fn open_decoder<B: AsRef<[u8]>>(
    bytes: B,
    limits: DecodeLimits,
    budget_bytes: usize,
    color_output: ColorOutput,
) -> Result<Decoder<GifInput<B>>, DecodeError> {
    let mut options = DecodeOptions::new();
    options.set_color_output(color_output);
    let memory_limit = NonZeroU64::new(u64_from_usize(budget_bytes).max(1))
        .expect("memory limit is clamped to at least 1 byte");
    options.set_memory_limit(MemoryLimit::Bytes(memory_limit));
    options
        .read_info(GifInput::new(bytes))
        .map_err(|error| map_gif_error(error, limits))
}

/// The bytes of a GIF without its color profile and its XMP packet.
///
/// INVARIANT: `gif` would keep a copy of both as long as its decoder, in buffers that
/// take up to three times their size while they grow. So it never sees them, and
/// [`read_icc_profile`] makes the only copy of the profile
/// (`images_count_every_copy_of_a_profile`, `animations_count_every_copy_of_a_profile`,
/// `gifs_without_their_metadata_are_read_like_whole_ones`).
pub(super) struct GifInput<B> {
    bytes: B,
    position: usize,
    /// Where the next metadata starts, and where the bytes after it do.
    skipped: Range<usize>,
}

impl<B: AsRef<[u8]>> GifInput<B> {
    fn new(bytes: B) -> Self {
        let skipped = Self::next_skipped(bytes.as_ref(), first_block(bytes.as_ref()));
        Self {
            bytes,
            position: 0,
            skipped,
        }
    }

    fn next_skipped(bytes: &[u8], position: usize) -> Range<usize> {
        find_metadata(bytes, position).map_or(bytes.len()..bytes.len(), |found| found.range)
    }
}

impl<B: AsRef<[u8]>> Read for GifInput<B> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let bytes = self.bytes.as_ref();
        while self.position == self.skipped.start && !self.skipped.is_empty() {
            self.position = self.skipped.end;
            self.skipped = Self::next_skipped(bytes, self.position);
        }
        let count = (&bytes[self.position..self.skipped.start]).read(output)?;
        self.position += count;
        Ok(count)
    }
}

/// An application extension with metadata.
struct Metadata<'a> {
    range: Range<usize>,
    /// What follows the name.
    sub_blocks: &'a [u8],
    is_icc: bool,
}

/// Where the first block lies, after the header and the global palette.
fn first_block(bytes: &[u8]) -> usize {
    let flags = bytes.get(10).copied().unwrap_or(0);
    let palette_bytes = if flags & 0x80 == 0 {
        0
    } else {
        3 << ((flags & 7) + 1)
    };
    13 + palette_bytes
}

/// The next color profile or XMP packet, from the start of a block on. `gif` keeps
/// only those before the first image. One that ends too early reaches to the end of the
/// file, so that `gif` reports the missing bytes.
fn find_metadata(bytes: &[u8], mut position: usize) -> Option<Metadata<'_>> {
    const EXTENSION: u8 = 0x21;
    const APPLICATION: u8 = 0xFF;
    loop {
        let [EXTENSION, label, blocks @ ..] = bytes.get(position..)? else {
            return None;
        };
        let length: usize = sub_blocks(blocks).map(|block| block.len() + 1).sum();
        // The extension ends with an empty block.
        let end = bytes.len().min(position + 2 + length + 1);
        if *label == APPLICATION {
            let (name, data) = blocks.split_at_checked(12)?;
            let is_icc = name == b"\x0bICCRGBG1012";
            if is_icc || name == b"\x0bXMP DataXMP" {
                return Some(Metadata {
                    range: position..end,
                    sub_blocks: data,
                    is_icc,
                });
            }
        }
        position = end;
    }
}

/// The data in sub-blocks up to the empty one or the end of `bytes`.
fn sub_blocks(mut bytes: &[u8]) -> impl Iterator<Item = &[u8]> {
    std::iter::from_fn(move || {
        let (&length, rest) = bytes.split_first().filter(|(length, _)| **length > 0)?;
        let (block, rest) = rest.split_at(rest.len().min(usize::from(length)));
        bytes = rest;
        Some(block)
    })
}

/// The sub-blocks of the color profile. The last one counts, as in `gif`.
fn find_icc_profile(bytes: &[u8]) -> Option<&[u8]> {
    let mut position = first_block(bytes);
    let mut profile = None;
    while let Some(metadata) = find_metadata(bytes, position) {
        position = metadata.range.end;
        if metadata.is_icc {
            profile = Some(metadata.sub_blocks);
        }
    }
    profile
}

/// The color profile of a GIF that [`open_decoder`] accepts.
pub(super) fn read_icc_profile(
    bytes: &[u8],
    limits: DecodeLimits,
) -> Result<Option<Vec<u8>>, DecodeError> {
    let Some(blocks) = find_icc_profile(bytes) else {
        return Ok(None);
    };
    let length = sub_blocks(blocks).map(<[u8]>::len).sum();
    if length > limits.memory_ceiling_bytes {
        return Err(DecodeError::DecoderMemoryLimit {
            limit: limits.memory_ceiling_bytes,
        });
    }
    let mut profile = Vec::new();
    profile
        .try_reserve_exact(length)
        .map_err(|source| DecodeError::ScratchAllocation {
            required: length,
            source,
        })?;
    sub_blocks(blocks).for_each(|block| profile.extend_from_slice(block));
    Ok(Some(profile))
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

#[cfg(test)]
mod tests {
    use gif::{ColorOutput, DecodeOptions, Decoder};

    use super::{open_decoder, read_icc_profile};
    use crate::decode::DecodeLimits;

    /// Also with every length that the file can be cut to.
    #[test]
    fn gifs_without_their_metadata_are_read_like_whole_ones() {
        // The size of the screen and a palette of two colors.
        let mut file = b"GIF89a\x02\0\x01\0\x80\0\0\0\0\0\xff\xff\xff".to_vec();
        let image = b"\x2c\0\0\0\0\x02\0\x01\0\0\x02\x02\x44\x0a\0";
        for block in [
            &b"\x21\xfe\x03abc\x02de\0"[..],
            b"\x21\xff\x0bICCRGBG1012\x05first\0",
            b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x07\0\0",
            b"\x21\xff\x0bXMP DataXMP\x04<x/>\0",
            b"\x21\xff\x0bICCRGBG1012\x03the\x06second\0",
            b"\x21\xff\x0bICCRGBG101\0\0",
            b"\x21\xff\0\x21\xf9\x04\0\x05\0\0\0",
            image,
            b"\x21\xff\x0bICCRGBG1012\x04late\0",
            image,
            b"\x3b",
        ] {
            file.extend(block);
        }
        // The profile and what the frames consist of.
        let limits = DecodeLimits::from_memory_ceiling_mib(1);
        let read = |bytes: &[u8]| {
            fn frames(mut decoder: Decoder<impl std::io::Read>) -> Vec<String> {
                let mut frames = Vec::new();
                loop {
                    match decoder.read_next_frame() {
                        Ok(Some(frame)) => frames.push(format!("{frame:?}")),
                        end => {
                            frames.push(format!("{end:?}"));
                            frames.push(format!("{:?}", decoder.repeat()));
                            return frames;
                        }
                    }
                }
            }
            let mut options = DecodeOptions::new();
            options.set_color_output(ColorOutput::RGBA);
            let whole = options.read_info(bytes).map_err(|error| error.to_string());
            let whole = whole.map(|decoder| {
                let profile = decoder.icc_profile().map(<[u8]>::to_vec);
                (profile, frames(decoder))
            });
            let ours = open_decoder(bytes, limits, 1 << 20, ColorOutput::RGBA);
            let ours = ours.map_err(|error| error.to_string()).map(|decoder| {
                assert!(decoder.icc_profile().is_none() && decoder.xmp_metadata().is_none());
                let profile = read_icc_profile(bytes, limits).expect("small profile");
                (profile, frames(decoder))
            });
            (whole, ours)
        };
        for length in 0..=file.len() {
            let (whole, ours) = read(&file[..length]);
            match (&whole, &ours) {
                (Err(whole), Err(ours)) => assert!(ours.contains(whole), "{ours}, not {whole}"),
                _ => assert_eq!(whole, ours, "{length} bytes"),
            }
        }
        let (profile, frames) = read(&file).1.expect("GIF");
        assert_eq!(profile.as_deref(), Some(&b"thesecond"[..]));
        assert_eq!(frames.len(), 4);
    }
}
