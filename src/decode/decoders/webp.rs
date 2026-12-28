//! WebP decoder backend powered by `image-webp`.

use std::io::Cursor;

use image_webp::{DecodingError, WebPDecoder};

use super::pipeline::{
    AlphaMode, ColorSpec, DecodeTarget, PixelData, RawImage, allocate_vec, copy_bytes,
    extract_exif_orientation, stored_channels, strip_exif_prefix,
};
use crate::decode::{DecodeError, DecodeLimits};
use crate::metadata::{MAX_METADATA_BYTES, parse_exif, parse_xmp_within};
use crate::units::u64_from_usize;

pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    target: DecodeTarget,
) -> Result<RawImage<'_>, DecodeError> {
    let mut decoder =
        WebPDecoder::new(Cursor::new(bytes)).map_err(|error| webp_error(error, limits))?;
    decoder.set_memory_limit(limits.memory_ceiling_bytes);

    let (width, height) = decoder.dimensions();
    checked_webp_canvas_bytes(width, height)?;
    let metadata = read_metadata(bytes, limits)?;
    let orientation = metadata
        .exif
        .map_or_else(Default::default, extract_exif_orientation);
    let exif = metadata
        .exif
        .map(|raw| parse_exif(strip_exif_prefix(raw), 0));
    // Nothing else is in memory yet.
    let xmp = metadata
        .xmp
        .and_then(|raw| parse_xmp_within(raw, limits.memory_ceiling_bytes));

    let (out_w, out_h) = orientation.oriented_dimensions(width, height);
    let out_bytes = decoder
        .output_buffer_size()
        .ok_or(DecodeError::SizeOverflow)?;
    // `image-webp` decodes opaque lossless images through an RGBA buffer. Lossy
    // images with alpha take YUV planes and the alpha as RGBA, and animations
    // take a canvas beside the first frame.
    let codec_bytes_per_pixel = if decoder.has_alpha() || decoder.is_animated() {
        8
    } else {
        4
    };
    let codec_bytes = u64::from(width) * u64::from(height) * codec_bytes_per_pixel;
    // The profile is copied once the codec is done, and stays until the pixels are
    // converted.
    let icc_bytes = u64_from_usize(metadata.icc.map_or(0, <[u8]>::len));
    target.validate_memory(
        out_w,
        out_h,
        stored_channels(decoder.has_alpha()),
        u64_from_usize(out_bytes)
            .checked_add(icc_bytes)
            .ok_or(DecodeError::SizeOverflow)?,
        codec_bytes.saturating_sub(icc_bytes),
        limits,
    )?;

    let mut samples = allocate_vec::<u8>(out_bytes, false)?;
    // For animated WebP, `read_image` decodes the first frame cleanly.
    decoder
        .read_image(&mut samples)
        .map_err(|error| webp_error(error, limits))?;

    let (channels, alpha) = if decoder.has_alpha() {
        (4, AlphaMode::Straight)
    } else {
        (3, AlphaMode::Opaque)
    };
    drop(decoder);
    let color = match metadata.icc {
        Some(icc) => ColorSpec::Icc(copy_bytes(icc)?),
        None => ColorSpec::srgb(),
    };

    Ok(RawImage {
        svg: None,
        width,
        height,
        pixels: PixelData::U8 { samples, channels },
        alpha,
        is_cmyk: false,
        orientation,
        color,
        intensity_target: None,
        linear_unit: None,
        exif,
        xmp,
        sanitize_non_finite: false,
        clamp_to_nominal_range: true,
        gain_map: None,
    })
}

/// Whether a WebP can be animated, which takes a flag in a leading `VP8X`
/// chunk. An unexpected start counts as animated, and the decoder decides.
pub(super) fn may_be_animated(bytes: &[u8]) -> bool {
    match (bytes.get(12..16), bytes.get(20)) {
        (Some(b"VP8 " | b"VP8L"), _) => false,
        (Some(b"VP8X"), Some(flags)) => flags & 0x02 != 0,
        _ => true,
    }
}

/// `image-webp 0.2.5` computes its internal canvas allocation as `width * height * 4`
/// in `u32`; reject dimensions that overflow `u32` before decoding a poster or frame.
pub(super) fn checked_webp_canvas_bytes(width: u32, height: u32) -> Result<u32, DecodeError> {
    width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(DecodeError::SizeOverflow)
}

#[derive(Default)]
pub(super) struct WebpMetadata<'a> {
    pub(super) icc: Option<&'a [u8]>,
    pub(super) exif: Option<&'a [u8]>,
    xmp: Option<&'a [u8]>,
}

// image-webp allocates from declared lengths before reading the payload.
// Borrow checked RIFF slices instead, keeping the full decoder limit for pixels.
pub(super) fn read_metadata(
    bytes: &[u8],
    limits: DecodeLimits,
) -> Result<WebpMetadata<'_>, DecodeError> {
    let mut metadata = WebpMetadata::default();
    let limit = MAX_METADATA_BYTES.min(limits.memory_ceiling_bytes);
    let mut remaining = limit;
    let mut chunks = bytes.get(12..).unwrap_or_default();
    while let Some((header, data)) = chunks.split_at_checked(8) {
        let size = u32::from_le_bytes(header[4..].try_into().expect("RIFF chunk length")) as usize;
        let slot = match &header[..4] {
            b"ICCP" => Some(&mut metadata.icc),
            b"EXIF" => Some(&mut metadata.exif),
            b"XMP " => Some(&mut metadata.xmp),
            _ => None,
        };
        if let Some(slot) = slot {
            remaining = remaining
                .checked_sub(size)
                .ok_or(DecodeError::DecoderMemoryLimit { limit })?;
            let payload = data
                .get(..size)
                .ok_or_else(|| DecodeError::Decoder("truncated WebP metadata".into()))?;
            slot.get_or_insert(payload);
        }
        // RIFF pads odd-sized chunks to an even boundary.
        chunks = data
            .get(size.saturating_add(size % 2)..)
            .unwrap_or_default();
    }
    Ok(metadata)
}

pub(super) fn webp_error(error: DecodingError, limits: DecodeLimits) -> DecodeError {
    match error {
        DecodingError::MemoryLimitExceeded | DecodingError::ImageTooLarge => {
            DecodeError::DecoderMemoryLimit {
                limit: limits.memory_ceiling_bytes,
            }
        }
        other => DecodeError::Decoder(Box::new(other)),
    }
}
