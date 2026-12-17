//! SVG (`.svg`) and gzipped SVG (`.svgz`) decoder backend powered by `resvg`,
//! `usvg`, and `flate2`.
//!
//! `.svgz` payloads are gunzipped within a strict byte ceiling to prevent zip
//! bombs before parsing XML. Raster dimensions are clamped safely against
//! `DecodeLimits`, and `tiny_skia`'s premultiplied sRGB pixmap is converted to
//! straight-alpha sRGB for `pipeline.rs`.

use std::borrow::Cow;
use std::io::{self, Cursor, Read};

use flate2::read::MultiGzDecoder;
use resvg::{tiny_skia, usvg};

use super::pipeline::{
    AlphaMode, ColorSpec, Orientation, PixelData, RawImage, validate_image_memory,
};
use crate::color::SourceIntensityTarget;
use crate::decode::{DecodeError, DecodeLimits};
use crate::units::{u64_from_usize, usize_from_u32};

/// Hard ceiling on decompressed `.svgz` XML bytes (64 MiB), further bounded by
/// `DecodeLimits::memory_ceiling_bytes`.
const MAX_SVG_XML_BYTES: usize = 64 * 1024 * 1024;
/// Upper bound on either rasterized SVG dimension when scaling intrinsic size.
const MAX_SVG_RASTER_DIMENSION: u32 = 8_192;

pub(super) fn decode(
    bytes: &[u8],
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<RawImage<'_>, DecodeError> {
    let xml = maybe_gunzip_svg(bytes, limits)?;

    // Disable filesystem and inline `data:` image resolution so untrusted SVGs
    // cannot read local files (e.g. `/dev/zero`), trigger recursive sub-SVG
    // bombs, or decode unbounded inline raster images outside `DecodeLimits`.
    let resolvers = usvg::Resolvers {
        image_href: usvg::ImageHrefResolver {
            resolve_data: Box::new(|_, _, _, _| None),
            resolve_string: Box::new(|_, _, _| None),
        },
    };
    let tree = usvg::Tree::from_data(xml.as_ref(), &usvg::Options::default(), &resolvers)
        .map_err(|error| DecodeError::Decoder(Box::new(error)))?;

    let size = tree.size();
    let src_w = f64::from(size.width());
    let src_h = f64::from(size.height());
    if !src_w.is_finite() || !src_h.is_finite() || src_w <= 0.0 || src_h <= 0.0 {
        return Err(invalid_svg("SVG document has invalid dimensions"));
    }

    let (raster_w, raster_h) = clamp_raster_dimensions(src_w, src_h, limits, maximum_retained_bytes)?;

    let mut pixmap = tiny_skia::Pixmap::new(raster_w, raster_h)
        .ok_or_else(|| invalid_svg("failed to allocate SVG raster pixmap"))?;

    #[expect(clippy::cast_precision_loss)] // SVG transform scale in f32.
    let transform = tiny_skia::Transform::from_scale(
        raster_w as f32 / size.width(),
        raster_h as f32 / size.height(),
    );
    resvg::render(&tree, transform, &mut pixmap.as_mut());

    // `tiny_skia::Pixmap` stores premultiplied sRGB u8 RGBA; unpremultiply in
    // place so `pipeline.rs` receives straight-alpha sRGB.
    let mut samples = pixmap.take();
    unpremultiply_srgb_rgba(&mut samples);

    Ok(RawImage {
        width: raster_w,
        height: raster_h,
        pixels: PixelData::U8 {
            samples,
            channels: 4,
        },
        alpha: AlphaMode::Straight,
        is_cmyk: false,
        orientation: Orientation::Identity,
        color: ColorSpec::srgb(),
        intensity_target: SourceIntensityTarget::REFERENCE_WHITE,
        linear_unit: None,
        exif: None,
        xmp: None,
        sanitize_non_finite: false,
        clamp_to_nominal_range: true,
        gain_map: None,
    })
}

fn maybe_gunzip_svg(bytes: &[u8], limits: DecodeLimits) -> Result<Cow<'_, [u8]>, DecodeError> {
    if bytes.starts_with(&[0x1F, 0x8B]) {
        let cap = limits.memory_ceiling_bytes.min(MAX_SVG_XML_BYTES);
        let mut decoder = MultiGzDecoder::new(Cursor::new(bytes));
        let mut out = Vec::new();
        let mut chunk = [0_u8; 8_192];
        loop {
            let read = decoder
                .read(&mut chunk)
                .map_err(|error| DecodeError::Decoder(Box::new(error)))?;
            if read == 0 {
                break;
            }
            let next_len = out.len().saturating_add(read);
            if next_len > cap {
                return Err(DecodeError::DecoderMemoryLimit { limit: cap });
            }
            out.try_reserve(read)
                .map_err(|source| DecodeError::ScratchAllocation {
                    required: next_len,
                    source,
                })?;
            out.extend_from_slice(&chunk[..read]);
        }
        Ok(Cow::Owned(out))
    } else {
        Ok(Cow::Borrowed(bytes))
    }
}

fn clamp_raster_dimensions(
    src_w: f64,
    src_h: f64,
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<(u32, u32), DecodeError> {
    let max_dim = f64::from(MAX_SVG_RASTER_DIMENSION);
    let dim_scale = (max_dim / src_w).min(max_dim / src_h).min(1.0);
    let mut w = rounded_dim(src_w * dim_scale);
    let mut h = rounded_dim(src_h * dim_scale);

    if fits_memory_limits(w, h, limits, maximum_retained_bytes) {
        return Ok((w, h));
    }

    // Binary-search the largest aspect-preserving scale in `(0, dim_scale]`
    // whose raster pixmap + canonical tile store fits within `DecodeLimits`.
    let mut low = 0.0_f64;
    let mut high = dim_scale;
    let mut best: Option<(u32, u32)> = None;
    for _ in 0..32 {
        let mid = f64::midpoint(low, high);
        let cand_w = rounded_dim(src_w * mid);
        let cand_h = rounded_dim(src_h * mid);
        if fits_memory_limits(cand_w, cand_h, limits, maximum_retained_bytes) {
            best = Some((cand_w, cand_h));
            low = mid;
        } else {
            high = mid;
        }
    }

    if let Some((best_w, best_h)) = best {
        w = best_w;
        h = best_h;
        return Ok((w, h));
    }

    // Even 1x1 did not fit; call `validate_image_memory` to surface the exact
    // typed limit error (`OutputMemoryLimit` or `PrefetchTooLarge`).
    validate_image_memory(1, 1, 4, limits, maximum_retained_bytes)?;
    Ok((1, 1))
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn rounded_dim(value: f64) -> u32 {
    value
        .ceil()
        .clamp(1.0, f64::from(MAX_SVG_RASTER_DIMENSION)) as u32
}

fn fits_memory_limits(
    width: u32,
    height: u32,
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> bool {
    let Some(pixmap_bytes) = usize_from_u32(width)
        .checked_mul(usize_from_u32(height))
        .and_then(|pixels| pixels.checked_mul(4))
    else {
        return false;
    };
    validate_image_memory(
        width,
        height,
        u64_from_usize(pixmap_bytes),
        limits,
        maximum_retained_bytes,
    )
    .is_ok()
}

fn unpremultiply_srgb_rgba(samples: &mut [u8]) {
    for pixel in samples.as_chunks_mut::<4>().0 {
        let a = pixel[3];
        if a == 0 {
            pixel[0] = 0;
            pixel[1] = 0;
            pixel[2] = 0;
        } else if a < 255 {
            let alpha = u16::from(a);
            let half = alpha / 2;
            for channel in &mut pixel[..3] {
                let unpremul = (u16::from(*channel) * 255 + half) / alpha;
                *channel = unpremul.min(255) as u8;
            }
        }
    }
}

fn invalid_svg(message: &str) -> DecodeError {
    DecodeError::Decoder(Box::new(io::Error::new(
        io::ErrorKind::InvalidData,
        message.to_owned(),
    )))
}
