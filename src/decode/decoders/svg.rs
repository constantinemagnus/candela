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
/// Maximum leading XML prologue bytes scanned during SVG format probing.
pub(super) const MAX_PROLOGUE_PROBE_BYTES: usize = 64 * 1024;
/// Maximum nesting depth when walking `usvg` groups, patterns, masks, and filters.
const MAX_TREE_WALK_DEPTH: usize = 64;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SvgProbe {
    Matched,
    /// The probe ended inside a valid XML prologue (whitespace, comment,
    /// processing instruction, or doctype) before `MAX_PROLOGUE_PROBE_BYTES`.
    Incomplete,
    Invalid,
}

/// Byte-level SVG XML prologue probe (never assumes UTF-8 and rejects binary
/// control bytes), distinguishing truncated prologues from non-SVG input.
pub(super) fn probe_xml_prologue(bytes: &[u8]) -> SvgProbe {
    let truncated_by_cap = bytes.len() >= MAX_PROLOGUE_PROBE_BYTES;
    let incomplete = if truncated_by_cap {
        SvgProbe::Invalid
    } else {
        SvgProbe::Incomplete
    };
    let mut probe = &bytes[..bytes.len().min(MAX_PROLOGUE_PROBE_BYTES)];
    if probe.starts_with(&[0xEF, 0xBB, 0xBF]) {
        probe = &probe[3..];
    } else if matches!(probe, [0xEF] | [0xEF, 0xBB]) {
        return incomplete;
    }
    // Reject NUL or non-whitespace ASCII control bytes so binary data never matches.
    if probe
        .iter()
        .any(|&b| b < 0x20 && !matches!(b, b'\t' | b'\n' | b'\r'))
    {
        return SvgProbe::Invalid;
    }

    let mut pos = 0;
    loop {
        while pos < probe.len() && is_ascii_ws(probe[pos]) {
            pos += 1;
        }
        let rest = &probe[pos..];
        if rest.is_empty() {
            return if pos > 0 {
                incomplete
            } else {
                SvgProbe::Invalid
            };
        }
        if rest[0] != b'<' {
            return SvgProbe::Invalid;
        }
        if starts_with_svg_tag(rest) {
            return SvgProbe::Matched;
        }
        if rest.len() < 4
            && starts_with_prefix_of_any(rest, &[b"<svg", b"<?xml", b"<!--", b"<!doctype"])
        {
            return incomplete;
        }
        if rest.starts_with(b"<!--") {
            let Some(end) = find_subslice(&rest[4..], b"-->") else {
                return incomplete;
            };
            pos += 4 + end + 3;
        } else if starts_with_ignore_ascii_case(rest, b"<?") {
            let Some(end) = find_subslice(&rest[2..], b"?>") else {
                return incomplete;
            };
            pos += 2 + end + 2;
        } else if starts_with_ignore_ascii_case(rest, b"<!doctype")
            || (rest.len() < 9 && b"<!doctype"[..rest.len()].eq_ignore_ascii_case(rest))
        {
            if rest.len() < 9 {
                return incomplete;
            }
            // Handle optional `[...]` internal DTD subset when locating the closing `>`.
            let mut i = 9;
            let mut in_subset = false;
            let mut close = None;
            while i < rest.len() {
                match rest[i] {
                    b'[' => in_subset = true,
                    b']' => in_subset = false,
                    b'>' if !in_subset => {
                        close = Some(i);
                        break;
                    }
                    _ => {}
                }
                i += 1;
            }
            let decl = close.map_or(&rest[9..], |end| &rest[9..end]);
            if contains_ignore_ascii_case(decl, b"svg") {
                return SvgProbe::Matched;
            }
            let Some(end) = close else {
                return incomplete;
            };
            pos += end + 1;
        } else if rest.len() == 4 && rest.eq_ignore_ascii_case(b"<svg") {
            return incomplete;
        } else {
            return SvgProbe::Invalid;
        }
    }
}

fn starts_with_svg_tag(bytes: &[u8]) -> bool {
    bytes.len() >= 4
        && bytes[..4].eq_ignore_ascii_case(b"<svg")
        && bytes
            .get(4)
            .is_some_and(|&next| is_ascii_ws(next) || next == b'>' || next == b'/')
}

fn starts_with_prefix_of_any(slice: &[u8], candidates: &[&[u8]]) -> bool {
    candidates.iter().any(|candidate| {
        slice.len() <= candidate.len() && candidate[..slice.len()].eq_ignore_ascii_case(slice)
    })
}

fn starts_with_ignore_ascii_case(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.len() >= needle.len() && haystack[..needle.len()].eq_ignore_ascii_case(needle)
}

fn contains_ignore_ascii_case(haystack: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty()
        && haystack
            .windows(needle.len())
            .any(|window| window.eq_ignore_ascii_case(needle))
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

const fn is_ascii_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0B | 0x0C)
}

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

    let (raster_w, raster_h) =
        clamp_raster_dimensions(src_w, src_h, limits, maximum_retained_bytes)?;

    #[expect(clippy::cast_precision_loss)] // SVG transform scale in f32.
    let transform = tiny_skia::Transform::from_scale(
        raster_w as f32 / size.width(),
        raster_h as f32 / size.height(),
    );
    validate_svg_effects(&tree, transform, raster_w, raster_h, limits)?;

    let mut pixmap = tiny_skia::Pixmap::new(raster_w, raster_h)
        .ok_or_else(|| invalid_svg("failed to allocate SVG raster pixmap"))?;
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
    value.ceil().clamp(1.0, f64::from(MAX_SVG_RASTER_DIMENSION)) as u32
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

struct EffectBudget {
    limit: u64,
    active: u64,
}

impl EffectBudget {
    fn new(limit_bytes: usize, base_raster_bytes: u64) -> Result<Self, DecodeError> {
        let limit = u64_from_usize(limit_bytes);
        if base_raster_bytes > limit {
            return Err(DecodeError::DecoderMemoryLimit { limit: limit_bytes });
        }
        Ok(Self {
            limit,
            active: base_raster_bytes,
        })
    }

    fn check_peak(&self, additional: u64) -> Result<u64, DecodeError> {
        let total = self
            .active
            .checked_add(additional)
            .ok_or(DecodeError::SizeOverflow)?;
        if total > self.limit {
            return Err(DecodeError::DecoderMemoryLimit {
                limit: usize::try_from(self.limit).unwrap_or(usize::MAX),
            });
        }
        Ok(total)
    }

    fn enter(&mut self, additional: u64) -> Result<(), DecodeError> {
        self.active = self.check_peak(additional)?;
        Ok(())
    }

    fn leave(&mut self, additional: u64) {
        self.active = self.active.saturating_sub(additional);
    }
}

#[derive(Clone, Copy)]
struct WalkContext {
    max_bbox: tiny_skia::IntRect,
    needed_bbox: tiny_skia::IntRect,
}

/// Walks the parsed `usvg::Tree` before `resvg::render` to ensure transformed
/// pattern pixmaps, isolated group layers, clip/mask surfaces, and filter
/// intermediate buffers fit within `DecodeLimits::memory_ceiling_bytes`.
fn validate_svg_effects(
    tree: &usvg::Tree,
    transform: tiny_skia::Transform,
    raster_w: u32,
    raster_h: u32,
    limits: DecodeLimits,
) -> Result<(), DecodeError> {
    let base_bytes = pixmap_bytes_u64(raster_w, raster_h)?;
    let mut budget = EffectBudget::new(limits.memory_ceiling_bytes, base_bytes)?;
    let Some(needed_bbox) = tiny_skia::IntRect::from_xywh(0, 0, raster_w, raster_h) else {
        return Ok(());
    };
    let ctx = WalkContext {
        max_bbox: max_filter_bbox(raster_w, raster_h),
        needed_bbox,
    };
    walk_group_children(tree.root(), ctx, transform, 0, &mut budget)?;
    // Also validate any pattern definition in `tree.patterns()` under its own
    // transform in case a paint server is referenced only indirectly.
    for pattern in tree.patterns() {
        let _ = check_pattern_dimensions(pattern, transform, &budget)?;
    }
    Ok(())
}

fn walk_group_children(
    parent: &usvg::Group,
    ctx: WalkContext,
    transform: tiny_skia::Transform,
    depth: usize,
    budget: &mut EffectBudget,
) -> Result<(), DecodeError> {
    if depth > MAX_TREE_WALK_DEPTH {
        return Err(invalid_svg("SVG nesting depth exceeds limit"));
    }
    for node in parent.children() {
        match node {
            usvg::Node::Group(group) => walk_group(group, ctx, transform, depth + 1, budget)?,
            usvg::Node::Path(path) => {
                if let Some(fill) = path.fill() {
                    walk_paint(fill.paint(), ctx, transform, depth + 1, budget)?;
                }
                if let Some(stroke) = path.stroke() {
                    walk_paint(stroke.paint(), ctx, transform, depth + 1, budget)?;
                }
            }
            usvg::Node::Text(text) => {
                walk_group(text.flattened(), ctx, transform, depth + 1, budget)?;
            }
            usvg::Node::Image(image) => {
                if let usvg::ImageKind::SVG(sub_tree) = image.kind() {
                    walk_group_children(sub_tree.root(), ctx, transform, depth + 1, budget)?;
                }
            }
        }
    }
    Ok(())
}

fn walk_paint(
    paint: &usvg::Paint,
    ctx: WalkContext,
    transform: tiny_skia::Transform,
    depth: usize,
    budget: &mut EffectBudget,
) -> Result<(), DecodeError> {
    let usvg::Paint::Pattern(pattern) = paint else {
        return Ok(());
    };
    let Some((pw, ph, pat_bytes)) = check_pattern_dimensions(pattern, transform, budget)? else {
        return Ok(());
    };
    let rect = pattern.rect();
    #[expect(clippy::cast_precision_loss)]
    let pat_ts =
        tiny_skia::Transform::from_scale(pw as f32 / rect.width(), ph as f32 / rect.height());
    let Some(pat_needed) = tiny_skia::IntRect::from_xywh(0, 0, pw, ph) else {
        return Ok(());
    };
    let pat_ctx = WalkContext {
        max_bbox: ctx.max_bbox,
        needed_bbox: pat_needed,
    };
    budget.enter(pat_bytes)?;
    let res = walk_group_children(pattern.root(), pat_ctx, pat_ts, depth + 1, budget);
    budget.leave(pat_bytes);
    res
}

/// Mirrors `resvg::path::render_pattern_pixmap`'s exact dimension calculation.
fn check_pattern_dimensions(
    pattern: &usvg::Pattern,
    transform: tiny_skia::Transform,
    budget: &EffectBudget,
) -> Result<Option<(u32, u32, u64)>, DecodeError> {
    let (sx, sy) = transform.pre_concat(pattern.transform()).get_scale();
    let rect = pattern.rect();
    let raw_w = f64::from(rect.width()) * f64::from(sx).abs();
    let raw_h = f64::from(rect.height()) * f64::from(sy).abs();
    if !raw_w.is_finite() || !raw_h.is_finite() {
        return Err(DecodeError::DecoderMemoryLimit {
            limit: usize::try_from(budget.limit).unwrap_or(usize::MAX),
        });
    }
    let rounded_w = raw_w.round();
    let rounded_h = raw_h.round();
    if rounded_w < 1.0 || rounded_h < 1.0 {
        return Ok(None);
    }
    if rounded_w > f64::from(u32::MAX) || rounded_h > f64::from(u32::MAX) {
        return Err(DecodeError::SizeOverflow);
    }
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let (w, h) = (rounded_w as u32, rounded_h as u32);
    let bytes = pixmap_bytes_u64(w, h)?;
    budget.check_peak(bytes)?;
    Ok(Some((w, h, bytes)))
}

/// Mirrors `resvg::render::render_group` and `render_layer` layer sizing,
/// including `rest`/`inv_rest` for filtered groups and `filtra` primitive scratch.
fn walk_group(
    group: &usvg::Group,
    ctx: WalkContext,
    transform: tiny_skia::Transform,
    depth: usize,
    budget: &mut EffectBudget,
) -> Result<(), DecodeError> {
    let transform = transform.pre_concat(group.transform());
    if !group.should_isolate() {
        return walk_group_children(group, ctx, transform, depth, budget);
    }

    let has_filters = !group.filters().is_empty();
    let rest = if has_filters {
        let sx = transform.sx.hypot(transform.ky);
        let sy = transform.kx.hypot(transform.sy);
        if !sx.is_finite() || !sy.is_finite() || sx == 0.0 || sy == 0.0 {
            return Ok(());
        }
        tiny_skia::Transform::from_row(
            transform.sx / sx,
            transform.ky / sx,
            transform.kx / sy,
            transform.sy / sy,
            0.0,
            0.0,
        )
    } else {
        tiny_skia::Transform::identity()
    };
    let Some(inv_rest) = rest.invert() else {
        return Ok(());
    };
    let Some(max_bbox) = ctx
        .max_bbox
        .to_rect()
        .transform(inv_rest)
        .and_then(|r| r.round_out())
    else {
        return Ok(());
    };
    let Some(needed_bbox) = ctx
        .needed_bbox
        .to_rect()
        .transform(inv_rest)
        .and_then(|r| r.round_out())
    else {
        return Ok(());
    };
    let layer_ts = inv_rest.pre_concat(transform);

    let Some(ibbox) =
        compute_group_layer_bbox(group, layer_ts, has_filters, max_bbox, needed_bbox, budget)?
    else {
        return Ok(());
    };

    let layer_bytes = pixmap_bytes_u64(ibbox.width(), ibbox.height())?;
    budget.enter(layer_bytes)?;

    let result = (|| {
        #[expect(clippy::cast_precision_loss)]
        let shift_ts =
            tiny_skia::Transform::from_translate(-(ibbox.x() as f32), -(ibbox.y() as f32));
        let child_ts = shift_ts.pre_concat(layer_ts);
        if let (Some(child_max), Some(child_needed)) = (
            max_bbox.translate(-ibbox.x(), -ibbox.y()),
            tiny_skia::IntRect::from_xywh(0, 0, ibbox.width(), ibbox.height()),
        ) {
            let child_ctx = WalkContext {
                max_bbox: child_max,
                needed_bbox: child_needed,
            };
            walk_group_children(group, child_ctx, child_ts, depth, budget)?;

            for filter in group.filters() {
                // Account for `filtra`'s intermediate RGBA8 buffers (one per node plus scratch).
                let scratch_layers = u64_from_usize(filter.nodes().len().saturating_add(1));
                let filter_bytes = layer_bytes
                    .checked_mul(scratch_layers)
                    .ok_or(DecodeError::SizeOverflow)?;
                budget.check_peak(filter_bytes)?;
                for node in filter.nodes() {
                    if let usvg::filtra_types::Primitive::Image(img_group) = &node.primitive {
                        walk_group_children(img_group, child_ctx, child_ts, depth + 1, budget)?;
                    }
                }
            }
            if let Some(mask) = group.mask() {
                budget.enter(layer_bytes)?;
                let mask_res =
                    walk_group_children(mask.root(), child_ctx, child_ts, depth + 1, budget);
                budget.leave(layer_bytes);
                mask_res?;
            }
        }
        if let Some(clip_path) = group.clip_path() {
            budget.enter(layer_bytes)?;
            let clip_res = walk_group_children(clip_path.root(), ctx, transform, depth + 1, budget);
            budget.leave(layer_bytes);
            clip_res?;
        }
        Ok(())
    })();

    budget.leave(layer_bytes);
    result
}

fn compute_group_layer_bbox(
    group: &usvg::Group,
    layer_ts: tiny_skia::Transform,
    has_filters: bool,
    max_bbox: tiny_skia::IntRect,
    needed_bbox: tiny_skia::IntRect,
    budget: &EffectBudget,
) -> Result<Option<tiny_skia::IntRect>, DecodeError> {
    let Some(bbox) = group
        .layer_bounding_box()
        .and_then(|b| b.transform(layer_ts))
    else {
        return Ok(None);
    };
    if !bbox.width().is_finite() || !bbox.height().is_finite() {
        return Err(DecodeError::DecoderMemoryLimit {
            limit: usize::try_from(budget.limit).unwrap_or(usize::MAX),
        });
    }
    if has_filters {
        let clamped_w = bbox.width().ceil().max(1.0);
        let clamped_h = bbox.height().ceil().max(1.0);
        if clamped_w > f32::from(u16::MAX) || clamped_h > f32::from(u16::MAX) {
            let max_bytes = pixmap_bytes_u64(max_bbox.width(), max_bbox.height())?;
            budget.check_peak(max_bytes)?;
            return Ok(Some(max_bbox));
        }
        #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let Some(raw) = tiny_skia::IntRect::from_xywh(
            bbox.x().floor() as i32,
            bbox.y().floor() as i32,
            clamped_w as u32,
            clamped_h as u32,
        ) else {
            return Ok(None);
        };
        return Ok(intersect_int_rect(raw, max_bbox));
    }
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let Some(raw) = tiny_skia::IntRect::from_xywh(
        (bbox.x().floor() as i32).saturating_sub(2),
        (bbox.y().floor() as i32).saturating_sub(2),
        (bbox.width().ceil().min(f64::from(u32::MAX) as f32) as u32).saturating_add(4),
        (bbox.height().ceil().min(f64::from(u32::MAX) as f32) as u32).saturating_add(4),
    ) else {
        return Ok(None);
    };
    Ok(intersect_int_rect(raw, needed_bbox))
}

fn max_filter_bbox(width: u32, height: u32) -> tiny_skia::IntRect {
    tiny_skia::IntRect::from_xywh(
        i32::try_from(width).unwrap_or(i32::MAX).saturating_mul(-2),
        i32::try_from(height).unwrap_or(i32::MAX).saturating_mul(-2),
        width.saturating_mul(5),
        height.saturating_mul(5),
    )
    .unwrap_or_else(|| {
        tiny_skia::IntRect::from_ltrb(i32::MIN / 2, i32::MIN / 2, i32::MAX / 2, i32::MAX / 2)
            .expect("valid fallback IntRect")
    })
}

fn intersect_int_rect(a: tiny_skia::IntRect, b: tiny_skia::IntRect) -> Option<tiny_skia::IntRect> {
    tiny_skia::IntRect::from_ltrb(
        a.left().max(b.left()),
        a.top().max(b.top()),
        a.right().min(b.right()),
        a.bottom().min(b.bottom()),
    )
}

fn pixmap_bytes_u64(width: u32, height: u32) -> Result<u64, DecodeError> {
    u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(DecodeError::SizeOverflow)
}
