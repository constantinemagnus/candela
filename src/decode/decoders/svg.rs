//! SVG (`.svg`) and gzipped SVG (`.svgz`) decoder backend powered by `resvg`,
//! `usvg`, and `flate2`.
//!
//! `.svgz` payloads are gunzipped within a strict byte ceiling to prevent zip
//! bombs before parsing XML. Raster dimensions are clamped safely against
//! `DecodeLimits`, and `tiny_skia`'s premultiplied sRGB pixmap is converted to
//! straight-alpha sRGB for `pipeline.rs`.

use std::borrow::Cow;
use std::collections::HashSet;
use std::io::{self, Cursor, Read};
use std::sync::{Arc, OnceLock};

use flate2::read::MultiGzDecoder;
use rayon::prelude::*;
use resvg::{tiny_skia, usvg};

use super::fit_dimensions;
use super::pipeline::{
    AlphaMode, ColorSpec, DecodeTarget, Orientation, PREVIEW_OVERSAMPLING, PixelData, RawImage,
    SERIAL_CLEAR_BYTES, coarse_dimensions, convert_straight_srgb_u8_rgba_row_to_canonical_rgba16f,
    validate_image_memory,
};
use crate::color::SourceIntensityTarget;
use crate::decode::{CANONICAL_BYTES_PER_PIXEL, DecodeError, DecodeLimits};
use crate::units::{u64_from_usize, usize_from_u32};

/// Hard ceiling on decompressed `.svgz` XML bytes (64 MiB), further bounded by
/// `DecodeLimits::memory_ceiling_bytes`.
const MAX_SVG_XML_BYTES: usize = 64 * 1024 * 1024;
/// Upper bound on either rasterized SVG dimension when scaling intrinsic size.
const MAX_SVG_RASTER_DIMENSION: u32 = 8_192;
// At 64x zoom, f32 snapping can drift by about 1–2 px in the worst case
// near the far edge of a 262,144 px canvas.
const MAX_SVG_LOGICAL_DIMENSION: u32 = 262_144;
// Keep small icons sharp while the viewport worker is waiting for motion to stop.
const INITIAL_SVG_RASTER_FLOOR: u32 = 1_024;
/// Maximum leading XML prologue bytes scanned during SVG format probing.
pub(super) const MAX_PROLOGUE_PROBE_BYTES: usize = 64 * 1024;
/// Maximum nesting depth when walking `usvg` groups, patterns, masks, and filters.
const MAX_TREE_WALK_DEPTH: usize = 64;
/// Approximate allocator bookkeeping for one boxed tree allocation.
const BOX_OVERHEAD_BYTES: usize = 2 * size_of::<usize>();
/// usvg boxes six cached bounding boxes per group on its first bbox query.
/// Rendering and effect validation make that query after the tree is measured.
const GROUP_BBOX_CACHE_BYTES: usize =
    6 * size_of::<OnceLock<Option<usvg::Rect>>>() + BOX_OVERHEAD_BYTES;
/// usvg boxes four cached bounding boxes per path, which group bbox queries
/// fill in for every child path.
const PATH_BBOX_CACHE_BYTES: usize =
    4 * size_of::<OnceLock<Option<usvg::Rect>>>() + BOX_OVERHEAD_BYTES;

#[derive(Clone, Debug)]
pub struct SvgSource {
    tree: Arc<usvg::Tree>,
    retained_tree_bytes: usize,
    logical_dimensions: (u32, u32),
    limits: DecodeLimits,
    /// True if walking the tree can visit any isolated group, pattern, nested
    /// SVG, or exceed `MAX_TREE_WALK_DEPTH`. Immutable once parsed.
    has_effects: bool,
}

#[derive(Debug, thiserror::Error)]
pub enum SvgViewportRenderError {
    #[error("SVG viewport render canceled")]
    Canceled,
    #[error("SVG viewport exceeds effect budget: {0}")]
    EffectBudgetExceeded(#[source] DecodeError),
    /// resvg would leave out content that the full-canvas preview shows.
    #[error("SVG viewport would drop visible content: {0}")]
    Unfaithful(&'static str),
    #[error(transparent)]
    Failed(#[from] io::Error),
}

impl SvgSource {
    #[must_use]
    pub fn tree(&self) -> &Arc<usvg::Tree> {
        &self.tree
    }

    #[must_use]
    pub const fn logical_dimensions(&self) -> (u32, u32) {
        self.logical_dimensions
    }

    #[must_use]
    pub fn intrinsic_size(&self) -> (f32, f32) {
        (self.tree.size().width(), self.tree.size().height())
    }

    #[must_use]
    pub const fn retained_bytes(&self) -> usize {
        self.retained_tree_bytes
    }

    #[must_use]
    pub const fn limits(&self) -> DecodeLimits {
        self.limits
    }

    /// Writes a transparent viewport with the visible canvas in canonical RGBA16F.
    /// Returns the number of rasterized RGBA8 source bytes.
    ///
    /// # Errors
    /// Returns an error on cancellation, invalid geometry, over-budget effects,
    /// effects that resvg would draw differently from the full canvas, or
    /// allocation or conversion failure.
    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // Pixel bounds are clamped, and tiny-skia requires f32.
    pub fn render_viewport_rgba16f(
        &self,
        (viewport_w, viewport_h): (u32, u32),
        (center_x, center_y): (f64, f64),
        view_scale: f64,
        output: &mut Vec<u8>,
        mut is_canceled: impl FnMut() -> bool,
    ) -> Result<usize, SvgViewportRenderError> {
        let (tree_w, tree_h) = self.intrinsic_size();
        let (tree_w, tree_h) = (f64::from(tree_w), f64::from(tree_h));
        if viewport_w == 0
            || viewport_h == 0
            || !center_x.is_finite()
            || !center_y.is_finite()
            || [view_scale, tree_w, tree_h]
                .iter()
                .any(|&v| !v.is_finite() || v <= 0.0)
        {
            return Err(io::Error::other("invalid SVG viewport geometry").into());
        }
        if is_canceled() {
            return Err(SvgViewportRenderError::Canceled);
        }
        let (logical_w, logical_h) = self.logical_dimensions;
        let sx = view_scale * (f64::from(logical_w) / tree_w);
        let sy = view_scale * (f64::from(logical_h) / tree_h);
        let tx = f64::from(viewport_w) * 0.5 - center_x * view_scale;
        let ty = f64::from(viewport_h) * 0.5 - center_y * view_scale;
        // Select pixel centers inside the half-open canvas, even for artwork
        // extending past its edges. Keep the subtraction in f64 until clipped.
        let bound =
            |edge: f64, extent: u32| (edge - 0.5).ceil().clamp(0.0, f64::from(extent)) as u32;
        let left = bound(tx, viewport_w);
        let top = bound(ty, viewport_h);
        let right = bound(tx + f64::from(logical_w) * view_scale, viewport_w);
        let bottom = bound(ty + f64::from(logical_h) * view_scale, viewport_h);
        let render_w = right.saturating_sub(left);
        let render_h = bottom.saturating_sub(top);

        let (tx, ty) = ((tx - f64::from(left)) as f32, (ty - f64::from(top)) as f32);
        let (sx, sy) = (sx as f32, sy as f32);
        if ![sx, sy, tx, ty].iter().all(|v| v.is_finite()) || sx <= 0.0 || sy <= 0.0 {
            return Err(io::Error::other("invalid SVG viewport transform").into());
        }
        let transform = tiny_skia::Transform::from_row(sx, 0.0, 0.0, sy, tx, ty);
        let byte_len = usize_from_u32(viewport_w)
            .checked_mul(usize_from_u32(viewport_h))
            .and_then(|pixels| pixels.checked_mul(CANONICAL_BYTES_PER_PIXEL))
            .ok_or_else(|| io::Error::other("SVG viewport size overflow"))?;
        let remaining = effect_limits(self.limits, self.retained_tree_bytes, byte_len)
            .map_err(SvgViewportRenderError::EffectBudgetExceeded)?;
        if render_w != 0 && render_h != 0 {
            if self.has_effects {
                validate_svg_effects(
                    &self.tree,
                    transform,
                    render_w,
                    render_h,
                    remaining,
                    RenderTarget::Viewport,
                )?;
            } else {
                // INVARIANT: `has_effects == false` proves `walk_group_children`
                // cannot reach any isolated group, pattern, nested SVG, or depth
                // error, so only the base pixmap check in `validate_svg_effects`
                // can reject this view (checked by `svg_has_effects_matches_walk`).
                let base_bytes = pixmap_bytes_u64(render_w, render_h).map_err(EffectError::from)?;
                EffectBudget::new(remaining.memory_ceiling_bytes, base_bytes)
                    .map_err(EffectError::from)?;
            }
        }

        let had_existing = prepare_viewport_output(output, byte_len)?;
        if render_w == 0 || render_h == 0 {
            if had_existing {
                zero_bytes(output);
            }
            return Ok(0);
        }

        if is_canceled() {
            return Err(SvgViewportRenderError::Canceled);
        }
        let mut pixmap = tiny_skia::Pixmap::new(render_w, render_h)
            .ok_or_else(|| io::Error::other("failed to allocate SVG viewport pixmap"))?;
        resvg::render(&self.tree, transform, &mut pixmap.as_mut());
        if is_canceled() {
            return Err(SvgViewportRenderError::Canceled);
        }
        let mut samples = pixmap.take();
        convert_viewport_rows(
            &mut samples,
            output,
            (viewport_w, viewport_h),
            (left, top, right, bottom),
            had_existing,
            is_canceled,
        )?;
        Ok(samples.len())
    }
}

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
    target: DecodeTarget,
) -> Result<RawImage<'_>, DecodeError> {
    let maximum_retained_bytes = target.maximum_retained_bytes();
    let xml = maybe_gunzip_svg(bytes, limits)?;
    // Reject impossible budgets before parsing, including for compressed sources.
    let xml_floor = xml.len().saturating_mul(2);
    RasterBudget::new(limits, maximum_retained_bytes, xml_floor)?;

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

    drop(xml);
    let retained_tree_bytes = TreeEstimate::measure(&tree, limits)?.max(xml_floor);
    let budget = RasterBudget::new(limits, maximum_retained_bytes, retained_tree_bytes)?;
    let size = tree.size();
    let src_w = f64::from(size.width());
    let src_h = f64::from(size.height());
    if !src_w.is_finite() || !src_h.is_finite() || src_w <= 0.0 || src_h <= 0.0 {
        return Err(invalid_svg("SVG document has invalid dimensions"));
    }

    let logical_dimensions = logical_dimensions(src_w, src_h);
    // Preview conversion starts after rendering has released its effect buffers.
    let effect_limits = effect_limits(limits, retained_tree_bytes, 0)?;
    let (mut raster_w, mut raster_h) = clamp_raster_dimensions(src_w, src_h, &budget)?;
    #[expect(clippy::cast_precision_loss)] // Raster dimensions are bounded by 8192.
    let scale = |w: u32, h: u32| {
        tiny_skia::Transform::from_scale(w as f32 / size.width(), h as f32 / size.height())
    };
    let preview_size = if let DecodeTarget::Preview { bounds } = target {
        // Derived from the whole image's preview, so the thumbnail keeps its
        // size and small icons are still enlarged.
        let (width, height) = coarse_dimensions(raster_w, raster_h);
        let (width, height) = fit_dimensions(width, height, bounds);
        let width = raster_w.min(width.saturating_mul(PREVIEW_OVERSAMPLING));
        let height = raster_h.min(height.saturating_mul(PREVIEW_OVERSAMPLING));
        // Drawn this small, content may vanish that the whole image shows, such
        // as patterns with tiny tiles and thin shapes without antialiasing. Those
        // keep the size of the whole image.
        let reduced = RenderTarget::Reduced;
        let transform = scale(width, height);
        validate_svg_effects(&tree, transform, width, height, effect_limits, reduced)
            .is_ok()
            .then_some((width, height))
    } else {
        None
    };
    let mut transform = scale(raster_w, raster_h);
    let canvas = RenderTarget::Canvas;
    if let Some((width, height)) = preview_size {
        (raster_w, raster_h) = (width, height);
        transform = scale(raster_w, raster_h);
    } else if let Err(error) =
        validate_svg_effects(&tree, transform, raster_w, raster_h, effect_limits, canvas)
    {
        if raster_w <= logical_dimensions.0 && raster_h <= logical_dimensions.1 {
            return Err(error.into());
        }
        // Upscaling can put a pattern or filter over budget even when the
        // original fits. Retry once without enlarging the canvas.
        (raster_w, raster_h) = fit_raster_to_memory(src_w, src_h, 1.0, &budget)?;
        transform = scale(raster_w, raster_h);
        validate_svg_effects(&tree, transform, raster_w, raster_h, effect_limits, canvas)?;
    }

    let mut pixmap = tiny_skia::Pixmap::new(raster_w, raster_h)
        .ok_or_else(|| invalid_svg("failed to allocate SVG raster pixmap"))?;
    resvg::render(&tree, transform, &mut pixmap.as_mut());

    // `tiny_skia::Pixmap` stores premultiplied sRGB u8 RGBA; unpremultiply in
    // place so `pipeline.rs` receives straight-alpha sRGB.
    let mut samples = pixmap.take();
    unpremultiply_srgb_rgba(&mut samples);

    let has_effects = group_children_have_effects(tree.root(), 0);
    let svg_source = SvgSource {
        tree: Arc::new(tree),
        retained_tree_bytes,
        logical_dimensions,
        limits,
        has_effects,
    };
    Ok(RawImage {
        svg: Some(Arc::new(svg_source)),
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

struct TreeEstimate {
    bytes: usize,
    limit: usize,
    seen: HashSet<*const ()>,
}

impl TreeEstimate {
    fn measure(tree: &usvg::Tree, limits: DecodeLimits) -> Result<usize, DecodeError> {
        let mut estimate = Self {
            bytes: 0,
            limit: limits.memory_ceiling_bytes,
            seen: HashSet::new(),
        };
        estimate.charge(size_of_val(tree))?;
        estimate.group(tree.root(), 0)?;
        Ok(estimate.bytes)
    }

    fn charge(&mut self, bytes: usize) -> Result<(), DecodeError> {
        self.bytes = self.bytes.saturating_add(bytes);
        if self.bytes > self.limit {
            return Err(DecodeError::DecoderMemoryLimit { limit: self.limit });
        }
        Ok(())
    }

    // Expanded <use> nodes own their boxes, but may share Arc-backed data.
    fn first_reference<T>(&mut self, value: &T) -> Result<bool, DecodeError> {
        let fresh = self.seen.insert(std::ptr::from_ref(value).cast());
        if fresh {
            self.charge(size_of::<T>() + 2 * size_of::<usize>())?;
        }
        Ok(fresh)
    }

    // Root groups are inline in their owners. Charge only their buffers and
    // the bbox cache here.
    fn group(&mut self, group: &usvg::Group, depth: usize) -> Result<(), DecodeError> {
        if depth > MAX_TREE_WALK_DEPTH {
            return Err(invalid_svg("SVG nesting depth exceeds limit"));
        }
        self.charge(GROUP_BBOX_CACHE_BYTES)?;
        self.charge(size_of_val(group.children()))?;
        self.charge(size_of_val(group.filters()))?;
        let mut clip = group.clip_path();
        while let Some(path) = clip {
            if !self.first_reference(path)? {
                break;
            }
            self.group(path.root(), depth + 1)?;
            clip = path.clip_path();
        }
        let mut mask = group.mask();
        while let Some(layer) = mask {
            if !self.first_reference(layer)? {
                break;
            }
            self.group(layer.root(), depth + 1)?;
            mask = layer.mask();
        }
        for filter in group.filters() {
            if !self.first_reference(filter.as_ref())? {
                continue;
            }
            self.charge(size_of_val(filter.nodes()))?;
            for node in filter.nodes() {
                self.charge(size_of_val(node.inputs.as_slice()))?;
                if let usvg::filtra_types::Primitive::Image(root) = &node.primitive {
                    self.group(root, depth + 1)?;
                }
            }
        }
        for node in group.children() {
            self.charge(node.id().len())?;
            match node {
                usvg::Node::Group(child) => {
                    self.charge(size_of::<usvg::Group>())?;
                    self.group(child, depth + 1)?;
                }
                usvg::Node::Path(path) => {
                    self.charge(size_of::<usvg::Path>() + PATH_BBOX_CACHE_BYTES)?;
                    let data = path.data();
                    if self.first_reference(data)? {
                        self.charge(size_of_val(data.verbs()))?;
                        self.charge(size_of_val(data.points()))?;
                    }
                    if let Some(fill) = path.fill() {
                        self.paint(fill.paint(), depth + 1)?;
                    }
                    if let Some(stroke) = path.stroke() {
                        self.charge(stroke.dasharray().map_or(0, size_of_val))?;
                        self.paint(stroke.paint(), depth + 1)?;
                    }
                }
                usvg::Node::Text(text) => {
                    self.charge(size_of::<usvg::Text>())?;
                    self.charge(size_of_val(text.dx()))?;
                    self.charge(size_of_val(text.dy()))?;
                    self.charge(size_of_val(text.rotate()))?;
                    self.charge(size_of_val(text.chunks()))?;
                    for chunk in text.chunks() {
                        self.charge(chunk.text().len())?;
                        self.charge(size_of_val(chunk.spans()))?;
                    }
                    self.charge(size_of::<usvg::Group>() + BOX_OVERHEAD_BYTES)?;
                    self.group(text.flattened(), depth + 1)?;
                }
                // Both image resolvers are disabled in decode().
                usvg::Node::Image(_) => self.charge(size_of::<usvg::Image>())?,
            }
        }
        Ok(())
    }

    fn paint(&mut self, paint: &usvg::Paint, depth: usize) -> Result<(), DecodeError> {
        match paint {
            usvg::Paint::LinearGradient(g) if self.first_reference(g.as_ref())? => {
                self.charge(size_of_val(g.stops()))
            }
            usvg::Paint::RadialGradient(g) if self.first_reference(g.as_ref())? => {
                self.charge(size_of_val(g.stops()))
            }
            usvg::Paint::Pattern(p) if self.first_reference(p.as_ref())? => {
                self.group(p.root(), depth)
            }
            _ => Ok(()),
        }
    }
}

struct RasterBudget {
    limits: DecodeLimits,
    tree_bytes: u64,
    maximum_store_bytes: Option<u64>,
}

impl RasterBudget {
    fn new(
        limits: DecodeLimits,
        maximum_retained_bytes: Option<u64>,
        retained_tree_bytes: usize,
    ) -> Result<Self, DecodeError> {
        let tree_bytes = u64_from_usize(retained_tree_bytes);
        let limit = u64_from_usize(limits.memory_ceiling_bytes);
        if tree_bytes > limit {
            return Err(DecodeError::OutputMemoryLimit {
                required: tree_bytes,
                limit,
            });
        }
        let maximum_store_bytes = match maximum_retained_bytes {
            Some(available) => Some(available.checked_sub(tree_bytes).ok_or(
                DecodeError::PrefetchTooLarge {
                    required: tree_bytes,
                    available,
                },
            )?),
            None => None,
        };
        Ok(Self {
            limits,
            tree_bytes,
            maximum_store_bytes,
        })
    }

    fn validate(&self, width: u32, height: u32) -> Result<(), DecodeError> {
        let extra = pixmap_bytes_u64(width, height)?
            .checked_add(self.tree_bytes)
            .ok_or(DecodeError::SizeOverflow)?;
        // Rasterized SVGs keep straight alpha, so they store RGBA16F.
        let channels = AlphaMode::Straight.stored_channels();
        match validate_image_memory(
            width,
            height,
            channels,
            extra,
            self.limits,
            self.maximum_store_bytes,
        ) {
            // Report total costs against the caller's original prefetch budget.
            Err(DecodeError::PrefetchTooLarge {
                required,
                available,
            }) => Err(DecodeError::PrefetchTooLarge {
                required: required.saturating_add(self.tree_bytes),
                available: available + self.tree_bytes,
            }),
            result => result,
        }
    }
}

fn clamp_raster_dimensions(
    src_w: f64,
    src_h: f64,
    budget: &RasterBudget,
) -> Result<(u32, u32), DecodeError> {
    let max_dim = f64::from(MAX_SVG_RASTER_DIMENSION);
    let long_edge = src_w.max(src_h);
    let desired_long_edge = long_edge
        .max(f64::from(INITIAL_SVG_RASTER_FLOOR))
        .min(max_dim);
    let dim_scale = (desired_long_edge / long_edge)
        .min(max_dim / src_w)
        .min(max_dim / src_h);
    fit_raster_to_memory(src_w, src_h, dim_scale, budget)
}

fn fit_raster_to_memory(
    src_w: f64,
    src_h: f64,
    dim_scale: f64,
    budget: &RasterBudget,
) -> Result<(u32, u32), DecodeError> {
    let w = rounded_dim(src_w * dim_scale);
    let h = rounded_dim(src_h * dim_scale);

    if budget.validate(w, h).is_ok() {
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
        if budget.validate(cand_w, cand_h).is_ok() {
            best = Some((cand_w, cand_h));
            low = mid;
        } else {
            high = mid;
        }
    }

    if let Some(dimensions) = best {
        return Ok(dimensions);
    }

    // Surface the precise limit error if even the smallest preview cannot fit.
    budget.validate(1, 1)?;
    Ok((1, 1))
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn logical_dimensions(src_w: f64, src_h: f64) -> (u32, u32) {
    let maximum = f64::from(MAX_SVG_LOGICAL_DIMENSION);
    let scale = (maximum / src_w.max(src_h)).min(1.0);
    let dimension = |value: f64| (value * scale).round().clamp(1.0, maximum) as u32;
    (dimension(src_w), dimension(src_h))
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn rounded_dim(value: f64) -> u32 {
    value
        .round()
        .clamp(1.0, f64::from(MAX_SVG_RASTER_DIMENSION)) as u32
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

fn effect_limits(
    limits: DecodeLimits,
    tree_bytes: usize,
    output_bytes: usize,
) -> Result<DecodeLimits, DecodeError> {
    let limit = limits.memory_ceiling_bytes;
    let memory_ceiling_bytes = limit
        .checked_sub(tree_bytes)
        .and_then(|remaining| remaining.checked_sub(output_bytes))
        .ok_or(DecodeError::DecoderMemoryLimit { limit })?;
    Ok(DecodeLimits {
        memory_ceiling_bytes,
    })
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

enum EffectError {
    Budget(DecodeError),
    /// resvg would leave out content that the full canvas shows.
    Unfaithful(&'static str),
}

impl From<DecodeError> for EffectError {
    fn from(error: DecodeError) -> Self {
        Self::Budget(error)
    }
}

impl From<EffectError> for DecodeError {
    fn from(error: EffectError) -> Self {
        match error {
            EffectError::Budget(error) => error,
            // Only viewport validation checks fidelity.
            EffectError::Unfaithful(reason) => invalid_svg(reason),
        }
    }
}

impl From<EffectError> for SvgViewportRenderError {
    fn from(error: EffectError) -> Self {
        match error {
            EffectError::Budget(error) => Self::EffectBudgetExceeded(error),
            EffectError::Unfaithful(reason) => Self::Unfaithful(reason),
        }
    }
}

/// What a validated render draws. A viewport render must also match the full
/// canvas, because the coarse preview can stand in for it. So must a smaller
/// render for a thumbnail.
#[derive(Clone, Copy, Eq, PartialEq)]
enum RenderTarget {
    Canvas,
    Viewport,
    /// A thumbnail's, which may also not lose thin shapes.
    Reduced,
}

#[derive(Clone, Copy)]
struct WalkContext {
    max_bbox: tiny_skia::IntRect,
    needed_bbox: tiny_skia::IntRect,
    target: RenderTarget,
}

/// Resizes `output` to `byte_len` using checked reservation and parallel
/// zero-fill for newly allocated >1 MiB spans. Returns whether `output`
/// already held existing bytes that letterbox margins must clear.
///
/// INVARIANT: `output` never holds more than the `byte_len` that `effect_limits`
/// counts, so a buffer of another size is replaced
/// (`an_svg_render_keeps_only_an_output_of_its_own_size`).
fn prepare_viewport_output(output: &mut Vec<u8>, byte_len: usize) -> Result<bool, io::Error> {
    if output.capacity() != byte_len {
        *output = Vec::new();
    }
    let had_existing = !output.is_empty();
    if output.len() < byte_len {
        let extra = byte_len - output.len();
        output.try_reserve_exact(extra).map_err(io::Error::other)?;
        if extra > SERIAL_CLEAR_BYTES {
            output.par_extend(rayon::iter::repeat_n(0_u8, extra));
        } else {
            output.resize(byte_len, 0);
        }
    } else {
        output.truncate(byte_len);
    }
    Ok(had_existing)
}

fn convert_viewport_rows(
    samples: &mut [u8],
    output: &mut [u8],
    (viewport_w, viewport_h): (u32, u32),
    (left, top, right, bottom): (u32, u32, u32, u32),
    had_existing: bool,
    mut is_canceled: impl FnMut() -> bool,
) -> Result<(), SvgViewportRenderError> {
    let render_w = right - left;
    let render_h = bottom - top;
    let stride = usize_from_u32(viewport_w) * CANONICAL_BYTES_PER_PIXEL;
    let x0 = usize_from_u32(left) * CANONICAL_BYTES_PER_PIXEL;
    let x1 = usize_from_u32(right) * CANONICAL_BYTES_PER_PIXEL;
    let top_usize = usize_from_u32(top);
    let bottom_usize = usize_from_u32(bottom);
    let render_h_usize = usize_from_u32(render_h);
    if had_existing {
        if top > 0 {
            zero_bytes(&mut output[..top_usize * stride]);
        }
        if bottom < viewport_h {
            zero_bytes(&mut output[bottom_usize * stride..]);
        }
    }
    let src_row_bytes = usize_from_u32(render_w) * 4;
    let dst_rendered = &mut output[top_usize * stride..bottom_usize * stride];
    let band_rows = if render_h_usize <= 256 { 16 } else { 64 };
    let src_band_bytes = band_rows * src_row_bytes;
    let dst_band_bytes = band_rows * stride;
    let use_parallel = usize_from_u32(render_w).saturating_mul(band_rows) >= 32_768;
    let convert_row = |(src_row, dst_row): (&mut [u8], &mut [u8])| -> Result<(), io::Error> {
        if had_existing {
            if x0 > 0 {
                dst_row[..x0].fill(0);
            }
            if x1 < stride {
                dst_row[x1..].fill(0);
            }
        }
        unpremultiply_srgb_rgba(src_row);
        convert_straight_srgb_u8_rgba_row_to_canonical_rgba16f(src_row, &mut dst_row[x0..x1])
            .map_err(io::Error::other)
    };
    for (src_band, dst_band) in samples
        .chunks_mut(src_band_bytes)
        .zip(dst_rendered.chunks_mut(dst_band_bytes))
    {
        if is_canceled() {
            return Err(SvgViewportRenderError::Canceled);
        }
        if use_parallel {
            src_band
                .par_chunks_exact_mut(src_row_bytes)
                .zip(dst_band.par_chunks_exact_mut(stride))
                .try_for_each(convert_row)?;
        } else {
            src_band
                .chunks_exact_mut(src_row_bytes)
                .zip(dst_band.chunks_exact_mut(stride))
                .try_for_each(convert_row)?;
        }
    }
    Ok(())
}

fn zero_bytes(slice: &mut [u8]) {
    if slice.len() > SERIAL_CLEAR_BYTES {
        slice
            .par_chunks_mut(SERIAL_CLEAR_BYTES)
            .for_each(|chunk| chunk.fill(0));
    } else {
        slice.fill(0);
    }
}

/// Returns true if `walk_group_children` can visit any isolated group, pattern,
/// nested SVG, or exceed `MAX_TREE_WALK_DEPTH`.
fn group_children_have_effects(parent: &usvg::Group, depth: usize) -> bool {
    if depth > MAX_TREE_WALK_DEPTH {
        return true;
    }
    for node in parent.children() {
        match node {
            usvg::Node::Group(group) => {
                if group.should_isolate() || group_children_have_effects(group, depth + 1) {
                    return true;
                }
            }
            usvg::Node::Path(path) => {
                if path
                    .fill()
                    .is_some_and(|fill| matches!(fill.paint(), usvg::Paint::Pattern(_)))
                    || path
                        .stroke()
                        .is_some_and(|stroke| matches!(stroke.paint(), usvg::Paint::Pattern(_)))
                {
                    return true;
                }
            }
            usvg::Node::Text(text) => {
                let flattened = text.flattened();
                if flattened.should_isolate() || group_children_have_effects(flattened, depth + 1) {
                    return true;
                }
            }
            usvg::Node::Image(image) => {
                if matches!(image.kind(), usvg::ImageKind::SVG(_)) {
                    return true;
                }
            }
        }
    }
    false
}

/// Walks the parsed `usvg::Tree` before `resvg::render` to ensure transformed
/// pattern pixmaps, isolated group layers, clip/mask surfaces, and filter
/// intermediate buffers fit within `DecodeLimits::memory_ceiling_bytes`.
/// Viewport renders also reject patterns and filters that resvg would draw
/// differently from the full canvas.
fn validate_svg_effects(
    tree: &usvg::Tree,
    transform: tiny_skia::Transform,
    raster_w: u32,
    raster_h: u32,
    limits: DecodeLimits,
    target: RenderTarget,
) -> Result<(), EffectError> {
    let base_bytes = pixmap_bytes_u64(raster_w, raster_h)?;
    let mut budget = EffectBudget::new(limits.memory_ceiling_bytes, base_bytes)?;
    let Some(needed_bbox) = tiny_skia::IntRect::from_xywh(0, 0, raster_w, raster_h) else {
        return Ok(());
    };
    let ctx = WalkContext {
        max_bbox: max_filter_bbox(raster_w, raster_h),
        needed_bbox,
        target,
    };
    // resvg renders patterns only from paint sites, which the walk reaches
    // with their actual transforms: paths, flattened text, masks, `feImage`,
    // and nested patterns. usvg paints clip-path children solid black.
    walk_group_children(tree.root(), ctx, transform, 0, &mut budget)
}

fn walk_group_children(
    parent: &usvg::Group,
    ctx: WalkContext,
    transform: tiny_skia::Transform,
    depth: usize,
    budget: &mut EffectBudget,
) -> Result<(), EffectError> {
    if depth > MAX_TREE_WALK_DEPTH {
        return Err(invalid_svg("SVG nesting depth exceeds limit").into());
    }
    for node in parent.children() {
        match node {
            usvg::Node::Group(group) => walk_group(group, ctx, transform, depth + 1, budget)?,
            usvg::Node::Path(path) => {
                if ctx.target == RenderTarget::Reduced
                    && !path.rendering_mode().use_shape_antialiasing()
                {
                    return Err(EffectError::Unfaithful(
                        "a shape without antialiasing can vanish at a smaller size",
                    ));
                }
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
) -> Result<(), EffectError> {
    let usvg::Paint::Pattern(pattern) = paint else {
        return Ok(());
    };
    let Some((pw, ph, pat_bytes)) = check_pattern_dimensions(pattern, transform, budget)? else {
        // resvg skips a fill whose tile rounds to nothing. Zoomed out, the
        // preview may still show it.
        if ctx.target != RenderTarget::Canvas {
            return Err(EffectError::Unfaithful(
                "a pattern tile is smaller than a pixel at this zoom",
            ));
        }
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
        needed_bbox: pat_needed,
        ..ctx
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
    // Multiply and round in f32 like resvg. An f64 product can stay just
    // under 0.5 where resvg's rounds up to a 1 px tile and renders the
    // content (0.01 * 50 is 0.49999998 in f64 but 0.5 in f32).
    let rounded_w = (rect.width() * sx).round();
    let rounded_h = (rect.height() * sy).round();
    if !rounded_w.is_finite() || !rounded_h.is_finite() {
        return Err(DecodeError::DecoderMemoryLimit {
            limit: usize::try_from(budget.limit).unwrap_or(usize::MAX),
        });
    }
    if rounded_w < 1.0 || rounded_h < 1.0 {
        return Ok(None);
    }
    if f64::from(rounded_w) > f64::from(u32::MAX) || f64::from(rounded_h) > f64::from(u32::MAX) {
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
) -> Result<(), EffectError> {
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
    if has_filters
        && ctx.target != RenderTarget::Canvas
        && filter_reads_past_crop(group, layer_ts, max_bbox, needed_bbox)
    {
        return Err(EffectError::Unfaithful(
            "a filter moves pixels into view from beyond the render margin",
        ));
    }

    let Some(ibbox) =
        compute_group_layer_bbox(group, layer_ts, has_filters, max_bbox, needed_bbox, budget)?
    else {
        return Ok(());
    };

    let layer_bytes = pixmap_bytes_u64(ibbox.width(), ibbox.height())?;
    budget.enter(layer_bytes)?;

    let result = (|| -> Result<(), EffectError> {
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
                ..ctx
            };
            walk_group_children(group, child_ctx, child_ts, depth, budget)?;

            for filter in group.filters() {
                let plan = FilterPlan::new(filter, FilterTransform::new(child_ts), ibbox.size())?;
                budget.check_peak(plan.peak_bytes)?;
                walk_filter_images(filter, &plan, ctx.target, depth, budget)?;
            }
            if let Some(clip_path) = group.clip_path() {
                walk_clip_path(clip_path, ibbox.size(), depth + 1, budget)?;
            }
            if let Some(mask) = group.mask() {
                walk_mask(mask, child_ctx, child_ts, ibbox.size(), depth + 1, budget)?;
            }
        }
        Ok(())
    })();

    budget.leave(layer_bytes);
    result
}

/// Mirrors `resvg::filter::render_image`. filtra renders each `feImage` step
/// of its plan into its own buffer, covering the node's subregion within the
/// filter region and layer, while the buffers written before stay alive.
/// resvg draws the content from the subregion's corner and culls it only to
/// that buffer, not to the parent layer, so content far from the group's own
/// coordinates still renders.
fn walk_filter_images(
    filter: &usvg::filtra_types::Filter<usvg::Group>,
    plan: &FilterPlan,
    target: RenderTarget,
    depth: usize,
    budget: &mut EffectBudget,
) -> Result<(), EffectError> {
    if plan.images.is_empty() {
        return Ok(());
    }
    let ts = plan.transform;
    let subregions = filter.subregions();
    for image in &plan.images {
        let (Some(node), Some(subregion)) =
            (filter.nodes().get(image.node), subregions.get(image.node))
        else {
            continue;
        };
        let usvg::filtra_types::Primitive::Image(root) = &node.primitive else {
            continue;
        };
        let rect = image.rect;
        // filtra skips the callback for an empty buffer.
        if rect.is_empty() {
            continue;
        }
        #[expect(clippy::cast_precision_loss)] // resvg converts the corner the same way.
        let image_ts = tiny_skia::Transform::from_row(
            ts.sx,
            0.0,
            0.0,
            ts.sy,
            subregion.x * ts.sx + ts.tx - rect.x0 as f32,
            subregion.y * ts.sy + ts.ty - rect.y0 as f32,
        );
        let Some(bbox) = tiny_skia::IntRect::from_xywh(0, 0, rect.width(), rect.height()) else {
            continue;
        };
        let image_ctx = WalkContext {
            max_bbox: bbox,
            needed_bbox: bbox,
            target,
        };
        budget.enter(image.live_bytes)?;
        let content = walk_group_children(root, image_ctx, image_ts, depth + 1, budget);
        budget.leave(image.live_bytes);
        content?;
    }
    Ok(())
}

/// Padding filtra's decimated blur keeps on each side of every plane row.
const FILTRA_BLUR_PAD: u64 = 32;
/// Covers filtra's small per-step allocations: blur weights, turbulence
/// lattices, and the like.
const FILTRA_SMALL_SCRATCH_BYTES: u64 = 64 * 1024;

// A wide merge can leave hundreds of buffers to scan on every subsequent
// write, both here and in filtra. Bound each plan in units of a scan iteration.
const MAX_FILTER_PLAN_WORK: usize = 64 * 1024;

fn charge_filter_work(remaining: &mut usize, cost: usize) -> Result<(), DecodeError> {
    *remaining = remaining
        .checked_sub(cost)
        .ok_or_else(|| invalid_svg("SVG filter planner work limit exceeded"))?;
    Ok(())
}

/// One `filtra::apply` call (filtra 0.1.1), reduced to its memory.
struct FilterPlan {
    transform: FilterTransform,
    /// The most bytes its buffers and the running kernel's scratch hold at once.
    peak_bytes: u64,
    /// The `feImage` steps in execution order.
    images: Vec<PlannedImage>,
}

struct PlannedImage {
    node: usize,
    rect: PixelRect,
    /// Buffer bytes alive while the content renders, its own included.
    live_bytes: u64,
}

/// A step of filtra's plan, with the images it reads and writes by index.
struct PlannedStep {
    reads: Vec<usize>,
    write: usize,
    /// At most how many bytes the step's kernel allocates while it runs.
    scratch_bytes: u64,
    image_node: Option<usize>,
}

impl PlannedStep {
    const fn new(reads: Vec<usize>, write: usize) -> Self {
        Self {
            reads,
            write,
            scratch_bytes: 0,
            image_node: None,
        }
    }

    fn merge(reads: Vec<usize>, write: usize) -> Result<Self, DecodeError> {
        // filtra 0.1.1 holds a Vec<Source> while the kernel reserves a row
        // slice per input. Source holds a data slice and a Layout containing
        // the stride, origin and IntRect. Mirror their target-dependent sizes.
        type Layout = (usize, (i32, i32), PixelRect);
        let bytes = size_of::<(&[u8], Layout)>()
            .checked_add(size_of::<&[u8]>())
            .and_then(|per_input| per_input.checked_mul(reads.len()))
            .ok_or(DecodeError::SizeOverflow)?;
        Ok(Self {
            scratch_bytes: u64_from_usize(bytes),
            ..Self::new(reads, write)
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FilterSpace {
    Srgb,
    LinearRgb,
}

#[derive(Clone, Copy)]
struct PlannedOutput {
    image: usize,
    space: FilterSpace,
    /// The image converted to the other color space, once a step needs it.
    converted: Option<usize>,
}

impl FilterPlan {
    /// Plans like `filtra::Plan::new`, assigns buffers like its
    /// `assign_buffers`, and replays its executor, which allocates each
    /// buffer at the first write and grows it to fit larger images later.
    /// A step writing the result in place uses the target instead.
    fn new(
        filter: &usvg::filtra_types::Filter<usvg::Group>,
        transform: FilterTransform,
        layer: tiny_skia::IntSize,
    ) -> Result<Self, DecodeError> {
        let bounds = PixelRect {
            x0: 0,
            y0: 0,
            x1: i32::try_from(layer.width()).unwrap_or(i32::MAX),
            y1: i32::try_from(layer.height()).unwrap_or(i32::MAX),
        };
        let nodes = filter.nodes();
        // Bound the linear passes before allocating the plan. A node can
        // expand to several steps, and inputs are visited on multiple passes.
        let mut work_left = MAX_FILTER_PLAN_WORK;
        charge_filter_work(&mut work_left, nodes.len().saturating_mul(32))?;
        for node in nodes {
            charge_filter_work(&mut work_left, node.inputs.len().saturating_mul(4))?;
        }
        let mut planner = FilterPlanner {
            nodes,
            transform,
            region: transform.covered_pixels(filter.region).intersect(bounds),
            subregions: filter.subregions(),
            outputs: vec![None; nodes.len() + 2],
            steps: Vec::new(),
            rects: Vec::new(),
        };
        let output = planner.plan_output()?;
        let FilterPlanner { steps, rects, .. } = planner;
        let assigned = assign_filter_buffers(&steps, output, &rects, work_left)?;

        let in_place = steps.last().is_some_and(|last| {
            last.write == output
                && last.image_node.is_none()
                && last.reads.iter().all(|&read| assigned[read].is_some())
        });
        let mut held = vec![0_u64; assigned.iter().flatten().max().map_or(0, |&b| b + 1)];
        let mut live = 0_u64;
        let mut peak = 0_u64;
        let mut images = Vec::new();
        for (index, step) in steps.iter().enumerate() {
            let target_holds_it = in_place && index + 1 == steps.len();
            if let Some(buffer) = assigned[step.write]
                && !target_holds_it
            {
                let needed = rects[step.write].pixels().saturating_mul(4);
                if held[buffer] < needed {
                    // The larger buffer is allocated before the smaller one is freed.
                    peak = peak.max(live.saturating_add(needed));
                    live = live - held[buffer] + needed;
                    held[buffer] = needed;
                }
            }
            peak = peak.max(live.saturating_add(step.scratch_bytes));
            if let Some(node) = step.image_node {
                images.push(PlannedImage {
                    node,
                    rect: rects[step.write],
                    live_bytes: live,
                });
            }
        }
        Ok(Self {
            transform,
            peak_bytes: peak.saturating_add(FILTRA_SMALL_SCRATCH_BYTES),
            images,
        })
    }
}

/// Mirrors filtra's `plan::assign_buffers`: a buffer is freed after the last
/// step reading its image, and each write takes the smallest free buffer
/// that fits, else any free one, which then grows, else a new one.
fn assign_filter_buffers(
    steps: &[PlannedStep],
    output: usize,
    rects: &[PixelRect],
    mut work_left: usize,
) -> Result<Vec<Option<usize>>, DecodeError> {
    charge_filter_work(&mut work_left, steps.len())?;
    let mut last_reads: Vec<Option<usize>> = vec![None; rects.len()];
    for (index, step) in steps.iter().enumerate() {
        for &read in &step.reads {
            last_reads[read] = Some(index);
        }
    }
    last_reads[output] = Some(usize::MAX);

    let mut sizes: Vec<u64> = Vec::new();
    let mut free: Vec<usize> = Vec::new();
    let mut assigned: Vec<Option<usize>> = vec![None; rects.len()];
    for (index, step) in steps.iter().enumerate() {
        // min_by_key visits the entire list, even on an exact fit.
        charge_filter_work(&mut work_left, free.len())?;
        let size = rects[step.write].pixels();
        let fitting = free
            .iter()
            .enumerate()
            .filter(|&(_, &buffer)| sizes[buffer] >= size)
            .min_by_key(|&(_, &buffer)| sizes[buffer])
            .map(|(position, _)| position);
        let buffer = if let Some(position) = fitting.or((!free.is_empty()).then_some(0)) {
            free.swap_remove(position)
        } else {
            sizes.push(0);
            sizes.len() - 1
        };
        sizes[buffer] = sizes[buffer].max(size);
        assigned[step.write] = Some(buffer);

        // A step may read an image twice, but frees its buffer once.
        for &read in &step.reads {
            if last_reads[read] == Some(index) {
                free.extend(assigned[read]);
                last_reads[read] = None;
            }
        }
        if last_reads[step.write].is_none() {
            free.extend(assigned[step.write]);
        }
    }
    Ok(assigned)
}

/// Mirrors filtra's `plan::planner::Planner`, keeping only the images each
/// step reads and writes, their pixels, and the kernels' scratch.
struct FilterPlanner<'a> {
    nodes: &'a [usvg::filtra_types::Node<usvg::Group>],
    transform: FilterTransform,
    /// The filter region, clipped to the layer.
    region: PixelRect,
    subregions: Vec<usvg::filtra_types::Rect>,
    /// The outputs of the nodes, followed by `SourceGraphic` and `SourceAlpha`.
    outputs: Vec<Option<PlannedOutput>>,
    steps: Vec<PlannedStep>,
    rects: Vec<PixelRect>,
}

impl FilterPlanner<'_> {
    fn plan_output(&mut self) -> Result<usize, DecodeError> {
        use usvg::filtra_types::Input;

        let Some(last) = self.nodes.len().checked_sub(1) else {
            // A transparent flood.
            let dst = self.image(PixelRect::default());
            self.steps.push(PlannedStep::new(Vec::new(), dst));
            return Ok(dst);
        };
        let mut needed = vec![false; self.nodes.len()];
        needed[last] = true;
        for index in (0..self.nodes.len()).rev() {
            if !needed[index] {
                continue;
            }
            for input in &self.nodes[index].inputs {
                if let Input::Result(read) = *input {
                    needed[read] = true;
                }
            }
        }
        for (index, needed) in needed.into_iter().enumerate() {
            if needed {
                self.plan_node(index)?;
            }
        }
        Ok(self.convert(last, FilterSpace::Srgb))
    }

    fn plan_node(&mut self, index: usize) -> Result<(), DecodeError> {
        use usvg::filtra_types::{ColorInterpolation, Primitive};

        let node = &self.nodes[index];
        let subregion = self.transform.covered_pixels(self.subregions[index]);
        let slots: Vec<usize> = node
            .inputs
            .iter()
            .map(|&input| self.plan_input(input))
            .collect();
        let first = slots.first().map(|&slot| self.output(slot));
        let interpolation = match node.color_interpolation {
            ColorInterpolation::LinearRgb => FilterSpace::LinearRgb,
            ColorInterpolation::Srgb | ColorInterpolation::Auto => FilterSpace::Srgb,
        };
        // Moves keep their input's color space. Only a displacement map's
        // map is read in the primitive's.
        let space = match (&node.primitive, first) {
            (Primitive::Image(_) | Primitive::Flood(_), _) => FilterSpace::Srgb,
            (
                Primitive::Offset(_) | Primitive::Tile(_) | Primitive::DisplacementMap(_),
                Some(first),
            ) => first.space,
            _ => interpolation,
        };
        let map = matches!(node.primitive, Primitive::DisplacementMap(_)).then_some(1);
        // Lighting reads only alpha, which no color space changes.
        let alpha_only = matches!(
            node.primitive,
            Primitive::DiffuseLighting(_) | Primitive::SpecularLighting(_)
        );
        let mut inputs = Vec::with_capacity(slots.len());
        for (position, &slot) in slots.iter().enumerate() {
            let image = if alpha_only {
                self.output(slot).image
            } else if Some(position) == map {
                self.convert(slot, interpolation)
            } else {
                self.convert(slot, space)
            };
            inputs.push(image);
        }
        let dst = self.image(subregion.intersect(self.region));
        let width = u64::from(self.region.width());
        let height = u64::from(self.region.height());

        let mut step = PlannedStep::new(Vec::new(), dst);
        match (&node.primitive, inputs.as_slice()) {
            (Primitive::Image(_), []) => step.image_node = Some(index),
            (Primitive::Turbulence(_), []) => step.scratch_bytes = row_scratch_bytes(width),
            (
                Primitive::Offset(_)
                | Primitive::Tile(_)
                | Primitive::ColorMatrix(_)
                | Primitive::ComponentTransfer(_),
                &[_],
            )
            | (
                Primitive::Composite(_) | Primitive::Blend(_) | Primitive::DisplacementMap(_),
                &[_, _],
            ) => step.reads = inputs,
            (Primitive::Merge(_), _) => step = PlannedStep::merge(inputs, dst)?,
            (Primitive::GaussianBlur(_), &[_]) => {
                step.scratch_bytes = blur_scratch_bytes(width, height);
                step.reads = inputs;
            }
            (Primitive::DiffuseLighting(_) | Primitive::SpecularLighting(_), &[_]) => {
                step.scratch_bytes = row_scratch_bytes(width);
                step.reads = inputs;
            }
            (Primitive::Morphology(morphology), &[_]) => {
                // A radius that isn't positive passes the input on.
                if morphology.radius_x > 0.0 && morphology.radius_y > 0.0 {
                    step.scratch_bytes = morphology_scratch_bytes(width, height);
                }
                step.reads = inputs;
            }
            (Primitive::ConvolveMatrix(convolution), &[_]) => {
                step.scratch_bytes = convolve_scratch_bytes(convolution, width);
                step.reads = inputs;
            }
            (Primitive::DropShadow(shadow), &[src]) => {
                // Blur, color, and shift a copy, then merge it under the input.
                let (dx, dy) = self.transform.offset(shadow.dx, shadow.dy);
                let source_rect = self.rects[dst].moved_back(dx, dy).intersect(self.region);
                let blurred = self.image(source_rect);
                let colored = self.image(source_rect);
                let shifted = self.image(self.rects[dst]);
                let mut blur = PlannedStep::new(vec![src], blurred);
                blur.scratch_bytes = blur_scratch_bytes(width, height);
                self.steps.extend([
                    blur,
                    PlannedStep::new(vec![blurred], colored),
                    PlannedStep::new(vec![colored], shifted),
                ]);
                step.reads = vec![shifted, src];
            }
            // A flood, or a primitive with the wrong number of inputs, which
            // filtra floods transparent.
            _ => {}
        }
        self.steps.push(step);
        self.outputs[index] = Some(PlannedOutput {
            image: dst,
            space,
            converted: None,
        });
        Ok(())
    }

    fn plan_input(&mut self, input: usvg::filtra_types::Input) -> usize {
        use usvg::filtra_types::Input;

        let slot = match input {
            Input::Result(index) => return index,
            Input::SourceGraphic => self.nodes.len(),
            Input::SourceAlpha => self.nodes.len() + 1,
        };
        if self.outputs[slot].is_none() {
            let dst = self.image(self.region);
            if input == Input::SourceAlpha {
                let source = self.plan_input(Input::SourceGraphic);
                let src = self.output(source).image;
                self.steps.push(PlannedStep::new(vec![src], dst));
            }
            self.outputs[slot] = Some(PlannedOutput {
                image: dst,
                space: FilterSpace::Srgb,
                converted: None,
            });
        }
        slot
    }

    fn convert(&mut self, slot: usize, space: FilterSpace) -> usize {
        let output = self.output(slot);
        if output.space == space {
            return output.image;
        }
        if let Some(converted) = output.converted {
            return converted;
        }
        let dst = self.image(self.rects[output.image]);
        self.steps.push(PlannedStep::new(vec![output.image], dst));
        if let Some(output) = &mut self.outputs[slot] {
            output.converted = Some(dst);
        }
        dst
    }

    fn output(&self, slot: usize) -> PlannedOutput {
        self.outputs[slot].expect("filtra plans every input before the node reading it")
    }

    fn image(&mut self, rect: PixelRect) -> usize {
        self.rects.push(rect);
        self.rects.len() - 1
    }
}

// Upper bounds on what filtra 0.1.1's kernels allocate besides the plan's
// buffers, for images within a `width` x `height` region.

/// A decimated blur keeps at most three padded planes alive while one
/// grows: about one full image, since each halves the pixels along a
/// halved axis. Each pass adds a ring of up to 13 rows of 16-bit results.
fn blur_scratch_bytes(width: u64, height: u64) -> u64 {
    let planes = width
        .saturating_add(8 * FILTRA_BLUR_PAD)
        .saturating_mul(height.saturating_add(8))
        .saturating_mul(4);
    planes.saturating_add(width.saturating_add(32).saturating_mul(128))
}

/// The vertical pass writes a full column image, and its sliding window
/// stores up to one row per input row. The horizontal pass adds two
/// 8-row bands.
fn morphology_scratch_bytes(width: u64, height: u64) -> u64 {
    width
        .saturating_mul(height.saturating_add(16))
        .saturating_mul(8)
        .saturating_add(32)
}

/// Lighting and turbulence keep a few rows of f32 or f64 values.
fn row_scratch_bytes(width: u64) -> u64 {
    width.saturating_add(8).saturating_mul(32)
}

/// A convolution keeps one f32 row per kernel row, each extended by the
/// kernel width, unless a malformed kernel makes it a pass-through.
fn convolve_scratch_bytes(convolution: &usvg::filtra_types::ConvolveMatrix, width: u64) -> u64 {
    let (columns, rows) = match (convolution.order_x, convolution.order_y) {
        (0, _) | (_, 0) => (3, 3),
        (columns, rows) => (u64::from(columns), u64::from(rows)),
    };
    if Some(u64_from_usize(convolution.kernel.len())) != columns.checked_mul(rows) {
        return 0;
    }
    let cache = width
        .saturating_add(columns)
        .saturating_add(7)
        .saturating_mul(rows)
        .saturating_mul(16);
    cache
        .saturating_add(rows.saturating_mul(24))
        .saturating_add(width.saturating_add(8).saturating_mul(4))
}

/// Mirrors `resvg::clip::apply`, which keeps each clip path's coverage pixmap
/// while it applies the next one in a `clip-path` chain, then converts it to
/// a `tiny_skia::Mask`.
fn walk_clip_path(
    clip_path: &usvg::ClipPath,
    layer: tiny_skia::IntSize,
    depth: usize,
    budget: &mut EffectBudget,
) -> Result<(), EffectError> {
    if depth > MAX_TREE_WALK_DEPTH {
        return Err(invalid_svg("SVG nesting depth exceeds limit").into());
    }
    let layer_bytes = pixmap_bytes_u64(layer.width(), layer.height())?;
    budget.enter(layer_bytes)?;
    let result = (|| -> Result<(), EffectError> {
        walk_clip_children(clip_path.root(), layer, depth + 1, budget)?;
        if let Some(next) = clip_path.clip_path() {
            walk_clip_path(next, layer, depth + 1, budget)?;
        }
        budget.check_peak(alpha_mask_bytes(layer))?;
        Ok(())
    })();
    budget.leave(layer_bytes);
    result
}

/// Clip-path children draw straight into the clip pixmap, except groups with
/// their own `clip-path`, which `resvg::clip::clip_group` draws on another
/// full-size pixmap before clipping. usvg paints clip-path children solid
/// black, so they never reach a pattern.
fn walk_clip_children(
    parent: &usvg::Group,
    layer: tiny_skia::IntSize,
    depth: usize,
    budget: &mut EffectBudget,
) -> Result<(), EffectError> {
    if depth > MAX_TREE_WALK_DEPTH {
        return Err(invalid_svg("SVG nesting depth exceeds limit").into());
    }
    for node in parent.children() {
        match node {
            usvg::Node::Group(group) => {
                let Some(clip_path) = group.clip_path() else {
                    walk_clip_children(group, layer, depth + 1, budget)?;
                    continue;
                };
                let layer_bytes = pixmap_bytes_u64(layer.width(), layer.height())?;
                budget.enter(layer_bytes)?;
                let result = walk_clip_children(group, layer, depth + 1, budget)
                    .and_then(|()| walk_clip_path(clip_path, layer, depth + 1, budget));
                budget.leave(layer_bytes);
                result?;
            }
            usvg::Node::Text(text) => {
                walk_clip_children(text.flattened(), layer, depth + 1, budget)?;
            }
            usvg::Node::Path(_) | usvg::Node::Image(_) => {}
        }
    }
    Ok(())
}

/// Mirrors `resvg::mask::apply`. Mask content renders while both its layer
/// and a `tiny_skia::Mask` for `mask.rect()` are alive, and each mask in a
/// `mask` chain keeps its layer while the next one is applied. It then
/// converts the layer to another `tiny_skia::Mask`.
fn walk_mask(
    mask: &usvg::Mask,
    ctx: WalkContext,
    transform: tiny_skia::Transform,
    layer: tiny_skia::IntSize,
    depth: usize,
    budget: &mut EffectBudget,
) -> Result<(), EffectError> {
    if depth > MAX_TREE_WALK_DEPTH {
        return Err(invalid_svg("SVG nesting depth exceeds limit").into());
    }
    // An empty mask clears the layer without allocating.
    if mask.root().children().is_empty() {
        return Ok(());
    }
    let layer_bytes = pixmap_bytes_u64(layer.width(), layer.height())?;
    let alpha_bytes = alpha_mask_bytes(layer);
    budget.enter(layer_bytes)?;
    let result = (|| -> Result<(), EffectError> {
        budget.enter(alpha_bytes)?;
        let content = walk_group_children(mask.root(), ctx, transform, depth + 1, budget);
        budget.leave(alpha_bytes);
        content?;
        if let Some(next) = mask.mask() {
            walk_mask(next, ctx, transform, layer, depth + 1, budget)?;
        }
        budget.check_peak(alpha_bytes)?;
        Ok(())
    })();
    budget.leave(layer_bytes);
    result
}

/// resvg crops a filtered layer to `max_bbox`, a margin of two render sizes
/// around the visible area. Local effects such as blurs barely notice, but
/// offsets, displacement maps, and tiles can move pixels from beyond the
/// margin into view, and the full canvas still has those pixels.
fn filter_reads_past_crop(
    group: &usvg::Group,
    layer_ts: tiny_skia::Transform,
    max_bbox: tiny_skia::IntRect,
    needed_bbox: tiny_skia::IntRect,
) -> bool {
    use usvg::filtra_types::{Input, Primitive};

    let Some(region) = group
        .layer_bounding_box()
        .and_then(|bbox| bbox.transform(layer_ts))
    else {
        return false;
    };
    let crop = max_bbox.to_rect();
    if region.left() >= crop.left()
        && region.top() >= crop.top()
        && region.right() <= crop.right()
        && region.bottom() <= crop.bottom()
    {
        return false;
    }
    // filtra sees the layer transform's scale and translation. The crop and
    // this transform share the unshifted layer space.
    let ts = FilterTransform::new(layer_ts);
    // How far each result's pixels may come from, per filter node. Moves
    // along one chain add up, while results combined from several inputs
    // reach only as far as their farthest input. Chained filters start from
    // the previous filter's result.
    let mut source = Reach::default();
    for filter in group.filters() {
        let subregions = filter.subregions();
        let mut results: Vec<Reach> = Vec::with_capacity(filter.nodes().len());
        for node in filter.nodes() {
            let input = |position: usize| match node.inputs.get(position) {
                Some(&Input::Result(index)) => results.get(index).copied().unwrap_or(Reach::LOST),
                Some(Input::SourceGraphic | Input::SourceAlpha) => source,
                None => Reach::default(),
            };
            let farthest_input = (0..node.inputs.len())
                .map(input)
                .fold(Reach::default(), Reach::max);
            let reach = match &node.primitive {
                Primitive::Offset(offset) => input(0).moved(ts.offset_reach(offset.dx, offset.dy)),
                // A shadow merges the shifted copy with its unshifted input.
                Primitive::DropShadow(shadow) => {
                    input(0).moved(ts.offset_reach(shadow.dx, shadow.dy))
                }
                // `in` is displaced by `in2`, which is read in place.
                Primitive::DisplacementMap(map) => input(0)
                    .moved(ts.displacement_reach(map.scale))
                    .max(input(1)),
                // A tile repeats its input's cell wherever that lies, so the
                // cell must be filled from inside the crop. A faithful cell
                // makes the whole result faithful.
                Primitive::Tile(_) => {
                    let cell = match node.inputs.first() {
                        Some(&Input::Result(index)) => subregions.get(index).copied(),
                        _ => Some(filter.region),
                    };
                    let tiled = input(0);
                    match cell.map(|cell| ts.covered_pixels(cell)) {
                        // filtra floods an empty cell's tile transparent,
                        // whatever its input lost.
                        Some(cell) if cell.is_empty() => Reach::default(),
                        Some(cell) if !tiled.lost && cell.fills_from_inside(tiled, max_bbox) => {
                            Reach::default()
                        }
                        _ => Reach::LOST,
                    }
                }
                // Merge, blend, composite, and local effects such as blurs.
                _ => farthest_input,
            };
            results.push(reach);
        }
        // A filter without primitives makes the element transparent.
        source = results.last().copied().unwrap_or_default();
    }
    let margin_x = (f64::from(needed_bbox.left()) - f64::from(max_bbox.left()))
        .min(f64::from(max_bbox.right()) - f64::from(needed_bbox.right()));
    let margin_y = (f64::from(needed_bbox.top()) - f64::from(max_bbox.top()))
        .min(f64::from(max_bbox.bottom()) - f64::from(needed_bbox.bottom()));
    source.lost || source.x > margin_x || source.y > margin_y
}

/// How far, in layer pixels, a filter result's pixels may have moved from
/// the group content, and whether it lost content to the crop elsewhere.
#[derive(Clone, Copy, Default)]
struct Reach {
    x: f64,
    y: f64,
    lost: bool,
}

impl Reach {
    const LOST: Self = Self {
        x: 0.0,
        y: 0.0,
        lost: true,
    };

    fn moved(self, (dx, dy): (f64, f64)) -> Self {
        Self {
            x: self.x + dx,
            y: self.y + dy,
            lost: self.lost,
        }
    }

    fn max(self, other: Self) -> Self {
        Self {
            x: self.x.max(other.x),
            y: self.y.max(other.y),
            lost: self.lost || other.lost,
        }
    }
}

/// filtra's `Transform`: resvg passes it the layer transform's `get_scale()`
/// and translation (`resvg::filter::apply`).
#[derive(Clone, Copy)]
struct FilterTransform {
    sx: f32,
    sy: f32,
    tx: f32,
    ty: f32,
}

impl FilterTransform {
    fn new(ts: tiny_skia::Transform) -> Self {
        let (sx, sy) = ts.get_scale();
        Self {
            sx,
            sy,
            tx: ts.tx,
            ty: ts.ty,
        }
    }

    /// Mirrors filtra's `Transform::covered_pixels`, in f32 with saturating casts.
    #[expect(clippy::cast_possible_truncation)]
    fn covered_pixels(self, rect: usvg::filtra_types::Rect) -> PixelRect {
        let Self { sx, sy, tx, ty } = self;
        if !(rect.width > 0.0 && rect.height > 0.0 && sx.abs() > 0.0 && sy.abs() > 0.0) {
            return PixelRect::default();
        }
        let [x0, x1] = [rect.x, rect.x + rect.width].map(|x| x * sx + tx);
        let [y0, y1] = [rect.y, rect.y + rect.height].map(|y| y * sy + ty);
        PixelRect {
            x0: x0.min(x1).floor() as i32,
            y0: y0.min(y1).floor() as i32,
            x1: x0.max(x1).ceil() as i32,
            y1: y0.max(y1).ceil() as i32,
        }
    }

    /// filtra's planner rounds `feOffset` and `feDropShadow` shifts to whole
    /// pixels with saturating casts.
    #[expect(clippy::cast_possible_truncation)]
    fn offset(self, dx: f32, dy: f32) -> (i64, i64) {
        ((dx * self.sx).round() as i64, (dy * self.sy).round() as i64)
    }

    #[expect(clippy::cast_precision_loss)]
    fn offset_reach(self, dx: f32, dy: f32) -> (f64, f64) {
        let (dx, dy) = self.offset(dx, dy);
        (dx.unsigned_abs() as f64, dy.unsigned_abs() as f64)
    }

    /// filtra's kernel moves pixels by `round(scale * (channel - 0.5))`
    /// with the scale clamped to finite values, at most half the scale.
    fn displacement_reach(self, scale: f32) -> (f64, f64) {
        let half = |axis: f32| {
            let reach = f64::from(
                ((scale * axis).clamp(-f32::MAX, f32::MAX) * 0.5)
                    .round()
                    .abs(),
            );
            // A NaN scale displaces by an unspecified amount.
            if reach.is_nan() { f64::INFINITY } else { reach }
        };
        (half(self.sx), half(self.sy))
    }
}

/// filtra's half-open `IntRect` of whole pixels, which may be empty.
#[derive(Clone, Copy, Default)]
struct PixelRect {
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
}

impl PixelRect {
    fn intersect(self, other: Self) -> Self {
        Self {
            x0: self.x0.max(other.x0),
            y0: self.y0.max(other.y0),
            x1: self.x1.min(other.x1),
            y1: self.y1.min(other.y1),
        }
    }

    const fn is_empty(self) -> bool {
        self.x0 >= self.x1 || self.y0 >= self.y1
    }

    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // Clamped to u32.
    fn width(self) -> u32 {
        (i64::from(self.x1) - i64::from(self.x0)).clamp(0, i64::from(u32::MAX)) as u32
    }

    #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // Clamped to u32.
    fn height(self) -> u32 {
        (i64::from(self.y1) - i64::from(self.y0)).clamp(0, i64::from(u32::MAX)) as u32
    }

    fn pixels(self) -> u64 {
        u64::from(self.width()) * u64::from(self.height())
    }

    /// Mirrors filtra's `offset_source`: the pixels a shift by `(dx, dy)`
    /// moves into this rectangle.
    #[expect(clippy::cast_possible_truncation)] // Clamped to i32.
    fn moved_back(self, dx: i64, dy: i64) -> Self {
        let back = |edge: i32, delta: i64| {
            i64::from(edge)
                .saturating_sub(delta)
                .clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32
        };
        Self {
            x0: back(self.x0, dx),
            y0: back(self.y0, dy),
            x1: back(self.x1, dx),
            y1: back(self.y1, dy),
        }
    }

    /// Whether every pixel of this `feTile` cell comes from inside `crop`,
    /// given how far its content moved.
    fn fills_from_inside(self, reach: Reach, crop: tiny_skia::IntRect) -> bool {
        f64::from(self.x0) - reach.x >= f64::from(crop.left())
            && f64::from(self.y0) - reach.y >= f64::from(crop.top())
            && f64::from(self.x1) + reach.x <= f64::from(crop.right())
            && f64::from(self.y1) + reach.y <= f64::from(crop.bottom())
    }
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
    if !bbox.x().is_finite()
        || !bbox.y().is_finite()
        || !bbox.width().is_finite()
        || !bbox.height().is_finite()
    {
        return Err(DecodeError::DecoderMemoryLimit {
            limit: usize::try_from(budget.limit).unwrap_or(usize::MAX),
        });
    }
    // Mirror resvg's floor(origin) + ceil(extent), with two pixels of
    // padding for unfiltered groups. Clipping in f64 conservatively bounds
    // layers even when their transformed coordinates exceed the i32 range.
    let (clip, pad) = if has_filters {
        (max_bbox, 0.0)
    } else {
        (needed_bbox, 2.0)
    };
    let x = f64::from(bbox.x()).floor();
    let y = f64::from(bbox.y()).floor();
    let left = (x - pad).max(f64::from(clip.left()));
    let top = (y - pad).max(f64::from(clip.top()));
    let right = (x + f64::from(bbox.width()).ceil().max(1.0) + pad).min(f64::from(clip.right()));
    let bottom = (y + f64::from(bbox.height()).ceil().max(1.0) + pad).min(f64::from(clip.bottom()));
    if left >= right || top >= bottom {
        return Ok(None);
    }
    #[expect(clippy::cast_possible_truncation)] // Nonempty intersection lies within the i32 clip.
    Ok(tiny_skia::IntRect::from_ltrb(
        left as i32,
        top as i32,
        right as i32,
        bottom as i32,
    ))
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

fn pixmap_bytes_u64(width: u32, height: u32) -> Result<u64, DecodeError> {
    u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(DecodeError::SizeOverflow)
}

// One byte per pixel. Two u32 factors cannot overflow u64.
fn alpha_mask_bytes(size: tiny_skia::IntSize) -> u64 {
    u64::from(size.width()) * u64::from(size.height())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::decode_memory;

    #[test]
    fn svg_has_effects_matches_walk() {
        let cases: &[(&str, &str, bool)] = &[
            (
                "plain rect",
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">
                    <rect width="32" height="32" fill="red"/>
                </svg>"#,
                false,
            ),
            (
                "nested non-isolated groups with fill-opacity",
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">
                    <g transform="translate(2,2)"><g><circle cx="10" cy="10" r="8" fill="blue" fill-opacity="0.5"/></g></g>
                </svg>"#,
                false,
            ),
            (
                "shape opacity creates an isolated group in usvg",
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">
                    <circle cx="10" cy="10" r="8" fill="blue" opacity="0.5"/>
                </svg>"#,
                true,
            ),
            (
                "isolated opacity group",
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">
                    <g opacity="0.5"><rect width="16" height="16" fill="red"/><rect x="8" width="16" height="16" fill="blue"/></g>
                </svg>"#,
                true,
            ),
            (
                "pattern fill",
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">
                    <defs><pattern id="p" width="4" height="4" patternUnits="userSpaceOnUse"><rect width="2" height="2" fill="white"/></pattern></defs>
                    <rect width="32" height="32" fill="url(#p)"/>
                </svg>"#,
                true,
            ),
            (
                "pattern stroke",
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">
                    <defs><pattern id="p" width="4" height="4" patternUnits="userSpaceOnUse"><rect width="2" height="2" fill="white"/></pattern></defs>
                    <rect width="32" height="32" fill="none" stroke="url(#p)" stroke-width="2"/>
                </svg>"#,
                true,
            ),
            (
                "filter",
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">
                    <defs><filter id="f"><feGaussianBlur stdDeviation="1"/></filter></defs>
                    <rect width="32" height="32" fill="white" filter="url(#f)"/>
                </svg>"#,
                true,
            ),
            (
                "mask",
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">
                    <defs><mask id="m"><rect width="16" height="16" fill="white"/></mask></defs>
                    <rect width="32" height="32" fill="white" mask="url(#m)"/>
                </svg>"#,
                true,
            ),
            (
                "clip path",
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">
                    <defs><clipPath id="c"><rect width="16" height="16"/></clipPath></defs>
                    <rect width="32" height="32" fill="white" clip-path="url(#c)"/>
                </svg>"#,
                true,
            ),
        ];
        for &(name, xml, expected) in cases {
            let image = decode_memory(xml.as_bytes(), DecodeLimits::from_memory_ceiling_mib(8))
                .expect(name);
            let source = image.svg.as_ref().expect("svg source");
            assert_eq!(source.has_effects, expected, "{name}");
            if !expected {
                // Full walk must agree with the base-budget fast path across
                // transforms and tight limits.
                for (w, h, scale) in [(32, 32, 1.0_f32), (64, 64, 0.25), (128, 128, 8.0)] {
                    let ts = tiny_skia::Transform::from_scale(scale, scale);
                    let base = pixmap_bytes_u64(w, h).unwrap();
                    let exact = DecodeLimits {
                        memory_ceiling_bytes: usize::try_from(base).unwrap(),
                    };
                    let short = DecodeLimits {
                        memory_ceiling_bytes: usize::try_from(base - 1).unwrap(),
                    };
                    assert!(
                        validate_svg_effects(&source.tree, ts, w, h, exact, RenderTarget::Viewport)
                            .is_ok(),
                        "{name} {w}x{h} exact"
                    );
                    assert!(
                        validate_svg_effects(&source.tree, ts, w, h, short, RenderTarget::Viewport)
                            .is_err(),
                        "{name} {w}x{h} short"
                    );
                }
            }
        }
    }

    #[test]
    fn svg_viewport_reused_output_matches_fresh_across_layouts() {
        let svg = br##"<svg xmlns="http://www.w3.org/2000/svg" width="128" height="96">
            <rect x="8" y="8" width="112" height="80" fill="#33aa55" opacity="0.6"/>
            <circle cx="64" cy="48" r="30" fill="#ff2288"/>
        </svg>"##;
        let image = decode_memory(svg, DecodeLimits::from_memory_ceiling_mib(64)).expect("svg");
        let source = image.svg.as_ref().expect("svg source");

        // Exercise both small (serial) and >1 MiB (parallel clear + parallel row band)
        // viewports, including letterboxed, full-bleed, cropped, growing, shrinking,
        // and offscreen renders into a dirty reused buffer.
        let views = [
            ((512, 512), (64.0, 48.0), 2.5),   // 2 MiB, letterboxed all 4 sides
            ((512, 512), (64.0, 48.0), 8.0),   // 2 MiB, full-bleed (no margins)
            ((300, 200), (40.0, 30.0), 1.0),   // shrinking buffer, letterboxed
            ((600, 400), (64.0, 48.0), 2.0),   // growing >1 MiB from non-empty
            ((512, 512), (900.0, 900.0), 1.0), // offscreen into dirty >1 MiB buffer
            ((64, 64), (32.0, 32.0), 1.0),     // small buffer after large
        ];
        let mut reused = vec![0xFF_u8; 256 * 256 * CANONICAL_BYTES_PER_PIXEL];
        for (viewport, center, scale) in views {
            let mut fresh = Vec::new();
            let fresh_bytes = source
                .render_viewport_rgba16f(viewport, center, scale, &mut fresh, || false)
                .expect("fresh render");
            let reused_bytes = source
                .render_viewport_rgba16f(viewport, center, scale, &mut reused, || false)
                .expect("reused render");
            assert_eq!(reused_bytes, fresh_bytes, "{viewport:?}");
            assert_eq!(reused, fresh, "reused output diverged for {viewport:?}");
            // Poison buffer before next iteration to verify stale bytes never leak.
            reused.fill(0xCD);
        }
    }
}
