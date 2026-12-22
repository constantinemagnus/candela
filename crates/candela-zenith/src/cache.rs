#![forbid(unsafe_code)]

//! Bounded GPU neighbour cache: at most [`MAX_NEIGHBOURS`] prepared textures
//! (the selection's `index + 1` / `index - 1`) kept beside the renderer's
//! active image, so stepping onto a neighbour swaps textures instead of
//! decoding again.
//!
//! INVARIANT: prev + current + next = 3 canonical GPU textures at most, and
//! `active + cached <= gpu_budget_bytes(..)` after every insert / enforce;
//! admitting an upload also counts its transient raw source texture
//! (`UploadCost::peak`) (tests below).

use xl_view::zenith_viewer::{DecodedMeta, GpuImage, StreamPixelFormat};

const MIB: u64 = 1024 * 1024;
/// Neighbour textures held besides the active one.
pub const MAX_NEIGHBOURS: usize = 2;
/// Ceiling of the GPU texture budget (active + neighbours): three 4K
/// `Rgba16Float` full mip chains (~84.4 MiB each, ~253.1 MiB) plus one 4K
/// RGBA8 upload source (~31.6 MiB) = ~284.7 MiB fit.
const GPU_BUDGET_CAP_BYTES: u64 = 320 * MIB;
/// GPU texture budget when the host memory budget is unknown (`0`).
const GPU_BUDGET_UNKNOWN_BYTES: u64 = 192 * MIB;
/// Single-image upload cap when the host memory budget is unknown (`0`).
const SINGLE_IMAGE_UNKNOWN_BYTES: u64 = 1024 * MIB;
/// Bytes per texel of the renderer's `Rgba16Float` textures.
const TEXEL_BYTES: u64 = 8;

/// GPU bytes the active image plus cached neighbours may occupy:
/// a quarter of the host memory budget, at most [`GPU_BUDGET_CAP_BYTES`].
pub fn gpu_budget_bytes(memory_budget_bytes: u64) -> u64 {
    if memory_budget_bytes == 0 {
        GPU_BUDGET_UNKNOWN_BYTES
    } else {
        (memory_budget_bytes / 4).min(GPU_BUDGET_CAP_BYTES)
    }
}

/// Peak GPU bytes one displayed image may take while uploading (canonical
/// chain + raw source): half the host memory budget, never below
/// [`gpu_budget_bytes`], so 24 MP and 8K images still display even though
/// they do not fit the neighbour-cache budget.
pub fn single_image_cap_bytes(memory_budget_bytes: u64) -> u64 {
    if memory_budget_bytes == 0 {
        SINGLE_IMAGE_UNKNOWN_BYTES
    } else {
        (memory_budget_bytes / 2).max(gpu_budget_bytes(memory_budget_bytes))
    }
}

/// Full mip-chain bytes of the `Rgba16Float` texture the renderer allocates
/// for `meta` (used to reject a neighbour before any GPU allocation).
pub fn estimated_vram_bytes(meta: &DecodedMeta) -> u64 {
    mip_chain_bytes(meta.upload_width, meta.upload_height)
}

/// Bytes of the transient raw source texture `prepare_image_with` creates
/// for a GPU-finalized stream (`Rgba8Unorm` / `Rgba16Float` at the stream
/// size); it lives until the finalize pass is submitted.
pub fn estimated_staging_vram_bytes(meta: &DecodedMeta) -> u64 {
    match meta.pixel_format {
        StreamPixelFormat::CanonicalRgba16F => 0,
        StreamPixelFormat::RawRgba8(_) | StreamPixelFormat::RawLinearRgba16F(_) => {
            meta.pixel_bytes()
        }
    }
}

/// GPU bytes of one upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UploadCost {
    /// The canonical mip chain the image keeps.
    pub canonical: u64,
    /// The raw source texture alive only during the upload.
    pub staging: u64,
}

impl UploadCost {
    pub fn of(meta: &DecodedMeta) -> Self {
        Self {
            canonical: estimated_vram_bytes(meta),
            staging: estimated_staging_vram_bytes(meta),
        }
    }

    /// Resident while uploading.
    pub const fn peak(self) -> u64 {
        self.canonical.saturating_add(self.staging)
    }

    /// Resident after the upload.
    pub const fn retained(self) -> u64 {
        self.canonical
    }
}

/// What a foreground upload must do to stay inside the GPU budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReserveOutcome {
    /// Upload beside the active image (lower-ranked neighbours evicted).
    Proceed,
    /// Release the active image first: old + new + source never co-reside.
    ReleaseActive,
    /// The image alone peaks above the single-image cap: reject it.
    TooLarge,
}

fn mip_chain_bytes(width: u32, height: u32) -> u64 {
    let (mut w, mut h) = (u64::from(width.max(1)), u64::from(height.max(1)));
    let mut total = 0u64;
    loop {
        total = total.saturating_add(w.saturating_mul(h).saturating_mul(TEXEL_BYTES));
        if w == 1 && h == 1 {
            return total;
        }
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
}

/// Something that occupies GPU memory.
pub trait Vram {
    fn vram_bytes(&self) -> u64;
}

impl Vram for GpuImage {
    fn vram_bytes(&self) -> u64 {
        Self::vram_bytes(self)
    }
}

struct Entry<T> {
    name: String,
    image: T,
}

/// Prepared neighbour textures keyed by folder entry name, oldest first.
pub struct NeighbourCache<T = GpuImage> {
    entries: Vec<Entry<T>>,
}

impl<T> Default for NeighbourCache<T> {
    fn default() -> Self {
        Self {
            entries: Vec::with_capacity(MAX_NEIGHBOURS),
        }
    }
}

impl<T: Vram> NeighbourCache<T> {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn vram_bytes(&self) -> u64 {
        self.entries
            .iter()
            .map(|e| e.image.vram_bytes())
            .fold(0, u64::saturating_add)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.entries.iter().any(|e| e.name == name)
    }

    /// Removes and returns the texture cached for `name`.
    pub fn take(&mut self, name: &str) -> Option<T> {
        let at = self.entries.iter().position(|e| e.name == name)?;
        Some(self.entries.remove(at).image)
    }

    /// Drops every texture (frees its VRAM now).
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Keeps only entries whose name satisfies `keep`; returns how many were evicted.
    pub fn retain(&mut self, mut keep: impl FnMut(&str) -> bool) -> usize {
        let before = self.entries.len();
        self.entries.retain(|e| keep(&e.name));
        before - self.entries.len()
    }

    /// Whether `extra` more bytes fit beside `active` and the current entries.
    pub fn fits(&self, extra: u64, active: u64, budget: u64) -> bool {
        self.entries.len() < MAX_NEIGHBOURS
            && active
                .saturating_add(self.vram_bytes())
                .saturating_add(extra)
                <= budget
    }

    /// Makes room for a new entry costing `cost` by evicting, oldest first,
    /// entries that `evictable` allows, until both the upload peak
    /// (`active + cached + canonical + staging`) and the retained size
    /// (`active + cached + canonical`) fit `budget`. Evicts nothing and
    /// returns `false` when even evicting all of them would not suffice.
    pub fn make_room(
        &mut self,
        cost: UploadCost,
        active: u64,
        budget: u64,
        evictable: impl Fn(&str) -> bool,
    ) -> bool {
        let admits = |count: usize, cached: u64| {
            let resident = active.saturating_add(cached);
            count < MAX_NEIGHBOURS
                && resident.saturating_add(cost.peak()) <= budget
                && resident.saturating_add(cost.retained()) <= budget
        };
        let (mut count, mut bytes) = (self.entries.len(), self.vram_bytes());
        let mut victims = Vec::new();
        for (i, e) in self.entries.iter().enumerate() {
            if admits(count, bytes) {
                break;
            }
            if evictable(&e.name) {
                count -= 1;
                bytes = bytes.saturating_sub(e.image.vram_bytes());
                victims.push(i);
            }
        }
        if !admits(count, bytes) {
            return false;
        }
        for i in victims.into_iter().rev() {
            self.entries.remove(i);
        }
        true
    }

    /// Caches `image` under `name` if it fits (after evicting entries that
    /// `evictable` allows); otherwise drops it. Returns whether it was kept.
    pub fn insert(
        &mut self,
        name: String,
        image: T,
        active: u64,
        budget: u64,
        evictable: impl Fn(&str) -> bool,
    ) -> bool {
        let cost = UploadCost {
            canonical: image.vram_bytes(),
            staging: 0,
        };
        if self.contains(&name) || !self.make_room(cost, active, budget, evictable) {
            return false;
        }
        self.entries.push(Entry { name, image });
        true
    }

    /// Admission of a foreground upload costing `cost` while `active` bytes
    /// are on screen (`has_active`): rejects an image whose peak exceeds
    /// `single_image_cap`; otherwise evicts the lowest-ranked neighbours so
    /// `active + cached + peak <= budget` with at most 3 canonical textures,
    /// and asks to release the active image when even an empty cache is
    /// not enough.
    pub fn reserve_for_upload(
        &mut self,
        cost: UploadCost,
        active: u64,
        has_active: bool,
        budget: u64,
        single_image_cap: u64,
        rank: impl Fn(&str) -> Option<u8>,
    ) -> ReserveOutcome {
        if cost.peak().max(cost.retained()) > single_image_cap {
            return ReserveOutcome::TooLarge;
        }
        let max_entries = MAX_NEIGHBOURS - usize::from(has_active);
        self.enforce(
            max_entries,
            active.saturating_add(cost.peak()),
            budget,
            rank,
        );
        if has_active && active.saturating_add(cost.peak()) > budget {
            // The cache is empty here (enforce evicts down to nothing first).
            ReserveOutcome::ReleaseActive
        } else {
            ReserveOutcome::Proceed
        }
    }

    /// Evicts the lowest-priority entries (largest `rank`, `None` first, ties
    /// oldest first) until at most `max_entries` remain (never more than
    /// [`MAX_NEIGHBOURS`]) and `active + cached <= budget`; returns how many.
    pub fn enforce(
        &mut self,
        max_entries: usize,
        active: u64,
        budget: u64,
        rank: impl Fn(&str) -> Option<u8>,
    ) -> usize {
        let max_entries = max_entries.min(MAX_NEIGHBOURS);
        let mut evicted = 0;
        while !self.entries.is_empty()
            && (self.entries.len() > max_entries
                || active.saturating_add(self.vram_bytes()) > budget)
        {
            let worst = self
                .entries
                .iter()
                .enumerate()
                .max_by_key(|(i, e)| (rank(&e.name).map_or(u16::MAX, u16::from), usize::MAX - i))
                .map_or(0, |(i, _)| i);
            self.entries.remove(worst);
            evicted += 1;
        }
        evicted
    }
}

#[cfg(test)]
mod tests {
    use xl_view::zenith_viewer::{GpuFinalizeParams, GpuTransfer};

    use super::*;

    struct Fake(u64);

    impl Vram for Fake {
        fn vram_bytes(&self) -> u64 {
            self.0
        }
    }

    fn meta(width: u32, height: u32, pixel_format: StreamPixelFormat) -> DecodedMeta {
        DecodedMeta {
            logical_width: width,
            logical_height: height,
            upload_width: width,
            upload_height: height,
            source_peak_nits: 0.0,
            hdr_source: false,
            is_svg: false,
            color_summary: String::new(),
            dynamic_range_label: String::new(),
            histogram: std::array::from_fn(|_| 0),
            pixel_format,
        }
    }

    fn raw(src_width: u32, src_height: u32) -> GpuFinalizeParams {
        GpuFinalizeParams {
            src_width,
            src_height,
            orientation: 1,
            transfer: GpuTransfer::Srgb,
            matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            linear_scale: 1.0,
            premultiplied_source: false,
            sanitize_non_finite: false,
        }
    }

    fn canonical(width: u32, height: u32) -> DecodedMeta {
        meta(width, height, StreamPixelFormat::CanonicalRgba16F)
    }

    /// 3840x2160 `Rgba16Float` full chain: 88,472,440 B = ~84.4 MiB.
    const CHAIN_4K: u64 = 88_472_440;
    /// 4096x2304 `Rgba16Float` full chain: 100,663,256 B = ~96.0 MiB.
    const CHAIN_4096: u64 = 100_663_256;

    #[test]
    fn mip_chain_of_4k_matches_known_size() {
        assert_eq!(mip_chain_bytes(3840, 2160), CHAIN_4K);
        assert_eq!(mip_chain_bytes(1, 1), TEXEL_BYTES);
    }

    #[test]
    fn estimated_vram_matches_renderer_mip_chain() {
        // Levels = bit width of the larger side, each (dim >> level).max(1).
        for (w, h, bytes) in [
            (1024, 1024, 11_184_808),
            (3, 3, 80),
            (37, 21, 8_104),
            (1920, 1080, 22_117_240),
            (3840, 2160, CHAIN_4K),
            (4096, 2304, CHAIN_4096),
            (1, 1, 8),
        ] {
            assert_eq!(estimated_vram_bytes(&canonical(w, h)), bytes, "{w}x{h}");
        }
    }

    #[test]
    fn staging_counts_only_raw_streams() {
        assert_eq!(estimated_staging_vram_bytes(&canonical(3840, 2160)), 0);
        let rgba8 = meta(3840, 2160, StreamPixelFormat::RawRgba8(raw(3840, 2160)));
        assert_eq!(estimated_staging_vram_bytes(&rgba8), 3840 * 2160 * 4);
        let f16 = meta(
            3840,
            2160,
            StreamPixelFormat::RawLinearRgba16F(raw(3840, 2160)),
        );
        assert_eq!(estimated_staging_vram_bytes(&f16), 3840 * 2160 * 8);
        // Rotated source (EXIF 6): the source keeps its unoriented size.
        let mut rotated = raw(2160, 3840);
        rotated.orientation = 6;
        let rotated = meta(3840, 2160, StreamPixelFormat::RawRgba8(rotated));
        assert_eq!(estimated_staging_vram_bytes(&rotated), 2160 * 3840 * 4);
        let cost = UploadCost::of(&f16);
        assert_eq!(cost.retained(), CHAIN_4K);
        assert_eq!(cost.peak(), CHAIN_4K + 3840 * 2160 * 8);
    }

    #[test]
    fn budget_is_quarter_capped() {
        assert_eq!(gpu_budget_bytes(0), GPU_BUDGET_UNKNOWN_BYTES);
        assert_eq!(gpu_budget_bytes(400 * MIB), 100 * MIB);
        assert_eq!(gpu_budget_bytes(64 * 1024 * MIB), GPU_BUDGET_CAP_BYTES);
        assert_eq!(single_image_cap_bytes(0), SINGLE_IMAGE_UNKNOWN_BYTES);
        assert_eq!(single_image_cap_bytes(400 * MIB), 200 * MIB);
        assert_eq!(single_image_cap_bytes(4096 * MIB), 2048 * MIB);
    }

    #[test]
    fn three_4k_textures_plus_rgba8_source_fit_the_cap() {
        let budget = gpu_budget_bytes(64 * 1024 * MIB);
        let mut c = NeighbourCache::default();
        assert!(c.insert("prev".into(), Fake(CHAIN_4K), CHAIN_4K, budget, |_| false));
        let next = UploadCost::of(&meta(
            3840,
            2160,
            StreamPixelFormat::RawRgba8(raw(3840, 2160)),
        ));
        // 3 x 84.4 MiB + 31.6 MiB = ~284.7 MiB <= 320 MiB.
        assert!(c.make_room(next, CHAIN_4K, budget, |_| false));
        assert_eq!(c.len(), 1);
    }

    #[test]
    fn prefetch_admission_counts_the_transient_source() {
        let budget = gpu_budget_bytes(64 * 1024 * MIB);
        let next = UploadCost::of(&meta(
            4096,
            2304,
            StreamPixelFormat::RawRgba8(raw(4096, 2304)),
        ));
        let mut c = NeighbourCache::default();
        assert!(
            c.insert("prev".into(), Fake(CHAIN_4096), CHAIN_4096, budget, |_| {
                false
            })
        );
        // Retained 3 x 96 MiB = 288 MiB fits, but the peak (+36 MiB source)
        // = 324 MiB does not: refused, and nothing is evicted.
        assert!(CHAIN_4096 * 3 <= budget && CHAIN_4096 * 3 + next.staging > budget);
        assert!(!c.make_room(next, CHAIN_4096, budget, |_| false));
        assert!(c.contains("prev"));
        // Evicting the lower-priority neighbour makes the peak fit.
        assert!(c.make_room(next, CHAIN_4096, budget, |n| n == "prev"));
        assert_eq!(c.len(), 0);
    }

    #[test]
    fn prefetch_admission_enforces_retained_budget() {
        let mut c: NeighbourCache<Fake> = NeighbourCache::default();
        let too_big = UploadCost {
            canonical: 90,
            staging: 0,
        };
        assert!(!c.make_room(too_big, 20, 100, |_| true));
        let fits = UploadCost {
            canonical: 80,
            staging: 0,
        };
        assert!(c.make_room(fits, 20, 100, |_| true));
    }

    #[test]
    fn foreground_reserve_evicts_releases_or_rejects() {
        let rank = |n: &str| match n {
            "next" => Some(0),
            "prev" => Some(1),
            _ => None,
        };
        let cost = |canonical, staging| UploadCost { canonical, staging };
        let filled = || {
            let mut c = NeighbourCache::default();
            assert!(c.insert("next".into(), Fake(100), 0, 1000, |_| false));
            assert!(c.insert("prev".into(), Fake(100), 0, 1000, |_| false));
            c
        };

        // Room beside the active image: keep the best neighbour only (3
        // canonical textures), and the peak fits: 100 + 100 + 120 <= 320.
        let mut c = filled();
        let r = c.reserve_for_upload(cost(100, 20), 100, true, 320, 1000, rank);
        assert_eq!(r, ReserveOutcome::Proceed);
        assert!(c.contains("next") && !c.contains("prev"));

        // Even an empty cache leaves old + new + source over budget.
        let mut c = filled();
        let r = c.reserve_for_upload(cost(100, 50), 200, true, 320, 1000, rank);
        assert_eq!(r, ReserveOutcome::ReleaseActive);
        assert_eq!(c.len(), 0);

        // A lone image above the GPU budget but within the single-image cap.
        let mut c = filled();
        let r = c.reserve_for_upload(cost(300, 100), 0, false, 320, 1000, rank);
        assert_eq!(r, ReserveOutcome::Proceed);
        assert_eq!(c.len(), 0);

        // Above the single-image cap: rejected, cache untouched.
        let mut c = filled();
        let r = c.reserve_for_upload(cost(800, 300), 100, true, 320, 1000, rank);
        assert_eq!(r, ReserveOutcome::TooLarge);
        assert_eq!(c.len(), 2);
    }

    #[test]
    fn insert_respects_count_and_budget() {
        let mut c = NeighbourCache::default();
        assert!(c.insert("a".into(), Fake(10), 10, 40, |_| false));
        assert!(c.insert("b".into(), Fake(10), 10, 40, |_| false));
        // Count limit: a third entry needs an eviction.
        assert!(!c.insert("c".into(), Fake(1), 10, 40, |_| false));
        assert!(c.insert("c".into(), Fake(1), 10, 40, |n| n == "a"));
        assert!(!c.contains("a") && c.contains("b") && c.contains("c"));
        // Budget limit: nothing evicted when even evicting all would not help.
        assert!(!c.insert("d".into(), Fake(100), 10, 40, |_| true));
        assert_eq!(c.len(), 2);
    }

    #[test]
    fn enforce_evicts_worst_rank_first() {
        let mut c = NeighbourCache::default();
        assert!(c.insert("next".into(), Fake(10), 0, 100, |_| false));
        assert!(c.insert("prev".into(), Fake(10), 0, 100, |_| false));
        let rank = |n: &str| match n {
            "next" => Some(0),
            "prev" => Some(1),
            _ => None,
        };
        assert_eq!(c.enforce(MAX_NEIGHBOURS, 85, 100, rank), 1);
        assert!(c.contains("next") && !c.contains("prev"));
        assert_eq!(c.enforce(MAX_NEIGHBOURS, 95, 100, rank), 1);
        assert_eq!(c.len(), 0);
    }

    #[test]
    fn enforce_caps_entry_count() {
        let mut c = NeighbourCache::default();
        assert!(c.insert("next".into(), Fake(1), 0, 100, |_| false));
        assert!(c.insert("prev".into(), Fake(1), 0, 100, |_| false));
        let rank = |n: &str| (n == "prev").then_some(1).or(Some(0));
        // Reserve one texture slot for an upload: keep only the best entry.
        assert_eq!(c.enforce(MAX_NEIGHBOURS - 1, 0, 100, rank), 1);
        assert!(c.contains("next"));
    }
}
