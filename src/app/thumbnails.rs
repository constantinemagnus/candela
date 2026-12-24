//! Background thumbnail generation and a bounded LRU texture cache for the
//! thumbnail strip.
//!
//! Thumbnails are averaged in linear BT.2020 from `DecodedImage`'s coarse
//! preview and then tone- and gamut-mapped through `xl_view::color`'s SDR
//! `OutputTransform`. Gain map files use their SDR image on every display, so
//! a thumbnail never depends on where its image was decoded.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use egui::TextureHandle;
use xl_view::color::{
    HDR_REFERENCE_WHITE_NITS, OutputEncoding, OutputPeak, OutputTransform, srgb_oetf,
};
use xl_view::decode::{
    DecodeLimits, DecodeResult, DecodedImage, Rendition, decode_file_with_rendition,
};

use crate::ui::strip::GalleryItemState;

/// Maximum number of thumbnail textures retained in GPU memory.
const MAX_CACHED_THUMBNAILS: usize = 128;
/// Memory ceiling per thumbnail decode so huge files do not starve the viewer.
const THUMBNAIL_DECODE_LIMIT_MIB: u64 = 512;
/// Images decoded elsewhere that may wait for conversion. Each keeps its full
/// pixels alive outside the decoded-image cache's budget. One that is dropped
/// is still decoded from its file while its tile is in view.
const MAX_WAITING_DECODED: usize = 2;

/// Straight-alpha sRGB RGBA8 thumbnail ready to upload to egui.
#[derive(Debug)]
pub(super) struct ThumbnailImage {
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) rgba: Vec<u8>,
}

/// Result delivered from the background worker to the main loop.
#[derive(Debug)]
pub(super) struct ThumbnailReady {
    pub(super) path: PathBuf,
    /// `None` when the image could not be decoded within the limits.
    pub(super) image: Option<ThumbnailImage>,
}

#[derive(Debug)]
enum Job {
    /// Shrinks an image that was already decoded for viewing.
    Convert(PathBuf, Arc<DecodedImage>),
    Decode(PathBuf),
}

#[derive(Debug, Default)]
struct WorkerState {
    /// The largest thumbnail size in physical pixels.
    bounds: (u32, u32),
    decoded: VecDeque<(PathBuf, Arc<DecodedImage>)>,
    pending: VecDeque<PathBuf>,
    /// The path of the running job.
    active: Option<PathBuf>,
    paused: bool,
    shutdown: bool,
}

impl WorkerState {
    /// Images that are already decoded go first and also run while paused,
    /// because shrinking one takes only milliseconds.
    fn next_job(&mut self) -> Option<Job> {
        let job = if let Some((path, image)) = self.decoded.pop_front() {
            self.pending.retain(|pending| *pending != path);
            self.active = Some(path.clone());
            Job::Convert(path, image)
        } else if self.paused {
            return None;
        } else {
            let path = self.pending.pop_front()?;
            self.active = Some(path.clone());
            Job::Decode(path)
        };
        Some(job)
    }
}

type Shared = (Mutex<WorkerState>, Condvar);

fn lock(shared: &Shared) -> MutexGuard<'_, WorkerState> {
    shared.0.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Single background thread that decodes only the thumbnails in view.
pub(super) struct ThumbnailWorker {
    shared: Arc<Shared>,
}

impl ThumbnailWorker {
    pub(super) fn spawn<F>(deliver: F) -> Result<Self, std::io::Error>
    where
        F: Fn(ThumbnailReady) + Send + 'static,
    {
        let limits = DecodeLimits::from_memory_ceiling_mib(THUMBNAIL_DECODE_LIMIT_MIB);
        Self::spawn_with_decode(
            move |path| decode_file_with_rendition(path, limits, Rendition::Sdr),
            deliver,
        )
    }

    fn spawn_with_decode<D, F>(decode: D, deliver: F) -> Result<Self, std::io::Error>
    where
        D: Fn(&Path) -> DecodeResult + Send + 'static,
        F: Fn(ThumbnailReady) + Send + 'static,
    {
        let shared = Arc::new(Shared::default());
        let worker_shared = Arc::clone(&shared);
        // Detached: see `Drop`.
        std::thread::Builder::new()
            .name("xl-view-thumbnails".to_owned())
            .spawn(move || run_worker(&worker_shared, &decode, &deliver))?;
        Ok(Self { shared })
    }

    /// Replaces the queue with `paths`, which must be every thumbnail in view
    /// that is still missing. The one being made right now is not repeated.
    pub(super) fn set_requests(&self, paths: Vec<PathBuf>, bounds: (u32, u32)) {
        let mut state = lock(&self.shared);
        state.bounds = bounds;
        state.pending = paths.into();
        if let Some(active) = state.active.take() {
            state.pending.retain(|path| *path != active);
            state.active = Some(active);
        }
        self.shared.1.notify_one();
    }

    /// Makes a thumbnail from an image that was decoded for viewing.
    pub(super) fn convert(&self, path: PathBuf, image: Arc<DecodedImage>, bounds: (u32, u32)) {
        let mut state = lock(&self.shared);
        state.bounds = bounds;
        state.decoded.retain(|(waiting, _)| *waiting != path);
        state.decoded.push_back((path, image));
        if state.decoded.len() > MAX_WAITING_DECODED {
            state.decoded.pop_front();
        }
        self.shared.1.notify_one();
    }

    /// Holds back new decodes, so opening an image and preloading its
    /// neighbors get priority.
    pub(super) fn set_paused(&self, paused: bool) {
        let mut state = lock(&self.shared);
        if state.paused != paused {
            state.paused = paused;
            self.shared.1.notify_one();
        }
    }

    /// Drops all queued work. A running job still finishes.
    pub(super) fn clear(&self) {
        let mut state = lock(&self.shared);
        state.pending.clear();
        state.decoded.clear();
    }
}

impl Drop for ThumbnailWorker {
    /// Like `DecodeCoordinator::shutdown`, this does not wait for a running
    /// decode, which cannot be interrupted. The thread owns what it still
    /// needs and ends after that decode without delivering it.
    fn drop(&mut self) {
        self.clear();
        lock(&self.shared).shutdown = true;
        self.shared.1.notify_one();
    }
}

fn run_worker(
    shared: &Shared,
    decode: &dyn Fn(&Path) -> DecodeResult,
    deliver: &dyn Fn(ThumbnailReady),
) {
    loop {
        let (job, bounds) = {
            let mut state = lock(shared);
            loop {
                if state.shutdown {
                    return;
                }
                if let Some(job) = state.next_job() {
                    break (job, state.bounds);
                }
                state = shared.1.wait(state).unwrap_or_else(PoisonError::into_inner);
            }
        };
        let (path, decoded) = match job {
            Job::Convert(path, image) => (path, Some(image)),
            Job::Decode(path) => {
                let decoded = decode(&path)
                    .inspect_err(|error| {
                        tracing::debug!(path = %path.display(), %error, "failed to decode a thumbnail");
                    })
                    .ok();
                (path, decoded)
            }
        };
        let image = decoded.map(|decoded| thumbnail_from_decoded(&decoded, bounds));
        let mut state = lock(shared);
        state.active = None;
        if state.shutdown {
            return;
        }
        drop(state);
        deliver(ThumbnailReady { path, image });
    }
}

enum CacheValue {
    Ready(TextureHandle),
    Failed,
}

struct CacheEntry {
    value: CacheValue,
    last_used: u64,
}

/// Bounded LRU cache of uploaded thumbnail textures and failed files.
#[derive(Default)]
pub(super) struct ThumbnailCache {
    entries: HashMap<PathBuf, CacheEntry>,
    clock: u64,
}

impl ThumbnailCache {
    pub(super) fn status(&self, path: &Path) -> GalleryItemState<'_> {
        match self.entries.get(path).map(|entry| &entry.value) {
            Some(CacheValue::Ready(texture)) => GalleryItemState::Ready(texture),
            Some(CacheValue::Failed) => GalleryItemState::Failed,
            None => GalleryItemState::Loading,
        }
    }

    pub(super) fn is_ready(&self, path: &Path) -> bool {
        matches!(self.status(path), GalleryItemState::Ready(_))
    }

    /// Marks the thumbnails of `paths` as used and returns the paths that
    /// have none yet.
    pub(super) fn touch_and_find_missing(&mut self, paths: &[PathBuf]) -> Vec<PathBuf> {
        let mut missing = Vec::new();
        for path in paths {
            self.clock += 1;
            match self.entries.get_mut(path) {
                Some(entry) => entry.last_used = self.clock,
                None => missing.push(path.clone()),
            }
        }
        missing
    }

    pub(super) fn insert_ready(&mut self, path: PathBuf, texture: TextureHandle) {
        self.insert(path, CacheValue::Ready(texture));
    }

    /// Keeps a thumbnail that was already made from the decoded image, such
    /// as for a file over the thumbnail memory limit.
    pub(super) fn insert_failed(&mut self, path: PathBuf) {
        if !self.is_ready(&path) {
            self.insert(path, CacheValue::Failed);
        }
    }

    /// Drops every thumbnail, such as those made for another display scale.
    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }

    fn insert(&mut self, path: PathBuf, value: CacheValue) {
        self.clock += 1;
        let last_used = self.clock;
        self.entries.insert(path, CacheEntry { value, last_used });
        if self.entries.len() > MAX_CACHED_THUMBNAILS
            && let Some(oldest) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(path, _)| path.clone())
        {
            self.entries.remove(&oldest);
        }
    }
}

/// Builds a straight-alpha sRGB thumbnail that fits `bounds` by averaging the
/// coarse preview in linear light and then applying the SDR output transform.
fn thumbnail_from_decoded(decoded: &DecodedImage, bounds: (u32, u32)) -> ThumbnailImage {
    let (src_w, src_h) = decoded.store.coarse_dimensions();
    let src = decoded.store.coarse_pixels();
    let (dst_w, dst_h) = fit_dimensions(src_w, src_h, bounds);

    let white = f64::from(HDR_REFERENCE_WHITE_NITS);
    let transform = OutputTransform {
        encoding: OutputEncoding::SdrSrgbHardware,
        source_peak: decoded.source_peak,
        output_peak: OutputPeak::new(white).expect("reference white is positive"),
        presentation_white_nits: white,
        exposure_stops: 0.0,
    };

    let mut rgba = Vec::with_capacity((dst_w as usize) * (dst_h as usize) * 4);
    for dy in 0..dst_h {
        let y0 = (dy * src_h) / dst_h;
        let y1 = (((dy + 1) * src_h) / dst_h).max(y0 + 1).min(src_h);
        for dx in 0..dst_w {
            let x0 = (dx * src_w) / dst_w;
            let x1 = (((dx + 1) * src_w) / dst_w).max(x0 + 1).min(src_w);

            // Weighted by alpha, so transparent pixels do not darken edges.
            let mut sum = [0.0_f64; 4];
            for sy in y0..y1 {
                let start = ((sy * src_w + x0) as usize) * 4;
                let end = ((sy * src_w + x1) as usize) * 4;
                for pixel in src[start..end].as_chunks::<4>().0 {
                    let alpha = f64::from(pixel[3]).clamp(0.0, 1.0);
                    sum[0] += f64::from(pixel[0]) * alpha;
                    sum[1] += f64::from(pixel[1]) * alpha;
                    sum[2] += f64::from(pixel[2]) * alpha;
                    sum[3] += alpha;
                }
            }
            let average = if sum[3] > 0.0 {
                let count = f64::from((y1 - y0) * (x1 - x0));
                [
                    sum[0] / sum[3],
                    sum[1] / sum[3],
                    sum[2] / sum[3],
                    sum[3] / count,
                ]
            } else {
                [0.0; 4]
            };
            let [red, green, blue, alpha] = transform.transform(average);
            rgba.extend([red, green, blue].map(|channel| to_u8(srgb_oetf(channel))));
            rgba.push(to_u8(alpha));
        }
    }

    ThumbnailImage {
        width: dst_w,
        height: dst_h,
        rgba,
    }
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // At most the source size.
fn fit_dimensions(src_w: u32, src_h: u32, (max_w, max_h): (u32, u32)) -> (u32, u32) {
    let scale = (f64::from(max_w) / f64::from(src_w))
        .min(f64::from(max_h) / f64::from(src_h))
        .min(1.0);
    let fit = |length: u32| (f64::from(length) * scale).round().max(1.0) as u32;
    (fit(src_w), fit(src_h))
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // Clamped to 0..=255.
fn to_u8(value: f64) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::time::{Duration, Instant};

    use xl_view::decode::{DecodeError, decode_file};

    use super::*;
    use crate::test_utils::fixture_path;

    const BOUNDS: (u32, u32) = (80, 56);
    const TIMEOUT: Duration = Duration::from_secs(10);

    fn limits() -> DecodeLimits {
        DecodeLimits::from_memory_ceiling_mib(256)
    }

    fn paths(range: std::ops::Range<usize>) -> Vec<PathBuf> {
        range.map(|i| PathBuf::from(format!("{i:03}"))).collect()
    }

    /// A worker whose decodes report their start, wait to be released and
    /// then fail.
    fn blocking_worker() -> (
        ThumbnailWorker,
        Receiver<PathBuf>,
        Sender<()>,
        Receiver<ThumbnailReady>,
    ) {
        let (started_sender, started) = mpsc::channel();
        let (release, released) = mpsc::channel();
        let (ready_sender, ready) = mpsc::channel();
        let worker = ThumbnailWorker::spawn_with_decode(
            move |path| {
                let _ = started_sender.send(path.to_path_buf());
                let _ = released.recv();
                Err(DecodeError::Canceled)
            },
            move |thumbnail| {
                let _ = ready_sender.send(thumbnail);
            },
        )
        .unwrap();
        (worker, started, release, ready)
    }

    #[test]
    fn scrolling_keeps_every_missing_thumbnail_queued_once() {
        let (worker, started, release, ready) = blocking_worker();
        let mut cache = ThumbnailCache::default();
        let all = paths(0..40);
        let view = |cache: &mut ThumbnailCache, range: std::ops::Range<usize>| {
            worker.set_requests(cache.touch_and_find_missing(&all[range]), BOUNDS);
        };
        view(&mut cache, 0..13);
        assert_eq!(started.recv_timeout(TIMEOUT).unwrap(), all[0]);
        // The views overlap, like those of the scroll animation.
        for start in 0..=5 {
            view(&mut cache, start..start + 13);
        }
        view(&mut cache, 0..14);
        let mut made = Vec::new();
        for _ in 0..14 {
            release.send(()).unwrap();
            let thumbnail = ready.recv_timeout(TIMEOUT).unwrap();
            made.push(thumbnail.path.clone());
            cache.insert_failed(thumbnail.path);
        }
        assert_eq!(made, all[..14]);
        assert_eq!(cache.touch_and_find_missing(&all[..14]), paths(0..0));
        assert!(lock(&worker.shared).pending.is_empty());
    }

    #[test]
    fn a_paused_worker_converts_decoded_images_but_decodes_nothing() {
        let (worker, started, release, ready) = blocking_worker();
        worker.set_paused(true);
        let shown = fixture_path("alpha.jxl");
        let image = decode_file(&shown, limits()).unwrap();
        worker.set_requests(vec![shown.clone(), PathBuf::from("other")], BOUNDS);
        worker.convert(shown.clone(), image, BOUNDS);
        let thumbnail = ready.recv_timeout(TIMEOUT).unwrap();
        assert_eq!(thumbnail.path, shown);
        assert!(thumbnail.image.is_some());
        assert!(started.try_recv().is_err());
        // The converted image is not decoded again after the pause.
        worker.set_paused(false);
        assert_eq!(
            started.recv_timeout(TIMEOUT).unwrap(),
            PathBuf::from("other")
        );
        release.send(()).unwrap();
        assert!(ready.recv_timeout(TIMEOUT).unwrap().image.is_none());
        assert!(started.try_recv().is_err());
    }

    #[test]
    fn few_decoded_images_wait_and_a_dropped_one_stays_queued() {
        let image = decode_file(&fixture_path("alpha.jxl"), limits()).unwrap();
        let (worker, started, _release, _ready) = blocking_worker();
        worker.set_requests(paths(9..10), BOUNDS);
        started.recv_timeout(TIMEOUT).unwrap();
        worker.set_requests(paths(0..3), BOUNDS);
        for path in paths(0..3) {
            worker.convert(path, Arc::clone(&image), BOUNDS);
        }
        let state = lock(&worker.shared);
        assert_eq!(state.decoded.len(), MAX_WAITING_DECODED);
        assert!(state.pending.contains(&PathBuf::from("000")));
    }

    #[test]
    fn dropping_the_worker_does_not_wait_for_a_running_decode() {
        let (worker, started, release, ready) = blocking_worker();
        worker.set_requests(paths(0..1), BOUNDS);
        started.recv_timeout(TIMEOUT).unwrap();
        let (dropped_sender, dropped) = mpsc::channel();
        std::thread::spawn(move || {
            drop(worker);
            let _ = dropped_sender.send(Instant::now());
        });
        assert!(dropped.recv_timeout(TIMEOUT).is_ok());
        // The decode ends later and its result goes nowhere.
        release.send(()).unwrap();
        assert!(ready.recv_timeout(TIMEOUT).is_err());
    }

    #[test]
    fn the_least_recently_viewed_thumbnail_is_evicted() {
        let mut cache = ThumbnailCache::default();
        let all = paths(0..MAX_CACHED_THUMBNAILS + 1);
        for path in &all[..MAX_CACHED_THUMBNAILS] {
            cache.insert_failed(path.clone());
        }
        cache.touch_and_find_missing(&all[..1]);
        cache.insert_failed(all[MAX_CACHED_THUMBNAILS].clone());
        assert_eq!(cache.entries.len(), MAX_CACHED_THUMBNAILS);
        assert_eq!(cache.touch_and_find_missing(&all), [all[1].clone()]);
    }

    #[test]
    fn an_opened_image_replaces_its_failed_thumbnail_for_good() {
        let ctx = egui::Context::default();
        let texture = ctx.load_texture(
            "thumbnail",
            egui::ColorImage::filled([1, 1], egui::Color32::WHITE),
            egui::TextureOptions::LINEAR,
        );
        let path = PathBuf::from("large");
        let mut cache = ThumbnailCache::default();
        cache.insert_failed(path.clone());
        assert!(!cache.is_ready(&path));
        cache.insert_ready(path.clone(), texture);
        // A decode that was already running may still fail afterwards.
        cache.insert_failed(path.clone());
        assert!(cache.is_ready(&path));
    }

    #[test]
    fn fit_dimensions_preserves_aspect_ratio_without_upscaling() {
        assert_eq!(fit_dimensions(400, 200, (160, 120)), (160, 80));
        assert_eq!(fit_dimensions(200, 400, (160, 120)), (60, 120));
        assert_eq!(fit_dimensions(80, 60, (160, 120)), (80, 60));
        assert_eq!(fit_dimensions(4000, 1, (80, 56)), (80, 1));
    }

    #[test]
    fn gain_map_files_decode_as_their_sdr_image() {
        let path = fixture_path("test_pattern-gain-map.jxl");
        let decode = |rendition| decode_file_with_rendition(&path, limits(), rendition).unwrap();
        assert!(!decode(Rendition::Sdr).hdr_source);
        assert!(decode(Rendition::Hdr).hdr_source);
    }

    #[test]
    fn hdr_and_transparent_images_give_thumbnails_within_the_bounds() {
        for name in ["test_pattern-PQ.jxl", "alpha.jxl"] {
            let decoded = decode_file(&fixture_path(name), limits()).unwrap();
            let thumbnail = thumbnail_from_decoded(&decoded, BOUNDS);
            assert!((1..=BOUNDS.0).contains(&thumbnail.width));
            assert!((1..=BOUNDS.1).contains(&thumbnail.height));
            let pixels = (thumbnail.width as usize) * (thumbnail.height as usize);
            assert_eq!(thumbnail.rgba.len(), pixels * 4);
            let has_transparency = thumbnail.rgba.as_chunks::<4>().0.iter().any(|p| p[3] < 255);
            assert_eq!(has_transparency, name == "alpha.jxl");
        }
    }
}
