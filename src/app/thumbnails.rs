//! Background thumbnail generation and a bounded LRU texture cache for the
//! thumbnail strip.
//!
//! Thumbnails are averaged in linear BT.2020 from an image's coarse preview
//! and then tone- and gamut-mapped through `xl_view::color`'s SDR
//! `OutputTransform`. Gain map files use their SDR image on every display, so
//! a thumbnail never depends on where its image was decoded.

use std::collections::{HashMap, VecDeque};
use std::panic::{self, AssertUnwindSafe};
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};

use egui::TextureHandle;
use xl_view::color::{
    HDR_REFERENCE_WHITE_NITS, OutputEncoding, OutputPeak, OutputTransform, SourceIntensityTarget,
    srgb_oetf,
};
use xl_view::decode::{
    DecodeError, DecodeLimits, DecodedImage, DecodedPreview, decode_file_preview, fit_dimensions,
};

use super::files::ImageFile;
use crate::ui::strip::GalleryItemState;

/// Maximum number of thumbnail textures retained in GPU memory.
const MAX_CACHED_THUMBNAILS: usize = 128;
/// Memory ceiling per thumbnail decode so huge files do not starve the viewer.
const THUMBNAIL_DECODE_LIMIT_MIB: u64 = 512;
/// Images decoded elsewhere that may wait for conversion. Each keeps its full
/// pixels alive outside the decoded-image cache's budget. One that is dropped
/// is still decoded from its file while its tile is in view. This is enough for
/// the shown image and its neighbors.
const MAX_WAITING_DECODED: usize = 3;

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
    pub(super) file: ImageFile,
    /// See [`ThumbnailWorker::is_current`].
    generation: u64,
    /// `None` when the image could not be decoded within the limits.
    pub(super) image: Option<ThumbnailImage>,
}

#[derive(Debug)]
enum Job {
    /// Shrinks an image that was already decoded for viewing.
    Convert(ImageFile, Arc<DecodedImage>),
    Decode(ImageFile),
}

#[derive(Debug, Default)]
struct WorkerState {
    /// The largest thumbnail size in physical pixels.
    bounds: (u32, u32),
    decoded: VecDeque<(ImageFile, Arc<DecodedImage>)>,
    pending: VecDeque<ImageFile>,
    /// The file of the running job.
    active: Option<ImageFile>,
    /// Counts the calls of [`ThumbnailWorker::invalidate`].
    generation: u64,
    paused: bool,
    shutdown: bool,
}

impl WorkerState {
    /// Images that are already decoded go first and also run while paused,
    /// because shrinking one takes only milliseconds.
    fn next_job(&mut self) -> Option<Job> {
        let job = if let Some((file, image)) = self.decoded.pop_front() {
            self.pending.retain(|pending| *pending != file);
            self.active = Some(file.clone());
            Job::Convert(file, image)
        } else if self.paused {
            return None;
        } else {
            let file = self.pending.pop_front()?;
            self.active = Some(file.clone());
            Job::Decode(file)
        };
        Some(job)
    }

    fn add_decoded(&mut self, file: ImageFile, image: Arc<DecodedImage>) {
        self.decoded.retain(|(waiting, _)| *waiting != file);
        self.decoded.push_back((file, image));
        if self.decoded.len() > MAX_WAITING_DECODED {
            self.decoded.pop_front();
        }
    }
}

type Shared = (Mutex<WorkerState>, Condvar);
type PreviewResult = Result<DecodedPreview, DecodeError>;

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
            move |path, bounds| decode_file_preview(path, limits, bounds),
            deliver,
        )
    }

    fn spawn_with_decode<D, F>(decode: D, deliver: F) -> Result<Self, std::io::Error>
    where
        D: Fn(&Path, (u32, u32)) -> PreviewResult + Send + 'static,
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

    /// Replaces the queue with `files`, which must be every thumbnail in view
    /// that is still missing. The one being made right now is not repeated.
    /// `decoded` holds those of them that are already decoded.
    pub(super) fn set_requests(
        &self,
        files: Vec<ImageFile>,
        decoded: Vec<(ImageFile, Arc<DecodedImage>)>,
        bounds: (u32, u32),
    ) {
        let mut state = lock(&self.shared);
        state.bounds = bounds;
        state.pending = files.into();
        if let Some(active) = state.active.take() {
            state.pending.retain(|file| *file != active);
            state.active = Some(active);
        }
        for (file, image) in decoded {
            state.add_decoded(file, image);
        }
        self.shared.1.notify_one();
    }

    /// Makes a thumbnail from an image that was decoded for viewing.
    pub(super) fn convert(&self, file: ImageFile, image: Arc<DecodedImage>, bounds: (u32, u32)) {
        let mut state = lock(&self.shared);
        state.bounds = bounds;
        state.add_decoded(file, image);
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

    /// Drops all queued work and the result of a running job, which may have
    /// the wrong size or show an old state of its file.
    ///
    /// INVARIANT: the running file no longer counts as being made, so the next
    /// `set_requests` queues it again. Its tile would otherwise load forever
    /// (`an_invalidated_job_delivers_nothing_and_its_file_is_made_again`).
    pub(super) fn invalidate(&self) {
        self.clear();
        let mut state = lock(&self.shared);
        state.generation = state.generation.wrapping_add(1);
        state.active = None;
    }

    /// Whether `ready` was made after the last `invalidate`. One that was
    /// already delivered may still wait in the event queue.
    pub(super) fn is_current(&self, ready: &ThumbnailReady) -> bool {
        ready.generation == lock(&self.shared).generation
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

/// Turns a panic into an error of the one image, like the decode coordinator.
/// INVARIANT: a panic must not end the only thumbnail thread, which would leave
/// `active` set and every later thumbnail loading
/// (`a_panicking_decode_fails_only_its_own_thumbnail`). The panic hook logs it.
fn catch_crash(
    make: impl FnOnce() -> Result<ThumbnailImage, DecodeError>,
) -> Result<ThumbnailImage, DecodeError> {
    panic::catch_unwind(AssertUnwindSafe(make))
        .unwrap_or_else(|_| Err(DecodeError::Decoder("the decoder crashed".into())))
}

fn run_worker(
    shared: &Shared,
    decode: &dyn Fn(&Path, (u32, u32)) -> PreviewResult,
    deliver: &dyn Fn(ThumbnailReady),
) {
    loop {
        let (job, bounds, generation) = {
            let mut state = lock(shared);
            loop {
                if state.shutdown {
                    return;
                }
                if let Some(job) = state.next_job() {
                    break (job, state.bounds, state.generation);
                }
                state = shared.1.wait(state).unwrap_or_else(PoisonError::into_inner);
            }
        };
        let (file, result) = match job {
            Job::Convert(file, image) => (
                file,
                catch_crash(|| Ok(thumbnail_from_decoded(&image, bounds))),
            ),
            Job::Decode(file) => {
                let result = catch_crash(|| {
                    decode(&file.path, bounds)
                        .map(|preview| thumbnail_from_preview(&preview, bounds))
                });
                (file, result)
            }
        };
        let image = result
            .inspect_err(|error| {
                tracing::debug!(path = %file.path.display(), %error, "failed to make a thumbnail");
            })
            .ok();
        let mut state = lock(shared);
        state.active = None;
        if state.shutdown {
            return;
        }
        if state.generation != generation {
            continue;
        }
        drop(state);
        deliver(ThumbnailReady {
            file,
            generation,
            image,
        });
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

/// Bounded LRU cache of uploaded thumbnail textures and failed files. A file
/// that has changed has no entry here until its new thumbnail is made.
#[derive(Default)]
pub(super) struct ThumbnailCache {
    entries: HashMap<ImageFile, CacheEntry>,
    clock: u64,
}

impl ThumbnailCache {
    pub(super) fn status(&self, file: &ImageFile) -> GalleryItemState<'_> {
        match self.entries.get(file).map(|entry| &entry.value) {
            Some(CacheValue::Ready(texture)) => GalleryItemState::Ready(texture),
            Some(CacheValue::Failed) => GalleryItemState::Failed,
            None => GalleryItemState::Loading,
        }
    }

    pub(super) fn is_ready(&self, file: &ImageFile) -> bool {
        matches!(self.status(file), GalleryItemState::Ready(_))
    }

    /// Marks the thumbnails of `files` as used and returns the files that have
    /// none yet.
    pub(super) fn touch_and_find_missing(&mut self, files: &[ImageFile]) -> Vec<ImageFile> {
        let mut missing = Vec::new();
        for file in files {
            self.clock += 1;
            match self.entries.get_mut(file) {
                Some(entry) => entry.last_used = self.clock,
                None => missing.push(file.clone()),
            }
        }
        missing
    }

    pub(super) fn insert_ready(&mut self, file: ImageFile, texture: TextureHandle) {
        self.insert(file, CacheValue::Ready(texture));
    }

    /// Keeps a thumbnail that was already made from the decoded image, such
    /// as for a file over the thumbnail memory limit.
    pub(super) fn insert_failed(&mut self, file: ImageFile) {
        if !self.is_ready(&file) {
            self.insert(file, CacheValue::Failed);
        }
    }

    /// Drops the thumbnail or the failure of `path` in every version of the file.
    pub(super) fn evict_path(&mut self, path: &Path) {
        self.entries.retain(|file, _| file.path != path);
    }

    /// Drops every thumbnail, such as those made for another display scale.
    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }

    fn insert(&mut self, file: ImageFile, value: CacheValue) {
        self.clock += 1;
        let last_used = self.clock;
        self.entries.insert(file, CacheEntry { value, last_used });
        if self.entries.len() > MAX_CACHED_THUMBNAILS
            && let Some(oldest) = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_used)
                .map(|(file, _)| file.clone())
        {
            self.entries.remove(&oldest);
        }
    }
}

fn thumbnail_from_decoded(decoded: &DecodedImage, bounds: (u32, u32)) -> ThumbnailImage {
    let store = &decoded.store;
    shrink(
        store.coarse_pixels(),
        store.coarse_dimensions(),
        decoded.source_peak,
        bounds,
    )
}

fn thumbnail_from_preview(preview: &DecodedPreview, bounds: (u32, u32)) -> ThumbnailImage {
    shrink(
        preview.pixels.as_flattened(),
        (preview.width, preview.height),
        preview.source_peak,
        bounds,
    )
}

/// Builds a straight-alpha sRGB thumbnail that fits `bounds` by averaging the
/// coarse preview in linear light and then applying the SDR output transform.
fn shrink(
    src: &[f32],
    (src_w, src_h): (u32, u32),
    source_peak: SourceIntensityTarget,
    bounds: (u32, u32),
) -> ThumbnailImage {
    let (dst_w, dst_h) = fit_dimensions(src_w, src_h, bounds);

    let transform = sdr_transform(source_peak);
    let mut rgba = Vec::with_capacity((dst_w as usize) * (dst_h as usize) * 4);
    for dy in 0..dst_h {
        let y0 = (dy * src_h) / dst_h;
        let y1 = (((dy + 1) * src_h) / dst_h).max(y0 + 1).min(src_h);
        for dx in 0..dst_w {
            let x0 = (dx * src_w) / dst_w;
            let x1 = (((dx + 1) * src_w) / dst_w).max(x0 + 1).min(src_w);

            // Coarse previews are premultiplied linear BT.2020: sum premultiplied
            // RGB directly, then unpremultiply once by accumulated alpha so
            // transparent neighbors do not darken edges and alpha is applied once.
            let mut sum = [0.0_f64; 4];
            for sy in y0..y1 {
                let start = ((sy * src_w + x0) as usize) * 4;
                let end = ((sy * src_w + x1) as usize) * 4;
                for pixel in src[start..end].as_chunks::<4>().0 {
                    let alpha = f64::from(pixel[3]).clamp(0.0, 1.0);
                    sum[0] += f64::from(pixel[0]);
                    sum[1] += f64::from(pixel[1]);
                    sum[2] += f64::from(pixel[2]);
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
            rgba.extend(srgb8(transform, average));
        }
    }

    ThumbnailImage {
        width: dst_w,
        height: dst_h,
        rgba,
    }
}

/// Shows an image with `source_peak` on an SDR display, without exposure.
pub(super) fn sdr_transform(source_peak: SourceIntensityTarget) -> OutputTransform {
    let white = f64::from(HDR_REFERENCE_WHITE_NITS);
    OutputTransform {
        encoding: OutputEncoding::SdrSrgbHardware,
        source_peak,
        output_peak: OutputPeak::new(white).expect("reference white is positive"),
        presentation_white_nits: white,
        exposure_stops: 0.0,
    }
}

/// Converts a pixel with straight alpha to 8-bit sRGB through `transform`.
pub(super) fn srgb8(transform: OutputTransform, straight: [f64; 4]) -> [u8; 4] {
    let [red, green, blue, alpha] = transform.transform(straight);
    let [red, green, blue] = [red, green, blue].map(|channel| to_u8(srgb_oetf(channel)));
    [red, green, blue, to_u8(alpha)]
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // Clamped to 0..=255.
fn to_u8(value: f64) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::mpsc::{self, Receiver, Sender};
    use std::time::{Duration, Instant};

    use xl_view::decode::{Rendition, decode_file, decode_file_with_rendition};

    use super::*;
    use crate::test_utils::{TestTempDir, fixture_path};

    const BOUNDS: (u32, u32) = (80, 56);
    const TIMEOUT: Duration = Duration::from_secs(10);

    fn limits() -> DecodeLimits {
        DecodeLimits::from_memory_ceiling_mib(256)
    }

    fn files(range: std::ops::Range<usize>) -> Vec<ImageFile> {
        range
            .map(|i| ImageFile::for_test(format!("{i:03}"), 1))
            .collect()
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
            move |path, _| {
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
        let all = files(0..40);
        let view = |cache: &mut ThumbnailCache, range: std::ops::Range<usize>| {
            worker.set_requests(
                cache.touch_and_find_missing(&all[range]),
                Vec::new(),
                BOUNDS,
            );
        };
        view(&mut cache, 0..13);
        assert_eq!(started.recv_timeout(TIMEOUT).unwrap(), all[0].path);
        // The views overlap, like those of the scroll animation.
        for start in 0..=5 {
            view(&mut cache, start..start + 13);
        }
        view(&mut cache, 0..14);
        let mut made = Vec::new();
        for _ in 0..14 {
            release.send(()).unwrap();
            let thumbnail = ready.recv_timeout(TIMEOUT).unwrap();
            made.push(thumbnail.file.clone());
            cache.insert_failed(thumbnail.file);
        }
        assert_eq!(made, all[..14]);
        assert_eq!(cache.touch_and_find_missing(&all[..14]), files(0..0));
        assert!(lock(&worker.shared).pending.is_empty());
    }

    #[test]
    fn a_paused_worker_converts_decoded_images_but_decodes_nothing() {
        let (worker, started, release, ready) = blocking_worker();
        worker.set_paused(true);
        let image = decode_file(&fixture_path("jxl/alpha.jxl"), limits()).unwrap();
        let [shown, neighbor, other] = ["shown", "neighbor", "other"].map(|name| {
            // Neither exists, so only the decoded image can give a thumbnail.
            ImageFile::for_test(name, 1)
        });
        // The strip opens on an image in memory, and another one is decoded
        // for viewing.
        worker.set_requests(
            vec![neighbor.clone(), shown.clone(), other],
            vec![(shown.clone(), Arc::clone(&image))],
            BOUNDS,
        );
        worker.convert(neighbor.clone(), image, BOUNDS);
        for file in [shown, neighbor] {
            let thumbnail = ready.recv_timeout(TIMEOUT).unwrap();
            assert_eq!(thumbnail.file, file);
            assert!(thumbnail.image.is_some());
        }
        assert!(started.try_recv().is_err());
        // The converted images are not decoded again after the pause.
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
    fn a_panicking_decode_fails_only_its_own_thumbnail() {
        let (ready_sender, ready) = mpsc::channel();
        let worker = ThumbnailWorker::spawn_with_decode(
            |path, bounds| {
                assert_ne!(path, Path::new("bad"), "a codec bug");
                decode_file_preview(&fixture_path("jxl/alpha.jxl"), limits(), bounds)
            },
            move |thumbnail| {
                let _ = ready_sender.send(thumbnail);
            },
        )
        .unwrap();
        let [bad, good, later] = ["bad", "good", "later"].map(|name| ImageFile::for_test(name, 1));
        let expect = |file: &ImageFile, made: bool| {
            let thumbnail = ready.recv_timeout(TIMEOUT).unwrap();
            assert_eq!(thumbnail.file, *file);
            assert_eq!(thumbnail.image.is_some(), made);
        };
        // One that is already queued, and one that is requested afterwards.
        worker.set_requests(vec![bad.clone(), good.clone()], Vec::new(), BOUNDS);
        expect(&bad, false);
        expect(&good, true);
        worker.set_requests(vec![later.clone()], Vec::new(), BOUNDS);
        expect(&later, true);
        // The crashed file is not left as the running job, so it can be retried.
        worker.set_requests(vec![bad.clone()], Vec::new(), BOUNDS);
        expect(&bad, false);
        let state = lock(&worker.shared);
        assert_eq!(state.active, None);
        assert!(state.pending.is_empty());
    }

    #[test]
    fn few_decoded_images_wait_and_a_dropped_one_stays_queued() {
        let image = decode_file(&fixture_path("jxl/alpha.jxl"), limits()).unwrap();
        let (worker, started, _release, _ready) = blocking_worker();
        worker.set_requests(files(9..10), Vec::new(), BOUNDS);
        started.recv_timeout(TIMEOUT).unwrap();
        let all = files(0..MAX_WAITING_DECODED + 1);
        let decoded = all
            .iter()
            .map(|file| (file.clone(), Arc::clone(&image)))
            .collect();
        worker.set_requests(all.clone(), decoded, BOUNDS);
        let state = lock(&worker.shared);
        // The last ones are kept.
        let waiting: Vec<_> = state.decoded.iter().map(|(file, _)| file).collect();
        assert_eq!(waiting, all[1..].iter().collect::<Vec<_>>());
        assert_eq!(state.pending, all);
    }

    #[test]
    fn an_invalidated_job_delivers_nothing_and_its_file_is_made_again() {
        let (worker, started, release, ready) = blocking_worker();
        let all = files(0..2);
        worker.set_requests(all.clone(), Vec::new(), BOUNDS);
        assert_eq!(started.recv_timeout(TIMEOUT).unwrap(), all[0].path);
        worker.invalidate();
        assert!(lock(&worker.shared).pending.is_empty());

        // The file is still being decoded for the old request.
        worker.set_requests(all[..1].to_vec(), Vec::new(), (160, 112));
        assert_eq!(lock(&worker.shared).pending, &all[..1]);
        release.send(()).unwrap();
        assert_eq!(started.recv_timeout(TIMEOUT).unwrap(), all[0].path);
        assert!(ready.try_recv().is_err());
        release.send(()).unwrap();
        let thumbnail = ready.recv_timeout(TIMEOUT).unwrap();
        assert_eq!(thumbnail.file, all[0]);
        assert!(worker.is_current(&thumbnail));

        // One that was delivered before is recognized as well.
        worker.invalidate();
        assert!(!worker.is_current(&thumbnail));
    }

    #[test]
    fn dropping_the_worker_does_not_wait_for_a_running_decode() {
        let (worker, started, release, ready) = blocking_worker();
        worker.set_requests(files(0..1), Vec::new(), BOUNDS);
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
        let all = files(0..MAX_CACHED_THUMBNAILS + 1);
        for file in &all[..MAX_CACHED_THUMBNAILS] {
            cache.insert_failed(file.clone());
        }
        cache.touch_and_find_missing(&all[..1]);
        cache.insert_failed(all[MAX_CACHED_THUMBNAILS].clone());
        assert_eq!(cache.entries.len(), MAX_CACHED_THUMBNAILS);
        assert_eq!(cache.touch_and_find_missing(&all), [all[1].clone()]);
    }

    fn texture() -> TextureHandle {
        egui::Context::default().load_texture(
            "thumbnail",
            egui::ColorImage::filled([1, 1], egui::Color32::WHITE),
            egui::TextureOptions::LINEAR,
        )
    }

    #[test]
    fn an_opened_image_replaces_its_failed_thumbnail_for_good() {
        let file = ImageFile::for_test("large", 1);
        let mut cache = ThumbnailCache::default();
        cache.insert_failed(file.clone());
        assert!(!cache.is_ready(&file));
        cache.insert_ready(file.clone(), texture());
        // A decode that was already running may still fail afterwards.
        cache.insert_failed(file.clone());
        assert!(cache.is_ready(&file));
    }

    #[test]
    fn evicting_a_path_drops_failures_and_every_version_of_the_file() {
        let [failed, ready] = [1, 2].map(|len| ImageFile::for_test("image", len));
        let other = ImageFile::for_test("other", 1);
        let mut cache = ThumbnailCache::default();
        cache.insert_failed(failed.clone());
        cache.insert_ready(ready.clone(), texture());
        cache.insert_failed(other.clone());
        cache.evict_path(&failed.path);
        let missing = cache.touch_and_find_missing(&[failed.clone(), ready.clone(), other]);
        assert_eq!(missing, [failed, ready]);
    }

    #[test]
    fn an_overwritten_file_gets_a_new_thumbnail() {
        let [before, after] = [1, 2].map(|len| ImageFile::for_test("image", len));
        let mut cache = ThumbnailCache::default();
        cache.insert_ready(before, texture());
        let missing = cache.touch_and_find_missing(std::slice::from_ref(&after));
        assert_eq!(missing, std::slice::from_ref(&after));
        assert!(matches!(cache.status(&after), GalleryItemState::Loading));
        // It is also made when the old file is being decoded right now.
        let (worker, started, _release, _ready) = blocking_worker();
        worker.set_requests(vec![ImageFile::for_test("image", 1)], Vec::new(), BOUNDS);
        started.recv_timeout(TIMEOUT).unwrap();
        worker.set_requests(missing, Vec::new(), BOUNDS);
        assert_eq!(lock(&worker.shared).pending, [after]);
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
        let path = fixture_path("jxl/pattern-gain-map.jxl");
        let decode = |rendition| decode_file_with_rendition(&path, limits(), rendition).unwrap();
        assert!(!decode(Rendition::Sdr).hdr_source);
        assert!(decode(Rendition::Hdr).hdr_source);
    }

    /// The largest and the mean difference between the channels of the thumbnails
    /// made from the file and from the whole image, in codes of 255.
    fn preview_error(path: &Path, bounds: (u32, u32)) -> (u8, f64) {
        let full = decode_file_with_rendition(path, limits(), Rendition::Sdr).unwrap();
        let expected = thumbnail_from_decoded(&full, bounds);
        let preview = decode_file_preview(path, limits(), bounds).unwrap();
        let (full_width, _) = full.store.coarse_dimensions();
        assert!(preview.width < full_width, "the preview is reduced");
        let actual = thumbnail_from_preview(&preview, bounds);
        assert_eq!(
            (actual.width, actual.height),
            (expected.width, expected.height)
        );
        let differences: Vec<u8> = actual
            .rgba
            .iter()
            .zip(&expected.rgba)
            .map(|(actual, expected)| actual.abs_diff(*expected))
            .collect();
        let sum: u32 = differences.iter().map(|&value| u32::from(value)).sum();
        let count = u32::try_from(differences.len()).unwrap();
        (
            differences.into_iter().max().unwrap(),
            f64::from(sum) / f64::from(count),
        )
    }

    /// The codec averages encoded values and the thumbnail averages light.
    /// They differ the most for black and white lines of one pixel, 128 against
    /// 188, and the fixture's lines get almost that thin.
    #[test]
    fn a_jpeg_thumbnail_from_a_reduced_decode_stays_close() {
        let (largest, mean) = preview_error(&fixture_path("zone-plate.jpg"), (20, 14));
        assert!(largest <= 50, "largest difference {largest}");
        assert!(mean <= 13.0, "mean difference {mean}");
    }

    /// Antialiasing also averages encoded values.
    #[test]
    fn an_svg_thumbnail_from_a_reduced_drawing_stays_close() {
        use std::fmt::Write;

        let mut svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="600" height="400"><filter id="blur"><feGaussianBlur stdDeviation="6"/></filter><rect width="600" height="400" fill="#fff"/><circle cx="450" cy="200" r="90" fill="#c42" filter="url(#blur)"/>"##.to_owned();
        for line in 0..40 {
            let x = line * 7;
            write!(svg, r##"<path d="M{x} 0l60 400" stroke="#024"/>"##).unwrap();
        }
        svg.push_str("</svg>");
        let directory = TestTempDir::new("svg-thumbnail");
        let path = directory.path().join("lines.svg");
        std::fs::write(&path, svg).unwrap();
        let (largest, mean) = preview_error(&path, BOUNDS);
        assert!(largest <= 28, "largest difference {largest}");
        assert!(mean <= 3.5, "mean difference {mean}");
    }

    #[test]
    fn hdr_and_transparent_images_give_thumbnails_within_the_bounds() {
        for name in ["jxl/pattern-pq.jxl", "jxl/alpha.jxl"] {
            let decoded = decode_file(&fixture_path(name), limits()).unwrap();
            let thumbnail = thumbnail_from_decoded(&decoded, BOUNDS);
            assert!((1..=BOUNDS.0).contains(&thumbnail.width));
            assert!((1..=BOUNDS.1).contains(&thumbnail.height));
            let pixels = (thumbnail.width as usize) * (thumbnail.height as usize);
            assert_eq!(thumbnail.rgba.len(), pixels * 4);
            let has_transparency = thumbnail.rgba.as_chunks::<4>().0.iter().any(|p| p[3] < 255);
            assert_eq!(has_transparency, name == "jxl/alpha.jxl");
        }
    }

    #[test]
    fn translucent_thumbnails_do_not_double_premultiply_jxl_or_png() {
        // `jxl/alpha.jxl` is 3x2: row 0 has opaque red (a=1), ~50% translucent
        // pure green (a=128/255), and transparent blue (a=0). Straight-alpha
        // green on pixel 1 must stay near 255, not ~188 (double alpha).
        let jxl_path = fixture_path("jxl/alpha.jxl");
        let jxl_decoded = decode_file(&jxl_path, limits()).unwrap();
        let jxl_from_decoded = thumbnail_from_decoded(&jxl_decoded, BOUNDS);
        let jxl_preview = decode_file_preview(&jxl_path, limits(), BOUNDS).unwrap();
        let jxl_from_preview = thumbnail_from_preview(&jxl_preview, BOUNDS);
        assert_eq!(
            (
                jxl_from_decoded.width,
                jxl_from_decoded.height,
                &jxl_from_decoded.rgba
            ),
            (
                jxl_from_preview.width,
                jxl_from_preview.height,
                &jxl_from_preview.rgba
            )
        );
        assert_eq!((jxl_from_decoded.width, jxl_from_decoded.height), (3, 2));
        let p0 = &jxl_from_decoded.rgba[0..4];
        let p1 = &jxl_from_decoded.rgba[4..8];
        let p2 = &jxl_from_decoded.rgba[8..12];
        assert_eq!(p0, &[255, 0, 0, 255]);
        assert!((126..=130).contains(&p1[3]), "half alpha: {p1:?}");
        assert!(
            p1[1] >= 253 && p1[0] <= 2 && p1[2] <= 2,
            "translucent JXL green was double-premultiplied: {p1:?}"
        );
        assert_eq!(p2, &[0, 0, 0, 0]);

        // Matching 3x1 translucent PNG through both cached and preview paths.
        let mut png_bytes = Vec::new();
        {
            let mut encoder = png::Encoder::new(&mut png_bytes, 3, 1);
            encoder.set_color(png::ColorType::Rgba);
            encoder.set_depth(png::BitDepth::Eight);
            let mut writer = encoder.write_header().unwrap();
            writer
                .write_image_data(&[255, 255, 255, 255, 255, 255, 255, 128, 255, 255, 255, 0])
                .unwrap();
        }
        let dir = crate::test_utils::TestTempDir::new("candela-thumb-alpha");
        let png_path = dir.path().join("alpha.png");
        std::fs::write(&png_path, &png_bytes).unwrap();
        let png_decoded = decode_file(&png_path, limits()).unwrap();
        let png_from_decoded = thumbnail_from_decoded(&png_decoded, BOUNDS);
        let png_preview = decode_file_preview(&png_path, limits(), BOUNDS).unwrap();
        let png_from_preview = thumbnail_from_preview(&png_preview, BOUNDS);
        assert_eq!(
            (
                png_from_decoded.width,
                png_from_decoded.height,
                &png_from_decoded.rgba
            ),
            (
                png_from_preview.width,
                png_from_preview.height,
                &png_from_preview.rgba
            )
        );
        assert_eq!(&png_from_decoded.rgba[0..4], &[255, 255, 255, 255]);
        assert_eq!(&png_from_decoded.rgba[4..8], &[255, 255, 255, 128]);
        assert_eq!(&png_from_decoded.rgba[8..12], &[0, 0, 0, 0]);
    }
}
