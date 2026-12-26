//! Persistent background animation worker, bounded frame ring buffer,
//! drift-free frame scheduler, and play/pause/step controller.

#![cfg_attr(not(test), warn(clippy::unwrap_used))]

use std::collections::VecDeque;
use std::io;
use std::ops::Deref;
use std::panic::{self, AssertUnwindSafe};
#[cfg(test)]
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use xl_view::decode::{
    AnimationFrame, AnimationInfo, AnimationStream, CANONICAL_BYTES_PER_PIXEL, DecodeError,
    DecodeLimits, ImageKey, LoopPolicy, can_image_animate,
};
use xl_view::units::mib_to_usize_bytes;

use crate::diagnostics::panic_payload_message;

/// Total CPU memory budget shared across the decoded ring buffer, in-flight
/// upload frame, retained current/history/redo frames, and async rewind (`64 MiB`).
pub(super) const RING_MAX_BYTES: usize = mib_to_usize_bytes(64);
const MAX_RING_FRAMES: usize = 8;
const MAX_HISTORY_FRAMES: usize = 4;

type ReadyCallback = Arc<dyn Fn(u64) + Send + Sync>;
type Shared = (Mutex<SharedState>, Condvar);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PlaybackState {
    Inactive,
    Playing,
    Paused,
    FinishedAtEnd,
}

/// Metadata retained for the frame currently displayed on the GPU.
///
/// For large frames (e.g. 4K at ~63 MiB) where retaining a CPU copy alongside
/// the next ring frame would exceed [`RING_MAX_BYTES`], only this lightweight
/// metadata is kept after upload while the raw pixel buffer is released.
#[derive(Clone, Copy, Debug)]
pub(super) struct CurrentFrameMeta {
    pub(super) index: u32,
    pub(super) delay: Duration,
    #[expect(dead_code)] // Preserved for diagnostics/parity checks alongside metadata.
    pub(super) source_peak_nits: f32,
}

impl CurrentFrameMeta {
    const fn from_frame(frame: &AnimationFrame) -> Self {
        Self {
            index: frame.index,
            delay: frame.delay,
            source_peak_nits: frame.source_peak_nits,
        }
    }
}

struct InFlightRelease {
    shared: Arc<Shared>,
    generation: u64,
    bytes: usize,
}

impl Drop for InFlightRelease {
    fn drop(&mut self) {
        let (mutex, wake) = self.shared.as_ref();
        let mut state = lock_unpoisoned(mutex);
        if state.generation == self.generation {
            state.in_flight_bytes = state.in_flight_bytes.saturating_sub(self.bytes);
            wake.notify_one();
        }
    }
}

/// One decoded frame leased to the UI thread for in-place GPU upload.
///
/// When the frame is too large to keep in `current_pixels` after upload, its
/// bytes remain charged to `SharedState::in_flight_bytes` until this lease is
/// dropped (immediately after GPU upload completes), preventing the worker from
/// transiently exceeding [`RING_MAX_BYTES`].
pub(super) struct UploadFrameLease {
    frame: Arc<AnimationFrame>,
    logical_dimensions: (u32, u32),
    _in_flight: Option<InFlightRelease>,
}

impl std::fmt::Debug for UploadFrameLease {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("UploadFrameLease")
            .field("index", &self.frame.index)
            .field("width", &self.frame.width)
            .field("height", &self.frame.height)
            .field("logical_dimensions", &self.logical_dimensions)
            .finish_non_exhaustive()
    }
}

impl UploadFrameLease {
    pub(super) const fn logical_dimensions(&self) -> (u32, u32) {
        self.logical_dimensions
    }
}

impl Deref for UploadFrameLease {
    type Target = AnimationFrame;

    fn deref(&self) -> &Self::Target {
        &self.frame
    }
}

/// The animation frame on screen, for copying it.
#[derive(Debug)]
pub(super) enum ShownFrame {
    /// No frame has been shown yet, or the image is not animated.
    None,
    Frame(Arc<AnimationFrame>),
    /// Only on the GPU, because the frame is too large to be kept, or because a
    /// seek needs the memory.
    Released,
}

/// Actions returned by [`AnimationController`] for `Application` to apply to
/// the GPU and info sidebar.
#[derive(Debug)]
pub(super) struct AnimationTick {
    /// Set once when an animated file is probed and needs read-only GPU target dimensions.
    pub(super) needs_gpu_target: Option<(u64, AnimationInfo)>,
    /// Set when a newly presented frame should be uploaded in-place to the GPU.
    pub(super) upload_frame: Option<UploadFrameLease>,
    /// Set when the `"Animation"` row in the info sidebar changed.
    pub(super) info_row_changed: bool,
    /// Current `"Animation"` row value (or `None` to remove it).
    pub(super) info_row: Option<String>,
}

impl AnimationTick {
    const EMPTY: Self = Self {
        needs_gpu_target: None,
        upload_frame: None,
        info_row_changed: false,
        info_row: None,
    };
}

enum AnimationSource {
    Key(ImageKey),
    #[cfg(test)]
    File(PathBuf),
    #[cfg(test)]
    Memory(Vec<u8>),
    #[cfg(test)]
    Custom(Box<dyn FnOnce() -> Option<(AnimationInfo, TestCustomStream)> + Send>),
}

#[cfg(test)]
struct TestCustomStream {
    frames: Vec<AnimationFrame>,
    index: usize,
    on_next_frame: Option<Box<dyn FnMut(usize) + Send>>,
}

#[cfg(test)]
impl TestCustomStream {
    fn new(frames: Vec<AnimationFrame>) -> Self {
        Self {
            frames,
            index: 0,
            on_next_frame: None,
        }
    }
}

struct ActiveJob {
    generation: u64,
    source: AnimationSource,
}

#[derive(Clone, Copy, Debug)]
struct SeekRequest {
    generation: u64,
    seq: u64,
    target_frame: u32,
    reset_loop_counter: bool,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum StreamEnd {
    #[default]
    Active,
    Eof,
    SingleFrame,
}

#[derive(Default)]
struct SharedState {
    generation: u64,
    /// Monotonic sequence bumped on every seek or session reset so stale EOFs
    /// and superseded backward seeks cannot overwrite newer work.
    seek_seq: u64,
    shutdown: bool,
    worker_sleeping: bool,
    job: Option<ActiveJob>,
    probed_info: Option<(u64, AnimationInfo)>,
    gpu_target: Option<(u64, u32, u32)>,
    seek_request: Option<SeekRequest>,
    ring: VecDeque<Arc<AnimationFrame>>,
    ring_bytes: usize,
    /// The frames right before the target of a seek (most recent at back). They
    /// become the history once the target, at the front of `ring`, is shown.
    seek_history: VecDeque<Arc<AnimationFrame>>,
    /// Bytes retained on the UI thread (`current_pixels + history + redo`) so
    /// the worker enforces one shared [`RING_MAX_BYTES`] budget.
    local_retained_bytes: usize,
    /// Bytes currently leased to the UI thread for an in-progress GPU upload
    /// of a non-retained large frame.
    in_flight_bytes: usize,
    end: StreamEnd,
    discovered_frame_count: Option<u32>,
}

impl SharedState {
    fn clear_session_data(&mut self) {
        self.seek_seq = self.seek_seq.wrapping_add(1);
        self.job = None;
        self.probed_info = None;
        self.gpu_target = None;
        self.seek_request = None;
        self.ring.clear();
        self.ring_bytes = 0;
        self.seek_history.clear();
        self.local_retained_bytes = 0;
        self.in_flight_bytes = 0;
        self.end = StreamEnd::Active;
        self.discovered_frame_count = None;
    }

    fn total_retained_bytes(&self) -> usize {
        self.ring_bytes
            .saturating_add(frames_bytes(&self.seek_history))
            .saturating_add(self.local_retained_bytes)
            .saturating_add(self.in_flight_bytes)
    }

    fn note_frame_count(&mut self, discovered: Option<u32>) {
        self.discovered_frame_count = discovered.or(self.discovered_frame_count);
    }

    /// Copies a discovered frame count to `known`. Returns whether the stream
    /// turned out to hold a single frame.
    fn sync_frame_count(&self, known: &mut Option<u32>) -> bool {
        *known = self.discovered_frame_count.or(*known);
        self.end == StreamEnd::SingleFrame || known.is_some_and(|count| count <= 1)
    }
}

/// What the ring holds for the UI thread.
enum RingPoll {
    SingleFrame,
    Frame(UploadFrameLease),
    Ended,
    /// Still decoding, or the window is hidden and the frame stays in the ring.
    Pending,
}

const fn can_retain_current_pixels(frame_bytes: usize) -> bool {
    frame_bytes.saturating_mul(2) <= RING_MAX_BYTES
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct VisibilityState {
    occluded: bool,
    minimized: bool,
    /// True after uploading a frame until `handle_redraw` actually presents it,
    /// so hidden/off-workspace Wayland windows stop waking and uploading.
    pending_present: bool,
}

impl VisibilityState {
    const fn is_suspended(self) -> bool {
        self.occluded || self.minimized || self.pending_present
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
enum StepWait {
    #[default]
    None,
    ForwardStep,
    Seek(u32),
}

impl StepWait {
    const fn is_waiting(self) -> bool {
        !matches!(self, Self::None)
    }

    const fn seek_target(self) -> Option<u32> {
        match self {
            Self::Seek(target) => Some(target),
            Self::None | Self::ForwardStep => None,
        }
    }
}

/// Coordinates one persistent `xl-view-animation` worker thread and owns
/// playback timing, loop state, and bounded frame history for the active image.
pub(super) struct AnimationController {
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
    generation: u64,
    seek_seq: u64,
    info: Option<AnimationInfo>,
    gpu_target_confirmed: bool,
    playback: PlaybackState,
    visibility: VisibilityState,
    next_frame_at: Option<Instant>,
    current_frame: Option<CurrentFrameMeta>,
    /// Retained pixel buffer for `current_frame` when `frame_bytes * 2 <= RING_MAX_BYTES`.
    current_pixels: Option<Arc<AnimationFrame>>,
    /// True when a manual step updated `current_pixels` while suspended and
    /// needs one GPU upload once visibility/presentation resumes.
    pending_upload_current: bool,
    /// Recently shown frames prior to `current_frame` (most recent at back).
    history: VecDeque<Arc<AnimationFrame>>,
    /// Frames stepped backward past `current_frame` (next frame at back).
    redo: VecDeque<Arc<AnimationFrame>>,
    step_wait: StepWait,
    discovered_frame_count: Option<u32>,
    last_info_row: Option<String>,
}

impl AnimationController {
    pub(super) fn spawn(
        limits: DecodeLimits,
        notify_ready: impl Fn(u64) + Send + Sync + 'static,
    ) -> Result<Self, io::Error> {
        let shared = Arc::new((Mutex::new(SharedState::default()), Condvar::new()));
        let worker_shared = Arc::clone(&shared);
        let callback: ReadyCallback = Arc::new(notify_ready);
        let worker = std::thread::Builder::new()
            .name("xl-view-animation".to_owned())
            .spawn(move || run_worker(&worker_shared, limits, &callback))?;
        Ok(Self {
            shared,
            worker: Some(worker),
            generation: 0,
            seek_seq: 0,
            info: None,
            gpu_target_confirmed: false,
            playback: PlaybackState::Inactive,
            visibility: VisibilityState::default(),
            next_frame_at: None,
            current_frame: None,
            current_pixels: None,
            pending_upload_current: false,
            history: VecDeque::new(),
            redo: VecDeque::new(),
            step_wait: StepWait::None,
            discovered_frame_count: None,
            last_info_row: None,
        })
    }

    /// Starts probing an installed image for animation using the format already
    /// detected during static decoding. Only known static formats skip the
    /// worker, since an evicted hint may have described a misnamed animation.
    /// Carry [`ImageKey`] into the worker so a replaced file cannot overwrite
    /// the installed static image.
    pub(super) fn start_for_image(&mut self, key: &ImageKey) {
        self.stop();
        if !can_image_animate(key) {
            return;
        }
        self.start_source(AnimationSource::Key(key.clone()));
    }

    #[cfg(test)]
    pub(super) fn start_for_path(&mut self, path: &Path) {
        self.stop();
        self.start_source(AnimationSource::File(path.to_path_buf()));
    }

    #[cfg(test)]
    pub(super) fn start_for_memory(&mut self, bytes: Vec<u8>) {
        self.stop();
        self.start_source(AnimationSource::Memory(bytes));
    }

    #[cfg(test)]
    fn start_for_custom(
        &mut self,
        factory: impl FnOnce() -> Option<(AnimationInfo, TestCustomStream)> + Send + 'static,
    ) {
        self.stop();
        self.start_source(AnimationSource::Custom(Box::new(factory)));
    }

    fn start_source(&mut self, source: AnimationSource) {
        let (mutex, wake) = self.shared.as_ref();
        let mut state = lock_unpoisoned(mutex);
        state.generation = state.generation.wrapping_add(1);
        let generation = state.generation;
        state.clear_session_data();
        self.seek_seq = state.seek_seq;
        state.job = Some(ActiveJob { generation, source });
        self.generation = generation;
        wake.notify_one();
    }

    /// Immediately cancels the active animation, drops all buffered CPU frames,
    /// and resets playback state so rapid image navigation never leaks memory.
    pub(super) fn stop(&mut self) {
        let (mutex, wake) = self.shared.as_ref();
        {
            let mut state = lock_unpoisoned(mutex);
            state.generation = state.generation.wrapping_add(1);
            self.generation = state.generation;
            state.clear_session_data();
            self.seek_seq = state.seek_seq;
            wake.notify_one();
        }
        self.clear_local_state();
    }

    fn clear_local_state(&mut self) {
        self.info = None;
        self.gpu_target_confirmed = false;
        self.playback = PlaybackState::Inactive;
        self.visibility.pending_present = false;
        self.next_frame_at = None;
        self.current_frame = None;
        self.current_pixels = None;
        self.pending_upload_current = false;
        self.history.clear();
        self.redo.clear();
        self.step_wait = StepWait::None;
        self.discovered_frame_count = None;
        self.last_info_row = None;
    }

    /// Sends the read-only GPU upload target dimensions to the worker so it can
    /// decode and scale frames before any GPU texture swap occurs.
    pub(super) fn confirm_gpu_target(
        &mut self,
        generation: u64,
        target_width: u32,
        target_height: u32,
    ) {
        if generation != self.generation || self.info.is_none() {
            return;
        }
        let (mutex, wake) = self.shared.as_ref();
        let mut state = lock_unpoisoned(mutex);
        if state.generation != generation {
            return;
        }
        state.gpu_target = Some((generation, target_width, target_height));
        self.gpu_target_confirmed = true;
        self.playback = PlaybackState::Playing;
        wake.notify_one();
    }

    pub(super) const fn generation(&self) -> u64 {
        self.generation
    }

    pub(super) fn is_active(&self) -> bool {
        self.playback != PlaybackState::Inactive && self.info.is_some()
    }

    pub(super) fn shown_frame(&self) -> ShownFrame {
        match (&self.current_frame, &self.current_pixels) {
            (None, _) => ShownFrame::None,
            (Some(_), Some(frame)) => ShownFrame::Frame(Arc::clone(frame)),
            (Some(_), None) => ShownFrame::Released,
        }
    }

    pub(super) const fn is_pending_present(&self) -> bool {
        self.visibility.pending_present
    }

    pub(super) const fn is_hidden(&self) -> bool {
        self.visibility.occluded || self.visibility.minimized
    }

    pub(super) fn set_occluded(&mut self, occluded: bool, now: Instant) {
        if self.visibility.occluded == occluded {
            return;
        }
        self.visibility.occluded = occluded;
        self.sync_visibility_resume(now);
    }

    pub(super) fn set_minimized(&mut self, minimized: bool, now: Instant) {
        if self.visibility.minimized == minimized {
            return;
        }
        self.visibility.minimized = minimized;
        self.sync_visibility_resume(now);
    }

    /// Marks that an animated frame was uploaded and awaits compositor presentation.
    pub(super) fn mark_present_pending(&mut self) {
        if self.is_active() {
            self.visibility.pending_present = true;
        }
    }

    // A pending presentation suppresses the normal animation deadline. Cap
    // the delay, never the number of retries while the window is visible.
    pub(super) fn retry_after_timeout(&self, now: Instant, retries: &mut u8) -> Option<Instant> {
        if self.is_hidden() || !self.is_pending_present() {
            return None;
        }
        let delay = super::surface_timeout_retry_delay(*retries);
        *retries = retries.saturating_add(1);
        Some(now + delay)
    }

    /// Clears presentation gating once a frame has actually been presented,
    /// snapping stale deadlines so playback resumes smoothly.
    pub(super) fn note_presented(&mut self, now: Instant) {
        if !self.visibility.pending_present {
            return;
        }
        self.visibility.pending_present = false;
        if self.playback == PlaybackState::Playing
            && !self.is_suspended()
            && !self.step_wait.is_waiting()
            && let Some(frame) = self.current_frame
            && self.next_frame_at.is_some_and(|deadline| deadline <= now)
        {
            self.next_frame_at = Some(now + frame.delay);
        }
    }

    fn is_suspended(&self) -> bool {
        self.visibility.is_suspended()
    }

    fn sync_visibility_resume(&mut self, now: Instant) {
        if self.visibility.occluded || self.visibility.minimized {
            self.next_frame_at = None;
        } else if self.playback == PlaybackState::Playing
            && !self.visibility.pending_present
            && !self.step_wait.is_waiting()
            && let Some(frame) = self.current_frame
        {
            self.next_frame_at = Some(now + frame.delay);
        }
    }

    /// Next wakeup deadline for `ControlFlow::WaitUntil`, or `None` when idle,
    /// paused, finished, occluded, minimized, waiting for presentation, or
    /// waiting passively on worker I/O / async seek.
    pub(super) fn deadline(&self) -> Option<Instant> {
        if self.playback != PlaybackState::Playing
            || self.is_suspended()
            || self.step_wait.is_waiting()
            || self.current_frame.is_none()
        {
            return None;
        }
        self.next_frame_at
    }

    /// Toggles play/pause on `Space`. Restarts from frame 0 if stopped at the
    /// end of a finite loop. Returns an [`AnimationTick`] for UI updates.
    pub(super) fn toggle_playback(&mut self, now: Instant) -> AnimationTick {
        if !self.is_active() {
            return AnimationTick::EMPTY;
        }
        match self.playback {
            PlaybackState::Inactive => return AnimationTick::EMPTY,
            PlaybackState::Playing => {
                self.playback = PlaybackState::Paused;
                self.next_frame_at = None;
            }
            PlaybackState::Paused => {
                self.playback = PlaybackState::Playing;
                if !self.is_suspended()
                    && !self.step_wait.is_waiting()
                    && let Some(frame) = self.current_frame
                {
                    self.next_frame_at = Some(now + frame.delay);
                }
            }
            PlaybackState::FinishedAtEnd => {
                self.playback = PlaybackState::Playing;
                self.next_frame_at = None;
                self.request_async_seek(0, true);
            }
        }
        self.build_tick(None)
    }

    /// Steps one frame forward (`.`), pausing playback if currently playing.
    pub(super) fn step_forward(&mut self) -> AnimationTick {
        if !self.is_active() {
            return AnimationTick::EMPTY;
        }
        self.playback = PlaybackState::Paused;
        self.next_frame_at = None;

        // If an async rewind/seek is already in flight, resolve forward
        // stepping relative to its target and supersede the obsolete seek.
        if let Some(pending_target) = self.step_wait.seek_target() {
            let next_target = pending_target.saturating_add(1);
            let wraps = self
                .total_frames()
                .is_some_and(|total| total > 0 && next_target >= total);
            self.request_async_seek(if wraps { 0 } else { next_target }, false);
            return self.build_tick(None);
        }

        self.step_wait = StepWait::None;

        if let Some(frame) = self.redo.pop_back() {
            self.commit_frame(&frame);
            return self.show_retained_current();
        }

        self.pending_upload_current = false;
        match self.poll_ring() {
            RingPoll::SingleFrame => self.deactivate_single_frame(),
            RingPoll::Frame(lease) => {
                self.commit_frame(&lease.frame);
                self.build_tick(Some(lease))
            }
            RingPoll::Ended => {
                // Wrap cleanly back to frame 0 when manually stepping past the end.
                self.request_async_seek(0, true);
                self.build_tick(None)
            }
            RingPoll::Pending => {
                // Wait asynchronously for the worker to deliver the next frame.
                self.step_wait = StepWait::ForwardStep;
                self.build_tick(None)
            }
        }
    }

    /// Steps one frame backward (`,`), pausing playback if currently playing.
    /// Uses the local bounded history window when available; otherwise issues a
    /// cancellable asynchronous rewind on the worker thread.
    pub(super) fn step_backward(&mut self) -> AnimationTick {
        if !self.is_active() {
            return AnimationTick::EMPTY;
        }
        self.playback = PlaybackState::Paused;
        self.next_frame_at = None;

        let Some(current) = self.current_frame else {
            return AnimationTick::EMPTY;
        };

        // A step forward that still waits for its frame is only taken back. The
        // step may have replaced the upload of the current frame, so repeat it.
        if self.step_wait == StepWait::ForwardStep {
            self.step_wait = StepWait::None;
            return self.show_retained_current();
        }

        // Fast path: previous frame is already in the bounded recent-history window.
        if let Some(previous) = self.history.pop_back() {
            if let Some(current_px) = self.current_pixels.take() {
                let budget = self.history_redo_budget(current_px.memory_bytes());
                retain_frame(&mut self.redo, &mut self.history, current_px, budget);
            }
            self.current_frame = Some(CurrentFrameMeta::from_frame(&previous));
            self.current_pixels = Some(previous);
            self.step_wait = StepWait::None;
            self.sync_local_retained_bytes();
            return self.show_retained_current();
        }

        // Compute target index (wrapping from frame 0 to last frame if count known).
        let base_index = self.step_wait.seek_target().unwrap_or(current.index);
        let target = if base_index > 0 {
            base_index - 1
        } else if let Some(total) = self.total_frames().filter(|&count| count > 1) {
            total - 1
        } else {
            return self.build_tick(None);
        };

        // Asynchronous cancellable rewind on the worker thread.
        self.request_async_seek(target, false);
        self.build_tick(None)
    }

    /// Polls probe results, worker-delivered step/seek frames, and due
    /// scheduled frame advances. Called from `about_to_wait` and on
    /// `UserEvent::AnimationReady`.
    pub(super) fn poll(&mut self, now: Instant) -> AnimationTick {
        // 1. Check if a new animation probe completed and needs GPU target dims.
        if self.info.is_none() {
            let probed = {
                let (mutex, _) = self.shared.as_ref();
                let mut state = lock_unpoisoned(mutex);
                if state.generation == self.generation {
                    state.probed_info.take()
                } else {
                    None
                }
            };
            if let Some((generation, info)) = probed {
                self.info = Some(info);
                self.discovered_frame_count = info.frame_count;
                return AnimationTick {
                    needs_gpu_target: Some((generation, info)),
                    ..AnimationTick::EMPTY
                };
            }
            return AnimationTick::EMPTY;
        }

        if !self.gpu_target_confirmed {
            return AnimationTick::EMPTY;
        }

        // Sync single-frame guard and discovered frame count from worker.
        let single_frame = {
            let (mutex, _) = self.shared.as_ref();
            let state = lock_unpoisoned(mutex);
            if state.generation != self.generation {
                return AnimationTick::EMPTY;
            }
            state.sync_frame_count(&mut self.discovered_frame_count)
        };
        if single_frame {
            return self.deactivate_single_frame();
        }

        if self.pending_upload_current {
            if self.is_suspended() {
                return self.build_tick(None);
            }
            self.pending_upload_current = false;
            if let Some(lease) = self.lease_retained_current() {
                return self.build_tick(Some(lease));
            }
        }

        if self.current_frame.is_none() || self.step_wait.is_waiting() {
            return self.poll_initial_or_step(now);
        }
        self.poll_scheduled_advance(now)
    }

    fn poll_initial_or_step(&mut self, now: Instant) -> AnimationTick {
        match self.poll_ring() {
            RingPoll::SingleFrame => self.deactivate_single_frame(),
            RingPoll::Frame(lease) => {
                self.step_wait = StepWait::None;
                self.commit_frame(&lease.frame);
                if self.playback == PlaybackState::Playing {
                    self.next_frame_at = Some(now + lease.delay);
                }
                // Frame 0 always uploads so `gpu.present_animation_frame` performs
                // the atomic single-texture activation without blank flashes.
                self.build_tick(Some(lease))
            }
            RingPoll::Ended => {
                // Clear pending step/seek unconditionally (even while Paused) so
                // subsequent `,` presses never decrement from a stale target.
                self.step_wait = StepWait::None;
                if self.playback == PlaybackState::Playing {
                    self.playback = PlaybackState::FinishedAtEnd;
                    self.next_frame_at = None;
                }
                self.build_tick(None)
            }
            RingPoll::Pending => self.build_tick(None),
        }
    }

    fn poll_scheduled_advance(&mut self, now: Instant) -> AnimationTick {
        if self.playback != PlaybackState::Playing || self.is_suspended() {
            return self.build_tick(None);
        }
        let due = self.next_frame_at.is_none_or(|deadline| now >= deadline);
        if !due {
            return self.build_tick(None);
        }
        let scheduled = self.next_frame_at.unwrap_or(now);

        if let Some(frame) = self.redo.pop_back() {
            self.next_frame_at = Some(next_frame_deadline(scheduled, now, frame.delay));
            self.commit_frame(&frame);
            return self.show_retained_current();
        }

        match self.poll_ring() {
            RingPoll::SingleFrame => self.deactivate_single_frame(),
            RingPoll::Frame(lease) => {
                self.next_frame_at = Some(next_frame_deadline(scheduled, now, lease.delay));
                self.commit_frame(&lease.frame);
                self.build_tick(Some(lease))
            }
            RingPoll::Ended => {
                self.playback = PlaybackState::FinishedAtEnd;
                self.next_frame_at = None;
                self.build_tick(None)
            }
            RingPoll::Pending => {
                // Frame still decoding on worker; wake passively via UserEvent.
                self.next_frame_at = None;
                self.build_tick(None)
            }
        }
    }

    pub(super) fn shutdown(&mut self) {
        let (mutex, wake) = self.shared.as_ref();
        {
            let mut state = lock_unpoisoned(mutex);
            state.shutdown = true;
            state.generation = state.generation.wrapping_add(1);
            state.clear_session_data();
            wake.notify_one();
        }
        self.clear_local_state();
        if let Some(worker) = self.worker.take()
            && worker.is_finished()
            && let Err(payload) = worker.join()
        {
            tracing::error!(
                panic = panic_payload_message(payload.as_ref()),
                "animation worker panicked"
            );
        }
    }

    fn request_async_seek(&mut self, target_frame: u32, reset_loop_counter: bool) {
        self.pending_upload_current = false;
        self.step_wait = StepWait::Seek(target_frame);
        self.history.clear();
        self.redo.clear();
        // Drop retained pixel buffer while keeping `current_frame` metadata so
        // async rewind has the full 64 MiB shared CPU cap available.
        self.current_pixels = None;
        let (mutex, wake) = self.shared.as_ref();
        let mut state = lock_unpoisoned(mutex);
        if state.generation != self.generation {
            return;
        }
        state.seek_seq = state.seek_seq.wrapping_add(1);
        let seq = state.seek_seq;
        self.seek_seq = seq;
        state.ring.clear();
        state.ring_bytes = 0;
        state.seek_history.clear();
        state.local_retained_bytes = 0;
        state.end = StreamEnd::Active;
        state.seek_request = Some(SeekRequest {
            generation: self.generation,
            seq,
            target_frame,
            reset_loop_counter,
        });
        wake.notify_one();
    }

    /// Takes the next frame out of the ring, unless the window is hidden.
    fn poll_ring(&mut self) -> RingPoll {
        let suspended = self.is_suspended();
        let (mutex, _) = self.shared.as_ref();
        let mut state = lock_unpoisoned(mutex);
        if state.generation != self.generation {
            return RingPoll::Pending;
        }
        if state.sync_frame_count(&mut self.discovered_frame_count) {
            return RingPoll::SingleFrame;
        }
        if state.seek_seq != self.seek_seq {
            return RingPoll::Pending;
        }
        let next = if suspended {
            None
        } else {
            state.ring.pop_front()
        };
        let Some(frame) = next else {
            let ended = state.ring.is_empty()
                && state.end == StreamEnd::Eof
                && state.seek_request.is_none();
            return if ended {
                RingPoll::Ended
            } else {
                RingPoll::Pending
            };
        };
        let bytes = frame.memory_bytes();
        // Atomically transfer ownership of the popped frame's bytes from
        // `ring_bytes` before releasing the mutex, preventing the worker
        // from admitting an over-budget decode in the handoff window.
        state.ring_bytes = state.ring_bytes.saturating_sub(bytes);
        let in_flight = if can_retain_current_pixels(bytes) {
            state.local_retained_bytes = state
                .local_retained_bytes
                .saturating_add(bytes)
                .saturating_add(frames_bytes(&state.seek_history));
            // Requesting the seek cleared the history.
            self.history.extend(state.seek_history.drain(..));
            None
        } else {
            state.in_flight_bytes = state.in_flight_bytes.saturating_add(bytes);
            Some(InFlightRelease {
                shared: Arc::clone(&self.shared),
                generation: self.generation,
                bytes,
            })
        };
        RingPoll::Frame(UploadFrameLease {
            logical_dimensions: self.logical_dimensions(&frame),
            frame,
            _in_flight: in_flight,
        })
    }

    fn logical_dimensions(&self, fallback: &AnimationFrame) -> (u32, u32) {
        self.info.map_or((fallback.width, fallback.height), |info| {
            (info.source_width, info.source_height)
        })
    }

    fn lease_retained_current(&self) -> Option<UploadFrameLease> {
        let frame = self.current_pixels.as_ref()?;
        Some(UploadFrameLease {
            logical_dimensions: self.logical_dimensions(frame),
            frame: Arc::clone(frame),
            _in_flight: None,
        })
    }

    /// Uploads the retained current frame, or once the window is shown again.
    fn show_retained_current(&mut self) -> AnimationTick {
        self.pending_upload_current = self.is_suspended();
        let lease = if self.pending_upload_current {
            None
        } else {
            self.lease_retained_current()
        };
        self.build_tick(lease)
    }

    /// Makes `frame` the current one and moves the previous one to the history.
    fn commit_frame(&mut self, frame: &Arc<AnimationFrame>) {
        self.current_frame = Some(CurrentFrameMeta::from_frame(frame));
        if can_retain_current_pixels(frame.memory_bytes()) {
            if let Some(previous) = self.current_pixels.replace(Arc::clone(frame)) {
                let bytes = previous.memory_bytes();
                let mut budget = self.history_redo_budget(bytes);
                // Uneven decode times make playback stutter with a single frame
                // decoded ahead, so leave room for a second one if that still
                // allows a history. Frames to redo must not make way for it,
                // because playback would skip them.
                if self.playback == PlaybackState::Playing
                    && self.redo.is_empty()
                    && budget / 2 >= bytes
                {
                    budget -= bytes;
                }
                retain_frame(&mut self.history, &mut self.redo, previous, budget);
            }
        } else {
            // Large frame (e.g. 4K ~63 MiB): keep metadata only after upload so
            // the worker can pre-decode the next frame within the 64 MiB cap.
            self.current_pixels = None;
            self.history.clear();
            self.redo.clear();
        }
        self.sync_local_retained_bytes();
    }

    fn history_redo_budget(&self, incoming_bytes: usize) -> usize {
        let current_bytes = self
            .current_pixels
            .as_ref()
            .map_or(0, |frame| frame.memory_bytes());
        // Reserve space for `current_pixels` plus at least 1 pre-decoded ring
        // frame so `current + history + redo + ring` stays within `RING_MAX_BYTES`.
        RING_MAX_BYTES
            .saturating_sub(current_bytes)
            .saturating_sub(incoming_bytes)
    }

    fn local_retained_bytes(&self) -> usize {
        let current_bytes = self
            .current_pixels
            .as_ref()
            .map_or(0, |frame| frame.memory_bytes());
        current_bytes
            .saturating_add(frames_bytes(&self.history))
            .saturating_add(frames_bytes(&self.redo))
    }

    fn sync_local_retained_bytes(&self) {
        let retained = self.local_retained_bytes();
        let (mutex, wake) = self.shared.as_ref();
        let mut state = lock_unpoisoned(mutex);
        if state.generation == self.generation {
            let decreased = retained < state.local_retained_bytes;
            state.local_retained_bytes = retained;
            if decreased {
                wake.notify_one();
            }
        }
    }

    fn deactivate_single_frame(&mut self) -> AnimationTick {
        self.clear_local_state();
        AnimationTick {
            info_row_changed: true,
            ..AnimationTick::EMPTY
        }
    }

    fn total_frames(&self) -> Option<u32> {
        self.discovered_frame_count
            .or_else(|| self.info.and_then(|info| info.frame_count))
    }

    fn format_info_row(&self) -> Option<String> {
        if !self.is_active() {
            return None;
        }
        let frame = self.current_frame.as_ref()?;
        let frame_num = frame.index.saturating_add(1);
        let delay_ms = frame.delay.as_millis();
        let state_label = match self.playback {
            PlaybackState::Inactive => return None,
            PlaybackState::Playing => "Playing",
            PlaybackState::Paused => "Paused",
            PlaybackState::FinishedAtEnd => "Finished",
        };
        let text = match self.total_frames() {
            Some(total) => format!("Frame {frame_num} / {total} ({delay_ms} ms) · {state_label}"),
            None => format!("Frame {frame_num} ({delay_ms} ms) · {state_label}"),
        };
        Some(text)
    }

    fn build_tick(&mut self, upload_frame: Option<UploadFrameLease>) -> AnimationTick {
        let info_row = self.format_info_row();
        let info_row_changed = info_row != self.last_info_row;
        if info_row_changed {
            self.last_info_row.clone_from(&info_row);
        }
        AnimationTick {
            needs_gpu_target: None,
            upload_frame,
            info_row_changed,
            info_row,
        }
    }

    #[cfg(test)]
    pub(super) fn playback_state(&self) -> PlaybackState {
        self.playback
    }

    #[cfg(test)]
    pub(super) fn current_frame(&self) -> Option<CurrentFrameMeta> {
        self.current_frame
    }

    #[cfg(test)]
    pub(super) fn ring_bytes(&self) -> usize {
        let (mutex, _) = self.shared.as_ref();
        lock_unpoisoned(mutex).ring_bytes
    }

    #[cfg(test)]
    pub(super) fn total_retained_bytes(&self) -> usize {
        let (mutex, _) = self.shared.as_ref();
        lock_unpoisoned(mutex).total_retained_bytes()
    }

    #[cfg(test)]
    pub(super) fn is_worker_sleeping(&self) -> bool {
        let (mutex, _) = self.shared.as_ref();
        let state = lock_unpoisoned(mutex);
        state.worker_sleeping && state.job.is_none()
    }

    #[cfg(test)]
    pub(super) fn is_waiting_for_step(&self) -> bool {
        self.step_wait.is_waiting()
    }
}

impl Drop for AnimationController {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn frames_bytes(frames: &VecDeque<Arc<AnimationFrame>>) -> usize {
    frames.iter().map(|frame| frame.memory_bytes()).sum()
}

/// Adds `frame` to the history or redo frames `kept`. Drops the frames farthest
/// from the current one, first of `kept`, then of `other`, until all fit into
/// `budget`. A frame that never fits leaves `kept` empty rather than with a gap.
fn retain_frame(
    kept: &mut VecDeque<Arc<AnimationFrame>>,
    other: &mut VecDeque<Arc<AnimationFrame>>,
    frame: Arc<AnimationFrame>,
    budget: usize,
) {
    let bytes = frame.memory_bytes();
    if bytes > budget {
        kept.clear();
        return;
    }
    while kept.len() >= MAX_HISTORY_FRAMES
        || frames_bytes(kept)
            .saturating_add(frames_bytes(other))
            .saturating_add(bytes)
            > budget
    {
        if kept.pop_front().is_none() {
            other.pop_front();
        }
    }
    kept.push_back(frame);
}

/// How many frames right before the target of a seek fit into `RING_MAX_BYTES`
/// besides the target and one frame decoded ahead. [`retain_frame`] keeps as
/// many while stepping.
fn seek_history_frames(frame_bytes: usize) -> u32 {
    let fitting = (RING_MAX_BYTES / frame_bytes.max(1)).saturating_sub(2);
    u32::try_from(fitting.min(MAX_HISTORY_FRAMES)).unwrap_or(0)
}

/// Computes the bounded ahead-of-playback frame capacity for `frame_bytes`
/// under `max_bytes`. Returns `0` when a single frame exceeds `max_bytes`,
/// `1` when one frame fits (e.g. 4K at ~63 MiB under 64 MiB), and caps at `8`
/// frames for small animations.
pub(super) fn ring_frame_capacity(frame_bytes: usize, max_bytes: usize) -> usize {
    if frame_bytes == 0 {
        return MAX_RING_FRAMES;
    }
    if frame_bytes > max_bytes {
        return 0;
    }
    (max_bytes / frame_bytes).clamp(1, MAX_RING_FRAMES)
}

/// Drift-free deadline stepping: advances from `scheduled` by `delay` unless
/// playback fell behind `now`, in which case it snaps to `now + delay` to avoid
/// bursting frames.
pub(super) fn next_frame_deadline(scheduled: Instant, now: Instant, delay: Duration) -> Instant {
    let candidate = scheduled + delay;
    if candidate <= now {
        now + delay
    } else {
        candidate
    }
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn wait_unpoisoned<'a, T>(wake: &Condvar, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
    wake.wait(guard)
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The error of a codec call that panicked. The panic hook logs the panic.
fn crash_error() -> DecodeError {
    DecodeError::Decoder("the decoder crashed".into())
}

/// INVARIANT: a panic in a codec must not end the only animation thread, so
/// every call into one is caught
/// (`a_panicking_codec_fails_only_its_own_animation`).
enum WorkerStream {
    Real(Box<AnimationStream>),
    /// A codec call panicked, which may have left the codec in any state. It is
    /// dropped, and every further call fails, so that seeks still get an answer.
    Crashed,
    #[cfg(test)]
    Custom(TestCustomStream),
}

impl WorkerStream {
    fn catch_crash<T>(
        &mut self,
        call: impl FnOnce(&mut Self) -> Result<T, DecodeError>,
    ) -> Result<T, DecodeError> {
        panic::catch_unwind(AssertUnwindSafe(|| call(self))).unwrap_or_else(|_| {
            let crashed = std::mem::replace(self, Self::Crashed);
            // Dropping a broken codec may panic as well.
            let _ = panic::catch_unwind(AssertUnwindSafe(|| drop(crashed)));
            Err(crash_error())
        })
    }

    fn set_target_dimensions(&mut self, width: u32, height: u32) {
        match self {
            Self::Real(stream) => stream.set_target_dimensions(width, height),
            Self::Crashed => {}
            #[cfg(test)]
            Self::Custom(_) => {}
        }
    }

    fn next_frame(&mut self) -> Result<Option<AnimationFrame>, DecodeError> {
        self.catch_crash(|stream| match stream {
            Self::Real(stream) => stream.next_frame(),
            Self::Crashed => Err(crash_error()),
            #[cfg(test)]
            Self::Custom(stream) => {
                if let Some(hook) = stream.on_next_frame.as_mut() {
                    hook(stream.index);
                }
                let frame = stream.frames.get(stream.index).cloned();
                if frame.is_some() {
                    stream.index += 1;
                }
                Ok(frame)
            }
        })
    }

    fn rewind(&mut self) -> Result<(), DecodeError> {
        self.catch_crash(|stream| match stream {
            Self::Real(stream) => stream.rewind(),
            Self::Crashed => Err(crash_error()),
            #[cfg(test)]
            Self::Custom(stream) => {
                stream.index = 0;
                Ok(())
            }
        })
    }

    fn discovered_frame_count(&self) -> Option<u32> {
        match self {
            Self::Real(stream) => stream.discovered_frame_count(),
            // The shared state keeps a count that was found before.
            Self::Crashed => None,
            #[cfg(test)]
            Self::Custom(stream) => u32::try_from(stream.frames.len()).ok(),
        }
    }
}

fn run_worker(shared: &Shared, limits: DecodeLimits, notify_ready: &ReadyCallback) {
    loop {
        let Some((generation, source)) = wait_for_job(shared) else {
            return;
        };

        let opened = panic::catch_unwind(AssertUnwindSafe(|| match source {
            AnimationSource::Key(key) => AnimationStream::open_for_key(&key, limits)
                .map(|opt| opt.map(|s| (s.info(), WorkerStream::Real(Box::new(s))))),
            #[cfg(test)]
            AnimationSource::File(path) => AnimationStream::open_file(&path, limits)
                .map(|opt| opt.map(|s| (s.info(), WorkerStream::Real(Box::new(s))))),
            #[cfg(test)]
            AnimationSource::Memory(bytes) => AnimationStream::open_memory(bytes, limits)
                .map(|opt| opt.map(|s| (s.info(), WorkerStream::Real(Box::new(s))))),
            #[cfg(test)]
            AnimationSource::Custom(factory) => {
                Ok(factory().map(|(info, s)| (info, WorkerStream::Custom(s))))
            }
        }))
        .unwrap_or_else(|_| Err(crash_error()));

        let (info, mut stream) = match opened {
            Ok(Some(pair)) => pair,
            Ok(None) => continue,
            Err(error) => {
                tracing::debug!(%error, "animation stream probe failed; keeping static image");
                continue;
            }
        };

        let published = {
            let (mutex, _) = shared;
            let mut state = lock_unpoisoned(mutex);
            if state.shutdown || state.generation != generation {
                false
            } else {
                state.probed_info = Some((generation, info));
                true
            }
        };
        if !published {
            continue;
        }
        notify_ready(generation);

        let Some((target_w, target_h)) = wait_for_gpu_target(shared, generation) else {
            continue;
        };
        stream.set_target_dimensions(target_w, target_h);

        let frame_bytes = usize::try_from(target_w)
            .ok()
            .and_then(|w| {
                usize::try_from(target_h)
                    .ok()
                    .and_then(|h| w.checked_mul(h))
            })
            .and_then(|px| px.checked_mul(CANONICAL_BYTES_PER_PIXEL))
            .unwrap_or(usize::MAX);
        let ring_cap = ring_frame_capacity(frame_bytes, RING_MAX_BYTES);

        stream_animation_loop(
            shared,
            generation,
            &mut stream,
            info.loop_policy,
            ring_cap,
            frame_bytes,
            notify_ready,
        );
    }
}

fn wait_for_job(shared: &Shared) -> Option<(u64, AnimationSource)> {
    let (mutex, wake) = shared;
    let mut state = lock_unpoisoned(mutex);
    loop {
        if state.shutdown {
            state.worker_sleeping = false;
            return None;
        }
        if let Some(job) = state.job.take() {
            state.worker_sleeping = false;
            return Some((job.generation, job.source));
        }
        state.worker_sleeping = true;
        state = wait_unpoisoned(wake, state);
    }
}

fn wait_for_gpu_target(shared: &Shared, generation: u64) -> Option<(u32, u32)> {
    let (mutex, wake) = shared;
    let mut state = lock_unpoisoned(mutex);
    loop {
        if state.shutdown || state.generation != generation {
            return None;
        }
        if let Some((target_gen, width, height)) = state.gpu_target
            && target_gen == generation
        {
            state.gpu_target = None;
            return Some((width, height));
        }
        state = wait_unpoisoned(wake, state);
    }
}

enum WorkerStep {
    Stop,
    DecodeNext { seq: u64 },
    Seek(SeekRequest),
}

fn wait_for_stream_slot(
    shared: &Shared,
    generation: u64,
    ring_cap: usize,
    frame_bytes: usize,
) -> WorkerStep {
    let (mutex, wake) = shared;
    let mut state = lock_unpoisoned(mutex);
    loop {
        if state.shutdown || state.generation != generation {
            return WorkerStep::Stop;
        }
        if let Some(req) = state.seek_request.take()
            && req.generation == generation
            && req.seq == state.seek_seq
        {
            return WorkerStep::Seek(req);
        }
        let total_retained = state.total_retained_bytes();
        // Enforce `RING_MAX_BYTES` strictly across `ring + local_retained + in_flight`
        // with no empty-ring exemption.
        let over_budget = total_retained.saturating_add(frame_bytes) > RING_MAX_BYTES;
        let ring_full = ring_cap == 0 || state.ring.len() >= ring_cap || over_budget;
        if !ring_full && state.end == StreamEnd::Active {
            return WorkerStep::DecodeNext {
                seq: state.seek_seq,
            };
        }
        state = wait_unpoisoned(wake, state);
    }
}

fn stream_animation_loop(
    shared: &Shared,
    generation: u64,
    stream: &mut WorkerStream,
    loop_policy: LoopPolicy,
    ring_cap: usize,
    frame_bytes: usize,
    notify_ready: &ReadyCallback,
) {
    let mut completed_plays: u32 = 0;
    // The frame `stream` decodes next, or `None` if it must be rewound first.
    let mut position = Some(0_u32);

    loop {
        let work_seq = match wait_for_stream_slot(shared, generation, ring_cap, frame_bytes) {
            WorkerStep::Stop => return,
            WorkerStep::Seek(req) => {
                if req.reset_loop_counter {
                    completed_plays = 0;
                }
                if !perform_cancellable_seek(
                    shared,
                    generation,
                    req.seq,
                    stream,
                    &mut position,
                    req.target_frame,
                    notify_ready,
                ) {
                    return;
                }
                continue;
            }
            WorkerStep::DecodeNext { seq } => seq,
        };

        match stream.next_frame() {
            Ok(Some(frame)) => {
                position = position.map(|index| index.saturating_add(1));
                if !publish_decoded_frame(
                    shared,
                    generation,
                    work_seq,
                    frame,
                    stream.discovered_frame_count(),
                    notify_ready,
                ) {
                    return;
                }
            }
            Ok(None) => {
                let discovered = stream.discovered_frame_count();
                let frames_in_pass = position.take().unwrap_or(0);
                if frames_in_pass == 0 || discovered.is_some_and(|count| count <= 1) {
                    end_stream(
                        shared,
                        generation,
                        work_seq,
                        StreamEnd::SingleFrame,
                        discovered.or(Some(frames_in_pass)),
                        notify_ready,
                    );
                    return;
                }
                completed_plays = completed_plays.saturating_add(1);
                let should_loop = match loop_policy {
                    LoopPolicy::Infinite => true,
                    LoopPolicy::TotalPlays(max_plays) => completed_plays < max_plays.max(1),
                };
                if should_loop {
                    match stream.rewind() {
                        Ok(()) => {
                            position = Some(0);
                            let (mutex, _) = shared;
                            let mut state = lock_unpoisoned(mutex);
                            if !state.shutdown && state.generation == generation {
                                state.note_frame_count(discovered);
                            }
                            continue;
                        }
                        Err(error) => {
                            tracing::warn!(%error, "failed to rewind animation stream");
                        }
                    }
                }
                end_stream(
                    shared,
                    generation,
                    work_seq,
                    StreamEnd::Eof,
                    discovered,
                    notify_ready,
                );
            }
            Err(error) => {
                tracing::warn!(%error, "animation frame decode failed; pausing animation");
                position = None;
                end_stream(
                    shared,
                    generation,
                    work_seq,
                    StreamEnd::Eof,
                    stream.discovered_frame_count(),
                    notify_ready,
                );
            }
        }
    }
}

/// Returns `false` when the generation was canceled or terminated on a 1-frame stream.
fn publish_decoded_frame(
    shared: &Shared,
    generation: u64,
    work_seq: u64,
    frame: AnimationFrame,
    discovered: Option<u32>,
    notify_ready: &ReadyCallback,
) -> bool {
    let single_frame = discovered.is_some_and(|count| count <= 1);
    let frame = Arc::new(frame);
    let actual_bytes = frame.memory_bytes();
    if !single_frame && actual_bytes > RING_MAX_BYTES {
        tracing::warn!(
            actual_bytes,
            limit = RING_MAX_BYTES,
            "decoded animation frame exceeds shared CPU cap; pausing animation"
        );
        end_stream(
            shared,
            generation,
            work_seq,
            StreamEnd::Eof,
            discovered,
            notify_ready,
        );
        return false;
    }

    let (mutex, wake) = shared;
    let pushed = {
        let mut state = lock_unpoisoned(mutex);
        loop {
            if state.shutdown || state.generation != generation {
                return false;
            }
            if state.seek_seq != work_seq || state.seek_request.is_some() {
                break false;
            }
            if single_frame {
                state.note_frame_count(discovered);
                state.end = StreamEnd::SingleFrame;
                break true;
            }
            if state.total_retained_bytes().saturating_add(actual_bytes) <= RING_MAX_BYTES {
                state.note_frame_count(discovered);
                state.ring_bytes = state.ring_bytes.saturating_add(actual_bytes);
                state.ring.push_back(frame);
                break true;
            }
            state = wait_unpoisoned(wake, state);
        }
    };
    if pushed {
        notify_ready(generation);
    }
    !single_frame
}

/// Advances `stream` to `target_frame`, rewinding it only if it is already past
/// that frame, and checks for cancellation or a superseding seek sequence
/// between every frame so large animations never block navigation or rapid
/// stepping. Keeps the last frames before the target, so that stepping further
/// back does not seek for every frame. Returns `false` when the generation was
/// canceled.
fn perform_cancellable_seek(
    shared: &Shared,
    generation: u64,
    req_seq: u64,
    stream: &mut WorkerStream,
    position: &mut Option<u32>,
    target_frame: u32,
    notify_ready: &ReadyCallback,
) -> bool {
    let start = match position.take() {
        Some(index) if index <= target_frame => Ok(index),
        _ => stream.rewind().map(|()| 0),
    };
    let mut passed = None;
    match start {
        Ok(mut current) => loop {
            {
                let (mutex, _) = shared;
                let mut state = lock_unpoisoned(mutex);
                if state.shutdown || state.generation != generation {
                    return false;
                }
                if state.seek_seq != req_seq || state.seek_request.is_some() {
                    // The newer seek continues from here if it can.
                    *position = Some(current);
                    return true;
                }
                state.seek_history.extend(passed.take());
            }
            match stream.next_frame() {
                Ok(Some(frame)) => {
                    let index = current;
                    current = current.saturating_add(1);
                    if index == target_frame {
                        *position = Some(current);
                        return deliver_seek_frame(
                            shared,
                            generation,
                            req_seq,
                            frame,
                            stream.discovered_frame_count(),
                            notify_ready,
                        );
                    }
                    if target_frame - index <= seek_history_frames(frame.memory_bytes()) {
                        passed = Some(Arc::new(frame));
                    }
                }
                Ok(None) => break,
                Err(error) => {
                    tracing::warn!(%error, "animation seek decode failed");
                    break;
                }
            }
        },
        Err(error) => tracing::warn!(%error, "failed to rewind animation for seek"),
    }
    end_stream(
        shared,
        generation,
        req_seq,
        StreamEnd::Eof,
        stream.discovered_frame_count(),
        notify_ready,
    );
    true
}

/// Returns `false` when the generation was canceled.
fn deliver_seek_frame(
    shared: &Shared,
    generation: u64,
    req_seq: u64,
    frame: AnimationFrame,
    discovered: Option<u32>,
    notify_ready: &ReadyCallback,
) -> bool {
    let frame = Arc::new(frame);
    let bytes = frame.memory_bytes();
    if bytes > RING_MAX_BYTES {
        tracing::warn!(
            bytes,
            limit = RING_MAX_BYTES,
            "rewound animation frame exceeds shared CPU cap"
        );
        end_stream(
            shared,
            generation,
            req_seq,
            StreamEnd::Eof,
            discovered,
            notify_ready,
        );
        return true;
    }
    let (mutex, wake) = shared;
    let delivered = {
        let mut state = lock_unpoisoned(mutex);
        loop {
            if state.shutdown || state.generation != generation {
                return false;
            }
            if state.seek_seq != req_seq || state.seek_request.is_some() {
                break false;
            }
            // Clear any stale ring contents before checking the shared budget
            // (including any in-flight GPU upload lease).
            state.ring.clear();
            state.ring_bytes = 0;
            if state.total_retained_bytes().saturating_add(bytes) <= RING_MAX_BYTES {
                state.ring_bytes = bytes;
                state.ring.push_back(frame);
                state.end = StreamEnd::Active;
                break true;
            }
            // Frames of one size always fit. Never wait for memory held here.
            if state.seek_history.pop_front().is_some() {
                continue;
            }
            state = wait_unpoisoned(wake, state);
        }
    };
    if delivered {
        notify_ready(generation);
    }
    true
}

/// Marks the end of the stream and wakes the UI thread, unless the work was
/// canceled or superseded by a seek.
fn end_stream(
    shared: &Shared,
    generation: u64,
    work_seq: u64,
    end: StreamEnd,
    discovered: Option<u32>,
    notify_ready: &ReadyCallback,
) {
    let (mutex, _) = shared;
    let mut state = lock_unpoisoned(mutex);
    if !state.shutdown
        && state.generation == generation
        && state.seek_seq == work_seq
        && state.seek_request.is_none()
    {
        state.note_frame_count(discovered);
        state.end = end;
        if state.ring.is_empty() {
            // A seek that failed has no target its history could lead to.
            state.seek_history.clear();
        }
        drop(state);
        notify_ready(generation);
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;

    use gif::{DisposalMethod, Encoder as GifEncoder, Frame as GifFrame, Repeat};

    use super::*;
    use crate::test_utils::fixture_path;

    fn make_solid_gif(frame_count: u32, delay_cs: u16, repeat: Repeat) -> Vec<u8> {
        let mut out = Vec::new();
        {
            let mut encoder = GifEncoder::new(&mut out, 2, 2, &[]).unwrap();
            encoder.set_repeat(repeat).unwrap();
            for i in 0..frame_count {
                let r = u8::try_from((i * 37) % 256).unwrap();
                let g = u8::try_from((i * 73) % 256).unwrap();
                let b = u8::try_from((i * 19 + 40) % 256).unwrap();
                let palette = vec![r, g, b, 0, 0, 0];
                let mut frame = GifFrame::from_palette_pixels(2, 2, vec![0_u8; 4], palette, None);
                frame.delay = delay_cs;
                frame.dispose = DisposalMethod::Keep;
                encoder.write_frame(&frame).unwrap();
            }
        }
        out
    }

    fn wait_for_probe_and_confirm(
        controller: &mut AnimationController,
        rx: &mpsc::Receiver<u64>,
        now: Instant,
    ) -> AnimationInfo {
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            let tick = controller.poll(now);
            if let Some((generation, info)) = tick.needs_gpu_target {
                controller.confirm_gpu_target(generation, info.source_width, info.source_height);
                return info;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(
                !remaining.is_zero(),
                "timed out waiting for animation probe"
            );
            let _ = rx.recv_timeout(remaining.min(Duration::from_millis(50)));
        }
    }

    fn wait_until_condition(
        controller: &mut AnimationController,
        rx: &mpsc::Receiver<u64>,
        now: Instant,
        mut pred: impl FnMut(&AnimationController, &AnimationTick) -> bool,
    ) -> AnimationTick {
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            let tick = controller.poll(now);
            if pred(controller, &tick) {
                return tick;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(
                !remaining.is_zero(),
                "timed out waiting for animation state"
            );
            let _ = rx.recv_timeout(remaining.min(Duration::from_millis(50)));
        }
    }

    fn wait_for_worker_sleep(controller: &AnimationController) {
        let deadline = Instant::now() + Duration::from_secs(3);
        while !controller.is_worker_sleeping() {
            assert!(
                Instant::now() < deadline,
                "worker failed to return to sleeping idle state"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn drift_free_deadline_compensates_jitter_and_snaps_after_stall() {
        let base = Instant::now();
        let delay = Duration::from_millis(40);
        assert_eq!(
            next_frame_deadline(base, base + Duration::from_millis(3), delay),
            base + delay
        );
        let late = base + Duration::from_millis(200);
        assert_eq!(next_frame_deadline(base, late, delay), late + delay);
    }

    #[test]
    fn ring_capacity_enforces_byte_cap_including_4k_and_8k() {
        // Tiny frame -> capped at 8 frames.
        assert_eq!(ring_frame_capacity(1_024, RING_MAX_BYTES), 8);
        // 16 MiB frame under 64 MiB cap -> 4 frames.
        assert_eq!(
            ring_frame_capacity(mib_to_usize_bytes(16), RING_MAX_BYTES),
            4
        );
        // 4K (~63.28 MiB) and exact 64 MiB frames -> 1 pre-decoded ring frame.
        assert_eq!(
            ring_frame_capacity(3_840 * 2_160 * CANONICAL_BYTES_PER_PIXEL, RING_MAX_BYTES),
            1
        );
        assert_eq!(
            ring_frame_capacity(mib_to_usize_bytes(64), RING_MAX_BYTES),
            1
        );
        // Unscaled 8K (~256 MiB) exceeds 64 MiB single-frame cap -> 0 (must downscale).
        assert_eq!(
            ring_frame_capacity(mib_to_usize_bytes(256), RING_MAX_BYTES),
            0
        );
    }

    #[test]
    fn shared_64_mib_budget_caps_ring_plus_current_plus_history() {
        let (tx, rx) = mpsc::channel();
        let limits = DecodeLimits::from_memory_ceiling_mib(256);
        let mut controller = AnimationController::spawn(limits, move |generation| {
            let _ = tx.send(generation);
        })
        .unwrap();

        // 16 MiB frames (2048x1024 RGBA16F): 6 frames total.
        // Shared 64 MiB cap must bound `ring + current + history + redo <= 64 MiB`.
        let frame_bytes = mib_to_usize_bytes(16);
        controller.start_for_custom(move || {
            let frames = (0..6_u32)
                .map(|index| AnimationFrame {
                    index,
                    width: 2048,
                    height: 1024,
                    delay: Duration::from_millis(20),
                    source_peak_nits: 203.0,
                    pixels: vec![u8::try_from(index).unwrap(); frame_bytes],
                })
                .collect();
            Some((
                AnimationInfo {
                    source_width: 2048,
                    source_height: 1024,
                    frame_count: Some(6),
                    loop_policy: LoopPolicy::Infinite,
                    first_frame_differs_from_static: false,
                },
                TestCustomStream::new(frames),
            ))
        });

        let mut now = Instant::now();
        let _ = wait_for_probe_and_confirm(&mut controller, &rx, now);
        wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
            ctrl.current_frame().is_some_and(|frame| frame.index == 0)
        });
        assert!(controller.total_retained_bytes() <= RING_MAX_BYTES);

        for expected in 1..=4_u32 {
            now += Duration::from_millis(25);
            wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
                ctrl.current_frame()
                    .is_some_and(|frame| frame.index == expected)
            });
            // Let worker fill ring up to its limit and verify strict 64 MiB ceiling.
            std::thread::sleep(Duration::from_millis(15));
            assert!(
                controller.total_retained_bytes() <= RING_MAX_BYTES,
                "retained {} bytes exceeded {} byte cap at frame {expected}",
                controller.total_retained_bytes(),
                RING_MAX_BYTES
            );
        }
    }

    #[test]
    fn static_and_corrupt_probes_return_worker_to_idle_without_spinning() {
        let (tx, rx) = mpsc::channel();
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let mut controller = AnimationController::spawn(limits, move |generation| {
            let _ = tx.send(generation);
        })
        .unwrap();

        // 1. Static JXL file -> worker probes, gets Ok(None), returns to sleeping idle.
        controller.start_for_path(&fixture_path("jxl/pattern-srgb.jxl"));
        wait_for_worker_sleep(&controller);
        assert!(!controller.is_active());
        assert_eq!(controller.deadline(), None);

        // 2. Corrupt bytes -> worker gets Err(_), returns to sleeping idle.
        controller.start_for_memory(b"GIF89a_corrupt_payload".to_vec());
        wait_for_worker_sleep(&controller);
        assert!(!controller.is_active());

        // 3. Subsequent valid animation still runs on the same persistent worker.
        controller.start_for_memory(make_solid_gif(2, 4, Repeat::Infinite));
        let now = Instant::now();
        let _ = wait_for_probe_and_confirm(&mut controller, &rx, now);
        wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
            ctrl.current_frame().is_some_and(|frame| frame.index == 0)
        });
        assert_eq!(controller.playback_state(), PlaybackState::Playing);
    }

    #[test]
    fn a_panicking_codec_fails_only_its_own_animation() {
        let (tx, rx) = mpsc::channel();
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let mut controller = AnimationController::spawn(limits, move |generation| {
            let _ = tx.send(generation);
        })
        .unwrap();
        let play_another = |controller: &mut AnimationController| {
            controller.start_for_memory(make_solid_gif(2, 4, Repeat::Infinite));
            let now = Instant::now();
            let _ = wait_for_probe_and_confirm(controller, &rx, now);
            wait_until_condition(controller, &rx, now, |ctrl, _| {
                ctrl.current_frame().is_some_and(|frame| frame.index == 0)
            });
            assert_eq!(controller.playback_state(), PlaybackState::Playing);
        };

        // 1. Opening the stream panics, and the static image stays.
        controller.start_for_custom(|| panic!("a codec bug"));
        wait_for_worker_sleep(&controller);
        assert!(!controller.is_active());
        play_another(&mut controller);

        // 2. Decoding the second of three frames panics.
        let (decoded_tx, decoded) = mpsc::channel();
        controller.start_for_custom(move || {
            let frames = (0..3_u32)
                .map(|index| AnimationFrame {
                    index,
                    width: 2,
                    height: 2,
                    delay: Duration::from_millis(20),
                    source_peak_nits: 203.0,
                    pixels: vec![0; 32],
                })
                .collect();
            let mut stream = TestCustomStream::new(frames);
            stream.on_next_frame = Some(Box::new(move |index| {
                let _ = decoded_tx.send(index);
                assert_ne!(index, 1, "a codec bug");
            }));
            Some((
                AnimationInfo {
                    source_width: 2,
                    source_height: 2,
                    frame_count: Some(3),
                    loop_policy: LoopPolicy::Infinite,
                    first_frame_differs_from_static: false,
                },
                stream,
            ))
        });
        let mut now = Instant::now();
        let _ = wait_for_probe_and_confirm(&mut controller, &rx, now);
        wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
            ctrl.current_frame().is_some_and(|frame| frame.index == 0)
        });
        now += Duration::from_millis(25);
        wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
            ctrl.playback_state() == PlaybackState::FinishedAtEnd
        });
        assert_eq!(decoded.try_iter().collect::<Vec<_>>(), [0, 1]);
        // The broken codec is dropped at once, and with it the hook's sender.
        assert_eq!(decoded.try_recv(), Err(mpsc::TryRecvError::Disconnected));

        // Playing it again asks the dropped codec to rewind, which only fails.
        let _ = controller.toggle_playback(now);
        assert!(controller.is_waiting_for_step());
        wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
            ctrl.playback_state() == PlaybackState::FinishedAtEnd
        });
        assert!(!controller.is_waiting_for_step());
        assert_eq!(controller.deadline(), None);
        play_another(&mut controller);
    }

    #[test]
    fn zero_visible_frame_infinite_loop_stream_exits_cleanly() {
        let (tx, rx) = mpsc::channel();
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let mut controller = AnimationController::spawn(limits, move |generation| {
            let _ = tx.send(generation);
        })
        .unwrap();

        controller.start_for_custom(|| {
            Some((
                AnimationInfo {
                    source_width: 2,
                    source_height: 2,
                    frame_count: None,
                    loop_policy: LoopPolicy::Infinite,
                    first_frame_differs_from_static: false,
                },
                TestCustomStream::new(Vec::new()),
            ))
        });

        let now = Instant::now();
        let _ = wait_for_probe_and_confirm(&mut controller, &rx, now);
        wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
            ctrl.playback_state() == PlaybackState::Inactive
        });
        wait_for_worker_sleep(&controller);
        assert_eq!(controller.deadline(), None);
        assert!(!controller.is_active());
    }

    #[test]
    fn double_space_before_frame_zero_does_not_busy_spin() {
        let (tx, rx) = mpsc::channel();
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let mut controller = AnimationController::spawn(limits, move |generation| {
            let _ = tx.send(generation);
        })
        .unwrap();

        controller.start_for_memory(make_solid_gif(3, 5, Repeat::Infinite));
        let now = Instant::now();
        let _ = wait_for_probe_and_confirm(&mut controller, &rx, now);
        assert!(controller.current_frame().is_none());

        // Toggle Playing -> Paused -> Playing while frame 0 has not been consumed yet.
        let _ = controller.toggle_playback(now);
        assert_eq!(controller.playback_state(), PlaybackState::Paused);
        assert_eq!(controller.deadline(), None);

        let _ = controller.toggle_playback(now);
        assert_eq!(controller.playback_state(), PlaybackState::Playing);
        assert_eq!(controller.deadline(), None);
    }

    #[test]
    fn eof_while_paused_clears_step_wait_without_leaving_stale_seek() {
        let (tx, rx) = mpsc::channel();
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let mut controller = AnimationController::spawn(limits, move |generation| {
            let _ = tx.send(generation);
        })
        .unwrap();

        // Stream claims 3 frames in header but hits EOF after 2 frames.
        controller.start_for_custom(|| {
            let mk = |index| AnimationFrame {
                index,
                width: 1,
                height: 1,
                delay: Duration::from_millis(40),
                source_peak_nits: 203.0,
                pixels: vec![0_u8; 8],
            };
            Some((
                AnimationInfo {
                    source_width: 1,
                    source_height: 1,
                    frame_count: Some(3),
                    loop_policy: LoopPolicy::TotalPlays(1),
                    first_frame_differs_from_static: false,
                },
                TestCustomStream::new(vec![mk(0), mk(1)]),
            ))
        });

        let now = Instant::now();
        let _ = wait_for_probe_and_confirm(&mut controller, &rx, now);
        wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
            ctrl.current_frame().is_some_and(|frame| frame.index == 0)
        });

        // Step forward to frame 1 (now Paused), then seek to unreachable frame 2 (EOF while Paused).
        let tick = controller.step_forward();
        if tick.upload_frame.is_none() {
            wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
                ctrl.current_frame().is_some_and(|frame| frame.index == 1)
            });
        }
        assert_eq!(controller.playback_state(), PlaybackState::Paused);

        // Request an async seek to frame 5 (past EOF) directly to simulate a mid-stream truncation.
        controller.step_wait = StepWait::Seek(5);
        controller.request_async_seek(5, false);
        wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
            !ctrl.is_waiting_for_step()
        });
        assert!(!controller.is_waiting_for_step());
        assert_eq!(controller.playback_state(), PlaybackState::Paused);
    }

    #[test]
    fn finite_loop_stops_at_end_and_space_restarts_from_frame_zero() {
        let (tx, rx) = mpsc::channel();
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let mut controller = AnimationController::spawn(limits, move |generation| {
            let _ = tx.send(generation);
        })
        .unwrap();

        controller.start_for_memory(make_solid_gif(2, 2, Repeat::Finite(0)));
        let mut now = Instant::now();
        let info = wait_for_probe_and_confirm(&mut controller, &rx, now);
        assert_eq!(info.loop_policy, LoopPolicy::TotalPlays(1));

        wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
            ctrl.current_frame().is_some_and(|frame| frame.index == 0)
        });
        assert_eq!(controller.playback_state(), PlaybackState::Playing);

        now += Duration::from_millis(25);
        wait_until_condition(&mut controller, &rx, now, |ctrl, tick| {
            tick.upload_frame.is_some()
                && ctrl.current_frame().is_some_and(|frame| frame.index == 1)
        });

        now += Duration::from_millis(25);
        wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
            ctrl.playback_state() == PlaybackState::FinishedAtEnd
        });
        assert_eq!(controller.deadline(), None);

        let _ = controller.toggle_playback(now);
        assert_eq!(controller.playback_state(), PlaybackState::Playing);
        wait_until_condition(&mut controller, &rx, now, |ctrl, tick| {
            tick.upload_frame.is_some()
                && ctrl.current_frame().is_some_and(|frame| frame.index == 0)
        });
        assert!(controller.deadline().is_some());
    }

    #[test]
    fn single_visible_frame_jxl_guard_deactivates_wakes() {
        let (tx, rx) = mpsc::channel();
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let mut controller = AnimationController::spawn(limits, move |generation| {
            let _ = tx.send(generation);
        })
        .unwrap();

        controller.start_for_path(&fixture_path("jxl/animation-hidden-frame.jxl"));
        let now = Instant::now();
        let _ = wait_for_probe_and_confirm(&mut controller, &rx, now);

        wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
            ctrl.playback_state() == PlaybackState::Inactive
        });
        assert_eq!(controller.deadline(), None);
        assert!(!controller.is_active());
    }

    #[test]
    fn backward_stepping_uses_history_window_and_async_rewind_past_history() {
        let (tx, rx) = mpsc::channel();
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let mut controller = AnimationController::spawn(limits, move |generation| {
            let _ = tx.send(generation);
        })
        .unwrap();

        controller.start_for_memory(make_solid_gif(7, 2, Repeat::Infinite));
        let now = Instant::now();
        let _ = wait_for_probe_and_confirm(&mut controller, &rx, now);
        wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
            ctrl.current_frame().is_some_and(|frame| frame.index == 0)
        });

        for expected in 1..=6_u32 {
            let tick = controller.step_forward();
            if tick.upload_frame.is_none() {
                wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
                    ctrl.current_frame()
                        .is_some_and(|frame| frame.index == expected)
                });
            }
            assert_eq!(controller.current_frame().unwrap().index, expected);
        }
        assert_eq!(controller.playback_state(), PlaybackState::Paused);

        for expected in (2..=5_u32).rev() {
            let tick = controller.step_backward();
            assert_eq!(tick.upload_frame.as_ref().unwrap().index, expected);
            assert_eq!(controller.current_frame().unwrap().index, expected);
        }

        let fwd = controller.step_forward();
        assert_eq!(fwd.upload_frame.as_ref().unwrap().index, 3);
        let back = controller.step_backward();
        assert_eq!(back.upload_frame.as_ref().unwrap().index, 2);

        let async_tick = controller.step_backward();
        assert!(async_tick.upload_frame.is_none());
        wait_until_condition(&mut controller, &rx, now, |ctrl, tick| {
            tick.upload_frame.is_some()
                && ctrl.current_frame().is_some_and(|frame| frame.index == 1)
        });
        assert_eq!(controller.playback_state(), PlaybackState::Paused);
    }

    #[test]
    fn rapid_navigation_and_repeated_backward_seeks_cancel_obsolete_work() {
        let (tx, rx) = mpsc::channel();
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let mut controller = AnimationController::spawn(limits, move |generation| {
            let _ = tx.send(generation);
        })
        .unwrap();

        let gif_bytes = make_solid_gif(10, 2, Repeat::Infinite);
        // Rapid navigation across 8 generations: only the final generation survives.
        for _ in 0..8 {
            controller.start_for_memory(gif_bytes.clone());
        }
        let now = Instant::now();
        let _ = wait_for_probe_and_confirm(&mut controller, &rx, now);
        wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
            ctrl.current_frame().is_some_and(|frame| frame.index == 0)
        });

        // Advance to frame 8.
        for expected in 1..=8_u32 {
            let tick = controller.step_forward();
            if tick.upload_frame.is_none() {
                wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
                    ctrl.current_frame()
                        .is_some_and(|frame| frame.index == expected)
                });
            }
        }
        // Drain the 4-frame history window (8 -> 7 -> 6 -> 5 -> 4).
        for _ in 0..4 {
            let _ = controller.step_backward();
        }
        assert_eq!(controller.current_frame().unwrap().index, 4);

        // Fire 3 rapid backward seeks past history without waiting (4 -> 3 -> 2 -> 1).
        let _ = controller.step_backward();
        let _ = controller.step_backward();
        let _ = controller.step_backward();
        wait_until_condition(&mut controller, &rx, now, |ctrl, tick| {
            tick.upload_frame.is_some()
                && ctrl.current_frame().is_some_and(|frame| frame.index == 1)
        });

        controller.stop();
        assert_eq!(controller.ring_bytes(), 0);
        wait_for_worker_sleep(&controller);
    }

    #[test]
    fn stop_cancels_generation_and_releases_ring_memory_immediately() {
        let (tx, rx) = mpsc::channel();
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let mut controller = AnimationController::spawn(limits, move |generation| {
            let _ = tx.send(generation);
        })
        .unwrap();

        controller.start_for_memory(make_solid_gif(6, 5, Repeat::Infinite));
        let now = Instant::now();
        let gen1 = controller.generation();
        let _ = wait_for_probe_and_confirm(&mut controller, &rx, now);
        wait_until_condition(&mut controller, &rx, now, |ctrl, _| ctrl.ring_bytes() > 0);
        assert!(controller.ring_bytes() > 0);

        controller.stop();
        assert_ne!(controller.generation(), gen1);
        assert_eq!(controller.ring_bytes(), 0);
        assert_eq!(controller.playback_state(), PlaybackState::Inactive);
        assert_eq!(controller.deadline(), None);
        wait_for_worker_sleep(&controller);
    }

    #[test]
    fn occlusion_minimization_and_pending_present_suspend_wake_deadlines() {
        let (tx, rx) = mpsc::channel();
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let mut controller = AnimationController::spawn(limits, move |generation| {
            let _ = tx.send(generation);
        })
        .unwrap();

        controller.start_for_memory(make_solid_gif(3, 5, Repeat::Infinite));
        let now = Instant::now();
        let _ = wait_for_probe_and_confirm(&mut controller, &rx, now);
        wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
            ctrl.current_frame().is_some()
        });
        assert!(controller.deadline().is_some());

        controller.set_occluded(true, now);
        assert_eq!(controller.deadline(), None);
        controller.set_occluded(false, now);
        assert!(controller.deadline().is_some());

        controller.set_minimized(true, now);
        assert_eq!(controller.deadline(), None);
        controller.set_minimized(false, now);
        assert!(controller.deadline().is_some());

        // Wayland pending-present gating suppresses wakes while off-workspace
        // and snaps stale deadlines smoothly once presentation resumes.
        controller.mark_present_pending();
        assert_eq!(controller.deadline(), None);
        let mut later = now;
        let mut retries = 0;
        for _ in 0..10 {
            later = controller
                .retry_after_timeout(later, &mut retries)
                .expect("pending retry");
            assert!(controller.poll(later).upload_frame.is_none());
        }
        controller.note_presented(later);
        assert!(!controller.is_pending_present());
        assert!(
            controller
                .retry_after_timeout(later, &mut retries)
                .is_none()
        );
        assert_eq!(
            controller.deadline(),
            Some(later + Duration::from_millis(50))
        );
    }

    #[test]
    fn four_k_animation_stays_under_64_mib_cap_without_downscaling() {
        let (tx, rx) = mpsc::channel();
        let limits = DecodeLimits::from_memory_ceiling_mib(256);
        let mut controller = AnimationController::spawn(limits, move |generation| {
            let _ = tx.send(generation);
        })
        .unwrap();

        // 3840x2160 RGBA16F = 63.28 MiB/frame (fits in 64 MiB single-frame cap).
        let frame_bytes = 3_840 * 2_160 * CANONICAL_BYTES_PER_PIXEL;
        assert!(frame_bytes <= RING_MAX_BYTES);
        controller.start_for_custom(move || {
            let frames = (0..3_u32)
                .map(|index| AnimationFrame {
                    index,
                    width: 3_840,
                    height: 2_160,
                    delay: Duration::from_millis(20),
                    source_peak_nits: 203.0,
                    pixels: vec![u8::try_from(index).unwrap(); frame_bytes],
                })
                .collect();
            Some((
                AnimationInfo {
                    source_width: 3_840,
                    source_height: 2_160,
                    frame_count: Some(3),
                    loop_policy: LoopPolicy::Infinite,
                    first_frame_differs_from_static: false,
                },
                TestCustomStream::new(frames),
            ))
        });

        let mut now = Instant::now();
        let info = wait_for_probe_and_confirm(&mut controller, &rx, now);
        assert_eq!((info.source_width, info.source_height), (3_840, 2_160));

        let tick0 = wait_until_condition(&mut controller, &rx, now, |_, tick| {
            tick.upload_frame.is_some()
        });
        let lease0 = tick0.upload_frame.unwrap();
        assert_eq!((lease0.width, lease0.height), (3_840, 2_160));
        assert_eq!(lease0.logical_dimensions(), (3_840, 2_160));
        // While GPU upload lease is held, worker must not decode a second 63.28 MiB frame.
        std::thread::sleep(Duration::from_millis(15));
        assert_eq!(controller.ring_bytes(), 0);
        assert_eq!(controller.total_retained_bytes(), frame_bytes);
        assert!(controller.total_retained_bytes() <= RING_MAX_BYTES);
        drop(lease0);

        // Once lease drops, worker pre-decodes frame 1 within the 64 MiB cap.
        wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
            ctrl.ring_bytes() == frame_bytes
        });
        assert_eq!(controller.total_retained_bytes(), frame_bytes);

        now += Duration::from_millis(25);
        let tick1 = wait_until_condition(&mut controller, &rx, now, |_, tick| {
            tick.upload_frame.is_some()
        });
        assert_eq!(tick1.upload_frame.as_ref().unwrap().index, 1);
        assert!(controller.total_retained_bytes() <= RING_MAX_BYTES);
        drop(tick1);

        // Async rewind on 4K frame also honors the strict 64 MiB cap.
        let _ = controller.step_backward();
        let rewind_tick = wait_until_condition(&mut controller, &rx, now, |_, tick| {
            tick.upload_frame.is_some()
        });
        assert_eq!(rewind_tick.upload_frame.as_ref().unwrap().index, 0);
        assert!(controller.total_retained_bytes() <= RING_MAX_BYTES);
    }

    #[test]
    fn stale_eof_does_not_cancel_newer_async_rewind() {
        let (tx, rx) = mpsc::channel();
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let mut controller = AnimationController::spawn(limits, move |generation| {
            let _ = tx.send(generation);
        })
        .unwrap();

        let (eof_reached_tx, eof_reached_rx) = mpsc::channel();
        let (eof_release_tx, eof_release_rx) = mpsc::channel();
        let mut gated_once = false;

        controller.start_for_custom(move || {
            let mk = |index| AnimationFrame {
                index,
                width: 2,
                height: 2,
                delay: Duration::from_millis(20),
                source_peak_nits: 203.0,
                pixels: vec![u8::try_from(index).unwrap(); 32],
            };
            let mut stream = TestCustomStream::new(vec![mk(0), mk(1)]);
            stream.on_next_frame = Some(Box::new(move |idx| {
                if idx == 2 && !gated_once {
                    gated_once = true;
                    let _ = eof_reached_tx.send(());
                    let _ = eof_release_rx.recv();
                }
            }));
            Some((
                AnimationInfo {
                    source_width: 2,
                    source_height: 2,
                    frame_count: Some(2),
                    loop_policy: LoopPolicy::TotalPlays(1),
                    first_frame_differs_from_static: false,
                },
                stream,
            ))
        });

        let now = Instant::now();
        let _ = wait_for_probe_and_confirm(&mut controller, &rx, now);
        // Wait until worker is paused right before returning EOF on pass 0.
        eof_reached_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("worker should reach EOF gate");

        // Consume frames 0 and 1, then request async rewind to frame 0 while EOF is still in flight.
        wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
            ctrl.current_frame().is_some_and(|frame| frame.index == 0)
        });
        let _ = controller.step_forward();
        assert_eq!(controller.current_frame().unwrap().index, 1);

        // Drain history so `,` triggers async rewind to frame 0.
        controller.history.clear();
        let _ = controller.step_backward();
        assert!(controller.is_waiting_for_step());

        // Release stale EOF from work_seq 0; controller must keep waiting and deliver frame 0.
        let _ = eof_release_tx.send(());
        wait_until_condition(&mut controller, &rx, now, |ctrl, tick| {
            tick.upload_frame.is_some()
                && ctrl.current_frame().is_some_and(|frame| frame.index == 0)
        });
        assert!(!controller.is_waiting_for_step());
    }

    #[test]
    fn reversing_step_direction_during_rewind_supersedes_obsolete_seek() {
        let (tx, rx) = mpsc::channel();
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let mut controller = AnimationController::spawn(limits, move |generation| {
            let _ = tx.send(generation);
        })
        .unwrap();

        let gate_armed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let gate_armed_worker = Arc::clone(&gate_armed);
        let (rewind_entered_tx, rewind_entered_rx) = mpsc::channel();
        let (rewind_release_tx, rewind_release_rx) = mpsc::channel();

        controller.start_for_custom(move || {
            let frames = (0..8_u32)
                .map(|index| AnimationFrame {
                    index,
                    width: 2,
                    height: 2,
                    delay: Duration::from_millis(20),
                    source_peak_nits: 203.0,
                    pixels: vec![u8::try_from(index).unwrap(); 32],
                })
                .collect();
            let mut stream = TestCustomStream::new(frames);
            stream.on_next_frame = Some(Box::new(move |idx| {
                if idx == 0 && gate_armed_worker.swap(false, std::sync::atomic::Ordering::SeqCst) {
                    let _ = rewind_entered_tx.send(());
                    let _ = rewind_release_rx.recv();
                }
            }));
            Some((
                AnimationInfo {
                    source_width: 2,
                    source_height: 2,
                    frame_count: Some(8),
                    loop_policy: LoopPolicy::Infinite,
                    first_frame_differs_from_static: false,
                },
                stream,
            ))
        });

        let now = Instant::now();
        let _ = wait_for_probe_and_confirm(&mut controller, &rx, now);
        wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
            ctrl.current_frame().is_some_and(|frame| frame.index == 0)
        });

        for expected in 1..=6_u32 {
            let tick = controller.step_forward();
            if tick.upload_frame.is_none() {
                wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
                    ctrl.current_frame()
                        .is_some_and(|frame| frame.index == expected)
                });
            }
        }
        assert_eq!(controller.current_frame().unwrap().index, 6);

        // Exhaust history so `,` initiates async rewind to frame 5.
        controller.history.clear();
        gate_armed.store(true, std::sync::atomic::Ordering::SeqCst);
        let _ = controller.step_backward();
        rewind_entered_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("worker should enter gated rewind");

        // Reverse direction before rewind completes: `,` (target 5) -> `.` (target 6) -> `.` (target 7).
        let _ = controller.step_forward();
        let _ = controller.step_forward();
        let _ = rewind_release_tx.send(());

        let delivered = wait_until_condition(&mut controller, &rx, now, |_, tick| {
            tick.upload_frame.is_some()
        });
        assert_eq!(delivered.upload_frame.as_ref().unwrap().index, 7);
        assert_eq!(controller.current_frame().unwrap().index, 7);
    }

    /// A paused 8-frame animation showing frame 7 without history. The worker
    /// reports every index it decodes, and waits for a `()` after reporting
    /// `gated`, once `armed` is set.
    struct GatedSeek {
        controller: AnimationController,
        rx: mpsc::Receiver<u64>,
        decoded: mpsc::Receiver<usize>,
        release: mpsc::Sender<()>,
        armed: Arc<std::sync::atomic::AtomicBool>,
        now: Instant,
    }

    impl GatedSeek {
        fn new(gated: usize, frame_bytes: usize) -> Self {
            let (tx, rx) = mpsc::channel();
            let limits = DecodeLimits::from_memory_ceiling_mib(64);
            let mut controller = AnimationController::spawn(limits, move |generation| {
                let _ = tx.send(generation);
            })
            .unwrap();
            let armed = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let armed_worker = Arc::clone(&armed);
            let (decoded_tx, decoded) = mpsc::channel();
            let (release, release_rx) = mpsc::channel();
            controller.start_for_custom(move || {
                let frames = (0..8_u32)
                    .map(|index| AnimationFrame {
                        index,
                        width: 2,
                        height: 2,
                        delay: Duration::from_millis(20),
                        source_peak_nits: 203.0,
                        pixels: vec![u8::try_from(index).unwrap(); frame_bytes],
                    })
                    .collect();
                let mut stream = TestCustomStream::new(frames);
                stream.on_next_frame = Some(Box::new(move |index| {
                    let _ = decoded_tx.send(index);
                    if index == gated
                        && armed_worker.swap(false, std::sync::atomic::Ordering::SeqCst)
                    {
                        let _ = release_rx.recv();
                    }
                }));
                Some((
                    AnimationInfo {
                        source_width: 2,
                        source_height: 2,
                        frame_count: Some(8),
                        loop_policy: LoopPolicy::TotalPlays(1),
                        first_frame_differs_from_static: false,
                    },
                    stream,
                ))
            });
            let now = Instant::now();
            let _ = wait_for_probe_and_confirm(&mut controller, &rx, now);
            wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
                ctrl.current_frame().is_some_and(|frame| frame.index == 0)
            });
            for expected in 1..=7_u32 {
                let _ = controller.step_forward();
                wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
                    ctrl.current_frame()
                        .is_some_and(|frame| frame.index == expected)
                });
            }
            controller.history.clear();
            controller.sync_local_retained_bytes();
            Self {
                controller,
                rx,
                decoded,
                release,
                armed,
                now,
            }
        }

        /// Arms the gate, steps backward and waits until the worker is held.
        fn step_backward_to_gate(&mut self, gated: usize) {
            // The worker decodes nothing on its own after the end of the stream.
            while self.decoded.recv_timeout(Duration::from_secs(3)).unwrap() < 8 {}
            self.armed.store(true, std::sync::atomic::Ordering::SeqCst);
            assert!(self.controller.step_backward().upload_frame.is_none());
            while self.decoded.recv_timeout(Duration::from_secs(3)).unwrap() != gated {}
        }

        fn wait_for_upload(&mut self) -> UploadFrameLease {
            wait_until_condition(&mut self.controller, &self.rx, self.now, |_, tick| {
                tick.upload_frame.is_some()
            })
            .upload_frame
            .unwrap()
        }

        fn release(&self) {
            self.release.send(()).unwrap();
        }
    }

    #[test]
    fn a_frame_released_for_a_seek_is_not_offered_for_copying() {
        let mut seek = GatedSeek::new(2, 32);
        assert!(matches!(
            seek.controller.shown_frame(),
            ShownFrame::Frame(frame) if frame.index == 7
        ));
        seek.step_backward_to_gate(2);
        // Frame 7 is still on screen.
        assert!(matches!(
            seek.controller.shown_frame(),
            ShownFrame::Released
        ));
        seek.release();
        let _ = seek.wait_for_upload();
        assert!(matches!(
            seek.controller.shown_frame(),
            ShownFrame::Frame(frame) if frame.index == 6
        ));
        seek.controller.stop();
        assert!(matches!(seek.controller.shown_frame(), ShownFrame::None));
    }

    #[test]
    fn newer_seek_continues_from_the_position_of_the_one_it_supersedes() {
        // Held while decoding frame 2 on the way to frame 6.
        let mut seek = GatedSeek::new(2, 32);
        seek.step_backward_to_gate(2);
        let _ = seek.controller.step_backward();
        let _ = seek.controller.step_backward();
        seek.release();
        let lease = seek.wait_for_upload();
        assert_eq!((lease.index, lease.pixels[0]), (4, 4));
        let decoded: Vec<usize> = seek.decoded.try_iter().take(2).collect();
        assert_eq!(decoded, [3, 4], "the stream must not be rewound again");
    }

    #[test]
    fn newer_seek_rewinds_a_stream_that_is_already_past_its_target() {
        // Held while decoding frame 5 on the way to frame 6.
        let mut seek = GatedSeek::new(5, 32);
        seek.step_backward_to_gate(5);
        let _ = seek.controller.step_backward();
        let _ = seek.controller.step_backward();
        let _ = seek.controller.step_backward();
        seek.release();
        let lease = seek.wait_for_upload();
        assert_eq!((lease.index, lease.pixels[0]), (3, 3));
        let decoded: Vec<usize> = seek.decoded.try_iter().take(4).collect();
        assert_eq!(decoded, [0, 1, 2, 3]);
    }

    #[test]
    fn stepping_back_takes_back_a_step_forward_that_still_waits() {
        for hidden in [false, true] {
            // Held while decoding frame 7, right after frame 6 was delivered.
            let mut seek = GatedSeek::new(7, 32);
            seek.step_backward_to_gate(7);
            assert_eq!(seek.wait_for_upload().index, 6);
            if hidden {
                // Frame 6 becomes current again while the window still shows 5.
                assert_eq!(
                    seek.controller.step_backward().upload_frame.unwrap().index,
                    5
                );
                seek.controller.set_occluded(true, seek.now);
                assert!(seek.controller.step_forward().upload_frame.is_none());
            }
            assert!(seek.controller.step_forward().upload_frame.is_none());
            assert!(seek.controller.is_waiting_for_step());

            let tick = seek.controller.step_backward();
            assert!(!seek.controller.is_waiting_for_step());
            assert_eq!(seek.controller.current_frame().unwrap().index, 6);
            if hidden {
                assert!(tick.upload_frame.is_none());
                seek.controller.set_occluded(false, seek.now);
                assert_eq!(seek.wait_for_upload().index, 6);
            } else {
                assert_eq!(tick.upload_frame.unwrap().index, 6);
            }

            // The frame that was waited for still comes next.
            seek.release();
            let tick = seek.controller.step_forward();
            let next = tick.upload_frame.unwrap_or_else(|| seek.wait_for_upload());
            assert_eq!(next.index, 7);
            assert_eq!(
                seek.controller.step_backward().upload_frame.unwrap().index,
                6
            );
        }
    }

    #[test]
    fn playback_decodes_two_large_frames_ahead_without_skipping_frames_to_redo() {
        let (tx, rx) = mpsc::channel();
        let limits = DecodeLimits::from_memory_ceiling_mib(256);
        let mut controller = AnimationController::spawn(limits, move |generation| {
            let _ = tx.send(generation);
        })
        .unwrap();
        let frame_bytes = mib_to_usize_bytes(16);
        controller.start_for_custom(move || {
            let frames = (0..12_u32)
                .map(|index| AnimationFrame {
                    index,
                    width: 2048,
                    height: 1024,
                    delay: Duration::from_millis(20),
                    source_peak_nits: 203.0,
                    pixels: vec![0; frame_bytes],
                })
                .collect();
            Some((
                AnimationInfo {
                    source_width: 2048,
                    source_height: 1024,
                    frame_count: Some(12),
                    loop_policy: LoopPolicy::Infinite,
                    first_frame_differs_from_static: false,
                },
                TestCustomStream::new(frames),
            ))
        });
        let mut now = Instant::now();
        let _ = wait_for_probe_and_confirm(&mut controller, &rx, now);
        let mut play_to = |controller: &mut AnimationController, first: u32, last: u32| {
            for expected in first..=last {
                now += Duration::from_millis(25);
                let tick = wait_until_condition(controller, &rx, now, |_, tick| {
                    tick.upload_frame.is_some()
                });
                assert_eq!(tick.upload_frame.unwrap().index, expected);
            }
            // Keeps the time, so that no other frame gets due.
            wait_until_condition(controller, &rx, now, |ctrl, _| {
                ctrl.ring_bytes() == 2 * frame_bytes
            });
            assert_eq!(controller.history.len(), 1);
            assert_eq!(controller.total_retained_bytes(), RING_MAX_BYTES);
        };
        play_to(&mut controller, 0, 4);

        // Show two more frames step by step, and go back over them.
        for expected in [5, 6] {
            let tick = controller.step_forward();
            assert_eq!(tick.upload_frame.unwrap().index, expected);
        }
        for expected in [5, 4] {
            let tick = controller.step_backward();
            assert_eq!(tick.upload_frame.unwrap().index, expected);
        }
        assert_eq!(controller.redo.len(), 2);
        let _ = controller.toggle_playback(Instant::now());
        controller.next_frame_at = None;
        play_to(&mut controller, 5, 9);
    }

    #[test]
    fn seek_keeps_the_frames_before_its_target_for_stepping_back() {
        // (frame size, frames kept): the limits of the history while playing.
        for (frame_bytes, kept) in [(32, 4), (mib_to_usize_bytes(16), 2)] {
            let mut seek = GatedSeek::new(0, frame_bytes);
            seek.step_backward_to_gate(0);
            seek.release();
            assert_eq!(seek.wait_for_upload().index, 6);
            assert_eq!(seek.controller.history.len(), kept);
            assert!(seek.controller.total_retained_bytes() <= RING_MAX_BYTES);
            for step in 1..=kept {
                let lease = seek.controller.step_backward().upload_frame.unwrap();
                let expected = u8::try_from(6 - step).unwrap();
                assert_eq!(
                    (lease.index, lease.pixels[0]),
                    (u32::from(expected), expected)
                );
            }
            assert!(seek.controller.step_backward().upload_frame.is_none());
            let expected = u32::try_from(5 - kept).unwrap();
            assert_eq!(seek.wait_for_upload().index, expected);
        }
    }

    #[test]
    fn superseded_and_canceled_seeks_release_their_history_at_once() {
        // Held while decoding frame 5, with frames 2 to 4 kept for the history.
        let mut seek = GatedSeek::new(5, 32);
        seek.step_backward_to_gate(5);
        assert_eq!(seek.controller.total_retained_bytes(), 3 * 32);
        let _ = seek.controller.step_backward();
        assert_eq!(seek.controller.total_retained_bytes(), 0);
        seek.release();
        assert_eq!(seek.wait_for_upload().index, 5);
        let history: Vec<u32> = seek
            .controller
            .history
            .iter()
            .map(|frame| frame.index)
            .collect();
        assert_eq!(history, [1, 2, 3, 4], "only frames of the newer seek");

        let mut seek = GatedSeek::new(5, 32);
        seek.step_backward_to_gate(5);
        seek.controller.stop();
        assert_eq!(seek.controller.total_retained_bytes(), 0);
        seek.release();
        wait_for_worker_sleep(&seek.controller);
        assert_eq!(seek.controller.total_retained_bytes(), 0);
    }

    #[test]
    fn seek_past_the_end_releases_its_history() {
        let mut seek = GatedSeek::new(0, 32);
        // As after a header that promised more frames than the file holds.
        seek.controller.request_async_seek(9, false);
        wait_until_condition(&mut seek.controller, &seek.rx, seek.now, |ctrl, _| {
            !ctrl.is_waiting_for_step()
        });
        assert_eq!(seek.controller.total_retained_bytes(), 0);
    }

    #[test]
    fn visibility_restore_during_restart_seek_does_not_schedule_expired_deadline() {
        let (tx, rx) = mpsc::channel();
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let mut controller = AnimationController::spawn(limits, move |generation| {
            let _ = tx.send(generation);
        })
        .unwrap();

        let gate_armed = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let gate_armed_worker = Arc::clone(&gate_armed);
        let (seek_entered_tx, seek_entered_rx) = mpsc::channel();
        let (seek_release_tx, seek_release_rx) = mpsc::channel();

        controller.start_for_custom(move || {
            let mk = |index| AnimationFrame {
                index,
                width: 2,
                height: 2,
                delay: Duration::from_millis(20),
                source_peak_nits: 203.0,
                pixels: vec![u8::try_from(index).unwrap(); 32],
            };
            let mut stream = TestCustomStream::new(vec![mk(0), mk(1)]);
            stream.on_next_frame = Some(Box::new(move |idx| {
                if idx == 0 && gate_armed_worker.swap(false, std::sync::atomic::Ordering::SeqCst) {
                    let _ = seek_entered_tx.send(());
                    let _ = seek_release_rx.recv();
                }
            }));
            Some((
                AnimationInfo {
                    source_width: 2,
                    source_height: 2,
                    frame_count: Some(2),
                    loop_policy: LoopPolicy::TotalPlays(1),
                    first_frame_differs_from_static: false,
                },
                stream,
            ))
        });

        let mut now = Instant::now();
        let _ = wait_for_probe_and_confirm(&mut controller, &rx, now);
        wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
            ctrl.current_frame().is_some_and(|frame| frame.index == 0)
        });
        now += Duration::from_millis(25);
        wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
            ctrl.current_frame().is_some_and(|frame| frame.index == 1)
        });
        now += Duration::from_millis(25);
        wait_until_condition(&mut controller, &rx, now, |ctrl, _| {
            ctrl.playback_state() == PlaybackState::FinishedAtEnd
        });

        // Press Space to restart, gate rewind, and toggle minimized while seek is pending.
        gate_armed.store(true, std::sync::atomic::Ordering::SeqCst);
        let _ = controller.toggle_playback(now);
        seek_entered_rx
            .recv_timeout(Duration::from_secs(3))
            .expect("worker should enter restart seek");

        controller.set_minimized(true, now);
        controller.set_minimized(false, now);
        assert_eq!(controller.deadline(), None);

        // Even well after the previous frame's delay, deadline stays None (no busy loop).
        let later = now + Duration::from_secs(1);
        assert!(controller.poll(later).upload_frame.is_none());
        assert_eq!(controller.deadline(), None);

        let _ = seek_release_tx.send(());
        wait_until_condition(&mut controller, &rx, later, |ctrl, tick| {
            tick.upload_frame.is_some()
                && ctrl.current_frame().is_some_and(|frame| frame.index == 0)
        });
        assert!(controller.deadline().is_some());
    }

    #[test]
    fn visibility_suspension_and_pending_present_gate_initial_and_step_uploads() {
        let (tx, rx) = mpsc::channel();
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let mut controller = AnimationController::spawn(limits, move |generation| {
            let _ = tx.send(generation);
        })
        .unwrap();

        let now = Instant::now();
        controller.set_minimized(true, now);
        controller.start_for_memory(make_solid_gif(4, 5, Repeat::Infinite));
        let _ = wait_for_probe_and_confirm(&mut controller, &rx, now);
        wait_until_condition(&mut controller, &rx, now, |ctrl, _| ctrl.ring_bytes() > 0);
        // Frame 0 is decoded in ring, but must not upload while minimized.
        assert!(controller.poll(now).upload_frame.is_none());
        assert!(controller.current_frame().is_none());

        controller.set_minimized(false, now);
        let tick0 = controller.poll(now);
        assert_eq!(tick0.upload_frame.as_ref().unwrap().index, 0);
        controller.mark_present_pending();

        // While presentation is pending, manual steps must not emit GPU uploads
        // even after the next frame is already buffered in the ring.
        let step1 = controller.step_forward();
        assert!(step1.upload_frame.is_none());
        wait_until_condition(&mut controller, &rx, now, |ctrl, _| ctrl.ring_bytes() > 0);
        assert!(controller.poll(now).upload_frame.is_none());

        // Clearing pending_present via actual presentation allows the deferred step upload.
        controller.note_presented(now);
        let tick1 = controller.poll(now);
        assert_eq!(tick1.upload_frame.as_ref().unwrap().index, 1);
    }

    #[test]
    fn open_for_key_rejects_replaced_file_revision() {
        let dir = crate::test_utils::TestTempDir::new("xl-view-anim-key-change");
        let path = dir.path().join("sample.gif");
        std::fs::write(&path, make_solid_gif(2, 4, Repeat::Infinite)).unwrap();
        let key = ImageKey::from_path(&path).unwrap();

        // Replace file with a different-length GIF before opening animation stream.
        std::fs::write(&path, make_solid_gif(5, 4, Repeat::Infinite)).unwrap();
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let err = AnimationStream::open_for_key(&key, limits)
            .err()
            .expect("replaced file must be rejected by ImageKey identity check");
        assert!(matches!(
            err,
            xl_view::decode::DecodeError::SourceChanged { .. }
        ));
    }
}
