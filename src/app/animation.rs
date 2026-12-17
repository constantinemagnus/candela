//! Persistent background animation worker, bounded frame ring buffer,
//! drift-free frame scheduler, and play/pause/step controller.

use std::collections::VecDeque;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use xl_view::decode::{
    AnimationFrame, AnimationInfo, AnimationStream, CANONICAL_BYTES_PER_PIXEL, DecodeLimits,
    ImageKey, LoopPolicy, can_image_animate,
};
use xl_view::units::mib_to_usize_bytes;

use crate::diagnostics::panic_payload_message;

/// Total CPU memory budget shared across the decoded ring buffer, currently
/// displayed frame, backward-step history, and redo stack (`64 MiB`).
pub(super) const RING_MAX_BYTES: usize = mib_to_usize_bytes(64);
const MAX_RING_FRAMES: usize = 8;
const MAX_HISTORY_FRAMES: usize = 4;

type ReadyCallback = Arc<dyn Fn(u64) + Send + Sync>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum PlaybackState {
    Inactive,
    Playing,
    Paused,
    FinishedAtEnd,
}

/// Actions returned by [`AnimationController`] for `Application` to apply to
/// the GPU and info sidebar.
#[derive(Debug)]
pub(super) struct AnimationTick {
    /// Set once when an animated file is probed and needs read-only GPU target dimensions.
    pub(super) needs_gpu_target: Option<(u64, AnimationInfo)>,
    /// Set when a newly presented frame should be uploaded in-place to the GPU.
    pub(super) upload_frame: Option<Arc<AnimationFrame>>,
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
}

struct ActiveJob {
    generation: u64,
    source: AnimationSource,
}

#[derive(Clone, Copy, Debug)]
struct SeekRequest {
    generation: u64,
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
    shutdown: bool,
    worker_sleeping: bool,
    job: Option<ActiveJob>,
    probed_info: Option<(u64, AnimationInfo)>,
    gpu_target: Option<(u64, u32, u32)>,
    seek_request: Option<SeekRequest>,
    ring: VecDeque<Arc<AnimationFrame>>,
    ring_bytes: usize,
    /// Bytes retained on the UI thread (`current_frame + history + redo`) so
    /// the worker enforces one shared [`RING_MAX_BYTES`] budget.
    local_retained_bytes: usize,
    end: StreamEnd,
    discovered_frame_count: Option<u32>,
}

impl SharedState {
    fn clear_session_data(&mut self) {
        self.job = None;
        self.probed_info = None;
        self.gpu_target = None;
        self.seek_request = None;
        self.ring.clear();
        self.ring_bytes = 0;
        self.local_retained_bytes = 0;
        self.end = StreamEnd::Active;
        self.discovered_frame_count = None;
    }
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
    shared: Arc<(Mutex<SharedState>, Condvar)>,
    worker: Option<JoinHandle<()>>,
    generation: u64,
    info: Option<AnimationInfo>,
    gpu_target_confirmed: bool,
    playback: PlaybackState,
    visibility: VisibilityState,
    next_frame_at: Option<Instant>,
    current_frame: Option<Arc<AnimationFrame>>,
    /// Recently shown frames prior to `current_frame` (most recent at back).
    history: VecDeque<Arc<AnimationFrame>>,
    history_bytes: usize,
    /// Frames stepped backward past `current_frame` (next frame at back).
    redo: Vec<Arc<AnimationFrame>>,
    redo_bytes: usize,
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
            info: None,
            gpu_target_confirmed: false,
            playback: PlaybackState::Inactive,
            visibility: VisibilityState::default(),
            next_frame_at: None,
            current_frame: None,
            history: VecDeque::new(),
            history_bytes: 0,
            redo: Vec::new(),
            redo_bytes: 0,
            step_wait: StepWait::None,
            discovered_frame_count: None,
            last_info_row: None,
        })
    }

    /// Starts probing an installed image for animation using the format already
    /// detected during static decoding. True non-animatable formats incur zero
    /// extra disk I/O and do not wake the worker; misnamed animated files still
    /// animate.
    pub(super) fn start_for_image(&mut self, key: &ImageKey, path: &Path) {
        self.stop();
        if !can_image_animate(key, path) {
            return;
        }
        self.start_source(AnimationSource::File(path.to_path_buf()));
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
        self.history.clear();
        self.history_bytes = 0;
        self.redo.clear();
        self.redo_bytes = 0;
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

    pub(super) fn set_occluded(&mut self, occluded: bool, now: Instant) {
        if self.visibility.occluded == occluded {
            return;
        }
        self.visibility.occluded = occluded;
        if !occluded {
            self.visibility.pending_present = false;
        }
        self.sync_visibility_resume(now);
    }

    pub(super) fn set_minimized(&mut self, minimized: bool, now: Instant) {
        if self.visibility.minimized == minimized {
            return;
        }
        self.visibility.minimized = minimized;
        if !minimized {
            self.visibility.pending_present = false;
        }
        self.sync_visibility_resume(now);
    }

    /// Marks that an animated frame was uploaded and awaits compositor presentation.
    pub(super) fn mark_present_pending(&mut self) {
        if self.is_active() {
            self.visibility.pending_present = true;
        }
    }

    /// Clears presentation gating once a frame has been presented (or on surface
    /// visibility resume), snapping stale deadlines so playback resumes smoothly.
    pub(super) fn note_presented(&mut self, now: Instant) {
        if !self.visibility.pending_present {
            return;
        }
        self.visibility.pending_present = false;
        if self.playback == PlaybackState::Playing
            && !self.is_suspended()
            && let Some(frame) = &self.current_frame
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
            && let Some(frame) = &self.current_frame
        {
            self.next_frame_at = Some(now + frame.delay);
        }
    }

    /// Next wakeup deadline for `ControlFlow::WaitUntil`, or `None` when idle,
    /// paused, finished, occluded, minimized, waiting for presentation, or
    /// waiting passively on worker I/O.
    pub(super) fn deadline(&self) -> Option<Instant> {
        if self.playback != PlaybackState::Playing || self.is_suspended() {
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
                self.step_wait = StepWait::None;
            }
            PlaybackState::Paused => {
                self.playback = PlaybackState::Playing;
                self.step_wait = StepWait::None;
                if !self.is_suspended()
                    && let Some(frame) = &self.current_frame
                {
                    self.next_frame_at = Some(now + frame.delay);
                }
            }
            PlaybackState::FinishedAtEnd => {
                self.playback = PlaybackState::Playing;
                self.next_frame_at = None;
                self.step_wait = StepWait::Seek(0);
                self.request_async_seek(0, true);
            }
        }
        self.build_tick(None, None)
    }

    /// Steps one frame forward (`.`), pausing playback if currently playing.
    pub(super) fn step_forward(&mut self) -> AnimationTick {
        if !self.is_active() {
            return AnimationTick::EMPTY;
        }
        self.playback = PlaybackState::Paused;
        self.next_frame_at = None;
        self.step_wait = StepWait::None;

        if let Some(frame) = self.pop_redo() {
            self.commit_presented_frame(Arc::clone(&frame));
            return self.build_tick(None, Some(frame));
        }
        let (frame, eof, single_frame) = self.pop_ring_frame();
        if single_frame {
            return self.deactivate_single_frame();
        }
        if let Some(frame) = frame {
            self.commit_presented_frame(Arc::clone(&frame));
            return self.build_tick(None, Some(frame));
        }
        if eof {
            // Wrap cleanly back to frame 0 when manually stepping past the end.
            self.step_wait = StepWait::Seek(0);
            self.request_async_seek(0, true);
            return self.build_tick(None, None);
        }
        // Wait asynchronously for the worker to deliver the next frame.
        self.step_wait = StepWait::ForwardStep;
        self.build_tick(None, None)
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

        let Some(current) = self.current_frame.clone() else {
            return AnimationTick::EMPTY;
        };

        // Fast path: previous frame is already in the bounded recent-history window.
        if let Some(previous) = self.history.pop_back() {
            self.history_bytes = self.history_bytes.saturating_sub(previous.memory_bytes());
            self.push_redo(current);
            self.current_frame = Some(Arc::clone(&previous));
            self.step_wait = StepWait::None;
            self.sync_local_retained_bytes();
            return self.build_tick(None, Some(previous));
        }

        // Compute target index (wrapping from frame 0 to last frame if count known).
        let base_index = self.step_wait.seek_target().unwrap_or(current.index);
        let target = if base_index > 0 {
            base_index - 1
        } else if let Some(total) = self.total_frames().filter(|&count| count > 1) {
            total - 1
        } else {
            return self.build_tick(None, None);
        };

        // Asynchronous cancellable rewind on the worker thread.
        self.step_wait = StepWait::Seek(target);
        self.request_async_seek(target, false);
        self.build_tick(None, None)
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
                    upload_frame: None,
                    info_row_changed: false,
                    info_row: None,
                };
            }
            return AnimationTick::EMPTY;
        }

        if !self.gpu_target_confirmed {
            return AnimationTick::EMPTY;
        }

        // Sync single-frame guard and discovered frame count from worker.
        let (single_frame, discovered) = {
            let (mutex, _) = self.shared.as_ref();
            let state = lock_unpoisoned(mutex);
            if state.generation != self.generation {
                return AnimationTick::EMPTY;
            }
            (state.end == StreamEnd::SingleFrame, state.discovered_frame_count)
        };
        if single_frame || discovered.is_some_and(|count| count <= 1) {
            return self.deactivate_single_frame();
        }
        if let Some(count) = discovered {
            self.discovered_frame_count = Some(count);
        }

        if self.current_frame.is_none() || self.step_wait.is_waiting() {
            return self.poll_initial_or_step(now);
        }
        self.poll_scheduled_advance(now)
    }

    fn poll_initial_or_step(&mut self, now: Instant) -> AnimationTick {
        let (frame, eof, single) = self.pop_ring_frame();
        if single {
            return self.deactivate_single_frame();
        }
        if let Some(frame) = frame {
            let is_initial = self.current_frame.is_none();
            let was_seek = self.step_wait.seek_target().is_some();
            self.step_wait = StepWait::None;
            if is_initial || was_seek {
                self.current_frame = Some(Arc::clone(&frame));
                self.sync_local_retained_bytes();
            } else {
                self.commit_presented_frame(Arc::clone(&frame));
            }
            if self.playback == PlaybackState::Playing && !self.is_suspended() {
                self.next_frame_at = Some(now + frame.delay);
            }
            // Frame 0 always uploads so `gpu.present_animation_frame` performs
            // the atomic single-texture activation without blank flashes.
            return self.build_tick(None, Some(frame));
        }
        if eof {
            // Clear pending step/seek unconditionally (even while Paused) so
            // subsequent `,` presses never decrement from a stale target.
            self.step_wait = StepWait::None;
            if self.playback == PlaybackState::Playing {
                self.playback = PlaybackState::FinishedAtEnd;
                self.next_frame_at = None;
            }
        }
        self.build_tick(None, None)
    }

    fn poll_scheduled_advance(&mut self, now: Instant) -> AnimationTick {
        if self.playback != PlaybackState::Playing || self.is_suspended() {
            return self.build_tick(None, None);
        }
        let due = self.next_frame_at.is_none_or(|deadline| now >= deadline);
        if !due {
            return self.build_tick(None, None);
        }
        let scheduled = self.next_frame_at.unwrap_or(now);

        if let Some(frame) = self.pop_redo() {
            self.next_frame_at = Some(next_frame_deadline(scheduled, now, frame.delay));
            self.commit_presented_frame(Arc::clone(&frame));
            return self.build_tick(None, Some(frame));
        }

        let (frame, eof, single) = self.pop_ring_frame();
        if single {
            return self.deactivate_single_frame();
        }
        if let Some(frame) = frame {
            self.next_frame_at = Some(next_frame_deadline(scheduled, now, frame.delay));
            self.commit_presented_frame(Arc::clone(&frame));
            return self.build_tick(None, Some(frame));
        }

        if eof {
            self.playback = PlaybackState::FinishedAtEnd;
            self.next_frame_at = None;
        } else {
            // Frame still decoding on worker; wake passively via UserEvent.
            self.next_frame_at = None;
        }
        self.build_tick(None, None)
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
        self.history.clear();
        self.history_bytes = 0;
        self.redo.clear();
        self.redo_bytes = 0;
        let current_bytes = self
            .current_frame
            .as_ref()
            .map_or(0, |frame| frame.memory_bytes());
        let (mutex, wake) = self.shared.as_ref();
        let mut state = lock_unpoisoned(mutex);
        if state.generation != self.generation {
            return;
        }
        state.ring.clear();
        state.ring_bytes = 0;
        state.local_retained_bytes = current_bytes;
        state.end = StreamEnd::Active;
        state.seek_request = Some(SeekRequest {
            generation: self.generation,
            target_frame,
            reset_loop_counter,
        });
        wake.notify_one();
    }

    fn pop_ring_frame(&mut self) -> (Option<Arc<AnimationFrame>>, bool, bool) {
        let (mutex, wake) = self.shared.as_ref();
        let mut state = lock_unpoisoned(mutex);
        if state.generation != self.generation {
            return (None, false, false);
        }
        if let Some(count) = state.discovered_frame_count {
            self.discovered_frame_count = Some(count);
        }
        if state.end == StreamEnd::SingleFrame
            || self.discovered_frame_count.is_some_and(|count| count <= 1)
        {
            return (None, true, true);
        }
        let eof = state.end == StreamEnd::Eof;
        if let Some(frame) = state.ring.pop_front() {
            state.ring_bytes = state.ring_bytes.saturating_sub(frame.memory_bytes());
            wake.notify_one();
            (Some(frame), eof, false)
        } else {
            (None, eof, false)
        }
    }

    fn commit_presented_frame(&mut self, next: Arc<AnimationFrame>) {
        if let Some(previous) = self.current_frame.replace(next) {
            self.push_history(previous);
        }
        self.sync_local_retained_bytes();
    }

    fn history_redo_budget(&self, incoming_bytes: usize) -> usize {
        let current_bytes = self
            .current_frame
            .as_ref()
            .map_or(0, |frame| frame.memory_bytes());
        // Reserve space for `current_frame` plus at least 1 pre-decoded ring
        // frame so `current + history + redo + ring` stays within `RING_MAX_BYTES`.
        RING_MAX_BYTES
            .saturating_sub(current_bytes)
            .saturating_sub(incoming_bytes)
    }

    fn push_history(&mut self, frame: Arc<AnimationFrame>) {
        let bytes = frame.memory_bytes();
        let budget = self.history_redo_budget(bytes);
        if bytes > budget {
            self.history.clear();
            self.history_bytes = 0;
            return;
        }
        while self.history.len() >= MAX_HISTORY_FRAMES
            || self
                .history_bytes
                .saturating_add(self.redo_bytes)
                .saturating_add(bytes)
                > budget
        {
            if let Some(oldest) = self.history.pop_front() {
                self.history_bytes = self.history_bytes.saturating_sub(oldest.memory_bytes());
            } else if !self.redo.is_empty() {
                let removed = self.redo.remove(0);
                self.redo_bytes = self.redo_bytes.saturating_sub(removed.memory_bytes());
            } else {
                break;
            }
        }
        self.history_bytes = self.history_bytes.saturating_add(bytes);
        self.history.push_back(frame);
    }

    fn push_redo(&mut self, frame: Arc<AnimationFrame>) {
        let bytes = frame.memory_bytes();
        let budget = self.history_redo_budget(bytes);
        if bytes > budget {
            return;
        }
        while self.redo.len() >= MAX_HISTORY_FRAMES
            || self
                .history_bytes
                .saturating_add(self.redo_bytes)
                .saturating_add(bytes)
                > budget
        {
            if !self.redo.is_empty() {
                let removed = self.redo.remove(0);
                self.redo_bytes = self.redo_bytes.saturating_sub(removed.memory_bytes());
            } else if let Some(oldest) = self.history.pop_front() {
                self.history_bytes = self.history_bytes.saturating_sub(oldest.memory_bytes());
            } else {
                break;
            }
        }
        self.redo_bytes = self.redo_bytes.saturating_add(bytes);
        self.redo.push(frame);
    }

    fn pop_redo(&mut self) -> Option<Arc<AnimationFrame>> {
        let frame = self.redo.pop()?;
        self.redo_bytes = self.redo_bytes.saturating_sub(frame.memory_bytes());
        Some(frame)
    }

    fn local_retained_bytes(&self) -> usize {
        let current_bytes = self
            .current_frame
            .as_ref()
            .map_or(0, |frame| frame.memory_bytes());
        current_bytes
            .saturating_add(self.history_bytes)
            .saturating_add(self.redo_bytes)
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
            needs_gpu_target: None,
            upload_frame: None,
            info_row_changed: true,
            info_row: None,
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

    fn build_tick(
        &mut self,
        needs_gpu_target: Option<(u64, AnimationInfo)>,
        upload_frame: Option<Arc<AnimationFrame>>,
    ) -> AnimationTick {
        let info_row = self.format_info_row();
        let info_row_changed = info_row != self.last_info_row;
        if info_row_changed {
            self.last_info_row.clone_from(&info_row);
        }
        AnimationTick {
            needs_gpu_target,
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
    pub(super) fn current_frame(&self) -> Option<&Arc<AnimationFrame>> {
        self.current_frame.as_ref()
    }

    #[cfg(test)]
    pub(super) fn ring_bytes(&self) -> usize {
        let (mutex, _) = self.shared.as_ref();
        lock_unpoisoned(mutex).ring_bytes
    }

    #[cfg(test)]
    pub(super) fn total_retained_bytes(&self) -> usize {
        self.ring_bytes().saturating_add(self.local_retained_bytes())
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

/// Computes the bounded ahead-of-playback frame capacity for `frame_bytes`
/// under `max_bytes`. Allows a 1-frame ring when `frame_bytes > max_bytes / 2`
/// (1 pre-decoded ring frame + `current_frame` is already double-buffered), and
/// caps at `8` frames for small animations.
pub(super) fn ring_frame_capacity(frame_bytes: usize, max_bytes: usize) -> usize {
    if frame_bytes == 0 {
        return MAX_RING_FRAMES;
    }
    let min_frames = if frame_bytes > max_bytes / 2 { 1 } else { 2 };
    (max_bytes / frame_bytes).clamp(min_frames, MAX_RING_FRAMES)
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

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

enum WorkerStream {
    Real(Box<AnimationStream>),
    #[cfg(test)]
    Custom(TestCustomStream),
}

impl WorkerStream {
    fn set_target_dimensions(&mut self, width: u32, height: u32) {
        match self {
            Self::Real(stream) => stream.set_target_dimensions(width, height),
            #[cfg(test)]
            Self::Custom(_) => {}
        }
    }

    fn next_frame(&mut self) -> Result<Option<AnimationFrame>, xl_view::decode::DecodeError> {
        match self {
            Self::Real(stream) => stream.next_frame(),
            #[cfg(test)]
            Self::Custom(stream) => {
                let frame = stream.frames.get(stream.index).cloned();
                if frame.is_some() {
                    stream.index += 1;
                }
                Ok(frame)
            }
        }
    }

    fn rewind(&mut self) -> Result<(), xl_view::decode::DecodeError> {
        match self {
            Self::Real(stream) => stream.rewind(),
            #[cfg(test)]
            Self::Custom(stream) => {
                stream.index = 0;
                Ok(())
            }
        }
    }

    fn discovered_frame_count(&self) -> Option<u32> {
        match self {
            Self::Real(stream) => stream.discovered_frame_count(),
            #[cfg(test)]
            Self::Custom(stream) => u32::try_from(stream.frames.len()).ok(),
        }
    }
}

fn run_worker(
    shared: &Arc<(Mutex<SharedState>, Condvar)>,
    limits: DecodeLimits,
    notify_ready: &ReadyCallback,
) {
    loop {
        let Some((generation, source)) = wait_for_job(shared) else {
            return;
        };

        let opened = match source {
            AnimationSource::File(path) => AnimationStream::open_file(&path, limits)
                .map(|opt| opt.map(|s| (s.info(), WorkerStream::Real(Box::new(s))))),
            #[cfg(test)]
            AnimationSource::Memory(bytes) => AnimationStream::open_memory(bytes, limits)
                .map(|opt| opt.map(|s| (s.info(), WorkerStream::Real(Box::new(s))))),
            #[cfg(test)]
            AnimationSource::Custom(factory) => {
                Ok(factory().map(|(info, s)| (info, WorkerStream::Custom(s))))
            }
        };

        let (info, mut stream) = match opened {
            Ok(Some(pair)) => pair,
            Ok(None) => continue,
            Err(error) => {
                tracing::debug!(%error, "animation stream probe failed; keeping static image");
                continue;
            }
        };

        let published = {
            let (mutex, _) = shared.as_ref();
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
            .and_then(|w| usize::try_from(target_h).ok().and_then(|h| w.checked_mul(h)))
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

fn wait_for_job(shared: &Arc<(Mutex<SharedState>, Condvar)>) -> Option<(u64, AnimationSource)> {
    let (mutex, wake) = shared.as_ref();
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
        state = wake
            .wait(state)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }
}

fn wait_for_gpu_target(
    shared: &Arc<(Mutex<SharedState>, Condvar)>,
    generation: u64,
) -> Option<(u32, u32)> {
    let (mutex, wake) = shared.as_ref();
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
        state = wake
            .wait(state)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }
}

enum WorkerStep {
    Stop,
    DecodeNext,
    Seek(SeekRequest),
}

fn wait_for_stream_slot(
    shared: &Arc<(Mutex<SharedState>, Condvar)>,
    generation: u64,
    ring_cap: usize,
    frame_bytes: usize,
) -> WorkerStep {
    let (mutex, wake) = shared.as_ref();
    let mut state = lock_unpoisoned(mutex);
    loop {
        if state.shutdown || state.generation != generation {
            return WorkerStep::Stop;
        }
        if let Some(req) = state.seek_request.take()
            && req.generation == generation
        {
            return WorkerStep::Seek(req);
        }
        let total_retained = state.ring_bytes.saturating_add(state.local_retained_bytes);
        // Always permit 1 pre-decoded frame when the ring is empty so even a
        // huge frame makes progress, while enforcing `RING_MAX_BYTES` across
        // `ring + current + history + redo` for all subsequent buffered frames.
        let over_budget =
            !state.ring.is_empty() && total_retained.saturating_add(frame_bytes) > RING_MAX_BYTES;
        let ring_full = state.ring.len() >= ring_cap || over_budget;
        if !ring_full && state.end == StreamEnd::Active {
            return WorkerStep::DecodeNext;
        }
        state = wake
            .wait(state)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }
}

enum SeekOutcome {
    Canceled,
    Delivered(u32),
    SupersededOrEof,
}

fn stream_animation_loop(
    shared: &Arc<(Mutex<SharedState>, Condvar)>,
    generation: u64,
    stream: &mut WorkerStream,
    loop_policy: LoopPolicy,
    ring_cap: usize,
    frame_bytes: usize,
    notify_ready: &ReadyCallback,
) {
    let mut completed_plays: u32 = 0;
    let mut frames_in_pass: u32 = 0;

    loop {
        match wait_for_stream_slot(shared, generation, ring_cap, frame_bytes) {
            WorkerStep::Stop => return,
            WorkerStep::Seek(req) => {
                if req.reset_loop_counter {
                    completed_plays = 0;
                }
                match perform_cancellable_seek(
                    shared,
                    generation,
                    stream,
                    req.target_frame,
                    notify_ready,
                ) {
                    SeekOutcome::Canceled => return,
                    SeekOutcome::Delivered(index) => frames_in_pass = index.saturating_add(1),
                    SeekOutcome::SupersededOrEof => frames_in_pass = 0,
                }
                continue;
            }
            WorkerStep::DecodeNext => {}
        }

        match stream.next_frame() {
            Ok(Some(frame)) => {
                frames_in_pass = frames_in_pass.saturating_add(1);
                if !publish_decoded_frame(shared, generation, frame, stream.discovered_frame_count(), notify_ready) {
                    return;
                }
            }
            Ok(None) => {
                let discovered = stream.discovered_frame_count();
                if frames_in_pass == 0 || discovered.is_some_and(|count| count <= 1) {
                    mark_stream_end(shared, generation, StreamEnd::SingleFrame, discovered.or(Some(frames_in_pass)));
                    notify_ready(generation);
                    return;
                }
                completed_plays = completed_plays.saturating_add(1);
                let should_loop = match loop_policy {
                    LoopPolicy::Infinite => true,
                    LoopPolicy::TotalPlays(max_plays) => completed_plays < max_plays.max(1),
                };
                if should_loop {
                    frames_in_pass = 0;
                    if let Err(error) = stream.rewind() {
                        tracing::warn!(%error, "failed to rewind animation stream");
                        mark_stream_end(shared, generation, StreamEnd::Eof, discovered);
                        notify_ready(generation);
                    } else if let Some(count) = discovered {
                        let (mutex, _) = shared.as_ref();
                        let mut state = lock_unpoisoned(mutex);
                        if !state.shutdown && state.generation == generation {
                            state.discovered_frame_count = Some(count);
                        }
                    }
                } else {
                    mark_stream_end(shared, generation, StreamEnd::Eof, discovered);
                    notify_ready(generation);
                }
            }
            Err(error) => {
                tracing::warn!(%error, "animation frame decode failed; pausing animation");
                mark_stream_end(shared, generation, StreamEnd::Eof, stream.discovered_frame_count());
                notify_ready(generation);
            }
        }
    }
}

/// Returns `false` when the generation was canceled or terminated on a 1-frame stream.
fn publish_decoded_frame(
    shared: &Arc<(Mutex<SharedState>, Condvar)>,
    generation: u64,
    frame: AnimationFrame,
    discovered: Option<u32>,
    notify_ready: &ReadyCallback,
) -> bool {
    let single_frame = discovered.is_some_and(|count| count <= 1);
    let frame = Arc::new(frame);
    let actual_bytes = frame.memory_bytes();
    let pushed = {
        let (mutex, _) = shared.as_ref();
        let mut state = lock_unpoisoned(mutex);
        if state.shutdown || state.generation != generation {
            return false;
        }
        if state.seek_request.is_some() {
            false
        } else {
            if let Some(count) = discovered {
                state.discovered_frame_count = Some(count);
            }
            if single_frame {
                state.end = StreamEnd::SingleFrame;
            } else {
                state.ring_bytes = state.ring_bytes.saturating_add(actual_bytes);
                state.ring.push_back(frame);
            }
            true
        }
    };
    if pushed {
        notify_ready(generation);
    }
    !single_frame
}

/// Rewinds `stream` and advances to `target_frame`, checking for cancellation or
/// a superseding seek request between every frame so large animations never
/// block navigation or rapid stepping.
fn perform_cancellable_seek(
    shared: &Arc<(Mutex<SharedState>, Condvar)>,
    generation: u64,
    stream: &mut WorkerStream,
    target_frame: u32,
    notify_ready: &ReadyCallback,
) -> SeekOutcome {
    if let Err(error) = stream.rewind() {
        tracing::warn!(%error, "failed to rewind animation for seek");
        mark_stream_end(shared, generation, StreamEnd::Eof, stream.discovered_frame_count());
        notify_ready(generation);
        return SeekOutcome::SupersededOrEof;
    }

    let mut current = 0_u32;
    loop {
        {
            let (mutex, _) = shared.as_ref();
            let state = lock_unpoisoned(mutex);
            if state.shutdown || state.generation != generation {
                return SeekOutcome::Canceled;
            }
            if state.seek_request.is_some() {
                return SeekOutcome::SupersededOrEof;
            }
        }
        match stream.next_frame() {
            Ok(Some(frame)) => {
                if current == target_frame {
                    let frame = Arc::new(frame);
                    let bytes = frame.memory_bytes();
                    let delivered = {
                        let (mutex, _) = shared.as_ref();
                        let mut state = lock_unpoisoned(mutex);
                        if state.shutdown || state.generation != generation {
                            return SeekOutcome::Canceled;
                        }
                        if state.seek_request.is_some() {
                            false
                        } else {
                            state.ring.clear();
                            state.ring_bytes = bytes;
                            state.ring.push_back(frame);
                            state.end = StreamEnd::Active;
                            true
                        }
                    };
                    if delivered {
                        notify_ready(generation);
                        return SeekOutcome::Delivered(current);
                    }
                    return SeekOutcome::SupersededOrEof;
                }
                current = current.saturating_add(1);
            }
            Ok(None) => {
                mark_stream_end(shared, generation, StreamEnd::Eof, stream.discovered_frame_count());
                notify_ready(generation);
                return SeekOutcome::SupersededOrEof;
            }
            Err(error) => {
                tracing::warn!(%error, "animation seek decode failed");
                mark_stream_end(shared, generation, StreamEnd::Eof, stream.discovered_frame_count());
                notify_ready(generation);
                return SeekOutcome::SupersededOrEof;
            }
        }
    }
}

fn mark_stream_end(
    shared: &Arc<(Mutex<SharedState>, Condvar)>,
    generation: u64,
    end: StreamEnd,
    discovered: Option<u32>,
) {
    let (mutex, _) = shared.as_ref();
    let mut state = lock_unpoisoned(mutex);
    if !state.shutdown && state.generation == generation {
        if let Some(count) = discovered {
            state.discovered_frame_count = Some(count);
        }
        state.end = end;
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
            assert!(!remaining.is_zero(), "timed out waiting for animation probe");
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
            assert!(!remaining.is_zero(), "timed out waiting for animation state");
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
        // 4K (~64 MiB) and 8K (~256 MiB) frames -> 1 pre-decoded ring frame.
        assert_eq!(
            ring_frame_capacity(mib_to_usize_bytes(64), RING_MAX_BYTES),
            1
        );
        assert_eq!(
            ring_frame_capacity(mib_to_usize_bytes(256), RING_MAX_BYTES),
            1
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
                TestCustomStream { frames, index: 0 },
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
        controller.start_for_path(&fixture_path("test_pattern-sRGB.jxl"));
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
                TestCustomStream {
                    frames: Vec::new(),
                    index: 0,
                },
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
                TestCustomStream {
                    frames: vec![mk(0), mk(1)],
                    index: 0,
                },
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

        controller.start_for_path(&fixture_path("animation.jxl"));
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
        let later = now + Duration::from_secs(5);
        assert!(controller.poll(later).upload_frame.is_none());
        controller.note_presented(later);
        assert_eq!(
            controller.deadline(),
            Some(later + Duration::from_millis(50))
        );
    }
}
