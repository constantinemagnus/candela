use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use wgpu::TextureFormat;
use xl_view::decode::{DecodedTileStore, SvgSource, SvgViewportRenderError};
use xl_view::units::{bytes_to_mib, milliseconds, u64_from_usize};

mod convolution;

use self::convolution::{ResampleError, ResamplingScratch, prepare_buffer, resample_lanczos2};
use super::mip::rgba16f_texture_budget_bytes;
use super::upload::TextureUploadLayout;
use super::{WorkReadyNotifier, WorkerContext, lock_unpoisoned};
use crate::diagnostics::panic_payload_message;

const RESAMPLING_DEBOUNCE: Duration = Duration::from_millis(50);
// Keep job scratch warm across back-to-back pan/zoom gestures, then release it
// back to the allocator once the worker has been idle. Switching images drops
// scratch immediately without waiting for this timeout.
const SCRATCH_IDLE_RELEASE: Duration = Duration::from_millis(250);

#[derive(Clone, Debug)]
pub(super) enum ResamplingSource {
    Raster(Arc<DecodedTileStore>),
    Svg(Arc<SvgSource>),
}

impl ResamplingSource {
    fn render(
        &self,
        view: ViewportRequest,
        scratch: &mut ResamplingScratch,
        is_canceled: impl Fn() -> bool + Sync,
    ) -> Result<usize, ResampleError> {
        match self {
            Self::Raster(store) => resample_lanczos2(store, view, scratch, is_canceled),
            Self::Svg(svg) => {
                scratch.retain_only_output();
                svg.render_viewport_rgba16f(
                    (view.target.width, view.target.height),
                    (view.center_x, view.center_y),
                    view.scale,
                    &mut scratch.output,
                    is_canceled,
                )
                .map_err(|error| match error {
                    SvgViewportRenderError::Canceled => ResampleError::Canceled,
                    SvgViewportRenderError::EffectBudgetExceeded(error) => {
                        ResampleError::SoftFallback(error.to_string())
                    }
                    SvgViewportRenderError::Unfaithful(reason) => {
                        ResampleError::SoftFallback(reason.to_owned())
                    }
                    SvgViewportRenderError::Failed(error) => ResampleError::Failed(error),
                })
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum ResamplingTiming {
    Debounced,
    Immediate,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct ViewportTarget {
    pub(super) width: u32,
    pub(super) height: u32,
}

impl ViewportTarget {
    const FALLBACK: Self = Self {
        width: 1,
        height: 1,
    };

    fn gpu_budget_bytes(self) -> u64 {
        rgba16f_texture_budget_bytes(self.width, self.height, 1, 1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ViewportRequest {
    target: ViewportTarget,
    center_x: f64,
    center_y: f64,
    scale: f64,
}

impl ViewportRequest {
    fn new(target: ViewportTarget, center_x: f64, center_y: f64, scale: f64) -> Option<Self> {
        if !center_x.is_finite() || !center_y.is_finite() || !scale.is_finite() || scale <= 0.0 {
            return None;
        }
        Some(Self {
            target,
            center_x,
            center_y,
            scale,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ResamplingJob {
    generation: u64,
    view: ViewportRequest,
    // INVARIANT: `None` (immediate) dispatches as soon as the worker is free,
    // so continuous SVG gestures never starve it; `Some` waits until the
    // deadline passes without a newer request. See
    // `immediate_views_skip_the_debounce_that_debounced_views_still_enforce`.
    deadline: Option<Instant>,
}

pub(super) struct ResampledViewport {
    texture: wgpu::Texture,
    elapsed: Duration,
    source_bytes: usize,
}

// A canceled job sends nothing: a newer generation always superseded it, and
// that generation's own result is the next one the UI needs to wake for.
enum ResamplingWorkResult<T = ResampledViewport> {
    Ready(ResamplingJob, T),
    SoftFallback(ResamplingJob, String),
    Failed(ResamplingJob, io::Error),
}

#[derive(Debug, Default)]
struct ResamplingWorkerState {
    generation: u64,
    pending: Option<ResamplingJob>,
    // The image of the current generation's job. Replacing it always bumps
    // the generation, so a job never renders another image's source.
    source: Option<ResamplingSource>,
    scratch_peak_bytes: usize,
    shutdown: bool,
    // Counts timed debounce waits so tests can prove immediate jobs skip them.
    #[cfg(test)]
    debounce_waits: usize,
    // Counts idle/image-release scratch drops so tests can synchronize without sleeps.
    #[cfg(test)]
    scratch_releases: usize,
}

/// Shared coordination between the UI thread and the resampling worker.
///
/// INVARIANT: `generation` and `shutdown` mirror the matching fields in `state`
/// and are updated under `state`'s lock with `Ordering::Release` so
/// `resampling_job_is_current` can check cancellation lock-free across rayon
/// worker threads.
#[derive(Debug, Default)]
struct ResamplingControl {
    state: Mutex<ResamplingWorkerState>,
    wake: Condvar,
    generation: AtomicU64,
    shutdown: AtomicBool,
}

impl ResamplingControl {
    fn shutdown(&self) {
        let mut state = lock_unpoisoned(&self.state);
        state.shutdown = true;
        state.pending = None;
        state.source = None;
        state.generation = state.generation.wrapping_add(1);
        self.shutdown.store(true, Ordering::Release);
        self.generation.store(state.generation, Ordering::Release);
        self.wake.notify_one();
    }
}

/// The surface's one viewport resampling thread. Switching images only
/// retargets it, so the UI never joins a slow `resvg::render`.
pub(super) struct ResamplingThread<T = ResampledViewport> {
    state: Arc<ResamplingControl>,
    results: Arc<Mutex<Receiver<ResamplingWorkResult<T>>>>,
    thread: Option<JoinHandle<()>>,
}

impl ResamplingThread {
    pub(super) fn spawn(context: WorkerContext) -> Result<Self, io::Error> {
        let notify_ready = Arc::clone(&context.work_ready);
        Self::spawn_with(notify_ready, move |source, job, scratch, state| {
            resample_job(
                source,
                &context.device,
                &context.queue,
                job,
                scratch,
                state,
                &context.submission_lock,
            )
        })
    }
}

impl<T: Send + 'static> ResamplingThread<T> {
    fn spawn_with(
        notify_ready: WorkReadyNotifier,
        process: impl FnMut(
            &ResamplingSource,
            ResamplingJob,
            &mut ResamplingScratch,
            &Arc<ResamplingControl>,
        ) -> Result<T, ResampleError>
        + Send
        + 'static,
    ) -> Result<Self, io::Error> {
        let state = Arc::new(ResamplingControl::default());
        let worker_state = Arc::clone(&state);
        let (result_sender, results) = mpsc::channel();
        let thread = std::thread::Builder::new()
            .name("xl-view-viewport-resample".to_owned())
            .spawn(move || {
                run_resampling_worker(&worker_state, &result_sender, &notify_ready, process);
            })?;
        Ok(Self {
            state,
            results: Arc::new(Mutex::new(results)),
            thread: Some(thread),
        })
    }

    pub(super) fn is_running(&self) -> bool {
        self.thread
            .as_ref()
            .is_some_and(|thread| !thread.is_finished())
    }

    fn attach(&self, source: ResamplingSource) -> ResamplingWorker<T> {
        ResamplingWorker {
            state: Arc::clone(&self.state),
            results: Arc::clone(&self.results),
            source,
        }
    }
}

impl<T> Drop for ResamplingThread<T> {
    fn drop(&mut self) {
        self.state.shutdown();
        if let Some(thread) = self.thread.take()
            && let Err(payload) = thread.join()
        {
            tracing::error!(
                panic = panic_payload_message(payload.as_ref()),
                "viewport resampling worker panicked"
            );
        }
    }
}

/// One image's link to the shared `ResamplingThread`.
struct ResamplingWorker<T = ResampledViewport> {
    state: Arc<ResamplingControl>,
    results: Arc<Mutex<Receiver<ResamplingWorkResult<T>>>>,
    source: ResamplingSource,
}

impl<T> ResamplingWorker<T> {
    fn scratch_peak_bytes(&self) -> usize {
        lock_unpoisoned(&self.state.state).scratch_peak_bytes
    }

    /// Returns the request's generation. The shared thread numbers requests
    /// from every image, so a late result for another image never matches.
    /// The one pending slot keeps only the latest request, and the new
    /// generation cancels an in-flight render at its next check.
    fn replace(&self, view: Option<ViewportRequest>, timing: ResamplingTiming) -> u64 {
        let mut state = lock_unpoisoned(&self.state.state);
        state.generation = state.generation.wrapping_add(1);
        let generation = state.generation;
        self.state.generation.store(generation, Ordering::Release);
        state.pending = view.map(|view| ResamplingJob {
            generation,
            view,
            deadline: match timing {
                ResamplingTiming::Immediate => None,
                ResamplingTiming::Debounced => Some(Instant::now() + RESAMPLING_DEBOUNCE),
            },
        });
        state.source = view.map(|_| self.source.clone());
        self.state.wake.notify_one();
        generation
    }

    /// Retires this image's request without waiting for the thread. An
    /// in-flight render stops at its next cancellation check, and a result it
    /// still sends fails the generation test.
    fn release(&self, generation: u64) {
        let mut state = lock_unpoisoned(&self.state.state);
        // A newer image may already own the thread.
        if state.generation != generation {
            return;
        }
        state.generation = state.generation.wrapping_add(1);
        self.state
            .generation
            .store(state.generation, Ordering::Release);
        state.pending = None;
        state.source = None;
        state.scratch_peak_bytes = 0;
        self.state.wake.notify_one();
    }
}

enum ResamplerLifecycle {
    Unavailable,
    Available(AvailableResampler),
}

struct AvailableResampler {
    worker: ResamplingWorker,
    generation: u64,
    phase: ResamplerPhase,
}

impl Drop for AvailableResampler {
    fn drop(&mut self) {
        self.worker.release(self.generation);
    }
}

enum ResamplerPhase {
    Inactive,
    // Pending work uses the one-pixel fallback binding.
    Pending(ViewportRequest),
    // Active work owns the completed texture represented by `ViewportResampler::texture`.
    Active(ViewportRequest),
}

impl ResamplerPhase {
    fn desired(&self) -> Option<ViewportRequest> {
        match self {
            Self::Pending(request) | Self::Active(request) => Some(*request),
            Self::Inactive => None,
        }
    }

    fn active_target(&self) -> Option<ViewportTarget> {
        match self {
            Self::Active(request) => Some(request.target),
            Self::Inactive | Self::Pending(_) => None,
        }
    }

    fn is_active(&self) -> bool {
        matches!(self, Self::Active(_))
    }

    fn replace_request(&mut self, desired: Option<ViewportRequest>) -> bool {
        let binding_changed = self.active_target().is_some();
        *self = desired.map_or(Self::Inactive, Self::Pending);
        binding_changed
    }
}

impl ResamplerLifecycle {
    fn attach(thread: Option<&ResamplingThread>, source: ResamplingSource) -> Self {
        match thread {
            Some(thread) => Self::Available(AvailableResampler {
                worker: thread.attach(source),
                generation: 0,
                phase: ResamplerPhase::Inactive,
            }),
            None => Self::Unavailable,
        }
    }

    fn worker_available(&self) -> bool {
        matches!(self, Self::Available(_))
    }

    fn desired(&self) -> Option<ViewportRequest> {
        match self {
            Self::Unavailable => None,
            Self::Available(available) => available.phase.desired(),
        }
    }

    fn active_target(&self) -> Option<ViewportTarget> {
        match self {
            Self::Unavailable => None,
            Self::Available(available) => available.phase.active_target(),
        }
    }

    fn is_active(&self) -> bool {
        matches!(self, Self::Available(available) if available.phase.is_active())
    }

    fn is_current(&self, job: ResamplingJob) -> bool {
        match self {
            Self::Available(available) => {
                job.generation == available.generation
                    && matches!(
                        &available.phase,
                        ResamplerPhase::Pending(request) if *request == job.view
                    )
            }
            Self::Unavailable => false,
        }
    }

    fn replace_request(
        &mut self,
        desired: Option<ViewportRequest>,
        timing: ResamplingTiming,
    ) -> bool {
        let Self::Available(available) = self else {
            return false;
        };
        let binding_changed = available.phase.replace_request(desired);
        available.generation = available.worker.replace(desired, timing);
        binding_changed
    }

    // Generation and phase must both match before the caller installs a texture.
    fn accept_result<T>(&mut self, result: &ResamplingWorkResult<T>) -> bool {
        match result {
            ResamplingWorkResult::Ready(job, _) if self.is_current(*job) => {
                self.mark_ready(job.view);
            }
            ResamplingWorkResult::SoftFallback(job, reason) if self.is_current(*job) => {
                tracing::debug!(%reason, "SVG viewport cannot render. Keeping coarse preview");
                self.mark_failed();
            }
            ResamplingWorkResult::Failed(job, error) if self.is_current(*job) => {
                tracing::warn!(%error, "viewport resampling failed. Keeping tiles or coarse preview");
                self.mark_failed();
            }
            ResamplingWorkResult::Failed(job, error) => {
                tracing::debug!(%error, generation = job.generation, "discarding stale viewport resampling failure");
                return false;
            }
            ResamplingWorkResult::Ready(..) | ResamplingWorkResult::SoftFallback(..) => {
                return false;
            }
        }
        true
    }

    fn mark_ready(&mut self, request: ViewportRequest) {
        if let Self::Available(available) = self {
            available.phase = ResamplerPhase::Active(request);
        }
    }

    fn mark_failed(&mut self) {
        if let Self::Available(available) = self {
            available.phase = ResamplerPhase::Inactive;
        }
    }

    fn disconnect(&mut self) -> bool {
        let binding_changed = self.active_target().is_some();
        *self = Self::Unavailable;
        binding_changed
    }

    #[cfg(test)]
    fn current_request(&self) -> Option<(u64, ViewportRequest)> {
        let Self::Available(available) = self else {
            return None;
        };
        available
            .phase
            .desired()
            .map(|request| (available.generation, request))
    }
}

pub(super) struct ViewportResampler {
    // Presentation always needs a valid binding. The lifecycle says whether this is
    // the fallback or the active resampled viewport.
    texture: wgpu::Texture,
    lifecycle: ResamplerLifecycle,
    allow_unit_scale: bool,
    memory_limit_bytes: u64,
    requests: u64,
    discarded_results: u64,
    completions: u64,
    last_elapsed: Option<Duration>,
    last_source_bytes: usize,
}

impl ViewportResampler {
    pub(super) fn fallback(device: &wgpu::Device, memory_limit_bytes: u64) -> Self {
        Self {
            texture: create_resampled_texture(device, ViewportTarget::FALLBACK),
            lifecycle: ResamplerLifecycle::Unavailable,
            allow_unit_scale: false,
            memory_limit_bytes,
            requests: 0,
            discarded_results: 0,
            completions: 0,
            last_elapsed: None,
            last_source_bytes: 0,
        }
    }

    pub(super) fn active(
        device: &wgpu::Device,
        thread: Option<&ResamplingThread>,
        source: ResamplingSource,
        memory_limit_bytes: u64,
    ) -> Self {
        let mut resampler = Self::fallback(device, memory_limit_bytes);
        resampler.allow_unit_scale = matches!(source, ResamplingSource::Svg(_));
        resampler.lifecycle = ResamplerLifecycle::attach(thread, source);
        resampler
    }

    pub(super) fn is_active(&self) -> bool {
        self.lifecycle.is_active()
    }

    pub(super) fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }

    pub(super) fn gpu_bytes(&self) -> u64 {
        self.lifecycle
            .active_target()
            .map_or(0, ViewportTarget::gpu_budget_bytes)
    }

    pub(super) fn scratch_peak_bytes(&self) -> u64 {
        match &self.lifecycle {
            ResamplerLifecycle::Unavailable => 0,
            ResamplerLifecycle::Available(available) => {
                u64_from_usize(available.worker.scratch_peak_bytes())
            }
        }
    }

    pub(super) fn set_memory_limit_bytes(&mut self, memory_limit_bytes: u64) {
        self.memory_limit_bytes = memory_limit_bytes;
    }

    /// Returns true when presentation must rebuild the texture binding.
    pub(super) fn request_view(
        &mut self,
        device: &wgpu::Device,
        viewport_dimensions: (u32, u32),
        view_transform: Option<super::view::ViewTransform>,
        maximum_texture_dimension: u32,
        timing: ResamplingTiming,
    ) -> bool {
        let desired = view_transform
            .and_then(|view| {
                // Resampled in the image's own orientation. The presentation
                // shader turns the result.
                resampling_target(
                    view.rotation().image_sides(viewport_dimensions),
                    view.scale(),
                    self.memory_limit_bytes,
                    maximum_texture_dimension,
                    self.allow_unit_scale,
                )
                .and_then(|target| {
                    let center = view.center();
                    ViewportRequest::new(target, center.x, center.y, view.scale())
                })
            })
            .filter(|_| self.lifecycle.worker_available());
        if desired == self.lifecycle.desired() {
            return false;
        }

        let binding_changed = self.lifecycle.replace_request(desired, timing);
        if binding_changed {
            self.texture = create_resampled_texture(device, ViewportTarget::FALLBACK);
        }
        if desired.is_some() {
            self.requests = self.requests.saturating_add(1);
        }
        binding_changed
    }

    /// Returns true when presentation must rebuild the resampled texture binding.
    pub(super) fn process_completions(&mut self, device: &wgpu::Device) -> bool {
        let mut binding_changed = false;
        loop {
            let result = match &self.lifecycle {
                ResamplerLifecycle::Unavailable => break,
                ResamplerLifecycle::Available(available) => {
                    let received = lock_unpoisoned(&available.worker.results).try_recv();
                    match received {
                        Ok(result) => result,
                        Err(TryRecvError::Empty) => break,
                        Err(TryRecvError::Disconnected) => {
                            tracing::warn!("viewport resampling worker stopped unexpectedly");
                            if self.lifecycle.disconnect() {
                                self.texture =
                                    create_resampled_texture(device, ViewportTarget::FALLBACK);
                                binding_changed = true;
                            }
                            break;
                        }
                    }
                }
            };
            if !self.lifecycle.accept_result(&result) {
                self.discarded_results = self.discarded_results.saturating_add(1);
            } else if let ResamplingWorkResult::Ready(_, ready) = result {
                self.texture = ready.texture;
                self.completions = self.completions.saturating_add(1);
                self.last_elapsed = Some(ready.elapsed);
                self.last_source_bytes = ready.source_bytes;
                binding_changed = true;
            }
        }
        binding_changed
    }

    pub(super) fn status(&self) -> String {
        let state = match &self.lifecycle {
            ResamplerLifecycle::Available(AvailableResampler {
                phase: ResamplerPhase::Active(request),
                ..
            }) => {
                format!("active {}x{}", request.target.width, request.target.height)
            }
            ResamplerLifecycle::Available(AvailableResampler {
                phase: ResamplerPhase::Pending(request),
                ..
            }) => {
                format!("pending {}x{}", request.target.width, request.target.height)
            }
            ResamplerLifecycle::Unavailable
            | ResamplerLifecycle::Available(AvailableResampler {
                phase: ResamplerPhase::Inactive,
                ..
            }) => "inactive".to_owned(),
        };
        let elapsed = self.last_elapsed.map_or_else(
            || "n/a".to_owned(),
            |value| format!("{:.2} ms", milliseconds(value)),
        );
        format!(
            "{state} (requests {}, completions {}, discarded {}, last resample {elapsed}, source {:.2} MiB)",
            self.requests,
            self.completions,
            self.discarded_results,
            bytes_to_mib(u64_from_usize(self.last_source_bytes)),
        )
    }
}

pub(super) fn resampling_target(
    (viewport_width, viewport_height): (u32, u32),
    scale: f64,
    memory_limit_bytes: u64,
    maximum_texture_dimension: u32,
    allow_unit_scale: bool,
) -> Option<ViewportTarget> {
    if viewport_width == 0
        || viewport_height == 0
        || !scale.is_finite()
        || scale <= 0.0
        || (!allow_unit_scale && scale.to_bits() == 1.0_f64.to_bits())
        || viewport_width > maximum_texture_dimension
        || viewport_height > maximum_texture_dimension
    {
        return None;
    }
    let target = ViewportTarget {
        width: viewport_width,
        height: viewport_height,
    };
    if target.gpu_budget_bytes() > memory_limit_bytes {
        return None;
    }
    Some(target)
}

pub(super) fn required_resampling_gpu_bytes(
    viewport_dimensions: (u32, u32),
    scale: f64,
    maximum_texture_dimension: u32,
    allow_unit_scale: bool,
) -> Option<u64> {
    resampling_target(
        viewport_dimensions,
        scale,
        u64::MAX,
        maximum_texture_dimension,
        allow_unit_scale,
    )
    .map(ViewportTarget::gpu_budget_bytes)
}

fn run_resampling_worker<T>(
    state: &Arc<ResamplingControl>,
    results: &mpsc::Sender<ResamplingWorkResult<T>>,
    notify_ready: &WorkReadyNotifier,
    mut process: impl FnMut(
        &ResamplingSource,
        ResamplingJob,
        &mut ResamplingScratch,
        &Arc<ResamplingControl>,
    ) -> Result<T, ResampleError>,
) {
    // Reuse scratch across back-to-back pan/zoom jobs to avoid re-faulting ~80 MiB
    // on every view step. `next_job` releases it immediately when the image is
    // released or after `SCRATCH_IDLE_RELEASE` once the worker goes idle.
    let mut scratch = ResamplingScratch::default();
    while let Some(job) = next_job(state, &mut scratch) {
        // A replacement can retire the job before its source is read.
        let Some(source) = current_source(state, job.generation) else {
            continue;
        };
        let outcome = process(&source, job, &mut scratch, state);
        record_scratch_peak(state, scratch.allocated_bytes());
        drop(source);
        let result = match outcome {
            Ok(ready) => ResamplingWorkResult::Ready(job, ready),
            Err(ResampleError::SoftFallback(reason)) => {
                ResamplingWorkResult::SoftFallback(job, reason)
            }
            // A newer generation superseded the job and brings its own
            // result, so waking the UI now would only redraw a stale frame.
            Err(ResampleError::Canceled) => continue,
            Err(ResampleError::Failed(error)) => ResamplingWorkResult::Failed(job, error),
        };
        if results.send(result).is_err() {
            return;
        }
        notify_ready();
    }
}

fn current_source(shared: &Arc<ResamplingControl>, generation: u64) -> Option<ResamplingSource> {
    let state = lock_unpoisoned(&shared.state);
    if state.shutdown || state.generation != generation {
        return None;
    }
    state.source.clone()
}

fn resample_job(
    source: &ResamplingSource,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    job: ResamplingJob,
    scratch: &mut ResamplingScratch,
    state: &Arc<ResamplingControl>,
    submission_lock: &Mutex<()>,
) -> Result<ResampledViewport, ResampleError> {
    let started = Instant::now();
    let source_bytes = source.render(job.view, scratch, || {
        !resampling_job_is_current(state, job.generation)
    })?;
    if matches!(source, ResamplingSource::Svg(_)) {
        // The pixmap overlaps output conversion, but is gone by the time
        // upload staging is allocated. Record the two peaks separately.
        record_scratch_peak(
            state,
            scratch.allocated_bytes().saturating_add(source_bytes),
        );
    }
    if !resampling_job_is_current(state, job.generation) {
        return Err(ResampleError::Canceled);
    }
    let texture = create_resampled_texture(device, job.view.target);
    upload_resampled_texture(
        queue,
        &texture,
        job,
        &scratch.output,
        &mut scratch.upload_staging,
        state,
        submission_lock,
    )?;
    if !resampling_job_is_current(state, job.generation) {
        return Err(ResampleError::Canceled);
    }
    Ok(ResampledViewport {
        texture,
        elapsed: started.elapsed(),
        source_bytes,
    })
}

fn record_scratch_peak(shared: &Arc<ResamplingControl>, bytes: usize) {
    let mut state = lock_unpoisoned(&shared.state);
    state.scratch_peak_bytes = state.scratch_peak_bytes.max(bytes);
}

/// Waits for a request and returns it once it is due, or `None` on shutdown.
/// An immediate request (no deadline) is due at once; a debounced one is due
/// when its deadline passes without a newer request.
///
/// INVARIANT: retained scratch is released outside the mutex lock immediately
/// when no image owns the worker (or on shutdown), and after
/// `SCRATCH_IDLE_RELEASE` once the worker is idle, so idle memory returns to 0
/// (`worker_reuses_scratch_across_jobs_and_releases_when_idle`).
#[inline(never)] // Keep blocking mutex/condvar state out of the worker's processing frame.
fn next_job(
    shared: &Arc<ResamplingControl>,
    scratch: &mut ResamplingScratch,
) -> Option<ResamplingJob> {
    let mut state = lock_unpoisoned(&shared.state);
    let mut waiting: Option<ResamplingJob> = None;
    let mut scratch_deadline: Option<Instant> = None;
    loop {
        if state.shutdown {
            drop(state);
            *scratch = ResamplingScratch::default();
            return None;
        }
        // Every replacement carries a new generation. A newer request takes
        // over the wait, and a cleared one ends it.
        if let Some(job) = state.pending.take() {
            waiting = Some(job);
            scratch_deadline = None;
        } else if waiting.is_some_and(|job| job.generation != state.generation) {
            waiting = None;
        }
        if state.source.is_none() && scratch.allocated_bytes() > 0 {
            let old = std::mem::take(scratch);
            scratch_deadline = None;
            #[cfg(test)]
            {
                state.scratch_releases = state.scratch_releases.saturating_add(1);
                shared.wake.notify_all();
            }
            drop(state);
            drop(old);
            state = lock_unpoisoned(&shared.state);
            continue;
        }
        let Some(job) = waiting else {
            if scratch.allocated_bytes() > 0 {
                let now = Instant::now();
                let deadline = *scratch_deadline.get_or_insert(now + SCRATCH_IDLE_RELEASE);
                if now >= deadline {
                    let old = std::mem::take(scratch);
                    scratch_deadline = None;
                    #[cfg(test)]
                    {
                        state.scratch_releases = state.scratch_releases.saturating_add(1);
                        shared.wake.notify_all();
                    }
                    drop(state);
                    drop(old);
                    state = lock_unpoisoned(&shared.state);
                    continue;
                }
                state = shared
                    .wake
                    .wait_timeout(state, deadline.saturating_duration_since(now))
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .0;
                continue;
            }
            state = shared
                .wake
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            continue;
        };
        let Some(deadline) = job.deadline else {
            return Some(job);
        };
        let now = Instant::now();
        if now >= deadline {
            return Some(job);
        }
        // Let the wakeup test synchronize on the worker entering this wait.
        #[cfg(test)]
        {
            state.debounce_waits = state.debounce_waits.saturating_add(1);
            shared.wake.notify_all();
        }
        state = shared
            .wake
            .wait_timeout(state, deadline.saturating_duration_since(now))
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .0;
    }
}

fn resampling_job_is_current(shared: &Arc<ResamplingControl>, generation: u64) -> bool {
    !shared.shutdown.load(Ordering::Acquire)
        && shared.generation.load(Ordering::Acquire) == generation
}

fn create_resampled_texture(device: &wgpu::Device, target: ViewportTarget) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("resampled canonical viewport"),
        size: wgpu::Extent3d {
            width: target.width,
            height: target.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    })
}

fn upload_resampled_texture(
    queue: &wgpu::Queue,
    texture: &wgpu::Texture,
    job: ResamplingJob,
    pixels: &[u8],
    staging: &mut Vec<u8>,
    state: &Arc<ResamplingControl>,
    submission_lock: &Mutex<()>,
) -> Result<(), ResampleError> {
    let upload_layout = TextureUploadLayout::rgba16f(
        job.view.target.width,
        job.view.target.height,
        "resampling upload",
    )?;
    upload_layout.validate_source_len(pixels.len())?;
    prepare_buffer(
        staging,
        upload_layout.staging_bytes(),
        "resampling upload staging",
    )?;
    for stripe in upload_layout.stripes() {
        if !resampling_job_is_current(state, job.generation) {
            return Err(ResampleError::Canceled);
        }
        upload_layout.copy_stripe(pixels, stripe, staging);
        let _submission_guard = lock_unpoisoned(submission_lock);
        if !resampling_job_is_current(state, job.generation) {
            return Err(ResampleError::Canceled);
        }
        upload_layout.write_stripe(queue, texture, 0, staging, stripe);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::test_utils::request_native_test_gpu;

    pub(super) fn centered_view(
        source: (u32, u32),
        target: (u32, u32),
        scale: f64,
    ) -> ViewportRequest {
        ViewportRequest {
            target: ViewportTarget {
                width: target.0,
                height: target.1,
            },
            center_x: f64::from(source.0) * 0.5,
            center_y: f64::from(source.1) * 0.5,
            scale,
        }
    }

    fn test_source() -> ResamplingSource {
        use xl_view::decode::{DecodeLimits, decode_memory};

        let image = decode_memory(b"P1\n1 1\n0\n", DecodeLimits::from_memory_ceiling_mib(1))
            .expect("1x1 PBM");
        ResamplingSource::Raster(Arc::clone(&image.store))
    }

    fn test_worker(
        state: Arc<ResamplingControl>,
        results: Receiver<ResamplingWorkResult>,
    ) -> ResamplingWorker {
        ResamplingWorker {
            state,
            results: Arc::new(Mutex::new(results)),
            source: test_source(),
        }
    }

    fn available_test_lifecycle(results: Receiver<ResamplingWorkResult>) -> ResamplerLifecycle {
        let state = Arc::new(ResamplingControl::default());
        ResamplerLifecycle::Available(AvailableResampler {
            worker: test_worker(state, results),
            generation: 0,
            phase: ResamplerPhase::Inactive,
        })
    }

    #[test]
    fn lifecycle_tracks_pending_active_and_unavailable_states() {
        let (_result_sender, results) = mpsc::channel();
        let request = centered_view((100, 100), (40, 30), 0.5);
        let mut lifecycle = available_test_lifecycle(results);
        let job = ResamplingJob {
            generation: 1,
            view: request,
            deadline: None,
        };

        assert!(!lifecycle.replace_request(Some(request), ResamplingTiming::Debounced));
        assert_eq!(lifecycle.desired(), Some(request));
        assert!(lifecycle.is_current(job));
        assert!(!lifecycle.is_active());
        assert!(lifecycle.active_target().is_none());

        lifecycle.mark_ready(request);
        assert!(!lifecycle.is_current(job));
        assert!(lifecycle.is_active());
        assert_eq!(lifecycle.active_target(), Some(request.target));

        assert!(lifecycle.replace_request(Some(request), ResamplingTiming::Debounced));
        assert!(!lifecycle.is_active());
        assert!(lifecycle.active_target().is_none());
        lifecycle.mark_failed();
        assert!(!lifecycle.is_active());
        assert!(lifecycle.desired().is_none());
        assert!(lifecycle.active_target().is_none());

        assert!(!lifecycle.replace_request(Some(request), ResamplingTiming::Debounced));
        assert!(!lifecycle.is_active());
        assert!(lifecycle.active_target().is_none());

        assert!(!lifecycle.disconnect());
        assert!(!lifecycle.worker_available());
        assert!(lifecycle.desired().is_none());
        assert!(lifecycle.active_target().is_none());

        let (_result_sender, results) = mpsc::channel();
        let mut lifecycle = available_test_lifecycle(results);
        assert!(!lifecycle.replace_request(Some(request), ResamplingTiming::Debounced));
        lifecycle.mark_ready(request);
        assert!(lifecycle.disconnect());
        assert!(!lifecycle.worker_available());
        assert!(lifecycle.active_target().is_none());
    }

    #[test]
    fn returning_to_the_same_view_discards_stale_results_and_recovers_after_fallback() {
        let (_sender, results) = mpsc::channel();
        let mut lifecycle = available_test_lifecycle(results);
        let ResamplerLifecycle::Available(available) = &lifecycle else {
            panic!("test worker should be available");
        };
        let state = Arc::clone(&available.worker.state);
        let view = centered_view((64, 64), (64, 64), 1.0);
        let away = ViewportRequest { scale: 2.0, ..view };
        let request = |lifecycle: &mut ResamplerLifecycle, view| {
            lifecycle.replace_request(Some(view), ResamplingTiming::Immediate);
            next_job(&state, &mut ResamplingScratch::default()).expect("queued test job")
        };

        let old = request(&mut lifecycle, view);
        let other = request(&mut lifecycle, away);
        let current = request(&mut lifecycle, view);
        assert_eq!(old.view, current.view);
        assert!(!lifecycle.accept_result(&ResamplingWorkResult::Ready(old, ())));
        let fallback =
            |job| ResamplingWorkResult::<()>::SoftFallback(job, "over budget".to_owned());
        assert!(!lifecycle.accept_result(&fallback(other)));
        assert!(lifecycle.is_current(current));
        assert!(!lifecycle.is_active());

        assert!(lifecycle.accept_result(&fallback(current)));
        assert_eq!(lifecycle.desired(), None);
        assert!(!lifecycle.is_active());
        assert!(lifecycle.worker_available());
        let retry = request(&mut lifecycle, view);
        assert!(lifecycle.accept_result(&ResamplingWorkResult::Ready(retry, ())));
        assert_eq!(lifecycle.active_target(), Some(view.target));
    }

    #[test]
    fn viewport_request_rejects_invalid_floating_point_inputs() {
        let target = ViewportTarget {
            width: 40,
            height: 30,
        };
        assert!(ViewportRequest::new(target, 50.0, 50.0, 0.5).is_some());
        for (center_x, center_y) in [
            (f64::NAN, 50.0),
            (50.0, f64::NAN),
            (f64::INFINITY, 50.0),
            (50.0, f64::NEG_INFINITY),
        ] {
            assert!(ViewportRequest::new(target, center_x, center_y, 0.5).is_none());
        }
        for scale in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.5] {
            assert!(ViewportRequest::new(target, 50.0, 50.0, scale).is_none());
        }
    }

    #[test]
    fn scratch_peak_preserves_the_largest_observation() {
        let state = Arc::new(ResamplingControl::default());
        record_scratch_peak(&state, 1_024);
        record_scratch_peak(&state, 512);
        assert_eq!(lock_unpoisoned(&state.state).scratch_peak_bytes, 1_024);
    }

    #[test]
    fn worker_deadline_tracks_request_timing() {
        let (_sender, results) = mpsc::channel();
        let ResamplerLifecycle::Available(available) = available_test_lifecycle(results) else {
            panic!("test worker should be available");
        };
        let worker = &available.worker;
        let request = centered_view((10, 10), (10, 10), 1.0);
        let queued = || {
            lock_unpoisoned(&worker.state.state)
                .pending
                .expect("queued job")
        };

        worker.replace(Some(request), ResamplingTiming::Immediate);
        assert_eq!(queued().deadline, None, "immediate jobs never debounce");

        let before = Instant::now();
        worker.replace(Some(request), ResamplingTiming::Debounced);
        let after = Instant::now();
        let deadline = queued().deadline.expect("debounced jobs carry a deadline");
        assert!((before + RESAMPLING_DEBOUNCE..=after + RESAMPLING_DEBOUNCE).contains(&deadline));
    }

    #[test]
    fn svg_resampling_distinguishes_cancellation_from_effect_failure() {
        use xl_view::decode::{DecodeLimits, decode_memory};

        let bytes = br#"<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64">
            <defs><pattern id="p" width="4" height="4" patternUnits="userSpaceOnUse">
                <rect width="4" height="4" fill="white"/>
            </pattern></defs>
            <rect width="64" height="64" fill="url(#p)"/>
        </svg>"#;
        let image = decode_memory(bytes, DecodeLimits::from_memory_ceiling_mib(2)).expect("SVG");
        let source = ResamplingSource::Svg(Arc::clone(image.svg.as_ref().expect("SVG source")));
        let mut scratch = ResamplingScratch::default();
        let view = centered_view((64, 64), (64, 64), 1.0);
        for cancel_at in [1, 2, 3, 5] {
            let checks = std::sync::atomic::AtomicUsize::new(0);
            let result = source.render(view, &mut scratch, || {
                checks.fetch_add(1, Ordering::Relaxed) + 1 == cancel_at
            });
            assert!(matches!(result, Err(ResampleError::Canceled)));
        }
        let zoom = ViewportRequest {
            scale: 4096.0,
            ..view
        };
        assert!(matches!(
            source.render(zoom, &mut scratch, || false),
            Err(ResampleError::SoftFallback(_))
        ));
        // At 0.1x the 4 px tile would vanish, so the preview stays.
        let zoomed_out = ViewportRequest { scale: 0.1, ..view };
        assert!(matches!(
            source.render(zoomed_out, &mut scratch, || false),
            Err(ResampleError::SoftFallback(_))
        ));
        let bytes = source
            .render(view, &mut scratch, || false)
            .expect("render after failure");
        assert_eq!(bytes, 64 * 64 * 4);
        assert_eq!(scratch.output.len(), 64 * 64 * 8);
    }

    #[test]
    fn immediate_request_wakes_a_worker_waiting_for_debounce() {
        let (_sender, results) = mpsc::channel();
        let ResamplerLifecycle::Available(available) = available_test_lifecycle(results) else {
            panic!("test worker should be available");
        };
        let worker = &available.worker;
        let first = centered_view((100, 100), (20, 20), 0.5);
        let latest = centered_view((100, 100), (30, 20), 1.0);
        assert_eq!(worker.replace(Some(first), ResamplingTiming::Debounced), 1);
        let mut guard = lock_unpoisoned(&worker.state.state);
        // Stretch only the old deadline so the test doesn't depend on a
        // scheduler reliably running both threads within 50 ms.
        guard.pending.as_mut().expect("debounced job").deadline =
            Some(Instant::now() + Duration::from_secs(10));
        let shared = Arc::clone(&worker.state);
        let (sender, received) = mpsc::channel();
        let consumer = std::thread::spawn(move || {
            let _ = sender.send(next_job(&shared, &mut ResamplingScratch::default()));
        });
        let (guard, _) = worker
            .state
            .wake
            .wait_timeout_while(guard, Duration::from_secs(2), |state| {
                state.pending.is_some()
            })
            .expect("worker lock");
        assert!(
            guard.pending.is_none(),
            "worker must be waiting on the old deadline"
        );
        drop(guard);
        assert_eq!(worker.replace(Some(latest), ResamplingTiming::Immediate), 2);
        let job = received
            .recv_timeout(Duration::from_secs(2))
            .expect("replacement must wake the worker before the old deadline")
            .expect("worker still running");
        consumer.join().expect("worker should exit after one job");
        assert_eq!(job.generation, 2);
        assert_eq!(job.view, latest);
        assert_eq!(job.deadline, None);
    }

    #[test]
    fn immediate_views_coalesce_to_the_latest_and_cancel_in_flight_work_silently() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let wait = Duration::from_secs(5);
        let notifications = Arc::new(AtomicUsize::new(0));
        let notified = Arc::clone(&notifications);
        let (started_sender, started) = mpsc::channel::<ResamplingJob>();
        let (resume_sender, resume) = mpsc::channel::<()>();
        let (canceled_sender, canceled) = mpsc::channel::<u64>();
        let mut renders = 0_usize;
        let thread = ResamplingThread::<()>::spawn_with(
            Arc::new(move || {
                notified.fetch_add(1, Ordering::SeqCst);
            }),
            move |_, job, _, state| {
                renders += 1;
                started_sender.send(job).expect("test is listening");
                if renders > 1 {
                    return Ok(());
                }
                // Block mid-render until the gesture has moved on, then hit
                // a cancellation check like a real render does.
                resume
                    .recv_timeout(Duration::from_secs(10))
                    .expect("resume");
                if resampling_job_is_current(state, job.generation) {
                    return Err(ResampleError::Failed(io::Error::other(
                        "in-flight view was not superseded",
                    )));
                }
                canceled_sender
                    .send(job.generation)
                    .expect("test is listening");
                Err(ResampleError::Canceled)
            },
        )
        .expect("spawn resampling thread");
        let worker = thread.attach(test_source());
        let views =
            [0.5, 0.75, 1.25, 1.5, 2.0].map(|scale| centered_view((100, 100), (40, 30), scale));

        let first = worker.replace(Some(views[0]), ResamplingTiming::Immediate);
        let in_flight = started.recv_timeout(wait).expect("the first view starts");
        assert_eq!(
            (in_flight.generation, in_flight.view, in_flight.deadline),
            (first, views[0], None)
        );

        // A rapid gesture while the worker is busy.
        let mut latest = first;
        for view in &views[1..] {
            latest = worker.replace(Some(*view), ResamplingTiming::Immediate);
        }
        assert_eq!(latest, first.wrapping_add(4));
        {
            let state = lock_unpoisoned(&thread.state.state);
            assert_eq!(
                state.pending.map(|job| (job.generation, job.view)),
                Some((latest, views[4])),
                "the single pending slot keeps only the latest view"
            );
        }

        resume_sender.send(()).expect("the first render is waiting");
        assert_eq!(canceled.recv_timeout(wait), Ok(first));
        let next = started.recv_timeout(wait).expect("the latest view starts");
        assert_eq!(
            (next.generation, next.view, next.deadline),
            (latest, views[4], None)
        );
        let result = lock_unpoisoned(&thread.results)
            .recv_timeout(wait)
            .expect("the latest view completes");
        assert!(matches!(
            result,
            ResamplingWorkResult::Ready(job, ()) if job.generation == latest && job.view == views[4]
        ));

        // Joining the worker settles every send and notification.
        let results = Arc::clone(&thread.results);
        drop(thread);
        assert!(
            started.try_recv().is_err(),
            "intermediate views must never start"
        );
        assert!(
            matches!(
                lock_unpoisoned(&results).try_recv(),
                Err(TryRecvError::Disconnected)
            ),
            "the canceled view must not send a result"
        );
        assert_eq!(
            notifications.load(Ordering::SeqCst),
            1,
            "only the completed view wakes the UI"
        );
    }

    #[test]
    fn immediate_views_skip_the_debounce_that_debounced_views_still_enforce() {
        let wait = Duration::from_secs(5);
        let thread = ResamplingThread::<()>::spawn_with(Arc::new(|| {}), |_, _, _, _| Ok(()))
            .expect("spawn resampling thread");
        let worker = thread.attach(test_source());
        let receive = || match lock_unpoisoned(&thread.results)
            .recv_timeout(wait)
            .expect("worker result")
        {
            ResamplingWorkResult::Ready(job, ()) => job,
            ResamplingWorkResult::SoftFallback(..) | ResamplingWorkResult::Failed(..) => {
                panic!("test renders always succeed")
            }
        };
        let debounce_waits = || lock_unpoisoned(&thread.state.state).debounce_waits;

        // Sequential mid-gesture views each complete without a debounce wait.
        for scale in [0.5, 0.75, 1.25, 1.5] {
            let view = centered_view((100, 100), (40, 30), scale);
            let generation = worker.replace(Some(view), ResamplingTiming::Immediate);
            let job = receive();
            assert_eq!(
                (job.generation, job.view, job.deadline),
                (generation, view, None)
            );
        }
        assert_eq!(debounce_waits(), 0, "immediate views must not wait");

        let view = centered_view((100, 100), (40, 30), 2.0);
        let submitted = Instant::now();
        let generation = worker.replace(Some(view), ResamplingTiming::Debounced);
        let job = receive();
        assert!(submitted.elapsed() >= RESAMPLING_DEBOUNCE);
        assert_eq!((job.generation, job.view), (generation, view));
        assert!(job.deadline.is_some());
        assert!(debounce_waits() >= 1, "debounced views must wait");
    }

    #[test]
    fn debounced_worker_uses_only_the_latest_request() {
        let state = Arc::new(ResamplingControl::default());
        let (_result_sender, results) = mpsc::channel();
        let worker = test_worker(Arc::clone(&state), results);
        let first = centered_view((100, 100), (20, 20), 0.5);
        let latest = centered_view((100, 100), (30, 20), 0.75);
        worker.replace(Some(first), ResamplingTiming::Debounced);
        let consumer_state = Arc::clone(&state);
        let consumer = std::thread::spawn(move || {
            next_job(&consumer_state, &mut ResamplingScratch::default())
        });
        worker.replace(Some(latest), ResamplingTiming::Debounced);

        let job = consumer
            .join()
            .unwrap()
            .expect("the latest request should survive the debounce");
        assert_eq!(job.generation, 2);
        assert_eq!(job.view, latest);
        assert!(resampling_job_is_current(&state, 2));
        assert!(!resampling_job_is_current(&state, 1));
    }

    #[test]
    fn waiting_resampling_worker_stops_on_shutdown() {
        let state = Arc::new(ResamplingControl::default());
        let consumer_state = Arc::clone(&state);
        let consumer = std::thread::spawn(move || {
            next_job(&consumer_state, &mut ResamplingScratch::default())
        });
        state.shutdown();

        assert!(consumer.join().unwrap().is_none());
        assert!(!resampling_job_is_current(&state, 0));
    }

    #[test]
    fn switching_images_mid_render_neither_waits_for_nor_accepts_the_outgoing_job() {
        use std::sync::atomic::{AtomicBool, Ordering};

        let outgoing_source = test_source();
        let ResamplingSource::Raster(outgoing_store) = outgoing_source.clone() else {
            unreachable!("test sources are raster");
        };
        let (started_sender, started) = mpsc::channel();
        let (finish_sender, finish) = mpsc::channel::<()>();
        let outgoing_finished = Arc::new(AtomicBool::new(false));
        let finished = Arc::clone(&outgoing_finished);
        let thread = ResamplingThread::spawn_with(Arc::new(|| {}), move |source, _, _, _| {
            let ResamplingSource::Raster(store) = source else {
                unreachable!("test sources are raster");
            };
            let outgoing = Arc::ptr_eq(store, &outgoing_store);
            started_sender.send(outgoing).expect("test is listening");
            if !outgoing {
                return Err(ResampleError::SoftFallback("incoming image".to_owned()));
            }
            // Stand in for a `resvg::render`, which can't observe cancellation.
            let _ = finish.recv_timeout(Duration::from_secs(10));
            finished.store(true, Ordering::SeqCst);
            Err(ResampleError::Failed(io::Error::other("outgoing render")))
        })
        .expect("spawn resampling thread");
        let view = centered_view((64, 64), (64, 64), 0.5);
        let wait = Duration::from_secs(5);

        let mut outgoing = ResamplerLifecycle::attach(Some(&thread), outgoing_source);
        outgoing.replace_request(Some(view), ResamplingTiming::Immediate);
        let (stale_generation, _) = outgoing.current_request().expect("outgoing request");
        assert!(started.recv_timeout(wait).expect("outgoing render starts"));

        // Dropping the outgoing resampler alone retires its job and source.
        drop(outgoing);
        assert!(!resampling_job_is_current(&thread.state, stale_generation));
        assert!(lock_unpoisoned(&thread.state.state).source.is_none());
        let mut incoming = ResamplerLifecycle::attach(Some(&thread), test_source());
        incoming.replace_request(Some(view), ResamplingTiming::Immediate);
        assert!(
            !outgoing_finished.load(Ordering::SeqCst),
            "switching must not wait for the outgoing render"
        );

        finish_sender.send(()).expect("outgoing render is waiting");
        let receive = || {
            lock_unpoisoned(&thread.results)
                .recv_timeout(wait)
                .expect("worker result")
        };
        let stale = receive();
        assert!(matches!(
            &stale,
            ResamplingWorkResult::Failed(job, _) if job.generation == stale_generation
        ));
        assert!(!incoming.accept_result(&stale));
        assert_eq!(incoming.desired(), Some(view));

        // The same thread moves on to the incoming image.
        assert!(!started.recv_timeout(wait).expect("incoming render starts"));
        assert!(incoming.accept_result(&receive()));
    }

    #[test]
    #[ignore = "requires a native GPU adapter for viewport texture lifecycle"]
    fn viewport_resampler_rejects_stale_results_and_handles_failures() {
        let (device, _) = request_native_test_gpu(
            wgpu::Features::empty(),
            "resampling lifecycle test requires a native GPU adapter",
        );
        let (result_sender, results) = mpsc::channel();
        let mut resampler = ViewportResampler::fallback(&device, 64 * 1024 * 1024);
        resampler.lifecycle = available_test_lifecycle(results);
        let view = super::super::view::ViewTransform::fit(
            winit::dpi::PhysicalSize::new(100, 100),
            winit::dpi::PhysicalSize::new(50, 50),
        );

        let timing = ResamplingTiming::Debounced;
        assert!(!resampler.request_view(&device, (50, 50), Some(view), 16_384, timing));
        assert_eq!(resampler.requests, 1);
        assert!(!resampler.request_view(&device, (50, 50), Some(view), 16_384, timing));
        assert_eq!(resampler.requests, 1);
        let (current_generation, request) = resampler
            .lifecycle
            .current_request()
            .expect("the resampler should have a pending request");
        result_sender
            .send(ResamplingWorkResult::Ready(
                ResamplingJob {
                    generation: current_generation.wrapping_sub(1),
                    view: request,
                    deadline: None,
                },
                ResampledViewport {
                    texture: create_resampled_texture(&device, request.target),
                    elapsed: Duration::from_millis(1),
                    source_bytes: 4,
                },
            ))
            .expect("resampler is receiving test results");
        assert!(!resampler.process_completions(&device));
        assert_eq!(resampler.discarded_results, 1);
        assert!(!resampler.is_active());

        result_sender
            .send(ResamplingWorkResult::Ready(
                ResamplingJob {
                    generation: current_generation,
                    view: request,
                    deadline: None,
                },
                ResampledViewport {
                    texture: create_resampled_texture(&device, request.target),
                    elapsed: Duration::from_millis(2),
                    source_bytes: 8,
                },
            ))
            .expect("resampler is receiving test results");
        assert!(resampler.process_completions(&device));
        assert!(resampler.is_active());
        assert_eq!(resampler.completions, 1);
        assert_eq!(resampler.last_source_bytes, 8);

        resampler.set_memory_limit_bytes(0);
        assert!(resampler.request_view(&device, (50, 50), Some(view), 16_384, timing));
        assert!(!resampler.is_active());
        assert!(resampler.lifecycle.desired().is_none());
        assert_eq!(resampler.gpu_bytes(), 0);

        resampler.set_memory_limit_bytes(64 * 1024 * 1024);
        assert!(!resampler.request_view(&device, (50, 50), Some(view), 16_384, timing));
        let (current_generation, request) = resampler
            .lifecycle
            .current_request()
            .expect("the resampler should have a pending request");
        result_sender
            .send(ResamplingWorkResult::Failed(
                ResamplingJob {
                    generation: current_generation.wrapping_sub(1),
                    view: request,
                    deadline: None,
                },
                io::Error::other("stale failure"),
            ))
            .unwrap();
        assert!(!resampler.process_completions(&device));
        assert_eq!(resampler.discarded_results, 2);
        assert_eq!(resampler.lifecycle.desired(), Some(request));
        result_sender
            .send(ResamplingWorkResult::Failed(
                ResamplingJob {
                    generation: current_generation,
                    view: request,
                    deadline: None,
                },
                io::Error::other("current failure"),
            ))
            .unwrap();
        assert!(!resampler.process_completions(&device));
        assert_eq!(resampler.discarded_results, 2);
        assert!(resampler.lifecycle.desired().is_none());

        drop(result_sender);
        assert!(!resampler.process_completions(&device));
        assert!(!resampler.lifecycle.worker_available());
    }

    #[test]
    #[ignore = "requires a native GPU adapter for viewport texture lifecycle"]
    fn worker_disconnection_releases_a_retained_viewport_texture() {
        let (device, _) = request_native_test_gpu(
            wgpu::Features::empty(),
            "resampling lifecycle test requires a native GPU adapter",
        );
        let (result_sender, results) = mpsc::channel();
        let mut resampler = ViewportResampler::fallback(&device, 64 * 1024 * 1024);
        resampler.lifecycle = available_test_lifecycle(results);
        let request = centered_view((100, 100), (50, 50), 0.5);
        assert!(
            !resampler
                .lifecycle
                .replace_request(Some(request), ResamplingTiming::Debounced)
        );
        resampler.texture = create_resampled_texture(&device, request.target);
        resampler.lifecycle.mark_ready(request);
        assert!(resampler.is_active());
        assert!(resampler.gpu_bytes() > 0);

        drop(result_sender);

        assert!(resampler.process_completions(&device));
        assert!(!resampler.lifecycle.worker_available());
        assert_eq!(resampler.gpu_bytes(), 0);
        assert_eq!(resampler.texture.width(), 1);
        assert_eq!(resampler.texture.height(), 1);
    }

    #[test]
    fn target_uses_the_bounded_viewport_at_every_non_unit_scale() {
        assert_eq!(
            resampling_target((1_000, 1_000), 1.0, 64 * 1024 * 1024, 16_384, true),
            Some(ViewportTarget {
                width: 1_000,
                height: 1_000
            })
        );
        assert_eq!(
            resampling_target((1_000, 1_000), 1.0, 1024, 16_384, true),
            None
        );
        assert_eq!(
            resampling_target((1_000, 1_000), 0.25, 64 * 1024 * 1024, 16_384, false),
            Some(ViewportTarget {
                width: 1_000,
                height: 1_000,
            })
        );
        assert_eq!(
            resampling_target((1_000, 1_000), 2.0, 64 * 1024 * 1024, 16_384, false),
            Some(ViewportTarget {
                width: 1_000,
                height: 1_000,
            })
        );
        assert_eq!(
            resampling_target((1_000, 1_000), 1.0, 64 * 1024 * 1024, 16_384, false),
            None
        );
    }

    #[test]
    fn target_rejects_zero_oversized_and_over_budget_viewports() {
        assert_eq!(resampling_target((0, 10), 0.5, 1024, 16_384, false), None);
        assert_eq!(resampling_target((100, 10), 0.5, 1024, 16_384, false), None);
        assert_eq!(
            resampling_target((20_000, 10), 0.5, u64::MAX, 16_384, false),
            None
        );
    }

    #[test]
    fn worker_reuses_scratch_across_jobs_and_releases_when_idle() {
        let wait = Duration::from_secs(5);
        let thread = ResamplingThread::<usize>::spawn_with(Arc::new(|| {}), |_, _, scratch, _| {
            let entry_bytes = scratch.allocated_bytes();
            prepare_buffer(&mut scratch.output, 64 * 1024, "test scratch")?;
            Ok(entry_bytes)
        })
        .expect("spawn resampling thread");
        let worker = thread.attach(test_source());
        let view = centered_view((100, 100), (40, 30), 0.5);
        let run_job = |scale| {
            let generation = worker.replace(
                Some(ViewportRequest { scale, ..view }),
                ResamplingTiming::Immediate,
            );
            let entry_bytes = match lock_unpoisoned(&thread.results)
                .recv_timeout(wait)
                .expect("worker result")
            {
                ResamplingWorkResult::Ready(_, entry_bytes) => entry_bytes,
                ResamplingWorkResult::SoftFallback(..) | ResamplingWorkResult::Failed(..) => {
                    panic!("test renders always succeed")
                }
            };
            (generation, entry_bytes)
        };
        let wait_for_release = |expected_releases: usize| {
            let guard = lock_unpoisoned(&thread.state.state);
            let (guard, _) = thread
                .state
                .wake
                .wait_timeout_while(guard, wait, |state| {
                    state.scratch_releases < expected_releases
                })
                .expect("worker lock");
            assert!(
                guard.scratch_releases >= expected_releases,
                "expected at least {expected_releases} scratch releases, got {}",
                guard.scratch_releases
            );
        };

        // First job starts empty; immediate follow-up reuses the 64 KiB buffer.
        assert_eq!(run_job(0.5).1, 0);
        let (gen2, reused_bytes) = run_job(0.75);
        assert!(reused_bytes >= 64 * 1024, "scratch should be reused");

        // Releasing the image drops retained scratch immediately.
        worker.release(gen2);
        wait_for_release(1);
        assert_eq!(run_job(1.25).1, 0, "release() must drop scratch");

        // Going idle drops retained scratch after SCRATCH_IDLE_RELEASE.
        wait_for_release(2);
        assert_eq!(run_job(1.5).1, 0, "idle timeout must drop scratch");
    }

    #[test]
    fn an_svg_render_keeps_only_an_output_of_its_own_size() {
        use xl_view::decode::{DecodeLimits, decode_memory};

        let raster = test_source();
        let svg_bytes = br#"<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32">
            <rect width="32" height="32" fill="white"/>
        </svg>"#;
        let svg_image =
            decode_memory(svg_bytes, DecodeLimits::from_memory_ceiling_mib(4)).expect("SVG");
        let svg = ResamplingSource::Svg(Arc::clone(svg_image.svg.as_ref().expect("SVG source")));

        let mut scratch = ResamplingScratch::default();
        raster
            .render(centered_view((1, 1), (40, 40), 2.0), &mut scratch, || false)
            .expect("raster render");
        prepare_buffer(&mut scratch.upload_staging, 4096, "test staging").expect("staging");
        let raster_bytes = scratch.allocated_bytes();
        let output_bytes = scratch.output.capacity();
        assert!(
            raster_bytes > output_bytes,
            "raster allocates extra buffers"
        );

        svg.render(centered_view((32, 32), (32, 32), 1.0), &mut scratch, || {
            false
        })
        .expect("svg render");
        assert_eq!(
            scratch.allocated_bytes(),
            32 * 32 * 8,
            "the SVG memory check counts exactly one output"
        );
    }
}
