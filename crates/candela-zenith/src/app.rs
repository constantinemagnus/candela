#![forbid(unsafe_code)]

//! UI instance: `ZenithApp` for Candela (input, scoped file pipeline, benches, draw).

use std::collections::HashMap;
use std::time::Instant;

use xl_view::decode::SUPPORTED_EXTENSIONS;
use xl_view::zenith_viewer::{DecodedMeta, GpuImage, ImageRenderer};
use zenith_egui::EguiShell;
use zenith_sdk::system::FileFilter;
use zenith_sdk::wasi::filesystem::types::Descriptor;
use zenith_sdk::{
    Action, Blob, CancelToken, GpuTextureView, InputEvent, KeyEvent, OpenedFile, Sample, Window,
    ZenithApp, host_fs, system, worker,
};

use crate::bench::{FrameBench, PrefetchScrubBench, ScrubBench, percentiles};
use crate::cache::{self, NeighbourCache, ReserveOutcome};
use crate::folder::Folder;
use crate::worker::{DecodeTask, worker_hard_cap_mib};
use crate::{LOG_PREFIX, guest_mem_mib, keys, log, ms};

/// Trailer at the end of every decode result blob (footer length + magic).
const TRAILER_BYTES: u64 = 8;
/// Largest metadata footer the UI will read (histogram + strings are a few KiB).
const MAX_FOOTER_BYTES: u32 = 1 << 20;
/// Draws before a bench may start (egui font atlas etc. allocated by then).
const WARMUP_DRAWS: u64 = 3;
const ZOOM_STEP_IN: f64 = 1.25;
const ZOOM_STEP_OUT: f64 = 0.8;
const EXPOSURE_STEP: f32 = 0.25;
const MIB: u64 = 1024 * 1024;
/// INVARIANT: at most one prefetch worker exists at a time (cancelled ones
/// count until `worker-done`), and prefetch reads share the single host read
/// slot, so idle prefetch adds at most one worker's linear memory to peak RSS
/// while still filling `index + 1` then `index - 1` back to back.
const MAX_CONCURRENT_PREFETCH_JOBS: usize = 1;
/// Neighbours not to prefetch again this folder session (failed / over
/// budget), so a malformed or bomb neighbour is never retried in a loop.
const MAX_SKIPPED_PREFETCH: usize = 32;

/// Why a read or decode is in flight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Purpose {
    /// Loads selection `generation` for display.
    Foreground(u64),
    /// Fills the neighbour cache for folder session `session`; never shows
    /// an error, never clears the active image, never redraws.
    Prefetch(u64),
}

impl Purpose {
    const fn is_prefetch(self) -> bool {
        matches!(self, Self::Prefetch(_))
    }
}

/// Eviction key of a cache rank: larger is evicted first (`None` = farthest).
fn rank_key(rank: Option<u8>) -> u8 {
    rank.unwrap_or(u8::MAX)
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / MIB as f64
}

/// The foreground `read-descriptor-to-blob` in flight on the host (at most
/// one). The host holds its own `Arc<File>`, so the guest drops the
/// descriptor once the read is submitted.
struct ActiveRead {
    id: u64,
    generation: u64,
    name: String,
}

/// The background neighbour read in flight (at most one). It never blocks a
/// foreground read: an unrelated one is marked `superseded` and its blob is
/// dropped on `read-done`.
///
/// INVARIANT: a new prefetch read starts only while no foreground read is in
/// flight and no previous prefetch read is draining, so at most two host
/// reads (one foreground + one draining prefetch) ever reserve blob memory.
struct PrefetchRead {
    id: u64,
    session: u64,
    name: String,
    superseded: bool,
}

/// Coalesced selection waiting behind the foreground [`ActiveRead`] so rapid
/// scrubbing never piles up overlapping host reads that exhaust the host
/// read budget.
enum QueuedRead {
    Descriptor {
        generation: u64,
        name: String,
        file: Descriptor,
    },
    Child {
        generation: u64,
        name: String,
    },
}

impl QueuedRead {
    const fn generation(&self) -> u64 {
        match self {
            Self::Descriptor { generation, .. } | Self::Child { generation, .. } => *generation,
        }
    }
}

/// A `decode` worker in flight. The token stays alive until `worker-done` so
/// `cancel()` can still reach the job.
struct Job {
    purpose: Purpose,
    name: String,
    token: CancelToken,
    cancelled: bool,
    read_ms: f32,
    spawned: Instant,
}

/// Timings of the image on screen.
pub struct LoadStats {
    pub read_ms: f32,
    pub decode_ms: f32,
    pub upload_ms: f32,
    pub total_ms: f32,
}

pub struct CandelaApp {
    pub(crate) egui: EguiShell,
    pub(crate) renderer: ImageRenderer,
    pub(crate) max_texture_dim: u32,
    pub(crate) budget_bytes: u64,
    surface: (u32, u32, wgpu::TextureFormat),

    // ---- scoped file pipeline
    /// Bumped on every selection; results of older generations are dropped.
    selection_gen: u64,
    selected_at: Instant,
    /// Name of the currently selected (possibly still loading) file.
    pub(crate) current_name: Option<String>,
    /// Name of the image currently installed on the GPU (kept in sync with
    /// `renderer.image_meta()` and `last_load` so the HUD never mislabels old
    /// pixels/metadata with a pending selection).
    pub(crate) installed_name: Option<String>,
    /// Folder index of `installed_name` when known.
    pub(crate) installed_index: Option<usize>,
    /// Folder session `installed_name` belongs to (names of other sessions
    /// may collide with entries of the current folder).
    installed_session: u64,
    /// VRAM of the active texture (`GpuImage::vram_bytes` at install).
    installed_vram: u64,
    /// Bumped on every `on_opened`: a new folder (or file) invalidates the
    /// neighbour cache, prefetch work and the skipped set.
    session: u64,
    cache: NeighbourCache,
    pub(crate) gpu_budget_bytes: u64,
    /// Peak upload bytes one displayed image may take (above the cache budget).
    single_image_cap_bytes: u64,
    prefetch_enabled: bool,
    prefetch_skipped: Vec<String>,
    cache_hits: u64,
    prefetch_filled: u64,
    prefetch_promoted: u64,
    prefetch_dropped: u64,
    prefetch_cancelled: u64,
    parent_dir: Option<Descriptor>,
    pub(crate) folder: Folder,
    list_request: Option<u64>,
    fg_read: Option<ActiveRead>,
    prefetch_read: Option<PrefetchRead>,
    queued_read: Option<QueuedRead>,
    jobs: HashMap<u64, Job>,
    picker: Option<u64>,
    pub(crate) last_load: Option<LoadStats>,
    pub(crate) error: Option<String>,
    cancelled: u64,
    errors: u64,

    // ---- input / HUD
    pointer: (f64, f64),
    dragging: bool,
    pub(crate) show_info: bool,
    quit: bool,
    /// Something visible changed since the last draw.
    dirty: bool,

    // ---- modes
    draws: u64,
    auto_wait: bool,
    settled_logged: bool,
    bench_frames: Option<FrameBench>,
    bench_scrub: Option<ScrubBench>,
    bench_prefetch_scrub: Option<PrefetchScrubBench>,
}

fn read_meta(blob: &Blob) -> Result<DecodedMeta, String> {
    let size = blob.size();
    if size < TRAILER_BYTES {
        return Err(format!(
            "decode result is {size} bytes, shorter than its trailer"
        ));
    }
    let raw = blob.read_range(size - TRAILER_BYTES, TRAILER_BYTES as u32);
    let trailer: [u8; TRAILER_BYTES as usize] = raw
        .as_slice()
        .try_into()
        .map_err(|_| format!("trailer read returned {} bytes", raw.len()))?;
    let footer_len = DecodedMeta::parse_trailer(&trailer)?;
    if footer_len > MAX_FOOTER_BYTES {
        return Err(format!(
            "metadata footer is {footer_len} bytes (max {MAX_FOOTER_BYTES})"
        ));
    }
    let footer_start = (size - TRAILER_BYTES)
        .checked_sub(u64::from(footer_len))
        .ok_or_else(|| {
            format!("metadata footer ({footer_len} B) overruns the {size}-byte result")
        })?;
    let footer = blob.read_range(footer_start, footer_len);
    let meta = DecodedMeta::decode_footer(&footer)?;
    let pixels = meta.pixel_bytes();
    if pixels != footer_start {
        return Err(format!(
            "decode result holds {footer_start} pixel bytes before footer, metadata says {pixels}"
        ));
    }
    Ok(meta)
}

impl CandelaApp {
    // ------------------------------------------------------------- state

    /// Work of the current selection still outstanding.
    fn busy(&self) -> bool {
        let g = self.selection_gen;
        self.fg_read.as_ref().is_some_and(|r| r.generation == g)
            || self
                .queued_read
                .as_ref()
                .is_some_and(|q| q.generation() == g)
            || self
                .jobs
                .values()
                .any(|j| j.purpose == Purpose::Foreground(g))
    }

    /// A prefetch read (draining superseded ones included) or prefetch
    /// worker (cancelled ones included) is in flight.
    fn prefetch_busy(&self) -> bool {
        self.prefetch_read.is_some() || self.jobs.values().any(|j| j.purpose.is_prefetch())
    }

    /// No foreground (stale reads included), prefetch or listing work outstanding.
    fn idle(&self) -> bool {
        !self.busy()
            && !self.prefetch_busy()
            && self.fg_read.is_none()
            && self.list_request.is_none()
    }

    pub(crate) fn loading_name(&self) -> Option<&str> {
        if self.busy() {
            self.current_name.as_deref()
        } else {
            None
        }
    }

    /// Workers in flight: foreground + prefetch (cancelled ones until they exit).
    pub(crate) fn worker_count(&self) -> usize {
        self.jobs.len()
    }

    pub(crate) fn prefetch_worker_count(&self) -> usize {
        self.jobs
            .values()
            .filter(|j| j.purpose.is_prefetch())
            .count()
    }

    /// (GPU textures held incl. the active one, their VRAM bytes).
    pub(crate) fn gpu_cache_usage(&self) -> (usize, u64) {
        let active = usize::from(self.renderer.has_image());
        (
            active + self.cache.len(),
            self.installed_vram.saturating_add(self.cache.vram_bytes()),
        )
    }

    fn surface_size(&self) -> (u32, u32) {
        let c = self.egui.surface_config();
        (c.width.max(1), c.height.max(1))
    }

    /// Keep the renderer's format and viewport in step with the surface.
    fn sync_surface(&mut self) {
        let (w, h) = self.surface_size();
        let format = self.egui.format();
        if self.surface != (w, h, format) {
            if self.surface.2 != format {
                self.renderer.set_format(format);
            }
            self.renderer.set_viewport(w, h);
            self.surface = (w, h, format);
            self.dirty = true;
        }
    }

    // ---------------------------------------------------------- pipeline

    /// Start a new selection (call after `folder.select` / folder reset):
    /// cancel every foreground decode and every prefetch decode whose target
    /// left `{index - 1, index, index + 1}` of this session, mark such a
    /// prefetch read superseded, and drop any superseded queued read.
    fn begin_selection(&mut self, name: String) -> u64 {
        self.selection_gen += 1;
        if self.queued_read.take().is_some() {
            self.cancelled += 1;
        }
        let session = self.session;
        if let Some(read) = self.prefetch_read.as_mut().filter(|r| {
            !r.superseded && !(r.session == session && self.folder.is_near_selection(&r.name))
        }) {
            read.superseded = true;
        }
        for job in self.jobs.values_mut().filter(|j| !j.cancelled) {
            let keep = match job.purpose {
                Purpose::Foreground(_) => false,
                Purpose::Prefetch(s) => s == session && self.folder.is_near_selection(&job.name),
            };
            if keep {
                continue;
            }
            job.token.cancel();
            job.cancelled = true;
            if job.purpose.is_prefetch() {
                self.prefetch_cancelled += 1;
            } else {
                self.cancelled += 1;
            }
        }
        self.current_name = Some(name);
        self.selected_at = Instant::now();
        self.dirty = true;
        self.selection_gen
    }

    /// Start a foreground read now, or coalesce it behind the foreground read
    /// in flight. A prefetch read never delays it (separate slot).
    fn start_read_descriptor(&mut self, generation: u64, name: String, file: Descriptor) {
        if self.fg_read.is_some() {
            self.queued_read = Some(QueuedRead::Descriptor {
                generation,
                name,
                file,
            });
            return;
        }
        let id = host_fs::read_descriptor_to_blob(&file);
        drop(file);
        self.fg_read = Some(ActiveRead {
            id,
            generation,
            name,
        });
    }

    fn start_read_child(&mut self, win: &Window, generation: u64, name: String) {
        if self.fg_read.is_some() {
            self.queued_read = Some(QueuedRead::Child { generation, name });
            return;
        }
        let opened = match self.parent_dir.as_ref() {
            Some(dir) => host_fs::open_child(dir, &name),
            None => Err("no parent directory".to_owned()),
        };
        match opened {
            Ok(file) => self.start_read_descriptor(generation, name, file),
            Err(e) => self.fail(win, generation, format!("open {name}: {e}")),
        }
    }

    fn dispatch_queued_read(&mut self, win: &Window) {
        if self.fg_read.is_some() {
            return;
        }
        let Some(queued) = self.queued_read.take() else {
            return;
        };
        if queued.generation() != self.selection_gen {
            self.cancelled += 1;
            return;
        }
        match queued {
            QueuedRead::Descriptor {
                generation,
                name,
                file,
            } => self.start_read_descriptor(generation, name, file),
            QueuedRead::Child { generation, name } => self.start_read_child(win, generation, name),
        }
    }

    fn fail(&mut self, win: &Window, generation: u64, msg: String) {
        if generation != self.selection_gen {
            return;
        }
        self.errors += 1;
        log("ERROR", "load", &msg);
        // The image on screen goes; keep it as a neighbour if it still is one.
        let previous = self.renderer.take_image();
        let previous_name = self.installed_name.take();
        self.installed_index = None;
        self.installed_vram = 0;
        if let (Some(image), Some(name)) = (previous, previous_name)
            && self.installed_session == self.session
        {
            self.retain_neighbour(image, name);
        }
        self.last_load = None;
        self.error = Some(msg);
        if let Some(name) = &self.current_name {
            win.set_title(&format!("{name} — Candela"));
        }
        if let Some(b) = self.bench_prefetch_scrub.as_mut() {
            b.record_error();
        }
        self.dirty = true;
    }

    /// `file-opened` (CLI / drop) or a picked file.
    fn on_opened(&mut self, opened: OpenedFile) {
        let OpenedFile {
            display_name,
            file,
            parent_dir,
        } = opened;
        // New folder session: every neighbour texture, prefetch job and
        // skipped name of the previous one is void (reset before
        // `begin_selection` so it cancels all prefetch jobs).
        self.session += 1;
        self.cache.clear();
        self.prefetch_skipped.clear();
        self.folder = Folder::default();
        let generation = self.begin_selection(display_name.clone());
        self.error = None;
        self.installed_index = None;
        self.list_request = parent_dir.as_ref().map(host_fs::list_dir);
        self.parent_dir = parent_dir;
        self.start_read_descriptor(generation, display_name, file);
    }

    fn on_dir_listed(&mut self, id: u64, result: Result<Vec<String>, String>) {
        if self.list_request != Some(id) {
            return;
        }
        self.list_request = None;
        match result {
            Ok(names) => {
                self.folder =
                    Folder::from_listing(names, self.current_name.as_deref().unwrap_or(""));
                self.installed_index = self
                    .installed_name
                    .as_deref()
                    .filter(|_| self.installed_session == self.session)
                    .and_then(|name| self.folder.position_of(name));
                self.evict_far_neighbours();
            }
            Err(e) => log("WARN", "list-dir", &e),
        }
        self.dirty = true;
    }

    /// Step `delta` images through the folder; `false` at either end.
    pub(crate) fn navigate(&mut self, win: &Window, delta: isize) -> bool {
        let Some((index, name)) = self.folder.neighbour(delta).map(|(i, n)| (i, n.to_owned()))
        else {
            return false;
        };
        if self.parent_dir.is_none() {
            return false;
        }
        self.folder.select(index);
        let generation = self.begin_selection(name.clone());
        // Free VRAM of every texture outside {index - 1, index, index + 1} now.
        self.evict_far_neighbours();
        if self.renderer.has_image()
            && self.installed_session == self.session
            && self.installed_name.as_deref() == Some(name.as_str())
        {
            // Back onto the image still on screen (its successor was loading).
            self.finish_cache_hit(win);
        } else if let Some(image) = self.cache.take(&name) {
            self.install_active(image, name);
            self.finish_cache_hit(win);
        } else if !self.promote_prefetch(&name, generation) {
            self.start_read_child(win, generation, name);
        }
        true
    }

    /// Adopt an in-flight prefetch decode or prefetch read of `name` as the
    /// foreground work of selection `generation` (keeps the work done so far).
    /// A matching prefetch read moves to the foreground slot only if that
    /// slot is free.
    fn promote_prefetch(&mut self, name: &str, generation: u64) -> bool {
        let pf = Purpose::Prefetch(self.session);
        if let Some(job) = self
            .jobs
            .values_mut()
            .find(|j| !j.cancelled && j.purpose == pf && j.name == name)
        {
            job.purpose = Purpose::Foreground(generation);
            job.read_ms = 0.0;
            self.prefetch_promoted += 1;
            return true;
        }
        let session = self.session;
        let matching = self
            .prefetch_read
            .as_ref()
            .is_some_and(|r| !r.superseded && r.session == session && r.name == name);
        if !matching {
            return false;
        }
        if self.fg_read.is_none()
            && let Some(read) = self.prefetch_read.take()
        {
            self.fg_read = Some(ActiveRead {
                id: read.id,
                generation,
                name: read.name,
            });
            self.prefetch_promoted += 1;
            return true;
        }
        // The foreground slot is still draining a stale read: let this one
        // drain too and read the file afresh behind it.
        if let Some(read) = self.prefetch_read.as_mut() {
            read.superseded = true;
        }
        false
    }

    /// Spawn a `decode` worker for `blob`. The blob handle moves to the
    /// worker; its bytes never enter this instance.
    fn spawn_decode(&mut self, purpose: Purpose, name: String, blob: Blob, read_ms: f32) {
        let task = DecodeTask {
            max_texture_dim: self.max_texture_dim,
            memory_budget_bytes: self.budget_bytes,
        };
        let token = CancelToken::new();
        let job_id = worker::spawn(&task.task_name(), blob, &token);
        self.jobs.insert(
            job_id,
            Job {
                purpose,
                name,
                token,
                cancelled: false,
                read_ms,
                spawned: Instant::now(),
            },
        );
    }

    fn on_read_done(&mut self, win: &Window, id: u64, result: Result<Blob, String>) {
        if let Some(ActiveRead {
            generation, name, ..
        }) = self.fg_read.take_if(|r| r.id == id)
        {
            if generation == self.selection_gen {
                match result {
                    Err(e) => self.fail(win, generation, format!("read {name}: {e}")),
                    Ok(blob) => {
                        let read_ms = ms(self.selected_at.elapsed());
                        self.spawn_decode(Purpose::Foreground(generation), name, blob, read_ms);
                    }
                }
            } else {
                // Superseded while reading: drop the stale blob immediately.
                drop(result);
                self.cancelled += 1;
            }
            // Start ONLY the latest coalesced foreground selection.
            self.dispatch_queued_read(win);
        } else if let Some(PrefetchRead {
            session,
            name,
            superseded,
            ..
        }) = self.prefetch_read.take_if(|r| r.id == id)
        {
            if superseded {
                drop(result);
                self.prefetch_dropped += 1;
            } else {
                self.on_prefetch_read(session, name, result);
            }
        }
    }

    fn on_worker_done(&mut self, win: &Window, id: u64, result: Result<Blob, String>) {
        let Some(job) = self.jobs.remove(&id) else {
            return;
        };
        match job.purpose {
            Purpose::Foreground(g) if g == self.selection_gen => {
                self.on_foreground_done(win, job, result);
            }
            Purpose::Prefetch(session) if !job.cancelled => {
                self.on_prefetch_done(session, job, result);
            }
            // Superseded / cancelled: drop the result blob now (frees its host memory).
            _ => {}
        }
    }

    /// Upload a decode result into a standalone texture (not displayed yet).
    fn upload(&mut self, meta: DecodedMeta, blob: &Blob) -> Result<(GpuImage, f32), String> {
        let t0 = Instant::now();
        let image = self
            .renderer
            .prepare_image_with(meta, |queue, texture, w, h, bytes_per_row| {
                zenith_wgpu::write_texture_from_blob(queue, texture, w, h, bytes_per_row, blob)
            })?
            .ok_or_else(|| "the renderer cannot hold this image".to_owned())?;
        Ok((image, ms(t0.elapsed())))
    }

    fn on_foreground_done(&mut self, win: &Window, job: Job, result: Result<Blob, String>) {
        let decode_ms = ms(job.spawned.elapsed());
        let prepared = result.and_then(|blob| {
            let meta = read_meta(&blob)?;
            self.renderer.validate_meta(&meta)?;
            self.admit_upload(&meta)?;
            self.upload(meta, &blob)
        });
        let (image, upload_ms) = match prepared {
            Ok(v) => v,
            Err(e) => {
                return self.fail(win, self.selection_gen, format!("decode {}: {e}", job.name));
            }
        };
        self.install_active(image, job.name.clone());
        let total_ms = ms(self.selected_at.elapsed());
        if let Some(meta) = self.renderer.image_meta() {
            println!(
                "{LOG_PREFIX} LOADED {}: {}x{} upload={}x{} cache_hit=false read={:.1}ms \
                 decode={decode_ms:.1}ms upload_gpu={upload_ms:.1}ms total={total_ms:.1}ms hdr={} \
                 guest_mem={:.2}MiB",
                job.name,
                meta.logical_width,
                meta.logical_height,
                meta.upload_width,
                meta.upload_height,
                job.read_ms,
                meta.hdr_source,
                guest_mem_mib(),
            );
        }
        win.set_title(&format!("{} — Candela", job.name));
        self.error = None;
        self.last_load = Some(LoadStats {
            read_ms: job.read_ms,
            decode_ms,
            upload_ms,
            total_ms,
        });
        if let Some(b) = self.bench_prefetch_scrub.as_mut() {
            b.record(false, total_ms);
        }
        self.dirty = true;
    }

    /// The selection is on screen without a decode (cached neighbour, or the
    /// image that was still displayed).
    fn finish_cache_hit(&mut self, win: &Window) {
        let total_ms = ms(self.selected_at.elapsed());
        self.cache_hits += 1;
        let name = self.installed_name.as_deref().unwrap_or("-");
        if let Some(meta) = self.renderer.image_meta() {
            println!(
                "{LOG_PREFIX} LOADED {name}: {}x{} upload={}x{} cache_hit=true total={total_ms:.2}ms \
                 hdr={} guest_mem={:.2}MiB",
                meta.logical_width,
                meta.logical_height,
                meta.upload_width,
                meta.upload_height,
                meta.hdr_source,
                guest_mem_mib(),
            );
        }
        win.set_title(&format!("{name} — Candela"));
        self.error = None;
        self.last_load = Some(LoadStats {
            read_ms: 0.0,
            decode_ms: 0.0,
            upload_ms: 0.0,
            total_ms,
        });
        if let Some(b) = self.bench_prefetch_scrub.as_mut() {
            b.record(true, total_ms);
        }
        self.dirty = true;
    }

    // ------------------------------------------------------- GPU cache

    /// Make `image` (for `name`) the active texture; the previous one stays
    /// cached when it neighbours the selection and fits the budget.
    fn install_active(&mut self, image: GpuImage, name: String) {
        let vram = image.vram_bytes();
        let previous = self.renderer.install_prepared(image, false);
        let previous_name = self.installed_name.replace(name);
        let previous_session = std::mem::replace(&mut self.installed_session, self.session);
        self.installed_vram = vram;
        self.installed_index = self
            .installed_name
            .as_deref()
            .and_then(|n| self.folder.position_of(n));
        if let (Some(image), Some(name)) = (previous, previous_name)
            && previous_session == self.session
        {
            self.retain_neighbour(image, name);
        }
        self.enforce_gpu_budget();
    }

    /// Cache a texture that left the screen if it is `index ± 1` of this
    /// session and fits; otherwise drop it (frees its VRAM now).
    fn retain_neighbour(&mut self, image: GpuImage, name: String) {
        if self.installed_name.as_deref() == Some(name.as_str()) {
            return;
        }
        let Some(rank) = self.folder.neighbour_rank(&name) else {
            return;
        };
        let folder = &self.folder;
        self.cache.insert(
            name,
            image,
            self.installed_vram,
            self.gpu_budget_bytes,
            |n| rank_key(folder.neighbour_rank(n)) > rank,
        );
    }

    fn evict_far_neighbours(&mut self) {
        let folder = &self.folder;
        self.cache.retain(|n| folder.is_near_selection(n));
    }

    fn enforce_gpu_budget(&mut self) {
        let folder = &self.folder;
        self.cache.enforce(
            cache::MAX_NEIGHBOURS,
            self.installed_vram,
            self.gpu_budget_bytes,
            |n| folder.neighbour_rank(n),
        );
    }

    /// Admission of a foreground upload (canonical chain + transient raw
    /// source, allocated while the old active texture is still on screen):
    /// evict the lowest-ranked neighbours so old active + cached + upload
    /// peak fits the GPU budget with at most 3 canonical textures; release
    /// the old active image first when even that is not enough; reject an
    /// image whose peak alone exceeds the single-image cap.
    fn admit_upload(&mut self, meta: &DecodedMeta) -> Result<(), String> {
        let cost = cache::UploadCost::of(meta);
        let folder = &self.folder;
        let outcome = self.cache.reserve_for_upload(
            cost,
            self.installed_vram,
            self.renderer.has_image(),
            self.gpu_budget_bytes,
            self.single_image_cap_bytes,
            |n| folder.neighbour_rank(n),
        );
        match outcome {
            ReserveOutcome::Proceed => Ok(()),
            ReserveOutcome::ReleaseActive => {
                log(
                    "INFO",
                    "gpu-budget",
                    &format!(
                        "releasing {} ({:.1} MiB) before a {:.1} MiB upload peak (budget {:.0} MiB)",
                        self.installed_name.as_deref().unwrap_or("-"),
                        mib(self.installed_vram),
                        mib(cost.peak()),
                        mib(self.gpu_budget_bytes),
                    ),
                );
                // Old + new + source are never resident together.
                drop(self.renderer.take_image());
                self.installed_name = None;
                self.installed_index = None;
                self.installed_vram = 0;
                Ok(())
            }
            ReserveOutcome::TooLarge => Err(format!(
                "needs {:.1} MiB of GPU memory to upload ({:.1} MiB texture + {:.1} MiB source), \
                 over the {:.0} MiB single-image limit",
                mib(cost.peak()),
                mib(cost.canonical),
                mib(cost.staging),
                mib(self.single_image_cap_bytes),
            )),
        }
    }

    // -------------------------------------------------------- prefetch

    /// `name` is `index ± 1` of folder session `session` and not yet on
    /// screen, cached or skipped.
    fn prefetch_wanted(&self, session: u64, name: &str) -> bool {
        session == self.session
            && self.folder.neighbour_rank(name).is_some()
            && !(self.installed_session == self.session
                && self.installed_name.as_deref() == Some(name))
            && !self.cache.contains(name)
            && !self.prefetch_skipped.iter().any(|n| n == name)
    }

    /// Never prefetch `name` again this folder session (no user error, the
    /// active image is untouched).
    fn skip_prefetch(&mut self, name: String, why: &str) {
        log("WARN", "prefetch", &format!("skip {name}: {why}"));
        if self.prefetch_skipped.len() >= MAX_SKIPPED_PREFETCH {
            self.prefetch_skipped.remove(0);
        }
        self.prefetch_skipped.push(name);
    }

    /// Next neighbour to prefetch: `index + 1` first, then `index - 1`.
    fn prefetch_candidate(&self) -> Option<String> {
        [1, -1].into_iter().find_map(|delta| {
            let (_, name) = self.folder.neighbour(delta)?;
            let in_flight = self
                .jobs
                .values()
                .any(|j| !j.cancelled && j.purpose.is_prefetch() && j.name == name);
            (!in_flight && self.prefetch_wanted(self.session, name)).then(|| name.to_owned())
        })
    }

    /// Start one neighbour read when the selection is idle on screen, no
    /// foreground read is in flight, no prefetch read is draining and no
    /// prefetch worker runs.
    fn maybe_prefetch(&mut self) {
        let ready = self.prefetch_enabled
            && !self.busy()
            && self.list_request.is_none()
            && self.parent_dir.is_some()
            && self.renderer.has_image()
            && self.fg_read.is_none()
            && self.prefetch_read.is_none()
            && self.installed_session == self.session
            && self.installed_name == self.current_name
            && self.prefetch_worker_count() < MAX_CONCURRENT_PREFETCH_JOBS
            && self
                .cache
                .fits(1, self.installed_vram, self.gpu_budget_bytes);
        if !ready {
            return;
        }
        while let Some(name) = self.prefetch_candidate() {
            let opened = match self.parent_dir.as_ref() {
                Some(dir) => host_fs::open_child(dir, &name),
                None => return,
            };
            match opened {
                Ok(file) => {
                    let id = host_fs::read_descriptor_to_blob(&file);
                    drop(file);
                    self.prefetch_read = Some(PrefetchRead {
                        id,
                        session: self.session,
                        name,
                        superseded: false,
                    });
                    return;
                }
                Err(e) => self.skip_prefetch(name, &format!("open: {e}")),
            }
        }
    }

    fn on_prefetch_read(&mut self, session: u64, name: String, result: Result<Blob, String>) {
        if !self.prefetch_wanted(session, &name)
            || self.prefetch_worker_count() >= MAX_CONCURRENT_PREFETCH_JOBS
        {
            // Superseded (the selection moved away): drop the blob now.
            drop(result);
            self.prefetch_dropped += 1;
            return;
        }
        match result {
            Err(e) => self.skip_prefetch(name, &format!("read: {e}")),
            Ok(blob) => self.spawn_decode(Purpose::Prefetch(session), name, blob, 0.0),
        }
    }

    /// Store a finished prefetch in the neighbour cache. Never sets `dirty`:
    /// background fills must not redraw.
    fn on_prefetch_done(&mut self, session: u64, job: Job, result: Result<Blob, String>) {
        let Job { name, spawned, .. } = job;
        if !self.prefetch_wanted(session, &name) {
            self.prefetch_dropped += 1;
            return;
        }
        let decode_ms = ms(spawned.elapsed());
        let budget = self.gpu_budget_bytes;
        let prepared = result.and_then(|blob| {
            let meta = read_meta(&blob)?;
            self.renderer.validate_meta(&meta)?;
            // Admit both the upload peak (canonical + raw source) and the
            // retained texture before allocating anything on the GPU.
            let cost = cache::UploadCost::of(&meta);
            let rank = rank_key(self.folder.neighbour_rank(&name));
            let folder = &self.folder;
            if !self
                .cache
                .make_room(cost, self.installed_vram, budget, |n| {
                    rank_key(folder.neighbour_rank(n)) > rank
                })
            {
                return Err(format!(
                    "{:.1} MiB texture (+{:.1} MiB upload source) exceeds the {:.0} MiB GPU cache budget",
                    mib(cost.canonical),
                    mib(cost.staging),
                    mib(budget)
                ));
            }
            self.upload(meta, &blob)
        });
        let (image, upload_ms) = match prepared {
            Ok(v) => v,
            Err(e) => return self.skip_prefetch(name, &e),
        };
        let vram = image.vram_bytes();
        let rank = rank_key(self.folder.neighbour_rank(&name));
        let folder = &self.folder;
        if self
            .cache
            .insert(name.clone(), image, self.installed_vram, budget, |n| {
                rank_key(folder.neighbour_rank(n)) > rank
            })
        {
            self.prefetch_filled += 1;
            log(
                "INFO",
                "prefetch",
                &format!(
                    "cached {name}: decode={decode_ms:.1}ms upload_gpu={upload_ms:.1}ms vram={:.1}MiB \
                     gpu_textures={} gpu_vram={:.1}/{:.0}MiB",
                    mib(vram),
                    self.gpu_cache_usage().0,
                    mib(self.gpu_cache_usage().1),
                    mib(budget),
                ),
            );
        } else {
            self.skip_prefetch(name, "texture does not fit the GPU cache budget");
        }
    }

    pub(crate) fn open_picker(&mut self) {
        if self.picker.is_some() {
            return;
        }
        let filters = [FileFilter {
            name: "Images".into(),
            extensions: SUPPORTED_EXTENSIONS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
        }];
        self.picker = Some(system::pick_open_file("Open image", &filters));
    }

    // -------------------------------------------------------------- view

    pub(crate) fn zoom_center(&mut self, factor: f64) {
        let (w, h) = self.surface_size();
        if let Some(view) = self.renderer.view_mut() {
            view.zoom_at(f64::from(w) * 0.5, f64::from(h) * 0.5, factor);
        }
    }

    pub(crate) fn fit(&mut self) {
        if let Some(view) = self.renderer.view_mut() {
            view.set_fit();
        }
    }

    pub(crate) fn one_to_one(&mut self) {
        if let Some(view) = self.renderer.view_mut() {
            view.set_one_to_one();
        }
    }

    // ------------------------------------------------------------- input

    fn on_key(&mut self, win: &Window, k: &KeyEvent) {
        if !k.pressed || self.egui.wants_keyboard_input() || self.egui.ime_preedit() {
            return;
        }
        let code = k.physical_code;
        let repeatable = matches!(
            code,
            keys::LEFT
                | keys::RIGHT
                | keys::H
                | keys::L
                | keys::EQUALS
                | keys::KP_PLUS
                | keys::MINUS
                | keys::KP_MINUS
                | keys::LEFT_BRACKET
                | keys::RIGHT_BRACKET
        );
        if k.repeat && !repeatable {
            return;
        }
        match code {
            keys::LEFT | keys::H => {
                self.navigate(win, -1);
            }
            keys::RIGHT | keys::L => {
                self.navigate(win, 1);
            }
            keys::EQUALS | keys::KP_PLUS => self.zoom_center(ZOOM_STEP_IN),
            keys::MINUS | keys::KP_MINUS => self.zoom_center(ZOOM_STEP_OUT),
            keys::DIGIT_0 | keys::KP_0 | keys::F => self.fit(),
            keys::DIGIT_1 | keys::KP_1 => self.one_to_one(),
            keys::LEFT_BRACKET => self.renderer.adjust_exposure(-EXPOSURE_STEP),
            keys::RIGHT_BRACKET => self.renderer.adjust_exposure(EXPOSURE_STEP),
            keys::BACKSLASH => self.renderer.set_exposure(0.0),
            keys::B => self.renderer.cycle_background(),
            keys::I => self.show_info = !self.show_info,
            keys::O => self.open_picker(),
            keys::Q | keys::ESC => self.quit = true,
            _ => return,
        }
        self.dirty = true;
    }

    /// Pan / zoom outside egui areas (physical pixel coordinates), then egui.
    fn on_input(&mut self, win: &Window, event: &InputEvent) {
        match *event {
            InputEvent::Key(ref k) => self.on_key(win, k),
            InputEvent::PointerMoved((x, y)) => {
                let (px, py) = self.pointer;
                self.pointer = (x, y);
                if self.dragging
                    && let Some(view) = self.renderer.view_mut()
                {
                    view.pan_by(x - px, y - py);
                    self.dirty = true;
                }
            }
            InputEvent::PointerButton((0, pressed, _)) => {
                self.dragging =
                    pressed && self.renderer.has_image() && !self.egui.is_pointer_over_egui();
            }
            InputEvent::Scroll((_, dy, pixels)) if !self.egui.is_pointer_over_egui() => {
                let steps = if pixels { dy / 120.0 } else { dy };
                let (x, y) = self.pointer;
                if let Some(view) = self.renderer.view_mut() {
                    let _ = view.zoom_at(x, y, (0.2 * steps).exp());
                    self.dirty = true;
                }
            }
            _ => {}
        }
        self.dirty |= self.egui.on_event(event);
    }

    // ------------------------------------------------------------ benches

    /// Warm-up done and nothing in flight (neighbour prefetch included, so a
    /// background decode never perturbs a measurement).
    fn bench_ready(&self) -> bool {
        self.draws >= WARMUP_DRAWS && self.idle()
    }

    /// Start benches whose preconditions hold; finish the scrub once its
    /// final image is in; log settling under `--auto-wait`.
    fn advance(&mut self) {
        let ready = self.bench_ready();
        if let Some(b) = self.bench_frames.as_mut().filter(|b| !b.started && ready) {
            b.started = true;
            log(
                "INFO",
                "bench-frames",
                &format!("start: {} animated draws", b.target),
            );
        }
        // The scrub waits for --bench-frames (both animate the view) and an opened file.
        let frames_done = self.bench_frames.as_ref().is_none_or(|b| b.done);
        let opened = self.current_name.is_some();
        if let Some(s) = self
            .bench_scrub
            .as_mut()
            .filter(|s| !s.done && s.start.is_none() && ready && frames_done)
        {
            if !opened || self.folder.len() < 2 {
                log(
                    "WARN",
                    "bench-scrub",
                    &format!(
                        "needs an opened file in a folder of >= 2 images (folder has {})",
                        self.folder.len()
                    ),
                );
                s.done = true;
            } else {
                s.start = Some(Instant::now());
                s.cancelled_base = self.cancelled;
                s.errors_base = self.errors;
                log(
                    "INFO",
                    "bench-scrub",
                    &format!(
                        "start: {} steps over {} images",
                        s.target,
                        self.folder.len()
                    ),
                );
            }
        }
        let busy = self.busy();
        if let Some(s) = self
            .bench_scrub
            .as_mut()
            .filter(|s| s.start.is_some() && !s.done)
            && s.steps >= s.target
            && !busy
        {
            s.done = true;
            let total = s.start.map_or(0.0, |t| ms(t.elapsed()));
            println!(
                "{LOG_PREFIX} BENCH scrub: steps={} cancelled={} errors={} final_name={} total_ms={total:.1} \
                 guest_mem={:.2}MiB",
                s.steps,
                self.cancelled - s.cancelled_base,
                self.errors - s.errors_base,
                self.current_name.as_deref().unwrap_or("-"),
                guest_mem_mib(),
            );
            self.dirty = true;
        }
        self.advance_prefetch_scrub(
            ready,
            frames_done && self.bench_scrub.as_ref().is_none_or(|s| s.done),
        );
        if self.auto_wait && !self.settled_logged && self.settled() {
            self.settled_logged = true;
            log(
                "INFO",
                "settled",
                &format!("draws={} guest_mem={:.2}MiB", self.draws, guest_mem_mib()),
            );
        }
    }

    /// `--bench-prefetch-scrub`: start once the other benches are done and
    /// the initial image plus its neighbour prefetch settled; report once
    /// the last step is on screen and prefetch settled again.
    fn advance_prefetch_scrub(&mut self, ready: bool, others_done: bool) {
        let opened = self.current_name.is_some();
        let len = self.folder.len();
        if let Some(b) = self
            .bench_prefetch_scrub
            .as_mut()
            .filter(|b| !b.started && !b.done && ready && others_done)
        {
            if !opened || len < 2 {
                log(
                    "WARN",
                    "bench-prefetch-scrub",
                    &format!("needs an opened file in a folder of >= 2 images (folder has {len})"),
                );
                b.done = true;
            } else {
                b.started = true;
                log(
                    "INFO",
                    "bench-prefetch-scrub",
                    &format!(
                        "start: {} steps over {len} images prefetch={}",
                        b.target, self.prefetch_enabled
                    ),
                );
            }
        }
        let idle = self.idle();
        if let Some(b) = self
            .bench_prefetch_scrub
            .as_mut()
            .filter(|b| b.started && !b.done && !b.armed && b.steps >= b.target)
            && idle
        {
            b.done = true;
            let (p50, p95, max) = b.summary();
            println!(
                "{LOG_PREFIX} BENCH prefetch-scrub: steps={} hits={} misses={} errors={} \
                 p50={p50:.2}ms p95={p95:.2}ms max={max:.2}ms guest_mem={:.2}MiB",
                b.steps,
                b.hits,
                b.misses,
                b.errors,
                guest_mem_mib(),
            );
            self.dirty = true;
        }
    }

    /// Nothing outstanding: initial open and neighbour prefetch done (zero
    /// reads / workers in flight for the selection or its neighbours),
    /// benches finished.
    fn settled(&self) -> bool {
        self.draws > 0
            && self.idle()
            && self.bench_frames.as_ref().is_none_or(|b| b.done)
            && self.bench_scrub.as_ref().is_none_or(|s| s.done)
            && self.bench_prefetch_scrub.as_ref().is_none_or(|b| b.done)
    }

    /// A bench needs the next frame now: it is running, or it is pending and
    /// only the warm-up draws stand in its way (never while waiting on a worker).
    fn bench_wants_frame(&self) -> bool {
        let idle = self.idle();
        let frames = self
            .bench_frames
            .as_ref()
            .is_some_and(|b| b.running() || (!b.started && idle));
        let scrub = self
            .bench_scrub
            .as_ref()
            .is_some_and(|s| s.stepping() || (s.start.is_none() && !s.done && idle));
        let prefetch_scrub = self
            .bench_prefetch_scrub
            .as_ref()
            .is_some_and(|b| idle && (b.stepping() || (!b.started && !b.done)));
        frames || scrub || prefetch_scrub
    }

    /// Deterministic pan/zoom for bench draw `i`.
    fn animate_view(&mut self, i: u64) {
        let (w, h) = self.surface_size();
        let (w, h) = (f64::from(w), f64::from(h));
        if let Some(view) = self.renderer.view_mut() {
            let t = i as f64 * 0.05;
            view.set_fit();
            view.zoom_at(w * 0.5, h * 0.5, 1.6 + 0.6 * (t * 0.9).sin());
            view.pan_by(w * 0.15 * t.sin(), h * 0.15 * (t * 0.7).cos());
        }
    }

    fn bench_frame_end(&mut self, t0: Instant) {
        let cpu = ms(t0.elapsed());
        let Some(b) = self.bench_frames.as_mut().filter(|b| b.running()) else {
            return;
        };
        if let Some(prev) = b.last_start {
            b.intervals_ms.push(ms(t0.duration_since(prev)));
        }
        b.last_start = Some(t0);
        b.cpu_ms.push(cpu);
        b.draws += 1;
        if b.draws < b.target {
            return;
        }
        b.done = true;
        let (p50, p95, p99) = percentiles(&b.intervals_ms);
        let (c50, c95, c99) = percentiles(&b.cpu_ms);
        println!(
            "{LOG_PREFIX} BENCH frames: draws={} p50={p50:.3}ms p95={p95:.3}ms p99={p99:.3}ms \
             cpu_p50={c50:.3}ms cpu_p95={c95:.3}ms cpu_p99={c99:.3}ms guest_mem={:.2}MiB",
            b.draws,
            guest_mem_mib(),
        );
        self.dirty = true;
    }

    fn scrub_step(&mut self, win: &Window) {
        let Some(dir) = self
            .bench_scrub
            .as_ref()
            .filter(|s| s.stepping())
            .map(|s| s.dir)
        else {
            return;
        };
        // Ping-pong at the folder ends (navigation does not wrap).
        let stepped = if self.navigate(win, dir) {
            true
        } else {
            if let Some(s) = self.bench_scrub.as_mut() {
                s.dir = -dir;
            }
            self.navigate(win, -dir)
        };
        if let Some(s) = self.bench_scrub.as_mut() {
            if stepped {
                s.steps += 1;
            } else {
                s.target = s.steps;
            }
        }
    }

    /// One `--bench-prefetch-scrub` step, only once the previous step is on
    /// screen and neighbour prefetch settled (ping-pong at the folder ends).
    fn prefetch_scrub_step(&mut self, win: &Window) {
        if !self.idle() {
            return;
        }
        let Some(dir) = self
            .bench_prefetch_scrub
            .as_mut()
            .filter(|b| b.stepping())
            .map(|b| {
                b.armed = true;
                b.dir
            })
        else {
            return;
        };
        let stepped = if self.navigate(win, dir) {
            true
        } else {
            if let Some(b) = self.bench_prefetch_scrub.as_mut() {
                b.dir = -dir;
            }
            self.navigate(win, -dir)
        };
        if let Some(b) = self.bench_prefetch_scrub.as_mut() {
            if stepped {
                b.steps += 1;
            } else {
                b.armed = false;
                b.target = b.steps;
            }
        }
    }
}

impl ZenithApp for CandelaApp {
    fn init(win: &Window) -> Self {
        let mut auto_wait = std::env::var("ZENITH_MODE").as_deref() == Ok("headless");
        let mut bench_frames = None;
        let mut bench_scrub = None;
        let mut bench_prefetch_scrub = None;
        let mut no_prefetch = false;
        let mut args = std::env::args().skip(1);
        while let Some(a) = args.next() {
            match a.as_str() {
                "--auto-wait" => auto_wait = true,
                "--no-prefetch" => no_prefetch = true,
                "--bench-prefetch-scrub" | "--bench-cached-scrub" => {
                    let n = args.next().and_then(|v| v.parse().ok()).unwrap_or(20);
                    bench_prefetch_scrub = Some(PrefetchScrubBench::new(n));
                }
                "--bench-frames" => {
                    let n = args.next().and_then(|v| v.parse().ok()).unwrap_or(600);
                    bench_frames = Some(FrameBench::new(n));
                }
                "--bench-scrub" => {
                    let n = args.next().and_then(|v| v.parse().ok()).unwrap_or(100);
                    bench_scrub = Some(ScrubBench::new(n));
                }
                // Positional files arrive as `file-opened`; ignore them (and unknown flags) here.
                _ => {}
            }
        }
        win.set_title("Candela");

        let budget_bytes = system::memory_budget_bytes();
        let gpu_budget_bytes = cache::gpu_budget_bytes(budget_bytes);
        let single_image_cap_bytes = cache::single_image_cap_bytes(budget_bytes);
        let worker_cap_bytes = u64::try_from(worker_hard_cap_mib())
            .unwrap_or(u64::MAX)
            .saturating_mul(MIB);
        // INVARIANT: a foreground worker plus one prefetch worker, each able
        // to grow to ZENITH_WORKER_HARD_CAP_MIB, must fit in half the host
        // memory budget (unknown budget = 0 allows prefetch).
        let prefetch_enabled = !no_prefetch
            && (budget_bytes == 0 || worker_cap_bytes.saturating_mul(2) <= budget_bytes / 2);
        let (device, queue) = zenith_wgpu::host_device_and_queue();
        let max_texture_dim = device.limits().max_texture_dimension_2d.min(8192);
        let egui = EguiShell::new(win, &device, &queue);
        let format = egui.format();
        let mut renderer = ImageRenderer::new(device, queue, format);
        let config = *egui.surface_config();
        let (w, h) = (config.width.max(1), config.height.max(1));
        renderer.set_viewport(w, h);
        log(
            "INFO",
            "init",
            &format!(
                "surface={w}x{h}@{:.2} {format:?} max_texture_dim={max_texture_dim} budget={:.0}MiB \
                 gpu_cache_budget={:.0}MiB single_image_cap={:.0}MiB worker_cap={:.0}MiB \
                 prefetch={prefetch_enabled} auto_wait={auto_wait} bench_frames={:?} bench_scrub={:?} \
                 bench_prefetch_scrub={:?} fonts=[{}] guest_mem={:.2}MiB",
                config.scale_factor,
                mib(budget_bytes),
                mib(gpu_budget_bytes),
                mib(single_image_cap_bytes),
                mib(worker_cap_bytes),
                bench_frames.as_ref().map(|b: &FrameBench| b.target),
                bench_scrub.as_ref().map(|s: &ScrubBench| s.target),
                bench_prefetch_scrub
                    .as_ref()
                    .map(|b: &PrefetchScrubBench| b.target),
                egui.font_status(),
                guest_mem_mib(),
            ),
        );

        Self {
            egui,
            renderer,
            max_texture_dim,
            budget_bytes,
            surface: (w, h, format),
            selection_gen: 0,
            selected_at: Instant::now(),
            current_name: None,
            installed_name: None,
            installed_index: None,
            installed_session: 0,
            installed_vram: 0,
            session: 0,
            cache: NeighbourCache::default(),
            gpu_budget_bytes,
            single_image_cap_bytes,
            prefetch_enabled,
            prefetch_skipped: Vec::with_capacity(MAX_SKIPPED_PREFETCH),
            cache_hits: 0,
            prefetch_filled: 0,
            prefetch_promoted: 0,
            prefetch_dropped: 0,
            prefetch_cancelled: 0,
            parent_dir: None,
            folder: Folder::default(),
            list_request: None,
            fg_read: None,
            prefetch_read: None,
            queued_read: None,
            jobs: HashMap::new(),
            picker: None,
            last_load: None,
            error: None,
            cancelled: 0,
            errors: 0,
            pointer: (0.0, 0.0),
            dragging: false,
            show_info: false,
            quit: false,
            dirty: true,
            draws: 0,
            auto_wait,
            settled_logged: false,
            bench_frames,
            bench_scrub,
            bench_prefetch_scrub,
        }
    }

    fn update(&mut self, win: &Window, events: Vec<Sample>) -> Action {
        for sample in events {
            match sample.event {
                InputEvent::CloseRequested => self.quit = true,
                InputEvent::FileOpened(opened) => self.on_opened(opened),
                InputEvent::FilePicked((id, opened)) => {
                    if self.picker == Some(id) {
                        self.picker = None;
                    }
                    if let Some(opened) = opened {
                        self.on_opened(opened);
                    }
                }
                InputEvent::DirListed((id, result)) => self.on_dir_listed(id, result),
                InputEvent::ReadDone((id, result)) => self.on_read_done(win, id, result),
                InputEvent::WorkerDone((id, result)) => self.on_worker_done(win, id, result),
                event => self.on_input(win, &event),
            }
        }
        self.sync_surface();
        // Before `advance` so `settled()` / bench readiness see the prefetch.
        self.maybe_prefetch();
        self.advance();

        if self.quit {
            return Action::Quit;
        }
        if self.dirty || self.bench_wants_frame() {
            return Action::Redraw;
        }
        // --auto-wait: once settled only real input (or a completion) wakes us.
        if self.egui.wants_repaint() && !(self.auto_wait && self.settled()) {
            Action::Redraw
        } else {
            Action::Wait
        }
    }

    fn draw(&mut self, win: &Window, generation: u64, target: &GpuTextureView) {
        let t0 = Instant::now();
        if generation != self.egui.surface_config().generation {
            self.egui.set_surface_config(win.surface_config());
        }
        self.sync_surface();
        self.dirty = false;

        if let Some(i) = self
            .bench_frames
            .as_ref()
            .filter(|b| b.running())
            .map(|b| b.draws)
        {
            self.animate_view(i);
        }

        let frame =
            EguiShell::run_pass_with(self, win, |app| &mut app.egui, |app, ctx| app.ui(ctx, win));
        // HUD actions may have changed the surface-independent state only; keep the renderer in step anyway.
        self.sync_surface();
        let Self { egui, renderer, .. } = self;
        egui.render(frame, target, |encoder, view| {
            renderer.record_pass(encoder, view)
        });

        self.draws += 1;
        self.bench_frame_end(t0);
        self.scrub_step(win);
        self.prefetch_scrub_step(win);
        self.advance();
    }

    fn shutdown(&mut self) {
        // Foreground and prefetch jobs alike.
        for job in self.jobs.values().filter(|j| !j.cancelled) {
            job.token.cancel();
        }
        let (textures, vram) = self.gpu_cache_usage();
        log(
            "INFO",
            "shutdown",
            &format!(
                "draws={} jobs_in_flight={} prefetch_jobs_in_flight={} fg_reads_in_flight={} \
                 prefetch_reads_in_flight={} cancelled={} errors={} cache_hits={} prefetch_filled={} \
                 prefetch_promoted={} prefetch_dropped={} prefetch_cancelled={} gpu_textures={textures} \
                 gpu_vram={:.1}MiB guest_mem={:.2}MiB",
                self.draws,
                self.jobs.len(),
                self.prefetch_worker_count(),
                usize::from(self.fg_read.is_some()),
                usize::from(self.prefetch_read.is_some()),
                self.cancelled,
                self.errors,
                self.cache_hits,
                self.prefetch_filled,
                self.prefetch_promoted,
                self.prefetch_dropped,
                self.prefetch_cancelled,
                mib(vram),
                guest_mem_mib(),
            ),
        );
        self.cache.clear();
    }
}
