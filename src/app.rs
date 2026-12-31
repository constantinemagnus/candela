//! [`Application`] owns the open windows and passes events on to them. Each
//! [`Viewer`] is one window and coordinates its input, file transfers, events,
//! and GPU lifecycle. Image selection and decode/cache/prefetch state live in
//! [`session::ImageSession`].

#[cfg(target_os = "linux")]
use std::ffi::OsStr;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::{Duration, Instant};

use winit::application::ApplicationHandler;
use winit::cursor::CursorIcon;
use winit::data_transfer::{DataTransferId, DataTransferSend, TransferType, TypeHint, TypedData};
use winit::dpi::{LogicalPosition, LogicalSize, PhysicalPosition, PhysicalSize};
use winit::event::{
    ButtonSource, ElementState, KeyEvent, MouseButton, MouseScrollDelta, TouchPhase, WindowEvent,
};
use winit::event_loop::{
    ActiveEventLoop, AsyncRequestSerial, ControlFlow, DndAction, EventLoop, EventLoopProxy,
};
use winit::keyboard::ModifiersState;
use winit::monitor::Fullscreen;
#[cfg(target_os = "macos")]
use winit::platform::macos::ActiveEventLoopExtMacOS;
#[cfg(target_os = "linux")]
use winit::platform::{
    startup_notify::{self, EventLoopExtStartupNotify},
    wayland::{EventLoopBuilderExtWayland, WindowAttributesWayland},
};
use winit::window::{Window, WindowAttributes, WindowId};

#[cfg(target_os = "linux")]
use crate::APPLICATION_ID;
use crate::APPLICATION_NAME;
use crate::app_icon;
#[cfg(target_os = "linux")]
use crate::cli::OutputMode;
use crate::cli::{BackgroundMode, Cli, ToolbarMode};
use crate::diagnostics;
use crate::error::{AppError, RuntimeError};
use crate::gpu;
use crate::ui::context_menu::{ContextMenu, ContextMenuView};
use crate::ui::strip::{GalleryItem, GalleryItems, GalleryView, MAX_TILE_SIZE};
use crate::ui::view::{Action, ImageView, OutputStatusLine, Screen};
use crate::ui::{Notice, UiRuntime};
use xl_view::color::HDR_REFERENCE_WHITE_NITS;
use xl_view::decode::{
    DecodeCompletion, DecodeCoordinator, DecodeLimits, DecodePurpose, DecodedImage, ImageKey,
    Rendition,
};
use xl_view::memory::total_system_memory_bytes;
use xl_view::units::{BYTES_PER_MIB, mib_to_bytes, milliseconds, u64_from_usize};

mod animation;
mod clipboard;
mod context_menu;
mod decoded_cache;
mod files;
mod folder;
mod info;
mod input;
mod reveal;
mod session;
mod thumbnails;
mod trash;

use self::animation::{AnimationController, AnimationTick, RING_MAX_BYTES, ShownFrame};
use self::clipboard::{
    Canceled, Clipboard, ClipboardError, CopiedImage, CopyJob, CopyOrder, CopySource, FileSearch,
    FoundFile, PasteStage, PastedImage, PendingPaste, UNREADABLE_CLIPBOARD,
};
use self::decoded_cache::automatic_decoded_cache_bytes;
use self::files::{
    FilePickerResult, ImageFile, absolute_path, choose_images, dropped_file_paths, file_name,
    first_image_path, open_failure, select_image_file,
};
use self::folder::{
    FolderDirection, FolderListing, FolderPosition, FolderReadError, FolderScope, FolderTarget,
    NeighborPaths,
};
use self::input::{
    FullscreenState, KeyboardAction, PrimaryClickTracker, RotatingArrows, image_cursor,
    keyboard_action,
};
use self::reveal::{RevealResult, Revealer};
use self::session::{
    DecodeEffect, ImageSession, LeaveDeleted, NavigationEffect, PendingImageInstall,
};
use self::thumbnails::{ThumbnailCache, ThumbnailReady, ThumbnailWorker};
use self::trash::{Trash, TrashResult};

const FULLSCREEN_CURSOR_HIDE_DELAY: Duration = Duration::from_secs(2);
const NOTHING_TO_PASTE: &str = "Failed to paste: no image or file on the clipboard";
const HDR_SHOWN_IN_SDR: &str = "HDR image shown in standard range";
#[cfg(target_os = "linux")]
const WAYLAND_MONITOR_POLL_INTERVAL: Duration = Duration::from_millis(500);
const INITIAL_WINDOW_SIZE: LogicalSize<f64> = LogicalSize::new(1024.0, 682.0);
/// How far a new window is placed from the one before, in logical pixels.
const WINDOW_CASCADE_OFFSET: f64 = 28.0;
/// Finder can open this many files at once. More would flood the screen and
/// memory.
#[cfg(any(test, target_os = "macos"))]
const MAX_FILES_PER_OPEN: usize = 10;
const NEW_WINDOW_FAILURE: &str = "Failed to create a new window";
const KEYBOARD_ZOOM_IN_FACTOR: f64 = 1.25;
const KEYBOARD_ZOOM_OUT_FACTOR: f64 = 0.8;
const KEYBOARD_PAN_STEP_PIXELS: f64 = 64.0;
const EXPOSURE_STEP_STOPS: f32 = 0.25;
// Each wheel line multiplies the zoom by exp(0.18), about 1.2.
const WHEEL_LOG_ZOOM_PER_LINE: f64 = 0.18;
const INITIAL_SURFACE_TIMEOUT_RETRY_DELAY: Duration = Duration::from_millis(16);
const MAX_SURFACE_TIMEOUT_RETRY_DELAY: Duration = Duration::from_millis(250);
/// How long quitting waits for the deleted files of all windows to reach the trash.
const TRASH_EXIT_TIMEOUT: Duration = Duration::from_secs(3);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PinchDirection {
    In,
    Out,
}

/// The thumbnail strip, which shows the folder of the current image.
struct GalleryState {
    visible: bool,
    scroll_to_active: bool,
    listing: Option<FolderListing>,
    /// The names of the listing's paths, for the tooltips.
    file_names: Vec<String>,
    /// The part of the listing whose thumbnails were last requested.
    last_visible_range: Option<Range<usize>>,
    /// Discard older folder listings even if they finish last.
    listing_generation: u64,
    cache: ThumbnailCache,
    worker: ThumbnailWorker,
}

impl GalleryState {
    fn spawn(event_sender: UserEventSender) -> Result<Self, std::io::Error> {
        let worker = ThumbnailWorker::spawn(move |ready| {
            event_sender.send(UserEvent::ThumbnailReady(ready));
        })?;
        Ok(Self {
            visible: false,
            scroll_to_active: false,
            listing: None,
            file_names: Vec::new(),
            last_visible_range: None,
            listing_generation: 0,
            cache: ThumbnailCache::default(),
            worker,
        })
    }

    /// Shows another folder, another current image or changed files. The
    /// cache keeps what it has, since it evicts by use.
    fn set_listing(&mut self, listing: FolderListing) {
        self.file_names = listing
            .files
            .iter()
            .map(|file| file_name(&file.path))
            .collect();
        self.listing = Some(listing);
        self.last_visible_range = None;
        self.scroll_to_active = true;
    }

    fn clear_listing(&mut self) {
        self.listing = None;
        self.file_names.clear();
        self.last_visible_range = None;
    }

    /// Pending listings and thumbnails must not restore a deleted file.
    fn remove_file(&mut self, path: &Path) {
        if let Some(listing) = self.listing.as_mut()
            && let Some(index) = listing.remove(path)
        {
            self.file_names.remove(index);
        }
        self.listing_generation = self.listing_generation.wrapping_add(1);
        self.cache.evict_path(path);
        self.worker.invalidate();
        self.last_visible_range = None;
    }

    fn lists_old_version(&self, file: &ImageFile) -> bool {
        self.listing.as_ref().is_some_and(|listing| {
            listing
                .files
                .iter()
                .any(|listed| listed.path == file.path && listed != file)
        })
    }
}

impl GalleryItems for GalleryState {
    fn count(&self) -> usize {
        self.listing
            .as_ref()
            .map_or(0, |listing| listing.files.len())
    }

    fn item(&self, index: usize) -> Option<GalleryItem<'_>> {
        let file = self.listing.as_ref()?.files.get(index)?;
        Some(GalleryItem {
            file_name: self.file_names.get(index)?,
            state: self.cache.status(file),
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum StartupDiagnosticsState {
    Pending,
    Finished,
}

/// What a viewer cannot do itself and asks [`Application`] for.
#[derive(Debug)]
enum WindowRequest {
    New,
    Close,
    /// The window cannot recover from this error.
    Fail(RuntimeError),
}

/// One window with its own image, view, GPU state and UI.
struct Viewer {
    animation: AnimationController,
    /// The cursor last set on the window.
    applied_cursor: Option<CursorIcon>,
    clipboard: Clipboard,
    context_menu: Option<ContextMenu>,
    cursor_hide_deadline: Option<Instant>,
    cursor_position: Option<PhysicalPosition<f64>>,
    cursor_visibility: CursorVisibility,
    display_change_pending: Arc<AtomicBool>,
    startup_diagnostics: StartupDiagnosticsState,
    event_receiver: Receiver<UserEvent>,
    event_sender: UserEventSender,
    file_picker_state: FilePickerState,
    /// The shown image's place in its folder, for the toolbar.
    folder_position: Option<FolderPosition>,
    /// The place of the image that folder navigation opens. It becomes
    /// `folder_position` when that image is shown, without another lookup.
    navigation_position: Option<FolderPosition>,
    fullscreen: FullscreenState,
    gallery: GalleryState,
    gpu: Option<gpu::GpuState>,
    gpu_options: gpu::GpuOptions,
    info_visible: bool,
    is_dragging: bool,
    last_drag_position: Option<PhysicalPosition<f64>>,
    modifiers: ModifiersState,
    pending_drop: Option<PendingDrop>,
    /// The `open_generation` of the files that were last checked for an image.
    probe_generation: Option<u64>,
    open_generation: u64,
    present_retry_deadline: Option<Instant>,
    present_timeout_retries: u8,
    pinch_fit_block: Option<PinchDirection>,
    primary_click: PrimaryClickTracker,
    /// Clipboard actions need the event loop, which is unavailable during redraw.
    queued_menu_action: Option<KeyboardAction>,
    revealer: Revealer,
    rotating_arrows: RotatingArrows,
    session: ImageSession,
    title_hdr_surface: Option<bool>,
    toolbar: ToolbarMode,
    trash: Trash,
    /// Exists together with the window.
    ui: Option<UiRuntime>,
    /// egui's cursor while the pointer is over the UI.
    ui_cursor: Option<CursorIcon>,
    window: Option<Arc<dyn Window>>,
    window_request: Option<WindowRequest>,
}

#[derive(Clone)]
struct UserEventSender {
    sender: Sender<UserEvent>,
    proxy: EventLoopProxy,
}

impl UserEventSender {
    /// Does nothing once the viewer is closed, as nobody needs the result then.
    fn send(&self, event: UserEvent) {
        if self.sender.send(event).is_ok() {
            self.proxy.wake_up();
        }
    }
}

#[derive(Debug)]
struct PendingDrop {
    id: DataTransferId,
    fetch_serial: AsyncRequestSerial,
    dropped: bool,
    /// `None` until the paths have arrived.
    data: Option<PendingDropData>,
}

#[derive(Debug)]
enum PendingDropData {
    Paths(Vec<PathBuf>),
    /// The dropped paths could not be read, so it is unknown what they are.
    Unreadable,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum FilePickerState {
    Closed,
    Open,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum CursorVisibility {
    Hidden,
    Visible,
}

impl PendingDrop {
    fn take_ready_data(&mut self) -> Option<PendingDropData> {
        if self.dropped { self.data.take() } else { None }
    }
}

impl Viewer {
    /// INVARIANT: every worker, cache, channel and generation counter in here belongs to
    /// this window alone (`windows_share_nothing_but_the_cache_budget`). Only `copy_order` is
    /// the same for all windows, like the clipboard itself.
    fn new(
        cli: &Cli,
        decode_limits: DecodeLimits,
        decoded_cache_bytes: u64,
        copy_order: CopyOrder,
        proxy: EventLoopProxy,
    ) -> Result<Self, RuntimeError> {
        let (sender, event_receiver) = mpsc::channel();
        let event_sender = UserEventSender { sender, proxy };
        let decode_event_sender = event_sender.clone();
        let decode_coordinator = DecodeCoordinator::spawn(decode_limits, move |completion| {
            decode_event_sender.send(UserEvent::DecodeComplete(Box::new(completion)));
        })
        .map_err(RuntimeError::DecodeCoordinator)?;
        let animation_event_sender = event_sender.clone();
        let animation = AnimationController::spawn(decode_limits, move |generation| {
            animation_event_sender.send(UserEvent::AnimationReady(generation));
        })
        .map_err(RuntimeError::DecodeCoordinator)?;
        let gallery =
            GalleryState::spawn(event_sender.clone()).map_err(RuntimeError::DecodeCoordinator)?;
        Ok(Self {
            animation,
            applied_cursor: None,
            clipboard: Clipboard::new(decode_limits, copy_order),
            context_menu: None,
            cursor_hide_deadline: None,
            cursor_position: None,
            cursor_visibility: CursorVisibility::Visible,
            display_change_pending: Arc::new(AtomicBool::new(false)),
            startup_diagnostics: if cli.diagnostics {
                StartupDiagnosticsState::Pending
            } else {
                StartupDiagnosticsState::Finished
            },
            event_receiver,
            event_sender,
            file_picker_state: FilePickerState::Closed,
            folder_position: None,
            navigation_position: None,
            fullscreen: FullscreenState::Windowed,
            gallery,
            gpu: None,
            gpu_options: gpu::GpuOptions {
                output_mode: cli.output,
                background: cli.background,
                diagnostics: cli.diagnostics,
                memory_limit_bytes: mib_to_bytes(cli.gpu_memory),
            },
            info_visible: false,
            is_dragging: false,
            last_drag_position: None,
            modifiers: ModifiersState::empty(),
            pending_drop: None,
            probe_generation: None,
            open_generation: 0,
            present_retry_deadline: None,
            present_timeout_retries: 0,
            pinch_fit_block: None,
            primary_click: PrimaryClickTracker::default(),
            queued_menu_action: None,
            revealer: Revealer::system(),
            rotating_arrows: RotatingArrows::default(),
            // No surface exists yet, so gain map images start as their SDR image
            // unless the output is forced to PQ.
            session: ImageSession::new(
                decoded_cache_bytes,
                decode_coordinator,
                gpu::gain_map_rendition(cli.output, false),
            ),
            title_hdr_surface: None,
            toolbar: cli.toolbar,
            trash: Trash::system(),
            ui: None,
            ui_cursor: None,
            window: None,
            window_request: None,
        })
    }

    /// Gives up on this window after an error it cannot recover from.
    fn fail(&mut self, error: RuntimeError) {
        self.set_window_request(WindowRequest::Fail(error));
    }

    /// Asks [`Application`] for `request`. A window that is about to close
    /// takes no other request, except that an error goes before everything else
    /// (`an_error_goes_before_a_window_that_is_about_to_close`).
    fn set_window_request(&mut self, request: WindowRequest) {
        let is_replaced = match &self.window_request {
            None | Some(WindowRequest::New) => true,
            Some(WindowRequest::Close) => matches!(request, WindowRequest::Fail(_)),
            Some(WindowRequest::Fail(_)) => false,
        };
        if is_replaced {
            self.window_request = Some(request);
        }
    }

    fn select_path(&mut self, path: PathBuf, direction: Option<FolderDirection>) {
        let cached = self.session.select_path(path, direction);
        self.follow_open(cached);
    }

    fn select_in_scope(&mut self, path: PathBuf, scope: FolderScope) {
        let cached = self.session.select_in_scope(path, scope);
        self.follow_open(cached);
    }

    fn follow_open(&mut self, cached: Option<PendingImageInstall>) {
        self.open_generation = self.open_generation.wrapping_add(1);
        // Keep the current animation running until a replacement image actually
        // commits in `install_image`, so failed opens/decodes/GPU installs
        // never permanently disable the previously displayed animation.
        if let Some(install) = cached {
            self.install_image(install);
        } else {
            self.update_window_title();
            self.request_ui_pass();
        }
        self.sync_thumbnail_pause();
    }

    fn install_image(&mut self, install: PendingImageInstall) {
        let previous_image_report = self.current_image_finished_report("replaced");
        let kept_view = self.kept_view(&install);
        if let Some(gpu) = self.gpu.as_mut() {
            if let Err(error) = gpu.set_image(install.image(), kept_view) {
                tracing::warn!(
                    path = %install.path().display(),
                    purpose = "demand",
                    selection_generation = install.generation(),
                    direction = ?install.direction(),
                    %error,
                    "failed to install the decoded image on the GPU"
                );
                self.session.reject_install(&install);
                self.update_window_title();
                return;
            }
            if let Some(report) = previous_image_report {
                diagnostics::print_report("image-finished", &report);
            }
        }

        if install.changes_scope(&self.session) {
            // The strip and the positions are those of other images. This comes before
            // the new image offers its own thumbnail
            // (`the_strip_of_a_selection_ends_with_it`).
            self.leave_folder();
        }
        self.offer_thumbnail_source(install.file(), install.image());
        if !install.preserves_view() {
            self.leave_context_menu();
            self.clipboard.copy.cancel();
            let pending_paste = &mut self.clipboard.pending_paste;
            pending_paste.take_if(|paste| paste.is_opening_file());
        }
        let retain_decoded_image = self.gpu.is_none();
        self.session.commit_install(install, retain_decoded_image);
        self.gallery.scroll_to_active = true;
        self.clear_present_retry();
        self.animation.stop();
        if self.gpu.is_some()
            && let Some(key) = self.session.current_key()
        {
            self.animation.start_for_image(key);
        }
        self.update_window_title();
        self.start_folder_position_lookup();
        self.request_ui_pass();
        self.update_cursor();
        self.request_redraw();
        self.sync_image_rendition();
    }

    /// Reloading the same file preserves rotation (`only_the_shown_file_keeps_its_rotation`).
    fn kept_view(&self, install: &PendingImageInstall) -> gpu::KeptView {
        if install.preserves_view() {
            gpu::KeptView::Everything
        } else if self.session.current_path() == Some(install.path()) {
            gpu::KeptView::Rotation
        } else {
            gpu::KeptView::Nothing
        }
    }

    fn clear_present_retry(&mut self) {
        self.present_retry_deadline = None;
        self.present_timeout_retries = 0;
    }

    fn apply_animation_tick(&mut self, tick: AnimationTick) {
        if let Some((generation, info)) = tick.needs_gpu_target {
            let cpu_frame_cap = u64_from_usize(RING_MAX_BYTES);
            let query = self.gpu.as_ref().map(|gpu| {
                gpu.query_animation_target(info.source_width, info.source_height, cpu_frame_cap)
            });
            match query {
                Some(Ok((target_w, target_h))) => {
                    self.animation
                        .confirm_gpu_target(generation, target_w, target_h);
                }
                Some(Err(error)) => {
                    tracing::warn!(%error, "failed to compute GPU animation target; keeping static frame");
                    self.clear_present_retry();
                    self.animation.stop();
                    self.session.set_animation_info(None);
                }
                None => {}
            }
        }
        if let Some(frame) = tick.upload_frame
            && let Some(gpu) = self.gpu.as_mut()
        {
            let (logical_w, logical_h) = frame.logical_dimensions();
            let result = gpu.present_animation_frame(
                &frame.pixels,
                frame.width,
                frame.height,
                logical_w,
                logical_h,
                frame.source_peak_nits,
            );
            // Drop the upload lease right after GPU upload completes so large
            // non-retained frames (e.g. 4K) immediately release their CPU budget.
            drop(frame);
            match result {
                Ok(dimensions_changed) => {
                    self.animation.mark_present_pending();
                    if dimensions_changed {
                        self.session.set_animation_dimensions(logical_w, logical_h);
                        if self.info_visible {
                            self.request_ui_pass();
                        }
                        self.update_window_title();
                    }
                }
                Err(error) => {
                    tracing::warn!(%error, "failed to upload animation frame; stopping animation");
                    self.clear_present_retry();
                    self.animation.stop();
                    self.session.set_animation_info(None);
                    if self.info_visible {
                        self.request_ui_pass();
                    }
                    return;
                }
            }
        }
        if tick.info_row_changed {
            self.session.set_animation_info(tick.info_row);
            if self.info_visible {
                self.request_ui_pass();
            }
        }
    }

    fn handle_animation_key(&mut self, action: KeyboardAction) {
        let tick = match action {
            KeyboardAction::TogglePlayback => self.animation.toggle_playback(Instant::now()),
            KeyboardAction::StepFrameBackward => self.animation.step_backward(),
            KeyboardAction::StepFrameForward => self.animation.step_forward(),
            _ => return,
        };
        self.apply_animation_tick(tick);
    }

    /// Gain map images follow the output surface: their SDR image unless it
    /// is HDR. When the surface changes, the session decodes the shown image
    /// again and swaps it in.
    fn sync_image_rendition(&mut self) {
        let Some(gpu) = self.gpu.as_ref() else {
            return;
        };
        self.session.sync_rendition(gpu.gain_map_rendition());
    }

    fn start_neighbor_lookup(&mut self) {
        let Some(request) = self.session.begin_neighbor_lookup() else {
            return;
        };
        let generation = request.generation;
        let anchor_key = request.anchor_key.clone();
        let anchor_path = request.anchor_path.clone();
        let scope = request.scope.clone();
        let event_sender = self.event_sender.clone();
        let spawn = std::thread::Builder::new()
            .name("xl-view-neighbor-prefetch-lookup".to_owned())
            .spawn(move || {
                let result = folder::neighbors(&anchor_path, &scope);
                event_sender.send(UserEvent::NeighborPathsComplete {
                    generation,
                    anchor_key,
                    result,
                });
            });
        if let Err(error) = spawn {
            self.session.neighbor_lookup_start_failed(&request, &error);
        }
    }

    /// Finds the shown image's place in its folder for the toolbar. Showing
    /// another rendition of the same file keeps the one already found. An
    /// overwritten file is looked up again, which updates its tile.
    fn start_folder_position_lookup(&mut self) {
        let Some(path) = self.session.current_path().map(Path::to_path_buf) else {
            return;
        };
        if self
            .folder_position
            .as_ref()
            .is_some_and(|position| position.path == path)
            && !self.session.current_key().is_some_and(|key| {
                self.gallery
                    .lists_old_version(&ImageFile::from_key(&path, key))
            })
        {
            return;
        }
        // Taken by any shown image, so a place found for an image that was
        // never shown cannot be used much later.
        if let Some(position) = self
            .navigation_position
            .take()
            .filter(|position| position.path == path)
        {
            self.folder_position = Some(position);
            // Moves the strip's outline at once.
            if let Some(listing) = self.gallery.listing.as_mut() {
                listing.current_index = listing.files.iter().position(|file| file.path == path);
            }
            // The strip also shows files that were added or removed since.
            if !self.gallery.visible {
                return;
            }
        }
        self.start_folder_listing(path);
    }

    /// Lists the folder of `path` for the toolbar's position and the strip.
    fn start_folder_listing(&mut self, path: PathBuf) {
        let generation = self.gallery.listing_generation.wrapping_add(1);
        let event_sender = self.event_sender.clone();
        let scope = self.session.scope().clone();
        let spawn = std::thread::Builder::new()
            .name("xl-view-folder-position".to_owned())
            .spawn(move || {
                let result = folder::listing(&path, &scope);
                event_sender.send(UserEvent::FolderListingComplete {
                    generation,
                    path,
                    result,
                });
            });
        match spawn {
            Ok(_) => self.gallery.listing_generation = generation,
            Err(error) => {
                tracing::debug!(%error, "failed to start the folder position lookup");
            }
        }
    }

    fn handle_folder_listing(
        &mut self,
        generation: u64,
        path: &Path,
        result: Result<FolderListing, FolderReadError>,
    ) {
        if generation != self.gallery.listing_generation
            || self.session.current_path() != Some(path)
        {
            return;
        }
        match result {
            Ok(listing) => {
                self.folder_position = listing.position();
                if self.gallery.listing.as_ref() != Some(&listing) {
                    self.gallery.set_listing(listing);
                }
            }
            Err(error) => {
                tracing::debug!(%error, "failed to list the image folder");
                self.folder_position = None;
                self.gallery.clear_listing();
            }
        }
        self.request_ui_pass();
    }

    /// The shown image's place in its folder, once it is known.
    fn current_folder_position(&self) -> Option<(usize, usize)> {
        let current = self.session.current_path()?;
        self.folder_position
            .as_ref()
            .filter(|position| position.path == current)
            .map(|position| (position.index, position.count))
    }

    /// Bypass the cache and rescan the folder even if the file looks unchanged.
    fn reload_image(&mut self) {
        if self.session.current_path().is_none() {
            return;
        }
        // Cancel the paste before opening the file again.
        self.cancel_paste();
        let Some(path) = self.session.reload() else {
            return;
        };
        self.open_generation = self.open_generation.wrapping_add(1);
        self.gallery.cache.evict_path(&path);
        self.gallery.worker.invalidate();
        self.gallery.last_visible_range = None;
        self.start_folder_listing(path);
        self.sync_thumbnail_pause();
    }

    /// Keep the image visible until the move to the trash succeeds.
    fn delete_image(&mut self) {
        // The user may already mean the image that these files open.
        if self.has_incoming_files() {
            return;
        }
        let Some((path, key)) = self.session.deletable_file() else {
            return;
        };
        let event_sender = self.event_sender.clone();
        let started = self.trash.start(path.clone(), move |path, result| {
            event_sender.send(UserEvent::TrashComplete { path, key, result });
        });
        if let Err(error) = started {
            tracing::warn!(path = %path.display(), %error, "failed to start moving to the trash");
            self.session
                .notify(Notice::error(trash_failure(&file_name(&path), None)));
        }
    }

    fn handle_trash_result(&mut self, path: &Path, key: &ImageKey, result: TrashResult) {
        self.trash.finish(path);
        if let Err(error) = result {
            tracing::warn!(path = %path.display(), %error, "failed to move to the trash");
            let reason = trash::failure_reason(&error);
            self.session
                .notify(Notice::error(trash_failure(&file_name(path), reason)));
            return;
        }
        tracing::info!(path = %path.display(), "moved to the trash");
        self.session.forget_deleted(path, key);
        self.gallery.remove_file(path);
        // Listings and searches that are still running may have seen the file.
        if let Some(current) = self.session.current_path()
            && current != path
        {
            self.start_folder_listing(current.to_path_buf());
        }
        if let Some(target) = self.session.search_target() {
            // A restarted search must not cancel a paste.
            let _ = self.navigate_folder(target);
        }
        self.sync_thumbnail_pause();
        self.update_window_title();
        self.request_ui_pass();
    }

    /// Wait for pending opens before replacing a deleted image.
    fn leave_deleted_image(&mut self) {
        if self.has_incoming_files() {
            return;
        }
        while let Some(step) = self.session.leave_deleted_image() {
            match step {
                LeaveDeleted::OpenSuccessor => {
                    let _ = self.navigate_folder(FolderTarget::Successor);
                }
                LeaveDeleted::Close => self.close_image(),
            }
        }
    }

    /// A late successor could replace newly arrived files.
    fn cancel_successor_search(&mut self) {
        if self.session.cancel_successor_search() {
            self.update_window_title();
            // Its progress toast ends too (`a_canceled_successor_search_hides_its_progress`).
            self.request_ui_pass();
        }
    }

    fn close_image(&mut self) {
        if let Some(report) = self.current_image_finished_report("closed") {
            diagnostics::print_report("image-finished", &report);
        }
        self.animation.stop();
        self.clear_present_retry();
        self.leave_context_menu();
        self.clipboard.copy.cancel();
        self.session.close_image();
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.clear_image();
        }
        self.leave_folder();
        self.stop_dragging();
        self.update_window_title();
        self.request_ui_pass();
        self.request_redraw();
    }

    /// Forgets the listed images, also those of a listing that is still running,
    /// when no image of a folder is shown any more or a selection ends.
    fn leave_folder(&mut self) {
        self.folder_position = None;
        self.navigation_position = None;
        self.gallery.clear_listing();
        self.gallery.listing_generation = self.gallery.listing_generation.wrapping_add(1);
        self.gallery.worker.invalidate();
    }

    /// Wait for the PNG before offering it and the optional file together.
    fn copy_image(&mut self) {
        let Some(still) = self.session.shown_pixels() else {
            return;
        };
        let source = match self.animation.shown_frame() {
            ShownFrame::None => still.clone(),
            ShownFrame::Frame(frame) => CopySource::from_frame(frame),
            ShownFrame::Released => {
                self.clipboard.copy.cancel();
                self.session.notify(Notice::error(
                    "Failed to copy the image: this frame is no longer in memory",
                ));
                return;
            }
        };
        let file = self
            .session
            .current_path()
            .and_then(clipboard::file_uri)
            .zip(self.session.current_key().cloned());
        let job = CopyJob {
            file,
            source,
            sdr_limits: self
                .session
                .shows_hdr_rendition()
                .then_some(self.clipboard.decode_limits),
        };
        let event_sender = self.event_sender.clone();
        let started = self.clipboard.copy.start(
            move |canceled| job.run(canceled),
            move |generation, result| {
                event_sender.send(UserEvent::ImageCopied { generation, result });
            },
        );
        match started {
            Ok(()) => self.clipboard.note_copy(),
            Err(error) => self.copy_failed(&error, None),
        }
    }

    fn handle_copied_image(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        generation: u64,
        result: Option<Result<CopiedImage, ClipboardError>>,
    ) {
        if !self.clipboard.finish_copy(generation) {
            return;
        }
        match result {
            Some(Ok(image)) => {
                self.set_clipboard(event_loop, image.into_transfer());
            }
            Some(Err(error)) => self.copy_failed(&error, error.reason().as_deref()),
            None => self.copy_failed(&"the encoder crashed", None),
        }
    }

    /// Returns whether the system took `transfer`. If not, a toast says so.
    fn set_clipboard(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        transfer: Box<dyn DataTransferSend>,
    ) -> bool {
        let result = event_loop.set_clipboard(transfer);
        if let Err(error) = &result {
            self.copy_failed(error, None);
        }
        result.is_ok()
    }

    fn copy_failed(&mut self, error: &dyn std::fmt::Display, reason: Option<&str>) {
        tracing::warn!(%error, "failed to copy to the clipboard");
        self.session.notify(Notice::error(match reason {
            Some(reason) => format!("Failed to copy the image: {reason}"),
            None => "Failed to copy to the clipboard".to_owned(),
        }));
    }

    fn copy_path(&mut self, event_loop: &dyn ActiveEventLoop) {
        let Some(path) = self.session.current_path() else {
            return;
        };
        let text = path.to_str().map(str::to_owned);
        match text {
            // INVARIANT: a pending image must not overwrite the path, but a path that was not
            // copied leaves the clipboard to the image, in this window
            // (`a_path_that_is_not_copied_leaves_the_pending_image_of_its_window`) or another
            // (`a_rejected_path_leaves_the_clipboard_to_the_image_of_another_window`).
            Some(text) => {
                if self.set_clipboard(event_loop, clipboard::text_transfer(text)) {
                    self.clipboard.copy.cancel();
                    self.clipboard.note_copy();
                }
            }
            // Lossy paths can name the wrong file.
            None => self.session.notify(Notice::error(
                "Failed to copy the path: it is not valid Unicode",
            )),
        }
    }

    /// Reveal the displayed file even while another image loads.
    fn reveal_file(&mut self) {
        let Some(path) = self.session.current_path().map(Path::to_path_buf) else {
            return;
        };
        let event_sender = self.event_sender.clone();
        let started = self
            .revealer
            .start(path.clone(), move |generation, path, result| {
                event_sender.send(UserEvent::RevealFinished {
                    generation,
                    path,
                    result,
                });
            });
        if let Err(error) = started {
            self.reveal_failed(&path, &error, None);
        }
    }

    fn handle_reveal_result(&mut self, generation: u64, path: &Path, result: Option<RevealResult>) {
        if !self.revealer.finish(generation) {
            return;
        }
        match result {
            Some(Ok(())) => {}
            Some(Err(error)) => self.reveal_failed(path, &error, error.reason()),
            None => self.reveal_failed(path, &"the thread crashed", None),
        }
    }

    fn reveal_failed(&mut self, path: &Path, error: &dyn std::fmt::Display, reason: Option<&str>) {
        tracing::warn!(path = %path.display(), %error, "failed to show the file in the file manager");
        // INVARIANT: Ignore late errors for deleted files even while their paths remain current
        // (`a_reveal_that_fails_too_late_shows_no_toast`).
        let is_stale = self.session.current_path() != Some(path)
            || self.session.shows_deleted_image()
            || self.trash.is_moving(path);
        if !is_stale {
            self.session
                .notify(Notice::error(reveal_failure(path, reason)));
        }
    }

    /// Cancel the pending file open too, even if the next action fails.
    fn cancel_paste(&mut self) {
        if self.clipboard.cancel_paste() {
            self.session.cancel_open();
            self.update_window_title();
        }
    }

    fn paste(&mut self, event_loop: &dyn ActiveEventLoop) {
        self.cancel_paste();
        let id = match event_loop.clipboard() {
            Ok(Some(id)) => id,
            Ok(None) => {
                self.session.notify(Notice::error(NOTHING_TO_PASTE));
                return;
            }
            Err(error) => {
                tracing::warn!(%error, "failed to access the clipboard");
                self.session.notify(Notice::error(UNREADABLE_CLIPBOARD));
                return;
            }
        };
        let list_type = clipboard::file_list_type;
        let failure = match request_clipboard_data(event_loop, id, list_type) {
            Ok(Some(serial)) => {
                self.wait_for_paste(id, PasteStage::FetchingFiles(serial), None);
                return;
            }
            Ok(None) => None,
            Err(()) => Some(UNREADABLE_CLIPBOARD.to_owned()),
        };
        self.paste_image(event_loop, id, failure);
    }

    /// Fall back to the clipboard image, keeping the file error in case both fail.
    fn paste_image(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        id: DataTransferId,
        failure: Option<String>,
    ) {
        self.cancel_paste();
        let notice = match request_clipboard_data(event_loop, id, clipboard::image_type) {
            Ok(Some(serial)) => {
                self.wait_for_paste(id, PasteStage::FetchingImage(serial), failure);
                return;
            }
            Ok(None) => NOTHING_TO_PASTE,
            Err(()) => UNREADABLE_CLIPBOARD,
        };
        let notice = failure.unwrap_or_else(|| notice.to_owned());
        self.session.notify(Notice::error(notice));
    }

    fn wait_for_paste(&mut self, id: DataTransferId, stage: PasteStage, failure: Option<String>) {
        self.clipboard.pending_paste = Some(PendingPaste { id, stage, failure });
        self.cancel_successor_search();
    }

    fn start_file_search(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        search: impl FnOnce(&Canceled) -> Result<FileSearch, ClipboardError> + Send + 'static,
    ) {
        let event_sender = self.event_sender.clone();
        let started = self
            .clipboard
            .paste
            .start(search, move |generation, result| {
                event_sender.send(UserEvent::PastedFilesSearched { generation, result });
            });
        if let Err(error) = started {
            tracing::warn!(%error, "failed to start looking at the pasted files");
            self.handle_file_search(event_loop, FileSearch::unreadable());
        }
    }

    fn handle_pasted_files(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        generation: u64,
        result: Option<Result<FileSearch, ClipboardError>>,
    ) {
        if !self.clipboard.paste.finish(generation) {
            return;
        }
        let search = match result {
            Some(Ok(search)) => search,
            // Winit sends another event when the data is ready.
            Some(Err(error)) if error.is_not_ready() => return,
            Some(Err(error)) => {
                tracing::warn!(%error, "failed to read the pasted file paths");
                FileSearch::unreadable()
            }
            None => FileSearch::unreadable(),
        };
        self.handle_file_search(event_loop, search);
    }

    fn handle_file_search(&mut self, event_loop: &dyn ActiveEventLoop, search: FileSearch) {
        let Some(paste) = self.clipboard.pending_paste.as_mut() else {
            return;
        };
        let Some(FoundFile { path, rest }) = search.found else {
            // The first failure is about the file that the user most likely means.
            let failure = paste.failure.take().or(search.failure);
            let id = paste.id;
            self.paste_image(event_loop, id, failure);
            return;
        };
        paste.stage = PasteStage::OpeningFile {
            path: path.clone(),
            rest,
        };
        self.forget_older_files();
        self.select_path(path, None);
    }

    /// Try the remaining files, then the clipboard image. `install_image` ends a successful paste.
    fn settle_pasted_file(&mut self, event_loop: &dyn ActiveEventLoop) {
        if self.session.is_opening() {
            return;
        }
        let Some(PendingPaste {
            id,
            stage: PasteStage::OpeningFile { path, rest },
            failure,
        }) = self
            .clipboard
            .pending_paste
            .take_if(|paste| paste.is_opening_file())
        else {
            return;
        };
        // It shows only if nothing else works either.
        let notice = self.session.take_notice();
        let failure = failure
            .or(notice.map(|notice| notice.text))
            .unwrap_or_else(|| open_failure(&path, "not found"));
        if rest.is_empty() {
            self.paste_image(event_loop, id, Some(failure));
        } else {
            self.wait_for_paste(id, PasteStage::SearchingFiles, Some(failure));
            self.start_file_search(event_loop, move |canceled| {
                clipboard::search_files(rest, canceled)
            });
        }
    }

    /// Lets no file that was dropped or sent earlier replace a pasted one.
    fn forget_older_files(&mut self) {
        self.open_generation = self.open_generation.wrapping_add(1);
        self.pending_drop.take_if(|drop| drop.dropped);
    }

    /// The current display determines the rendition because we discard the encoded bytes.
    fn start_paste_decode(&mut self, data: Arc<dyn TypedData>) {
        let limits = self.clipboard.decode_limits;
        let rendition = self
            .gpu
            .as_ref()
            .map_or(self.session.rendition(), gpu::GpuState::gain_map_rendition);
        let event_sender = self.event_sender.clone();
        let started = self.clipboard.paste.start(
            move |canceled| clipboard::decode_pasted(data, limits, rendition, canceled),
            move |generation, result| {
                event_sender.send(UserEvent::PasteDecoded { generation, result });
            },
        );
        if let Err(error) = started {
            self.paste_failed(&error, None);
        }
    }

    fn handle_paste_decoded(
        &mut self,
        generation: u64,
        result: Option<Result<PastedImage, ClipboardError>>,
    ) {
        if !self.clipboard.paste.finish(generation) {
            return;
        }
        match result {
            Some(Ok(pasted)) => {
                self.cancel_paste();
                self.show_pasted_image(&pasted);
            }
            // Winit sends another event when the data is ready.
            Some(Err(error)) if error.is_not_ready() => {}
            Some(Err(error)) => self.paste_failed(&error, error.reason().as_deref()),
            None => self.paste_failed(&"the decoder crashed", Some("the decoder crashed")),
        }
    }

    /// Prefer the file error when both paste paths fail.
    fn paste_failed(&mut self, error: &dyn std::fmt::Display, reason: Option<&str>) {
        tracing::warn!(%error, "failed to paste an image");
        let paste = self.clipboard.pending_paste.take();
        self.cancel_paste();
        let failure = paste.and_then(|paste| paste.failure);
        self.session
            .notify(Notice::error(failure.unwrap_or_else(|| match reason {
                Some(reason) => format!("Failed to paste the image: {reason}"),
                None => UNREADABLE_CLIPBOARD.to_owned(),
            })));
    }

    /// A pasted image has no file and supersedes pending opens.
    fn show_pasted_image(&mut self, pasted: &PastedImage) {
        let previous_image_report = self.current_image_finished_report("replaced");
        if let Some(gpu) = self.gpu.as_mut() {
            if let Err(error) = gpu.set_image(&pasted.image, gpu::KeptView::Nothing) {
                tracing::warn!(%error, "failed to install the pasted image on the GPU");
                self.session
                    .notify(Notice::error("Failed to display the pasted image"));
                return;
            }
            if let Some(report) = previous_image_report {
                diagnostics::print_report("image-finished", &report);
            }
        }
        self.leave_context_menu();
        self.clipboard.copy.cancel();
        self.forget_older_files();
        self.session.commit_pasted(pasted);
        self.clear_present_retry();
        self.animation.stop();
        self.leave_folder();
        self.update_window_title();
        self.request_ui_pass();
        self.update_cursor();
        self.request_redraw();
    }

    /// Starting a folder search supersedes a pending paste.
    fn navigate(&mut self, target: impl Into<FolderTarget>) {
        if self.navigate_folder(target) {
            self.cancel_paste();
        }
    }

    /// Returns whether there is a folder to look in.
    fn navigate_folder(&mut self, target: impl Into<FolderTarget>) -> bool {
        let Some(request) = self.session.begin_navigation(target) else {
            self.update_window_title();
            return false;
        };
        self.update_window_title();
        let generation = request.generation;
        let target = request.target;
        let lookup_path = request.source_path.clone();
        let scope = request.scope.clone();
        let event_sender = self.event_sender.clone();
        let spawn = std::thread::Builder::new()
            .name("xl-view-folder-navigation".to_owned())
            .spawn(move || {
                let result = folder::find_image(&lookup_path, target, &scope);
                event_sender.send(UserEvent::FolderNavigationComplete {
                    generation,
                    target,
                    source_path: lookup_path,
                    result,
                });
            });
        if let Err(error) = spawn {
            self.session.navigation_start_failed(&request, &error);
            self.update_window_title();
        }
        true
    }

    fn open_file_picker(&mut self) {
        if self.file_picker_state == FilePickerState::Open {
            return;
        }
        let Some(window) = self.window.as_ref().map(Arc::clone) else {
            return;
        };
        let current_folder = self
            .session
            .current_path()
            .and_then(Path::parent)
            .map(Path::to_path_buf);
        let event_sender = self.event_sender.clone();
        let spawn = std::thread::Builder::new()
            .name("xl-view-file-picker".to_owned())
            .spawn(move || {
                let result = select_image_file(window.as_ref(), current_folder);
                event_sender.send(UserEvent::FilePickerComplete(result));
            });
        match spawn {
            Ok(_) => self.file_picker_state = FilePickerState::Open,
            Err(error) => {
                tracing::warn!(%error, "failed to start the file picker");
                // The error is about the thread, so only the log shows it.
                self.session.notify(Notice::error(
                    "Failed to open the file picker. Drop an image or open one from the command line",
                ));
            }
        }
    }

    fn handle_file_picker_result(&mut self, result: FilePickerResult) {
        self.file_picker_state = FilePickerState::Closed;
        match result {
            FilePickerResult::Selected(path) => {
                self.cancel_paste();
                self.select_path(path, None);
            }
            FilePickerResult::Canceled => {}
            FilePickerResult::Unsupported(path) => {
                tracing::warn!(path = %path.display(), "selected file is not a supported image");
                self.session
                    .notify(Notice::error(open_failure(&path, "not a supported image")));
            }
        }
    }

    /// Over the UI, egui picks the cursor, such as a hand over a button. A
    /// drag of the image keeps the grabbing hand, even over the UI.
    fn update_cursor(&mut self) {
        let cursor = match self.ui_cursor {
            Some(cursor) if !self.is_dragging => cursor,
            _ => image_cursor(self.session.has_loaded_image(), self.is_dragging),
        };
        if self.applied_cursor == Some(cursor) {
            return;
        }
        if let Some(window) = self.window.as_ref() {
            window.set_cursor(cursor.into());
            self.applied_cursor = Some(cursor);
        }
    }

    fn set_cursor_visibility(&mut self, visible: bool) {
        let visibility = if visible {
            CursorVisibility::Visible
        } else {
            CursorVisibility::Hidden
        };
        if self.cursor_visibility == visibility {
            return;
        }
        self.cursor_visibility = visibility;
        if let Some(window) = self.window.as_ref() {
            window.set_cursor_visible(visible);
        }
    }

    fn note_pointer_activity(&mut self, now: Instant) {
        self.set_cursor_visibility(true);
        self.cursor_hide_deadline =
            fullscreen_cursor_hide_deadline(self.fullscreen, self.is_dragging, now);
    }

    fn show_cursor_without_timeout(&mut self) {
        self.cursor_hide_deadline = None;
        self.set_cursor_visibility(true);
    }

    fn hide_fullscreen_cursor_if_due(&mut self, now: Instant) {
        if self
            .cursor_hide_deadline
            .is_some_and(|deadline| now >= deadline)
        {
            self.cursor_hide_deadline = None;
            // Like the toolbar, the cursor stays while it rests on the UI.
            // This is judged now, after the UI has seen the latest input.
            // An open context menu waits for a click.
            if self.context_menu.is_none() && !self.ui.as_ref().is_some_and(UiRuntime::has_pointer)
            {
                self.set_cursor_visibility(false);
            }
        }
    }

    fn stop_dragging(&mut self) {
        self.is_dragging = false;
        self.last_drag_position = None;
        self.update_cursor();
    }

    fn toggle_fullscreen(&mut self) {
        self.set_fullscreen(self.fullscreen.toggled());
    }

    fn set_fullscreen(&mut self, fullscreen: FullscreenState) {
        self.fullscreen = fullscreen;
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.fit_view();
        }
        if let Some(window) = self.window.as_ref() {
            window.set_fullscreen(
                (fullscreen == FullscreenState::Fullscreen).then_some(Fullscreen::Borderless(None)),
            );
        }
        self.note_pointer_activity(Instant::now());
    }

    fn update_window_title(&mut self) {
        let Some(window) = self.window.as_ref() else {
            return;
        };
        let title = if let Some(message) = self.session.status_message() {
            format!("{APPLICATION_NAME} - {message}")
        } else if let Some(image) = self.session.loaded_image() {
            if image.hdr_source && self.gpu.as_ref().is_some_and(|gpu| !gpu.is_hdr_surface()) {
                format!(
                    "{APPLICATION_NAME} - {} - {}x{} - {HDR_SHOWN_IN_SDR}",
                    image.file_name, image.dimensions.0, image.dimensions.1
                )
            } else {
                format!(
                    "{APPLICATION_NAME} - {} - {}x{}",
                    image.file_name, image.dimensions.0, image.dimensions.1
                )
            }
        } else {
            format!("{APPLICATION_NAME} - No image open")
        };
        window.set_title(&title);
        self.title_hdr_surface = self.gpu.as_ref().map(gpu::GpuState::is_hdr_surface);
    }

    /// Runs wherever the output surface may have changed.
    fn sync_to_surface(&mut self) {
        if self.gpu.as_ref().map(gpu::GpuState::is_hdr_surface) != self.title_hdr_surface {
            self.update_window_title();
            self.request_ui_pass();
        }
        self.sync_image_rendition();
    }

    fn request_ui_pass(&mut self) {
        if let Some(ui) = self.ui.as_mut() {
            ui.request_pass();
        }
    }

    /// A display change can change the sidebar's status line.
    fn note_display_refresh(&mut self, refresh: gpu::DisplayRefresh) {
        if refresh.target_changed || refresh.render_changed {
            self.request_ui_pass();
        }
    }

    /// The sidebar floats over the image. The image keeps its fit.
    fn toggle_info(&mut self) {
        self.info_visible = !self.info_visible;
        self.request_ui_pass();
    }

    /// Toggles the thumbnail strip above the toolbar's buttons.
    fn toggle_gallery(&mut self) {
        (self.gallery.visible, self.toolbar) = toggled_gallery(self.gallery.visible, self.toolbar);
        self.gallery.last_visible_range = None;
        if self.gallery.visible {
            self.gallery.scroll_to_active = true;
            // While the strip was closed, the folder may have changed.
            if let Some(path) = self.session.current_path().map(Path::to_path_buf) {
                self.start_folder_listing(path);
            }
        } else {
            self.gallery.worker.clear();
        }
        self.request_ui_pass();
    }

    /// Runs UI passes that are due: after input, after something the UI
    /// shows changed, or when an animation asked for one. A pass draws only
    /// when it looks different, and its actions may ask for one more.
    /// Returns whether the window needs a redraw to show them.
    fn run_due_ui_passes(&mut self, now: Instant) -> bool {
        let mut changed = false;
        // An action such as opening the sidebar asks for one more pass to
        // show it. Two passes are enough, and a loop can never run forever.
        for _ in 0..2 {
            if !self.ui.as_ref().is_some_and(|ui| ui.is_due(now)) {
                break;
            }
            changed |= self.run_ui_pass();
        }
        changed
    }

    /// Runs one UI pass, draws it when it changed, and then applies what the
    /// user did in it. Returns whether the drawn UI changed.
    fn run_ui_pass(&mut self) -> bool {
        let (Some(gpu), Some(window)) = (self.gpu.as_ref(), self.window.as_ref()) else {
            return false;
        };
        let (size, scale_factor) = (window.surface_size(), window.scale_factor());
        let status = gpu.output_status();
        let (exposure_stops, background) = (gpu.exposure_stops(), gpu.background());
        let draw = |app: &mut Self, frame, panels, blur_radius| {
            app.gpu
                .as_mut()
                .is_some_and(|gpu| gpu.render_ui(frame, panels, blur_radius))
        };
        self.show_ui(
            size,
            scale_factor,
            &status,
            (exposure_stops, background),
            draw,
        )
    }

    /// The part of `run_ui_pass` that needs neither the window nor the GPU,
    /// so tests can run it without them. `draw` gets the frame, the panels to
    /// frost and their blur radius, and returns whether the drawn UI changed.
    fn show_ui(
        &mut self,
        size: PhysicalSize<u32>,
        scale_factor: f64,
        status: &gpu::OutputStatus,
        (exposure_stops, background): (f32, BackgroundMode),
        draw: impl FnOnce(&mut Self, Option<gpu::UiFrame>, Vec<gpu::BlurPanel>, f32) -> bool,
    ) -> bool {
        let position = self.current_folder_position();
        let disabled_menu_actions = self.disabled_menu_actions();
        // An HDR image on an SDR output is shown in standard range. That is
        // worth a warning, unlike an SDR image there.
        let tone_mapped = self
            .session
            .loaded_image()
            .is_some_and(|image| image.hdr_source && !status.hdr);
        let warnings: Vec<&str> = status
            .problem
            .as_deref()
            .into_iter()
            .chain(tone_mapped.then_some(HDR_SHOWN_IN_SDR))
            .collect();
        let gallery = (self.gallery.visible && self.gallery.count() > 0).then(|| GalleryView {
            items: &self.gallery,
            active_index: self
                .gallery
                .listing
                .as_ref()
                .and_then(|listing| listing.current_index),
            scroll_to_active: self.gallery.scroll_to_active,
        });
        let screen = match self.session.loaded_image() {
            Some(image) => Screen::Image(ImageView {
                file_name: &image.file_name,
                position,
                info_visible: self.info_visible,
                sections: &image.sections,
                status: OutputStatusLine {
                    hdr_output: status.hdr,
                    detail: &status.detail,
                    warnings: &warnings,
                },
                exposure_stops,
                background,
                toolbar: self.toolbar,
                gallery_visible: self.gallery.visible,
                gallery,
            }),
            None if self.gpu_options.diagnostics => Screen::Blank,
            None => Screen::Welcome,
        };
        let menu = self.context_menu.as_ref().map(|menu| ContextMenuView {
            menu,
            disabled: &disabled_menu_actions,
        });
        let with_menu = menu.as_ref().map(|menu| Screen::WithMenu(&screen, menu));
        let progress = self.session.progress();
        let Some(ui) = self.ui.as_mut() else {
            return false;
        };
        let pass = ui.run(
            size,
            with_menu.as_ref().unwrap_or(&screen),
            progress.as_ref(),
        );
        if self.gallery.visible && pass.visible_thumbnail_range.is_some() {
            self.gallery.scroll_to_active = false;
        }
        self.sync_visible_thumbnails(pass.visible_thumbnail_range, scale_factor);
        let changed = draw(self, pass.frame, pass.panels, pass.blur_radius);
        self.ui_cursor = pass.cursor;
        self.update_cursor();
        for action in pass.actions {
            self.handle_ui_action(action);
        }
        changed
    }

    /// Lets the thumbnail worker decode only while no image is being opened
    /// or preloaded.
    fn sync_thumbnail_pause(&self) {
        self.gallery
            .worker
            .set_paused(self.session.is_decode_busy() || self.clipboard.paste.is_running());
    }

    /// Makes the strip's thumbnail from an image that was just decoded for
    /// viewing, which saves decoding its file again.
    fn offer_thumbnail_source(&self, file: ImageFile, image: &Arc<DecodedImage>) {
        if !self.gallery.visible || !is_sdr_rendition(image) || self.gallery.cache.is_ready(&file) {
            return;
        }
        let scale_factor = self
            .window
            .as_ref()
            .map_or(1.0, |window| window.scale_factor());
        self.gallery.worker.convert(
            file,
            Arc::clone(image),
            thumbnail_pixel_bounds(scale_factor),
        );
    }

    /// Requests the missing thumbnails in view after the strip scrolled or its
    /// folder changed.
    fn sync_visible_thumbnails(&mut self, range: Option<Range<usize>>, scale_factor: f64) {
        if !self.gallery.visible {
            return;
        }
        let Some(range) = range else {
            return;
        };
        if self.gallery.last_visible_range.as_ref() == Some(&range) {
            return;
        }
        let Some(listing) = self.gallery.listing.as_ref() else {
            return;
        };
        self.gallery.last_visible_range = Some(range.clone());
        let visible = listing.files.get(range).unwrap_or(&[]);
        let missing = self.gallery.cache.touch_and_find_missing(visible);
        // Images still in memory need no decode, such as the shown one and
        // its neighbors when the strip opens.
        let mut decoded: Vec<_> = missing
            .iter()
            .filter_map(|file| Some((file.clone(), Arc::clone(self.session.decoded_image(file)?))))
            .filter(|(_, image)| is_sdr_rendition(image))
            .collect();
        // Only the last few are kept, and the shown image matters most.
        decoded.sort_by_key(|(file, _)| Some(file.path.as_path()) == self.session.current_path());
        self.gallery
            .worker
            .set_requests(missing, decoded, thumbnail_pixel_bounds(scale_factor));
    }

    fn handle_thumbnail_ready(&mut self, ready: ThumbnailReady) {
        if !self.gallery.worker.is_current(&ready) {
            return;
        }
        let Some(ui) = self.ui.as_ref() else {
            return;
        };
        match ready.image {
            Some(image) => {
                let texture = ui.load_thumbnail(
                    &ready.file.path.to_string_lossy(),
                    image.width as usize,
                    image.height as usize,
                    &image.rgba,
                );
                self.gallery.cache.insert_ready(ready.file, texture);
            }
            None => self.gallery.cache.insert_failed(ready.file),
        }
        if self.gallery.visible {
            self.request_ui_pass();
        }
    }

    fn handle_ui_action(&mut self, action: Action) {
        match action {
            Action::Open => self.open_file_picker(),
            Action::Previous => self.navigate(FolderDirection::Previous),
            Action::Next => self.navigate(FolderDirection::Next),
            Action::SetExposure(stops) => {
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.set_exposure(stops);
                }
            }
            Action::SetBackground(background) => {
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.set_background(background);
                }
            }
            Action::Menu(item) => self.queue_menu_action(item),
            Action::ToggleInfo => self.toggle_info(),
            Action::ToggleGallery => self.toggle_gallery(),
            Action::SelectImage(index) => {
                if let Some(listing) = self.gallery.listing.as_ref()
                    && let Some(file) = listing.files.get(index)
                    && let Some(direction) =
                        tile_direction(listing.current_index, index, self.session.is_opening())
                {
                    let path = file.path.clone();
                    self.cancel_paste();
                    self.select_path(path, Some(direction));
                }
            }
            Action::ToggleToolbarPin => {
                self.toolbar = match self.toolbar {
                    ToolbarMode::Auto => ToolbarMode::Pinned,
                    ToolbarMode::Pinned => ToolbarMode::Auto,
                    // A click on the fading bar keeps it hidden.
                    ToolbarMode::Hidden => ToolbarMode::Hidden,
                };
            }
        }
        self.request_ui_pass();
    }

    fn begin_file_drop(&mut self, event_loop: &dyn ActiveEventLoop, id: DataTransferId) {
        self.pending_drop = None;

        let transfer = match event_loop.data_transfer(id) {
            Ok(transfer) => transfer,
            Err(error) => {
                tracing::warn!(%error, "failed to inspect dragged data");
                return;
            }
        };
        if !transfer.has_type(&TypeHint::UriList) {
            let _ = event_loop.set_valid_dnd_actions(id, &[]);
            return;
        }
        if let Err(error) = event_loop.set_valid_dnd_actions(id, &[DndAction::Copy]) {
            tracing::warn!(%error, "failed to accept dragged file paths");
            return;
        }

        match event_loop.fetch_data_transfer(id, &TypeHint::UriList) {
            Ok(fetch_serial) => {
                self.pending_drop = Some(PendingDrop {
                    id,
                    fetch_serial,
                    dropped: false,
                    data: None,
                });
            }
            Err(error) => {
                let _ = event_loop.set_valid_dnd_actions(id, &[]);
                tracing::warn!(%error, "failed to read dragged file paths");
            }
        }
    }

    fn finish_pending_drop_if_ready(&mut self) {
        let data = self
            .pending_drop
            .as_mut()
            .and_then(PendingDrop::take_ready_data);
        let Some(data) = data else {
            return;
        };
        self.pending_drop = None;
        match data {
            PendingDropData::Paths(paths) => self.open_paths(paths),
            PendingDropData::Unreadable => {
                self.session
                    .notify(Notice::error("Failed to read the dropped files"));
            }
        }
    }

    fn open_paths(&mut self, paths: Vec<PathBuf>) {
        self.open_generation = self.open_generation.wrapping_add(1);
        // Preserve selection order. An unknown first path may be an image even
        // when a later path has a recognized extension.
        let Some(first) = paths.first() else {
            self.unsupported_files();
            return;
        };
        if files::is_supported_image(first) {
            self.select_path(first.clone(), None);
            return;
        }
        self.start_image_probe(move || Some((first_image_path(&paths)?, FolderScope::Folder)));
    }

    /// One path from the command line opens like a dropped file. Several from one
    /// folder also limit what navigation and the strip go through.
    fn open_arguments(&mut self, mut paths: Vec<PathBuf>) {
        if paths.len() > 1 {
            self.start_image_probe(move || choose_images(paths));
        } else if let Some(path) = paths.pop() {
            self.select_path(path, None);
        }
    }

    /// Reads files to find the one to open, which `ProbeComplete` reports.
    fn start_image_probe(
        &mut self,
        probe: impl FnOnce() -> Option<(PathBuf, FolderScope)> + Send + 'static,
    ) {
        let generation = self.open_generation;
        let sender = self.event_sender.clone();
        let spawn = std::thread::Builder::new()
            .name("candela-image-probe".to_owned())
            .spawn(move || {
                let found = probe();
                sender.send(UserEvent::ProbeComplete { generation, found });
            });
        match spawn {
            Ok(_) => {
                self.probe_generation = Some(generation);
                self.cancel_successor_search();
            }
            Err(error) => {
                tracing::warn!(%error, "failed to start image probe");
                self.session
                    .notify(Notice::error("Failed to inspect the files"));
            }
        }
    }

    /// A paste counts as incoming until its image appears, so deletion stays disabled.
    fn has_incoming_files(&self) -> bool {
        self.clipboard.pending_paste.is_some()
            || self.pending_drop.as_ref().is_some_and(|drop| drop.dropped)
            || self.probe_generation == Some(self.open_generation)
    }

    fn unsupported_files(&mut self) {
        self.session
            .notify(Notice::error(clipboard::NO_SUPPORTED_IMAGE));
    }

    fn handle_decode_completion(&mut self, completion: DecodeCompletion) {
        // An opened image is offered when it is installed.
        if let (DecodePurpose::Prefetch { .. }, Ok(image)) =
            (completion.purpose, &completion.result)
        {
            // One that was deleted while it was decoded has no tile any more.
            let has_tile = self.gallery.listing.as_ref().is_some_and(|listing| {
                let mut files = listing.files.iter();
                files.any(|file| file.path == completion.path)
            });
            if has_tile {
                let file = ImageFile::from_key(&completion.path, &completion.key);
                self.offer_thumbnail_source(file, image);
            }
        }
        match self.session.handle_decode_completion(completion) {
            DecodeEffect::Install(install) => self.install_image(install),
            DecodeEffect::StatusChanged => self.update_window_title(),
            DecodeEffect::None => {}
        }
    }

    fn handle_animation_ready(&mut self, generation: u64) {
        if generation == self.animation.generation() {
            let tick = self.animation.poll(Instant::now());
            self.apply_animation_tick(tick);
        }
    }

    fn handle_user_event(&mut self, event_loop: &dyn ActiveEventLoop, event: UserEvent) {
        match event {
            UserEvent::DecodeComplete(completion) => self.handle_decode_completion(*completion),
            UserEvent::FilePickerComplete(result) => self.handle_file_picker_result(result),
            UserEvent::ImageCopied { generation, result } => {
                self.handle_copied_image(event_loop, generation, result);
            }
            UserEvent::PastedFilesSearched { generation, result } => {
                self.handle_pasted_files(event_loop, generation, result);
            }
            UserEvent::PasteDecoded { generation, result } => {
                self.handle_paste_decoded(generation, result);
            }
            UserEvent::ProbeComplete { generation, found } => {
                if generation == self.open_generation {
                    self.probe_generation = None;
                    if let Some((path, scope)) = found {
                        self.select_in_scope(path, scope);
                    } else {
                        self.unsupported_files();
                    }
                }
            }
            UserEvent::FolderNavigationComplete {
                generation,
                target,
                source_path,
                result,
            } => match self.session.handle_navigation_result(
                generation,
                target,
                &source_path,
                result,
            ) {
                NavigationEffect::Select {
                    position,
                    direction,
                } => {
                    let path = position.path.clone();
                    self.navigation_position = Some(position);
                    self.select_path(path, Some(direction));
                }
                NavigationEffect::StatusChanged => {
                    self.update_window_title();
                    // The search is over, and with it its progress toast
                    // (`a_search_that_ends_without_an_image_hides_its_progress`).
                    self.request_ui_pass();
                }
                NavigationEffect::None => {}
            },
            UserEvent::NeighborPathsComplete {
                generation,
                anchor_key,
                result,
            } => self
                .session
                .handle_neighbor_paths(generation, &anchor_key, result),
            UserEvent::GpuFailure(failure) => {
                self.fail(failure.into());
            }
            UserEvent::DisplayChanged => {
                self.display_change_pending.store(false, Ordering::Relaxed);
                self.refresh_display_state(
                    "display parameters changed",
                    gpu::SurfaceCapabilities::Unchanged,
                    RuntimeError::DisplayChange,
                );
            }
            UserEvent::FolderListingComplete {
                generation,
                path,
                result,
            } => self.handle_folder_listing(generation, &path, result),
            UserEvent::RevealFinished {
                generation,
                path,
                result,
            } => self.handle_reveal_result(generation, &path, result),
            UserEvent::TrashComplete { path, key, result } => {
                self.handle_trash_result(&path, &key, result);
            }
            UserEvent::ThumbnailReady(ready) => {
                self.handle_thumbnail_ready(ready);
            }
            UserEvent::AnimationReady(generation) => self.handle_animation_ready(generation),
            UserEvent::GpuWorkReady => {
                if let Some(gpu) = self.gpu.as_mut()
                    && let Err(error) = gpu.process_background_work()
                {
                    self.fail(RuntimeError::GpuBackgroundWork(error));
                    return;
                }
                self.request_redraw();
            }
        }
        self.settle_pasted_file(event_loop);
    }

    fn request_redraw(&self) {
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }

    fn scale_factor(&self) -> f64 {
        self.window
            .as_ref()
            .map_or(1.0, |window| window.scale_factor())
    }

    fn zoom_anchor(&self) -> Option<PhysicalPosition<f64>> {
        self.cursor_position.or_else(|| {
            self.window.as_ref().map(|window| {
                let size = window.surface_size();
                PhysicalPosition::new(f64::from(size.width) / 2.0, f64::from(size.height) / 2.0)
            })
        })
    }

    fn handle_keyboard_action(&mut self, event_loop: &dyn ActiveEventLoop, action: KeyboardAction) {
        self.close_context_menu();
        let zoom_anchor = self.zoom_anchor();
        match (action, self.gpu.as_mut()) {
            (KeyboardAction::NewWindow, _) => self.set_window_request(WindowRequest::New),
            (KeyboardAction::CloseWindow, _) => {
                self.set_window_request(WindowRequest::Close);
                return;
            }
            (KeyboardAction::Open, _) => self.open_file_picker(),
            (KeyboardAction::ToggleGallery, _) => self.toggle_gallery(),
            (KeyboardAction::ToggleMetadata, _) => self.toggle_info(),
            (KeyboardAction::CycleToolbar, _) => {
                let (toolbar, message) = match self.toolbar {
                    ToolbarMode::Auto => (ToolbarMode::Pinned, "Toolbar pinned"),
                    ToolbarMode::Pinned => {
                        (ToolbarMode::Hidden, "Toolbar hidden. Press T to show it")
                    }
                    ToolbarMode::Hidden => (ToolbarMode::Auto, "Toolbar hides automatically"),
                };
                self.toolbar = toolbar;
                // A switch to auto shows nothing while the pointer rests.
                // The toast tells what changed.
                self.session.notify(Notice::info(message));
            }
            (KeyboardAction::ToggleFullscreen, _) => self.toggle_fullscreen(),
            (KeyboardAction::LeaveFullscreen, _) => self.set_fullscreen(FullscreenState::Windowed),
            (KeyboardAction::PreviousImage, _) => self.navigate(FolderDirection::Previous),
            (KeyboardAction::NextImage, _) => self.navigate(FolderDirection::Next),
            (KeyboardAction::FirstImage, _) => self.navigate(FolderTarget::First),
            (KeyboardAction::LastImage, _) => self.navigate(FolderTarget::Last),
            (KeyboardAction::Reload, _) => self.reload_image(),
            (KeyboardAction::Delete, _) => self.delete_image(),
            (KeyboardAction::CopyImage, _) => self.copy_image(),
            (KeyboardAction::CopyPath, _) => self.copy_path(event_loop),
            (KeyboardAction::Paste, _) => self.paste(event_loop),
            (KeyboardAction::RevealInFileManager, _) => self.reveal_file(),
            (KeyboardAction::Fit, Some(gpu)) => gpu.fit_view(),
            (KeyboardAction::OneToOne, Some(gpu)) => gpu.one_to_one(),
            (KeyboardAction::ZoomIn, Some(gpu)) => {
                if let Some(position) = zoom_anchor {
                    gpu.zoom_at(position, KEYBOARD_ZOOM_IN_FACTOR);
                }
            }
            (KeyboardAction::ZoomOut, Some(gpu)) => {
                if let Some(position) = zoom_anchor {
                    gpu.zoom_at(position, KEYBOARD_ZOOM_OUT_FACTOR);
                }
            }
            (KeyboardAction::ExposureDown, Some(gpu)) => gpu.adjust_exposure(-EXPOSURE_STEP_STOPS),
            (KeyboardAction::ExposureUp, Some(gpu)) => gpu.adjust_exposure(EXPOSURE_STEP_STOPS),
            (KeyboardAction::ResetViewAndExposure, Some(gpu)) => gpu.reset_view_and_exposure(),
            (KeyboardAction::CycleBackground, Some(gpu)) => gpu.cycle_background(),
            (KeyboardAction::PanLeft, Some(gpu)) => gpu.pan_by(KEYBOARD_PAN_STEP_PIXELS, 0.0),
            (KeyboardAction::PanRight, Some(gpu)) => gpu.pan_by(-KEYBOARD_PAN_STEP_PIXELS, 0.0),
            (KeyboardAction::PanUp, Some(gpu)) => gpu.pan_by(0.0, KEYBOARD_PAN_STEP_PIXELS),
            (KeyboardAction::PanDown, Some(gpu)) => gpu.pan_by(0.0, -KEYBOARD_PAN_STEP_PIXELS),
            (KeyboardAction::RotateClockwise, Some(gpu)) => gpu.rotate_clockwise(),
            (KeyboardAction::RotateCounterClockwise, Some(gpu)) => gpu.rotate_counterclockwise(),
            (
                KeyboardAction::TogglePlayback
                | KeyboardAction::StepFrameBackward
                | KeyboardAction::StepFrameForward,
                _,
            ) => {
                self.handle_animation_key(action);
                return;
            }
            (_, None) => {}
        }
        self.update_window_title();
        // Exposure, background and the sidebar show the result.
        self.request_ui_pass();
    }

    fn handle_surface_resized(&mut self, size: PhysicalSize<u32>, scale_factor: f64) {
        let minimized = size.width == 0
            || size.height == 0
            || self
                .window
                .as_ref()
                .and_then(|window| window.is_minimized())
                .unwrap_or(false);
        let now = Instant::now();
        self.animation.set_minimized(minimized, now);
        if minimized {
            self.clear_present_retry();
        } else {
            self.present_timeout_retries = 0;
        }
        if let Some(gpu) = self.gpu.as_mut()
            && let Err(error) = gpu.resize(size, scale_factor)
        {
            self.fail(RuntimeError::SurfaceResize(error));
            return;
        }
        self.sync_to_surface();
        self.request_ui_pass();
        self.request_redraw();
    }

    fn handle_scale_factor_changed(&mut self, scale_factor: f64) {
        if let Some(ui) = self.ui.as_mut() {
            ui.set_scale_factor(scale_factor);
        }
        // The thumbnails were made for the size of a tile at the old scale.
        self.gallery.cache.clear();
        self.gallery.worker.invalidate();
        self.gallery.last_visible_range = None;
        if let Some(window) = self.window.as_ref() {
            let size = window.surface_size();
            self.handle_surface_resized(size, scale_factor);
        }
    }

    /// Returns `false` after a refresh failure has been recorded as fatal.
    fn refresh_display_state(
        &mut self,
        reason: &str,
        capabilities: gpu::SurfaceCapabilities,
        error_context: fn(gpu::GpuOperationError) -> RuntimeError,
    ) -> bool {
        let Some(gpu) = self.gpu.as_mut() else {
            return true;
        };
        let refresh = match gpu.refresh_surface_selection(reason, capabilities) {
            Ok(refresh) => refresh,
            Err(error) => {
                self.fail(error_context(error));
                return false;
            }
        };
        self.sync_to_surface();
        if refresh.render_changed {
            self.request_redraw();
        }
        self.note_display_refresh(refresh);
        true
    }

    fn handle_window_moved(&mut self) {
        if !self.refresh_display_state(
            "window moved to another output",
            gpu::SurfaceCapabilities::MayHaveChanged,
            RuntimeError::DisplayMove,
        ) {
            return;
        }
        // The startup report waits until Wayland has identified the window's
        // output and is printed by a redraw. When an idle window notices the
        // output here, nothing else may request one.
        if self.startup_diagnostics == StartupDiagnosticsState::Pending {
            self.request_redraw();
        }
    }

    fn handle_focus_changed(&mut self, focused: bool) {
        if !focused {
            self.handle_pointer_departure();
            return;
        }
        self.rotating_arrows.window_focused(self.modifiers);
        if !self.refresh_display_state(
            "window regained focus",
            gpu::SurfaceCapabilities::MayHaveChanged,
            RuntimeError::DisplayFocus,
        ) {
            return;
        }
        self.present_timeout_retries = 0;
        if self.animation.is_pending_present() {
            self.request_redraw();
        }
        self.note_pointer_activity(Instant::now());
    }

    fn handle_file_dropped(&mut self, id: DataTransferId) {
        if let Some(pending) = self.pending_drop.as_mut()
            && pending.id == id
        {
            pending.dropped = true;
            self.cancel_paste();
            self.cancel_successor_search();
            self.finish_pending_drop_if_ready();
        }
    }

    fn handle_file_drag_left(&mut self, id: DataTransferId) {
        if self
            .pending_drop
            .as_ref()
            .is_some_and(|pending| pending.id == id)
        {
            self.pending_drop = None;
        }
    }

    /// Whether this window requested the data, for a paste or a drop.
    fn awaits_data(&self, id: DataTransferId, serial: AsyncRequestSerial) -> bool {
        let paste = self.clipboard.pending_paste.as_ref();
        let is_pasted = paste.is_some_and(|paste| {
            paste.id == id
                && matches!(
                    paste.stage,
                    PasteStage::FetchingFiles(fetch) | PasteStage::FetchingImage(fetch)
                        if fetch == serial
                )
        });
        let is_dropped = self
            .pending_drop
            .as_ref()
            .is_some_and(|drop| drop.id == id && drop.fetch_serial == serial);
        is_pasted || is_dropped
    }

    fn handle_data_transfer_received(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        id: DataTransferId,
        serial: AsyncRequestSerial,
        value: &Arc<dyn TypedData>,
    ) {
        let paste = self.clipboard.pending_paste.as_ref();
        match paste
            .filter(|paste| paste.id == id)
            .map(|paste| &paste.stage)
        {
            Some(PasteStage::FetchingFiles(fetch)) if *fetch == serial => {
                let data = Arc::clone(value);
                self.start_file_search(event_loop, move |canceled| {
                    clipboard::search_pasted(data, canceled)
                });
                return;
            }
            Some(PasteStage::FetchingImage(fetch)) if *fetch == serial => {
                self.start_paste_decode(Arc::clone(value));
                return;
            }
            _ => {}
        }
        if let Some(pending) = self.pending_drop.as_mut()
            && pending.id == id
            && pending.fetch_serial == serial
        {
            let data = match dropped_file_paths(value.as_ref()) {
                Ok(paths) => PendingDropData::Paths(paths),
                Err(error) if clipboard::is_not_ready(&error) => {
                    // winit re-delivers DataTransferReceived. A new drag replaces pending state.
                    return;
                }
                Err(error) => {
                    tracing::warn!(%error, "failed to decode dropped file paths");
                    PendingDropData::Unreadable
                }
            };
            pending.data = Some(data);
            self.finish_pending_drop_if_ready();
        }
    }

    fn handle_pointer_departure(&mut self) {
        self.primary_click.cancel();
        self.stop_dragging();
        self.show_cursor_without_timeout();
    }

    fn handle_pointer_entered(&mut self, position: PhysicalPosition<f64>) {
        self.cursor_position = Some(position);
        self.note_pointer_activity(Instant::now());
    }

    fn handle_pointer_moved(&mut self, position: PhysicalPosition<f64>) {
        self.cursor_position = Some(position);
        self.primary_click.move_to(position);
        if self.is_dragging {
            if let (Some(previous), Some(gpu)) = (self.last_drag_position, self.gpu.as_mut()) {
                gpu.pan_by(position.x - previous.x, position.y - previous.y);
            }
            self.last_drag_position = Some(position);
        }
        self.note_pointer_activity(Instant::now());
    }

    fn handle_pointer_button(&mut self, state: ElementState, button: &ButtonSource) {
        if matches!(button, ButtonSource::Mouse(MouseButton::Left)) {
            self.handle_primary_pointer_button(state);
        }
        self.note_pointer_activity(Instant::now());
    }

    fn handle_mouse_wheel(&mut self, delta: MouseScrollDelta) {
        self.note_pointer_activity(Instant::now());
        match delta {
            // Winit generally reports discrete mouse wheels in lines and touchpad scrolling in
            // pixels. Keeping line scrolling as zoom and pixel scrolling as pan avoids treating a
            // two-finger touchpad pan as zoom. A smooth-scroll mouse that only reports pixels will
            // pan as well because Winit does not expose the input source here.
            // see https://github.com/rust-windowing/winit/issues/4315.
            MouseScrollDelta::LineDelta(_, vertical) => {
                let amount = f64::from(vertical) * WHEEL_LOG_ZOOM_PER_LINE;
                if let (Some(position), Some(gpu)) = (self.cursor_position, self.gpu.as_mut()) {
                    gpu.zoom_at(position, amount.exp());
                }
            }
            MouseScrollDelta::PixelDelta(delta) => {
                if let Some(gpu) = self.gpu.as_mut() {
                    gpu.pan_by(delta.x, delta.y);
                }
            }
            _ => {}
        }
    }

    fn apply_pinch_delta(&mut self, delta: f64) {
        let factor = 1.0 + delta;
        if !factor.is_finite() || factor <= 0.0 {
            return;
        }

        let direction = if factor > 1.0 {
            PinchDirection::In
        } else if factor < 1.0 {
            PinchDirection::Out
        } else {
            return;
        };

        // Continuing into the stop stays at fit. Reversing releases it.
        if self.pinch_fit_block == Some(direction) {
            return;
        }
        self.pinch_fit_block = None;

        let anchor = self.zoom_anchor();
        if let (Some(gpu), Some(anchor)) = (self.gpu.as_mut(), anchor)
            && gpu.zoom_at(anchor, factor)
        {
            self.pinch_fit_block = Some(direction);
        }
    }

    // A single pinch may return from fit, but cannot cross through it.
    fn handle_pinch_gesture(&mut self, delta: f64, phase: TouchPhase) {
        self.note_pointer_activity(Instant::now());

        if phase == TouchPhase::Started {
            self.pinch_fit_block = None;
        }

        // Started and Ended may carry real magnification on macOS. Wayland sends zero there.
        if phase != TouchPhase::Cancelled {
            self.apply_pinch_delta(delta);
        }

        if matches!(phase, TouchPhase::Ended | TouchPhase::Cancelled) {
            self.pinch_fit_block = None;
        }
    }

    fn handle_pan_gesture(&mut self, delta: PhysicalPosition<f32>) {
        self.note_pointer_activity(Instant::now());
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.pan_by(f64::from(delta.x), f64::from(delta.y));
        }
    }

    fn handle_primary_pointer_button(&mut self, state: ElementState) {
        match state {
            ElementState::Pressed => {
                // Capture the current scale so drag slop stays stable for this press.
                let scale_factor = self.scale_factor();
                self.primary_click
                    .press(Instant::now(), self.cursor_position, scale_factor);
                self.is_dragging = self.session.has_loaded_image();
                self.last_drag_position =
                    self.is_dragging.then_some(self.cursor_position).flatten();
                self.update_cursor();
            }
            ElementState::Released => {
                // Resolve on release so this press has a chance to become a drag first.
                self.stop_dragging();
                if self.primary_click.release() {
                    self.toggle_fullscreen();
                }
            }
        }
    }

    fn handle_keyboard_input(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        event: &KeyEvent,
        is_synthetic: bool,
    ) {
        if event.state != ElementState::Pressed {
            return;
        }
        let rotating = self.rotating_arrows.press(
            event.physical_key,
            self.modifiers,
            event.repeat || is_synthetic,
        );
        if let Some(action) = keyboard_action(event.physical_key, self.modifiers, self.fullscreen) {
            if event.repeat && !action.allows_key_repeat() {
                return;
            }
            // INVARIANT: Restarting a slow search on every repeat would starve navigation
            // (`a_held_arrow_key_steps_even_if_folder_searches_are_slower_than_its_repeats`).
            if event.repeat
                && matches!(
                    action,
                    KeyboardAction::PreviousImage | KeyboardAction::NextImage
                )
                && (rotating || self.session.search_target().is_some())
            {
                return;
            }
            // Winit reports held keys when the window gains focus.
            if is_synthetic && !action.allows_synthetic_press() {
                return;
            }
            self.handle_keyboard_action(event_loop, action);
        }
    }

    fn handle_redraw(&mut self) {
        // Present the current UI, also where a live resize redraws without
        // returning to the event loop's idle point. This frame shows it, so
        // no other redraw is needed.
        self.run_due_ui_passes(Instant::now());
        let Some(gpu) = self.gpu.as_mut() else {
            return;
        };
        let render_result = gpu.render();
        if self.startup_diagnostics == StartupDiagnosticsState::Pending
            && let Some(report) = gpu.startup_diagnostics_report()
        {
            diagnostics::print_report("startup", &report);
            self.startup_diagnostics = StartupDiagnosticsState::Finished;
        }
        let display_refresh = match render_result {
            Err(error) => {
                self.session.cancel_pending_presentation();
                self.fail(RuntimeError::Render(error));
                None
            }
            Ok(outcome) => {
                if outcome.presented {
                    self.present_retry_deadline = None;
                    self.present_timeout_retries = 0;
                    self.animation.note_presented(Instant::now());
                } else if outcome.surface_timeout {
                    self.present_retry_deadline = self
                        .animation
                        .retry_after_timeout(Instant::now(), &mut self.present_timeout_retries);
                } else {
                    self.present_retry_deadline = None;
                }
                if outcome.presented
                    && let Some((path, opening)) = self.session.finish_presentation()
                {
                    let opening_time = opening.started.elapsed();
                    tracing::info!(
                        path = %path.display(),
                        purpose = "demand",
                        request = opening.request_kind(),
                        selection_generation = opening.generation,
                        direction = ?opening.direction,
                        cache_hit = opening.cache_hit,
                        width = opening.width,
                        height = opening.height,
                        decode_ms = milliseconds(opening.decode_time),
                        first_present_ms = milliseconds(opening_time),
                        "image opening completed"
                    );
                    if self.gpu_options.diagnostics {
                        let report = format!(
                            "  path: {}\n  request: {}\n  selection generation: {}\n  cache hit: {}\n  dimensions: {}x{}\n  decode: {:.2} ms\n  first presentation submission: {:.2} ms\n{}",
                            path.display(),
                            opening.request_kind(),
                            opening.generation,
                            opening.cache_hit,
                            opening.width,
                            opening.height,
                            milliseconds(opening.decode_time),
                            milliseconds(opening_time),
                            gpu.image_diagnostics_report(),
                        );
                        diagnostics::print_report("image-presented", &report);
                    }
                }
                Some(outcome.display_refresh)
            }
        };
        if let Some(refresh) = display_refresh {
            self.note_display_refresh(refresh);
        }
        self.sync_to_surface();
    }

    /// Exiting mid-move can interrupt a deletion.
    fn finish_deletions(&mut self, timeout: Duration) {
        finish_deletions(&mut self.trash, &self.event_receiver, timeout);
    }

    /// Ends the background work. Deletions go on, see [`ClosedWindowDeletions`].
    fn shutdown(&mut self) {
        self.animation.shutdown();
        self.session.shutdown();
        if let Some(report) = self.current_image_finished_report("shutdown") {
            diagnostics::print_report("image-finished", &report);
        }
    }

    fn current_image_finished_report(&self, reason: &str) -> Option<String> {
        if !self.gpu_options.diagnostics || !self.session.current_image_was_presented() {
            return None;
        }
        let path = self.session.current_path()?;
        let gpu = self.gpu.as_ref()?;
        Some(format!(
            "  path: {}\n  reason: {reason}\n{}",
            path.display(),
            gpu.image_finished_diagnostics_report(),
        ))
    }
}

/// As many names of files that could not be deleted as fit into a toast.
const MAX_TRASH_FAILURE_NAMES: usize = 3;

/// A file that a closed window could not move to the trash.
struct TrashFailure {
    name: String,
    reason: Option<&'static str>,
    /// This file and those after it that are counted but not named.
    count: usize,
}

/// The files that a closed window was still moving to the trash.
///
/// INVARIANT: closing a window never waits for them, because the other windows would stop
/// meanwhile. Only quitting waits (`closing_a_window_does_not_wait_for_its_deletion`).
struct ClosedWindowDeletions {
    trash: Trash,
    event_receiver: Receiver<UserEvent>,
}

impl ClosedWindowDeletions {
    /// Takes the results that have arrived, adds what went wrong to `failures` and returns
    /// whether anything did. It drops every other late event of the window, which may hold a
    /// decoded image.
    fn take_failures(&mut self, failures: &mut Vec<TrashFailure>) -> bool {
        let mut has_failed = false;
        while let Ok(event) = self.event_receiver.try_recv() {
            if let UserEvent::TrashComplete { path, result, .. } = event {
                self.trash.finish(&path);
                if let Err(error) = result {
                    tracing::warn!(path = %path.display(), %error, "failed to move to the trash");
                    note_trash_failure(failures, &path, trash::failure_reason(&error));
                    has_failed = true;
                }
            }
        }
        has_failed
    }
}

fn finish_deletions(trash: &mut Trash, events: &Receiver<UserEvent>, timeout: Duration) {
    let deadline = Instant::now() + timeout;
    while trash.is_busy() {
        let remaining = deadline.saturating_duration_since(Instant::now());
        let Ok(event) = events.recv_timeout(remaining) else {
            tracing::warn!("quitting before a deleted file reached the trash");
            return;
        };
        if let UserEvent::TrashComplete { path, result, .. } = event {
            trash.finish(&path);
            if let Err(error) = result {
                tracing::warn!(path = %path.display(), %error, "failed to move to the trash");
            }
        }
    }
}

/// Request the chosen type. `Ok(None)` means no type matched.
fn request_clipboard_data(
    event_loop: &dyn ActiveEventLoop,
    id: DataTransferId,
    choose: impl for<'a> Fn(&[&'a dyn TransferType]) -> Option<&'a dyn TransferType>,
) -> Result<Option<AsyncRequestSerial>, ()> {
    let transfer = event_loop.data_transfer(id).map_err(|error| {
        tracing::warn!(%error, "failed to inspect the clipboard");
    })?;
    let Some(transfer_type) = choose(&transfer.available_types()) else {
        return Ok(None);
    };
    event_loop
        .fetch_data_transfer(id, transfer_type)
        .map(Some)
        .map_err(|error| {
            tracing::warn!(%error, ?transfer_type, "failed to request the clipboard's content");
        })
}

fn surface_timeout_retry_delay(attempt: u8) -> Duration {
    let shift = u32::from(attempt.min(4));
    let factor = 1_u32 << shift;
    INITIAL_SURFACE_TIMEOUT_RETRY_DELAY
        .saturating_mul(factor)
        .min(MAX_SURFACE_TIMEOUT_RETRY_DELAY)
}

fn fullscreen_cursor_hide_deadline(
    fullscreen: FullscreenState,
    is_dragging: bool,
    now: Instant,
) -> Option<Instant> {
    (fullscreen == FullscreenState::Fullscreen && !is_dragging)
        .then_some(now + FULLSCREEN_CURSOR_HIDE_DELAY)
}

fn next_wake_deadline(
    prefetch_deadline: Option<Instant>,
    cursor_hide_deadline: Option<Instant>,
    ui_deadline: Option<Instant>,
) -> Option<Instant> {
    [prefetch_deadline, cursor_hide_deadline, ui_deadline]
        .into_iter()
        .flatten()
        .min()
}

/// The direction to open the clicked tile in, which keeps the decoded images
/// of the folder in memory. `None` when that image is shown already. While
/// another image is being opened, a click on the shown one goes back to it.
fn tile_direction(
    current: Option<usize>,
    clicked: usize,
    opening: bool,
) -> Option<FolderDirection> {
    match current {
        Some(current) if clicked == current && !opening => None,
        Some(current) if clicked < current => Some(FolderDirection::Previous),
        _ => Some(FolderDirection::Next),
    }
}

/// Whether `image` can give a thumbnail, which always shows the SDR image of
/// a gain map file.
fn is_sdr_rendition(image: &DecodedImage) -> bool {
    !image
        .gain_map
        .is_some_and(|status| status.differs_for(Rendition::Sdr))
}

/// The strip and the toolbar mode after the strip's button or key. A hidden
/// toolbar also hides an open strip, which this brings back.
const fn toggled_gallery(visible: bool, toolbar: ToolbarMode) -> (bool, ToolbarMode) {
    match toolbar {
        ToolbarMode::Hidden => (true, ToolbarMode::Auto),
        ToolbarMode::Auto | ToolbarMode::Pinned => (!visible, toolbar),
    }
}

fn trash_failure(name: &str, reason: Option<&str>) -> String {
    match reason {
        Some(reason) => format!("Failed to move {name} to the trash: {reason}"),
        None => format!("Failed to move {name} to the trash"),
    }
}

/// The toast for all `failures`, because only one shows at a time. The log has the reason of
/// each.
fn trash_failures(failures: &[TrashFailure]) -> String {
    if let [failure] = failures {
        return trash_failure(&failure.name, failure.reason);
    }
    let count: usize = failures.iter().map(|failure| failure.count).sum();
    let names: Vec<_> = failures
        .iter()
        .map(|failure| failure.name.as_str())
        .collect();
    let more = if count > names.len() { ", …" } else { "" };
    format!(
        "Failed to move {count} files to the trash: {}{more}",
        names.join(", ")
    )
}

/// INVARIANT: a stuck deletion can keep `failures` for as long as the application runs, so
/// only the first ones are named and the others counted
/// (`only_the_first_failed_deletions_are_kept_by_name`).
fn note_trash_failure(failures: &mut Vec<TrashFailure>, path: &Path, reason: Option<&'static str>) {
    if failures.len() == MAX_TRASH_FAILURE_NAMES
        && let Some(last) = failures.last_mut()
    {
        last.count += 1;
        return;
    }
    failures.push(TrashFailure {
        name: file_name(path),
        reason,
        count: 1,
    });
}

fn reveal_failure(path: &Path, reason: Option<&str>) -> String {
    let name = file_name(path);
    match reason {
        Some(reason) => format!("Failed to show {name} in the file manager: {reason}"),
        None => format!("Failed to show {name} in the file manager"),
    }
}

/// The largest thumbnail in physical pixels, the size of the largest tile.
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // Bounded positive thumbnail size.
fn thumbnail_pixel_bounds(scale_factor: f64) -> (u32, u32) {
    let scale = scale_factor.clamp(1.0, 4.0);
    let pixels = |points: f32| (f64::from(points) * scale).round() as u32;
    (pixels(MAX_TILE_SIZE.x), pixels(MAX_TILE_SIZE.y))
}

#[derive(Debug)]
enum UserEvent {
    DecodeComplete(Box<DecodeCompletion>),
    FilePickerComplete(FilePickerResult),
    ProbeComplete {
        generation: u64,
        /// The image to open, and what to go through from there.
        found: Option<(PathBuf, FolderScope)>,
    },
    FolderNavigationComplete {
        generation: u64,
        target: FolderTarget,
        source_path: PathBuf,
        result: Result<Option<FolderPosition>, FolderReadError>,
    },
    NeighborPathsComplete {
        generation: u64,
        anchor_key: ImageKey,
        result: Result<NeighborPaths, FolderReadError>,
    },
    FolderListingComplete {
        generation: u64,
        path: PathBuf,
        result: Result<FolderListing, FolderReadError>,
    },
    ThumbnailReady(ThumbnailReady),
    TrashComplete {
        path: PathBuf,
        key: ImageKey,
        result: TrashResult,
    },
    /// `None` in place of a result means that the work crashed.
    ImageCopied {
        generation: u64,
        result: Option<Result<CopiedImage, ClipboardError>>,
    },
    PastedFilesSearched {
        generation: u64,
        result: Option<Result<FileSearch, ClipboardError>>,
    },
    PasteDecoded {
        generation: u64,
        result: Option<Result<PastedImage, ClipboardError>>,
    },
    RevealFinished {
        generation: u64,
        path: PathBuf,
        result: Option<RevealResult>,
    },
    DisplayChanged,
    GpuFailure(gpu::GpuFailure),
    GpuWorkReady,
    AnimationReady(u64),
}

impl Viewer {
    /// Creates the window and its GPU state. Without a `position`, the system
    /// places the window.
    fn create_window(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        gpu_instance: wgpu::Instance,
        position: Option<LogicalPosition<f64>>,
    ) {
        let mut attributes = WindowAttributes::default()
            .with_title(APPLICATION_NAME)
            .with_window_icon(Some(app_icon::window_icon()))
            .with_surface_size(INITIAL_WINDOW_SIZE);
        if let Some(position) = position {
            attributes = attributes.with_position(position);
        }
        #[cfg(target_os = "linux")]
        let attributes = {
            let mut wayland_attributes =
                WindowAttributesWayland::default().with_name(APPLICATION_ID, APPLICATION_ID);
            if let Some(token) = event_loop.read_token_from_env() {
                startup_notify::reset_activation_token_env();
                wayland_attributes = wayland_attributes.with_activation_token(token);
            }
            attributes.with_platform_attributes(Box::new(wayland_attributes))
        };
        let window = match event_loop.create_window(attributes) {
            Ok(window) => Arc::<dyn Window>::from(window),
            Err(error) => {
                self.fail(RuntimeError::WindowCreation(error));
                return;
            }
        };

        let event_sender = self.event_sender.clone();
        let work_event_sender = self.event_sender.clone();
        let display_event_sender = self.event_sender.clone();
        let display_change_pending = Arc::clone(&self.display_change_pending);
        let callbacks = gpu::GpuCallbacks {
            report_failure: Arc::new(move |failure| {
                event_sender.send(UserEvent::GpuFailure(failure));
            }),
            work_ready: Arc::new(move || {
                work_event_sender.send(UserEvent::GpuWorkReady);
            }),
            display_changed: Arc::new(move || {
                // Preserve the latest provider state without building an event backlog.
                if !display_change_pending.swap(true, Ordering::Relaxed) {
                    display_event_sender.send(UserEvent::DisplayChanged);
                }
            }),
        };
        match gpu::initialize(gpu_instance, &window, self.gpu_options, callbacks) {
            Ok(mut gpu) => {
                let mut installed_initial_image = false;
                if let Some(image) = self.session.take_decoded_image() {
                    if let Err(error) = gpu.set_image(&image, gpu::KeptView::Nothing) {
                        self.session.cancel_pending_presentation();
                        self.fail(RuntimeError::ImageInstall(error));
                        return;
                    }
                    installed_initial_image = true;
                }
                window.request_redraw();
                self.ui = Some(UiRuntime::new(window.scale_factor()));
                self.gpu = Some(gpu);
                self.window = Some(window);
                self.update_window_title();
                self.start_folder_position_lookup();
                self.update_cursor();
                if let Some(window) = self.window.as_ref() {
                    window.set_cursor_visible(self.cursor_visibility == CursorVisibility::Visible);
                }
                self.sync_image_rendition();
                if installed_initial_image && let Some(key) = self.session.current_key() {
                    self.animation.start_for_image(key);
                }
            }
            Err(error) => {
                self.fail(RuntimeError::GpuInitialization(error));
            }
        }
    }

    /// Where the next window goes, so that it does not cover this one exactly.
    /// Only macOS needs this. Other systems spread new windows themselves.
    fn next_window_position(&self) -> Option<LogicalPosition<f64>> {
        if !cfg!(target_os = "macos") {
            return None;
        }
        let window = self.window.as_ref()?;
        let scale_factor = window.scale_factor();
        let frame = window
            .outer_position()
            .ok()?
            .to_logical::<f64>(scale_factor);
        // macOS places a new window by its content, which starts below the
        // title bar.
        let content = window.surface_position().to_logical::<f64>(scale_factor);
        Some(LogicalPosition::new(
            frame.x + content.x + WINDOW_CASCADE_OFFSET,
            frame.y + content.y + WINDOW_CASCADE_OFFSET,
        ))
    }

    /// Whether Finder may open a file here without replacing anything. The file
    /// picker must be closed, as its image would replace the one from Finder.
    #[cfg(any(test, target_os = "macos"))]
    fn can_take_file(&self) -> bool {
        self.session.is_empty()
            && !self.has_incoming_files()
            && self.file_picker_state == FilePickerState::Closed
            && self.window_request.is_none()
    }

    /// Handles a move to another output.
    ///
    /// Wayland has no move event for same-scale output transitions. Winit
    /// updates `current_monitor()` on surface enter/leave, but does not expose
    /// that update as an application event. The poll deadline in
    /// [`Self::run_due_work`] ensures this comparison still runs while the
    /// window is otherwise idle.
    #[cfg(target_os = "linux")]
    fn check_wayland_monitor(&mut self) {
        if self
            .gpu
            .as_ref()
            .is_some_and(gpu::GpuState::wayland_monitor_changed)
        {
            self.handle_window_moved();
        }
    }

    fn handle_user_events(&mut self, event_loop: &dyn ActiveEventLoop) {
        // Run the click before queued events can change the displayed image.
        self.run_queued_menu_action(event_loop);
        while let Ok(event) = self.event_receiver.try_recv() {
            self.handle_user_event(event_loop, event);
        }
    }

    /// Runs the work that is due now and returns when more will be due.
    fn run_due_work(&mut self, event_loop: &dyn ActiveEventLoop) -> Option<Instant> {
        // Any event can finish the last open and unblock replacement of a deleted image.
        self.leave_deleted_image();

        let now = Instant::now();
        let minimized = self.window.as_ref().is_some_and(|window| {
            let size = window.surface_size();
            size.width == 0 || size.height == 0 || window.is_minimized().unwrap_or(false)
        });
        self.animation.set_minimized(minimized, now);
        if self.animation.is_hidden() || !self.animation.is_pending_present() {
            self.clear_present_retry();
        } else if self
            .present_retry_deadline
            .is_some_and(|deadline| now >= deadline)
        {
            self.present_retry_deadline = None;
            if let Some(window) = self.window.as_ref() {
                window.request_redraw();
            }
        }
        let animation_tick = self.animation.poll(now);
        self.apply_animation_tick(animation_tick);
        if self
            .session
            .prefetch_deadline()
            .is_some_and(|deadline| now >= deadline)
        {
            self.start_neighbor_lookup();
        }
        self.hide_fullscreen_cursor_if_due(now);
        // Every event ends here, so a notice from any of them reaches the
        // UI. It waits in the session until the UI exists.
        if let Some(ui) = self.ui.as_mut()
            && let Some(notice) = self.session.take_notice()
        {
            ui.show_notice(notice);
        }
        // Likewise, an event that started or ended decoding reaches the
        // thumbnail worker here, before a pass can request thumbnails.
        self.sync_thumbnail_pause();
        if self.run_due_ui_passes(now) {
            self.request_redraw();
        }
        self.run_queued_menu_action(event_loop);

        let prefetch_deadline = self.session.prefetch_deadline();
        let next_deadline = next_wake_deadline(
            prefetch_deadline,
            self.cursor_hide_deadline,
            self.ui.as_ref().and_then(UiRuntime::deadline),
        );
        let next_deadline = [
            next_deadline,
            self.animation.deadline(),
            self.present_retry_deadline,
        ]
        .into_iter()
        .flatten()
        .min();

        #[cfg(target_os = "linux")]
        let monitor_poll_needed = self.window.as_ref().is_some_and(|window| {
            self.startup_diagnostics == StartupDiagnosticsState::Pending
                || (self.gpu_options.output_mode != OutputMode::Sdr && window.has_focus())
        });
        #[cfg(target_os = "linux")]
        let next_deadline = if monitor_poll_needed {
            // Only Auto and PQ depend on the active monitor's HDR information.
            // Polling only while focused catches interactive window moves without
            // waking an idle background window or rendering on every poll. The
            // one-shot startup report also polls until Wayland identifies the
            // window's output, including for an explicitly selected SDR surface.
            let monitor_deadline = now + WAYLAND_MONITOR_POLL_INTERVAL;
            Some(next_deadline.map_or(monitor_deadline, |deadline| deadline.min(monitor_deadline)))
        } else {
            next_deadline
        };

        next_deadline
    }

    fn handle_window_event(&mut self, event_loop: &dyn ActiveEventLoop, event: WindowEvent) {
        if self.dismiss_context_menu(&event) {
            return;
        }
        // The UI sees pointer input first. What it consumes, such as a click
        // on a button or a wheel turn over the sidebar, does not also reach
        // the image.
        let ui_consumed = self
            .ui
            .as_mut()
            .is_some_and(|ui| ui.on_window_event(&event));
        let pointer_over_ui = self.ui.as_ref().is_some_and(UiRuntime::pointer_over_ui);
        match event {
            WindowEvent::CloseRequested => self.set_window_request(WindowRequest::Close),
            WindowEvent::SurfaceResized(size) => {
                self.handle_surface_resized(size, self.scale_factor());
            }
            WindowEvent::ScaleFactorChanged { scale_factor, .. } => {
                self.handle_scale_factor_changed(scale_factor);
            }
            WindowEvent::Moved(_) => self.handle_window_moved(),
            WindowEvent::Focused(focused) => self.handle_focus_changed(focused),
            WindowEvent::Occluded(occluded) => {
                self.animation.set_occluded(occluded, Instant::now());
                if occluded {
                    self.clear_present_retry();
                } else {
                    self.present_timeout_retries = 0;
                    self.request_redraw();
                }
            }
            WindowEvent::DragEntered { id, .. } => self.begin_file_drop(event_loop, id),
            WindowEvent::DragDropped { id, .. } => self.handle_file_dropped(id),
            WindowEvent::DragLeft { id } => self.handle_file_drag_left(id),
            WindowEvent::DataTransferReceived { id, serial, value } => {
                self.handle_data_transfer_received(event_loop, id, serial, &value);
            }
            WindowEvent::PointerEntered { position, .. } => self.handle_pointer_entered(position),
            WindowEvent::PointerLeft { .. } => {
                // Without a position, the zoom keys zoom at the center.
                self.cursor_position = None;
                self.handle_pointer_departure();
            }
            WindowEvent::PointerMoved { position, .. } => self.handle_pointer_moved(position),
            WindowEvent::PointerButton {
                state: ElementState::Pressed,
                position,
                button,
                ..
            } if self.opens_context_menu(&button, ui_consumed) => {
                self.open_context_menu(position);
                self.note_pointer_activity(Instant::now());
            }
            // A release always reaches the viewer, so that a drag that
            // started on the image ends even over the UI.
            WindowEvent::PointerButton { state, .. }
                if ui_consumed && state == ElementState::Pressed =>
            {
                self.note_pointer_activity(Instant::now());
            }
            WindowEvent::PointerButton { state, button, .. } => {
                self.handle_pointer_button(state, &button);
            }
            WindowEvent::MouseWheel { .. } if ui_consumed => {
                self.note_pointer_activity(Instant::now());
            }
            WindowEvent::MouseWheel { delta, .. } => self.handle_mouse_wheel(delta),
            WindowEvent::PinchGesture { .. } | WindowEvent::PanGesture { .. }
                if pointer_over_ui =>
            {
                self.note_pointer_activity(Instant::now());
            }
            WindowEvent::PinchGesture { delta, phase, .. } => {
                self.handle_pinch_gesture(delta, phase);
            }
            WindowEvent::PanGesture { delta, .. } => self.handle_pan_gesture(delta),
            WindowEvent::ModifiersChanged(modifiers) => self.modifiers = modifiers.state(),
            WindowEvent::KeyboardInput {
                event,
                is_synthetic,
                ..
            } => {
                self.handle_keyboard_input(event_loop, &event, is_synthetic);
            }
            WindowEvent::RedrawRequested => self.handle_redraw(),
            _ => {}
        }
    }
}

/// The images among files from Finder whose names do not tell what they are.
#[cfg(any(test, target_os = "macos"))]
struct ProbedFiles {
    images: Vec<PathBuf>,
    /// How many images of the same selection have opened already.
    opened: usize,
}

struct Application<'a> {
    cli: &'a Cli,
    closed_window_deletions: Vec<ClosedWindowDeletions>,
    /// What closed windows could not delete, while other files of theirs are still on their
    /// way to the trash. At most [`MAX_TRASH_FAILURE_NAMES`].
    closed_window_failures: Vec<TrashFailure>,
    copy_order: CopyOrder,
    decode_limits: DecodeLimits,
    /// Divided between the viewers.
    decoded_cache_bytes: u64,
    /// The error that closed the last window. [`run`] returns it.
    fatal_error: Option<RuntimeError>,
    /// The files that Finder asks to open.
    #[cfg(target_os = "macos")]
    finder_files: Receiver<Vec<PathBuf>>,
    /// Exists from the first window on. See [`gpu::create_instance`].
    gpu_instance: Option<wgpu::Instance>,
    #[cfg(any(test, target_os = "macos"))]
    probed_files: (Sender<ProbedFiles>, Receiver<ProbedFiles>),
    proxy: EventLoopProxy,
    /// Never empty while the event loop runs.
    viewers: Vec<Viewer>,
}

impl Application<'_> {
    /// Adds an empty viewer. Its window follows in [`Self::create_windows`].
    fn add_viewer(&mut self) -> Result<&mut Viewer, RuntimeError> {
        let viewer = Viewer::new(
            self.cli,
            self.decode_limits,
            self.decoded_cache_bytes,
            self.copy_order.clone(),
            self.proxy.clone(),
        )?;
        self.viewers.push(viewer);
        self.divide_cache_budget();
        Ok(self.viewers.last_mut().expect("a viewer was just added"))
    }

    /// Closes a window while others stay open.
    fn remove_viewer(&mut self, index: usize) {
        let mut viewer = self.viewers.remove(index);
        viewer.shutdown();
        if viewer.trash.is_busy() {
            self.closed_window_deletions.push(ClosedWindowDeletions {
                trash: viewer.trash,
                event_receiver: viewer.event_receiver,
            });
        }
        self.divide_cache_budget();
    }

    /// The window is gone, so another one tells what could not be deleted.
    ///
    /// INVARIANT: a toast replaces the one before, and files fail one after the other. So each
    /// toast tells all failures since the last time that nothing was on its way to the trash
    /// (`every_failed_deletion_of_closed_windows_is_told`).
    fn settle_closed_window_deletions(&mut self) {
        let mut has_failed = false;
        self.closed_window_deletions.retain_mut(|deletions| {
            has_failed |= deletions.take_failures(&mut self.closed_window_failures);
            deletions.trash.is_busy()
        });
        if has_failed {
            let failures = trash_failures(&self.closed_window_failures);
            self.notify(Notice::error(failures));
        }
        if self.closed_window_deletions.is_empty() {
            self.closed_window_failures.clear();
        }
    }

    /// Ends all windows. They share one timeout for their deletions.
    fn shutdown(&mut self, trash_timeout: Duration) {
        let deadline = Instant::now() + trash_timeout;
        let remaining = || deadline.saturating_duration_since(Instant::now());
        for viewer in &mut self.viewers {
            viewer.finish_deletions(remaining());
            viewer.shutdown();
        }
        for deletions in &mut self.closed_window_deletions {
            finish_deletions(&mut deletions.trash, &deletions.event_receiver, remaining());
        }
    }

    fn divide_cache_budget(&mut self) {
        let budget = self.decoded_cache_bytes / u64_from_usize(self.viewers.len());
        for viewer in &mut self.viewers {
            viewer.session.set_cache_budget(budget);
        }
    }

    /// Creates the windows of new viewers, each placed next to the one before.
    fn create_windows(&mut self, event_loop: &dyn ActiveEventLoop) {
        let mut previous: Option<&Viewer> = None;
        for viewer in &mut self.viewers {
            // A viewer that failed is about to be closed.
            if viewer.window.is_none() && viewer.window_request.is_none() {
                let position = previous.and_then(Viewer::next_window_position);
                let gpu_instance = self.gpu_instance.get_or_insert_with(|| {
                    gpu::create_instance(wgpu::InstanceDescriptor::new_with_display_handle(
                        Box::new(event_loop.owned_display_handle()),
                    ))
                });
                viewer.create_window(event_loop, gpu_instance.clone(), position);
            }
            previous = Some(viewer);
        }
    }

    /// Opens every image in its own window. A window that is still empty is
    /// used first. If no name looks like an image, the content of the files tells
    /// whether one is, which one window looks at in the background. Beside images
    /// with a known name, the others follow once their content is known
    /// (`files_without_a_known_name_open_beside_known_ones`).
    #[cfg(any(test, target_os = "macos"))]
    fn open_finder_files(&mut self, paths: Vec<PathBuf>) {
        tracing::info!(
            path_count = paths.len(),
            "received macOS open-document event"
        );
        let (known, unknown): (Vec<_>, Vec<_>) = paths
            .into_iter()
            .partition(|path| files::is_supported_image(path));
        if known.is_empty() {
            match self.viewer_for_files() {
                Ok(viewer) => viewer.open_paths(unknown),
                Err(error) => self.report_window_failure(&error, NEW_WINDOW_FAILURE),
            }
            return;
        }
        let opened = known.len();
        if self.open_in_windows(known, 0) && opened < MAX_FILES_PER_OPEN && !unknown.is_empty() {
            self.probe_finder_files(unknown, opened);
        }
    }

    /// Opens images of a selection of which `opened` have opened already. Returns
    /// whether all windows could be made.
    #[cfg(any(test, target_os = "macos"))]
    fn open_in_windows(&mut self, images: Vec<PathBuf>, opened: usize) -> bool {
        let image_count = opened + images.len();
        for path in images
            .into_iter()
            .take(MAX_FILES_PER_OPEN.saturating_sub(opened))
        {
            match self.viewer_for_files() {
                Ok(viewer) => viewer.select_path(path, None),
                Err(error) => {
                    self.report_window_failure(&error, NEW_WINDOW_FAILURE);
                    return false;
                }
            }
        }
        if image_count > MAX_FILES_PER_OPEN {
            self.notify(Notice::info(format!(
                "Opened the first {MAX_FILES_PER_OPEN} of {image_count} images"
            )));
        }
        true
    }

    /// Reads the files in the background. No window waits for them, because it would stay
    /// empty if none is an image.
    #[cfg(any(test, target_os = "macos"))]
    fn probe_finder_files(&mut self, mut paths: Vec<PathBuf>, opened: usize) {
        let sender = self.probed_files.0.clone();
        let proxy = self.proxy.clone();
        let spawn = std::thread::Builder::new()
            .name("candela-finder-probe".to_owned())
            .spawn(move || {
                paths.retain(|path| files::is_selectable_image_path(path));
                let images = paths;
                if sender.send(ProbedFiles { images, opened }).is_ok() {
                    proxy.wake_up();
                }
            });
        if let Err(error) = spawn {
            tracing::warn!(%error, "failed to start the probe of files from Finder");
            self.notify(Notice::error("Failed to inspect the files"));
        }
    }

    /// An empty window, which comes to the front, or else a new one.
    #[cfg(any(test, target_os = "macos"))]
    fn viewer_for_files(&mut self) -> Result<&mut Viewer, RuntimeError> {
        let Some(index) = self.viewers.iter().position(Viewer::can_take_file) else {
            return self.add_viewer();
        };
        let viewer = &mut self.viewers[index];
        if let Some(window) = viewer.window.as_ref() {
            window.set_minimized(false);
            window.focus_window();
        }
        Ok(viewer)
    }

    /// Does what the viewers asked for. An error closes only its own window,
    /// unless that is the last one.
    fn handle_window_requests(&mut self, event_loop: &dyn ActiveEventLoop) {
        while let Some(index) = self
            .viewers
            .iter()
            .position(|viewer| viewer.window_request.is_some())
        {
            let Some(request) = self.viewers[index].window_request.take() else {
                break;
            };
            let is_last = self.viewers.len() == 1;
            match request {
                WindowRequest::New => {
                    if let Err(error) = self.add_viewer() {
                        self.report_window_failure(&error, NEW_WINDOW_FAILURE);
                    }
                    self.create_windows(event_loop);
                }
                // The last viewer stays until the event loop has ended.
                WindowRequest::Close if is_last => event_loop.exit(),
                // An open file picker would keep the closed window on the screen.
                WindowRequest::Close
                    if self.viewers[index].file_picker_state == FilePickerState::Open => {}
                WindowRequest::Close => self.remove_viewer(index),
                WindowRequest::Fail(error) if is_last => {
                    self.fatal_error = Some(error);
                    event_loop.exit();
                }
                WindowRequest::Fail(error) => {
                    let message = if self.viewers[index].window.is_some() {
                        "Failed to update a window, so it was closed"
                    } else {
                        NEW_WINDOW_FAILURE
                    };
                    self.remove_viewer(index);
                    self.report_window_failure(&error, message);
                }
            }
        }
    }

    /// The viewer that an event is for.
    ///
    /// INVARIANT: requested data goes to the viewer that asked for it. Winit sends it to the
    /// window that had the focus when it was requested, but a paste requests more in the
    /// background, when the focus may have moved on
    /// (`requested_data_reaches_the_window_that_asked_for_it`).
    fn recipient(&mut self, window_id: WindowId, event: &WindowEvent) -> Option<&mut Viewer> {
        let requested_by = match event {
            WindowEvent::DataTransferReceived { id, serial, .. } => self
                .viewers
                .iter()
                .position(|viewer| viewer.awaits_data(*id, *serial)),
            _ => None,
        };
        let index = requested_by.or_else(|| {
            self.viewers.iter().position(|viewer| {
                viewer
                    .window
                    .as_ref()
                    .is_some_and(|window| window.id() == window_id)
            })
        })?;
        self.viewers.get_mut(index)
    }

    fn report_window_failure(&mut self, error: &RuntimeError, message: &str) {
        tracing::error!(category = error.category(), %error, "{message}");
        self.notify(Notice::error(message));
    }

    /// Shows `notice` in the focused window, or else in the newest one. A new
    /// viewer without a window yet counts as focused, as its window will be.
    fn notify(&mut self, notice: Notice) {
        let focused = self.viewers.iter().rposition(|viewer| {
            viewer
                .window
                .as_ref()
                .is_none_or(|window| window.has_focus())
        });
        let index = focused.unwrap_or(self.viewers.len() - 1);
        self.viewers[index].session.notify(notice);
    }
}

impl ApplicationHandler for Application<'_> {
    fn can_create_surfaces(&mut self, event_loop: &dyn ActiveEventLoop) {
        // Tabs would hide the images that are opened to compare them.
        #[cfg(target_os = "macos")]
        event_loop.set_allows_automatic_window_tabbing(false);
        self.create_windows(event_loop);
    }

    fn proxy_wake_up(&mut self, event_loop: &dyn ActiveEventLoop) {
        #[cfg(target_os = "macos")]
        while let Ok(paths) = self.finder_files.try_recv() {
            self.open_finder_files(paths);
        }
        #[cfg(any(test, target_os = "macos"))]
        while let Ok(ProbedFiles { images, opened }) = self.probed_files.1.try_recv() {
            self.open_in_windows(images, opened);
        }
        for viewer in &mut self.viewers {
            viewer.handle_user_events(event_loop);
        }
        self.settle_closed_window_deletions();
    }

    fn about_to_wait(&mut self, event_loop: &dyn ActiveEventLoop) {
        // This can fail, so it runs before the window requests are handled.
        #[cfg(target_os = "linux")]
        for viewer in &mut self.viewers {
            viewer.check_wayland_monitor();
        }
        // Every event ends here. So apart from the first windows, all are
        // opened and closed in this one place.
        self.create_windows(event_loop);
        self.handle_window_requests(event_loop);
        let next_deadline = self
            .viewers
            .iter_mut()
            .filter_map(|viewer| viewer.run_due_work(event_loop))
            .min();
        event_loop
            .set_control_flow(next_deadline.map_or(ControlFlow::Wait, ControlFlow::WaitUntil));
    }

    fn window_event(
        &mut self,
        event_loop: &dyn ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        if let Some(viewer) = self.recipient(window_id, &event) {
            viewer.handle_window_event(event_loop, event);
        }
    }
}

pub(super) fn run(cli: &Cli) -> Result<(), AppError> {
    #[cfg(target_os = "linux")]
    require_native_wayland()?;
    let total_memory_bytes = total_system_memory_bytes()?;
    let decode_limits = DecodeLimits::from_total_memory_bytes(total_memory_bytes);
    let decoded_cache_bytes = cli.cache.map_or_else(
        || automatic_decoded_cache_bytes(total_memory_bytes),
        mib_to_bytes,
    );
    log_startup_options(cli, decoded_cache_bytes);

    let mut event_loop_builder = EventLoop::builder();
    #[cfg(target_os = "linux")]
    event_loop_builder.with_wayland();
    let mut event_loop = event_loop_builder.build()?;

    let proxy = event_loop.create_proxy();
    #[cfg(target_os = "macos")]
    let (finder_sender, finder_files) = mpsc::channel();
    #[cfg(target_os = "macos")]
    let _open_files = {
        let proxy = proxy.clone();
        let open_files = winit_macos_open::OpenFiles::install(move |paths| {
            if finder_sender.send(paths).is_ok() {
                proxy.wake_up();
            }
        });
        if open_files.is_none() {
            tracing::warn!("macOS open-document handling is unavailable");
        }
        open_files
    };
    let mut application = Application {
        cli,
        closed_window_deletions: Vec::new(),
        closed_window_failures: Vec::new(),
        copy_order: CopyOrder::default(),
        decode_limits,
        decoded_cache_bytes,
        fatal_error: None,
        #[cfg(target_os = "macos")]
        finder_files,
        gpu_instance: None,
        #[cfg(any(test, target_os = "macos"))]
        probed_files: mpsc::channel(),
        proxy,
        viewers: Vec::new(),
    };
    // Only the command line can supply a relative path. The file picker,
    // drops, and folder navigation give absolute ones.
    let paths = cli.images.iter().map(|path| absolute_path(path));
    application.add_viewer()?.open_arguments(paths.collect());

    let event_loop_result = event_loop
        .run_on_demand_ext()
        .expect("every desktop winit backend supports running on demand")
        .run_app_on_demand(&mut application);
    application.shutdown(TRASH_EXIT_TIMEOUT);
    event_loop_result?;
    application
        .fatal_error
        .map_or(Ok(()), |error| Err(error.into()))
}

fn log_startup_options(cli: &Cli, decoded_cache_bytes: u64) {
    let image = cli
        .images
        .first()
        .map_or("(none)", |path| path.to_str().unwrap_or("(non-UTF-8 path)"));
    tracing::info!(
        version = env!("CARGO_PKG_VERSION"),
        image,
        image_count = cli.images.len(),
        output = cli.output.as_str(),
        background = cli.background.as_str(),
        hdr_reference_white_nits = HDR_REFERENCE_WHITE_NITS,
        decoded_cache_mib = decoded_cache_bytes / BYTES_PER_MIB,
        decoded_cache_automatic = cli.cache.is_none(),
        gpu_memory_mib = cli.gpu_memory,
        diagnostics = cli.diagnostics,
        asynchronous_image_loading = !cli.images.is_empty(),
        "starting candela"
    );
}

#[cfg(target_os = "linux")]
fn require_native_wayland() -> Result<(), AppError> {
    let display_name = std::env::var_os("WAYLAND_DISPLAY");
    let inherited_socket = std::env::var_os("WAYLAND_SOCKET");

    if has_wayland_endpoint(display_name.as_deref(), inherited_socket.as_deref()) {
        Ok(())
    } else {
        Err(AppError::NoNativeWayland)
    }
}

#[cfg(target_os = "linux")]
fn has_wayland_endpoint(display_name: Option<&OsStr>, inherited_socket: Option<&OsStr>) -> bool {
    [display_name, inherited_socket]
        .into_iter()
        .flatten()
        .any(|value| !value.is_empty())
}

#[cfg(test)]
mod tests;
