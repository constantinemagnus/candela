//! Drives the application with winit events but without a window or a GPU:
//! shortcuts, the UI, folder listings, decoding and thumbnails all run for
//! real. The strip's thumbnails must arrive whatever interrupts them.

use clap::Parser;
use winit::cursor::{CustomCursor, CustomCursorSource};
use winit::data_transfer::{DataTransfer, TransferType};
use winit::error::{
    CreateWindowError, CustomCursorError, FetchError, TransferError, UnknownTransfer,
};
use winit::event::{KeyEvent, PointerSource, ScrollSource};
use winit::event_loop::{DeviceEvents, EventLoopProxyProvider, OwnedDisplayHandle};
use winit::keyboard::{Key, KeyCode, KeyLocation, PhysicalKey};
use winit::monitor::MonitorHandle;
use winit::raw_window_handle::HasDisplayHandle;
use winit::window::Theme;

use super::super::*;
use crate::test_utils::TestTempDir;

mod arguments;
mod clipboard;
mod context_menu;
mod windows;

use self::clipboard::FakeClipboard;

pub(super) const TIMEOUT: Duration = Duration::from_secs(20);
const SIZE: PhysicalSize<u32> = PhysicalSize::new(1200, 800);
/// A tile in a window 800 points tall, and the gap after it, as checked by
/// `tiles_follow_the_window_height_within_the_thumbnail_size`.
const TILE: (f32, f32) = (90.0, 64.0);
const TILE_GAP: f32 = 8.0;
/// From the panel's edge to the first tile, as in the toolbar's frame.
const PANEL_PADDING: (f32, f32) = (9.0, 7.0);

#[derive(Debug)]
struct NoWakeUp;

impl EventLoopProxyProvider for NoWakeUp {
    fn wake_up(&self) {}
}

/// An event loop that does nothing. The tests take the events from the
/// application's channel themselves.
#[derive(Debug)]
pub(super) struct HeadlessLoop;

impl ActiveEventLoop for HeadlessLoop {
    fn create_proxy(&self) -> EventLoopProxy {
        EventLoopProxy::new(Arc::new(NoWakeUp))
    }

    fn create_window(
        &self,
        _attributes: WindowAttributes,
    ) -> Result<Box<dyn Window>, CreateWindowError> {
        unreachable!("headless tests open no window")
    }

    fn create_custom_cursor(
        &self,
        _source: CustomCursorSource,
    ) -> Result<CustomCursor, CustomCursorError> {
        unreachable!("the application has no custom cursor")
    }

    fn available_monitors(&self) -> Box<dyn Iterator<Item = MonitorHandle>> {
        Box::new(std::iter::empty())
    }

    fn primary_monitor(&self) -> Option<MonitorHandle> {
        None
    }

    fn listen_device_events(&self, _allowed: DeviceEvents) {}

    fn system_theme(&self) -> Option<Theme> {
        None
    }

    fn set_control_flow(&self, _control_flow: ControlFlow) {}

    fn control_flow(&self) -> ControlFlow {
        ControlFlow::Wait
    }

    fn exit(&self) {
        panic!("the application asked to exit");
    }

    fn exiting(&self) -> bool {
        false
    }

    fn owned_display_handle(&self) -> OwnedDisplayHandle {
        unreachable!("headless tests have no display")
    }

    fn rwh_06_handle(&self) -> &dyn HasDisplayHandle {
        unreachable!("headless tests have no display")
    }

    fn fetch_data_transfer(
        &self,
        id: DataTransferId,
        transfer_type: &dyn TransferType,
    ) -> Result<AsyncRequestSerial, FetchError> {
        FakeClipboard::with(|clipboard| clipboard.fetch(id, transfer_type))
    }

    fn data_transfer(&self, id: DataTransferId) -> Result<Box<dyn DataTransfer>, UnknownTransfer> {
        FakeClipboard::with(|clipboard| clipboard.offer(id))
    }

    fn clipboard(&self) -> Result<Option<DataTransferId>, TransferError> {
        FakeClipboard::with(|clipboard| clipboard.id())
    }

    fn set_clipboard(&self, transfer: Box<dyn DataTransferSend>) -> Result<(), TransferError> {
        FakeClipboard::with(|clipboard| clipboard.set(transfer))
    }
}

#[expect(clippy::struct_excessive_bools)] // Each holds back another kind of event.
struct Headless {
    app: Viewer,
    size: PhysicalSize<u32>,
    /// The folder's images, in the strip's order.
    paths: Vec<PathBuf>,
    /// While set, finished decodes wait in `held`, as if they were slow.
    hold_decodes: bool,
    /// The same for finished thumbnails.
    hold_thumbnails: bool,
    /// The same for files that were checked for an image.
    hold_probes: bool,
    /// The same for copied and pasted images.
    hold_clipboard: bool,
    held: Vec<UserEvent>,
    /// The panels of the last pass.
    panels: Vec<gpu::BlurPanel>,
    /// The files that the fake trash was asked to take. It then waits for an
    /// outcome.
    trash_calls: Receiver<PathBuf>,
    trash_outcomes: Sender<TrashResult>,
    _folder: TestTempDir,
}

impl Headless {
    /// Shows the first of `count` small images in a folder.
    fn open_folder(count: usize, toolbar: ToolbarMode) -> Self {
        let mut headless = Self::beside_folder(count, toolbar);
        headless.app.select_path(headless.paths[0].clone(), None);
        headless.run_until("the first image and its folder", |headless| {
            headless.app.session.has_loaded_image() && headless.app.gallery.listing.is_some()
        });
        headless
    }

    /// Makes a folder with `count` small images, but opens none.
    fn beside_folder(count: usize, toolbar: ToolbarMode) -> Self {
        let folder = TestTempDir::new("candela-headless");
        // The shown image is compared by path, so it has no symbolic links.
        let root = folder.path().canonicalize().unwrap();
        let paths: Vec<PathBuf> = (0..count)
            .map(|index| root.join(format!("{index:03}.ppm")))
            .collect();
        for path in &paths {
            let mut image = b"P6\n4 4\n255\n".to_vec();
            image.resize(image.len() + 4 * 4 * 3, 128);
            std::fs::write(path, image).unwrap();
        }
        let (trash, trash_calls, trash_outcomes) = fake_trash();
        let mut app = viewer(toolbar);
        app.trash = trash;
        Self {
            app,
            size: SIZE,
            paths,
            hold_decodes: false,
            hold_thumbnails: false,
            hold_probes: false,
            hold_clipboard: false,
            held: Vec::new(),
            panels: Vec::new(),
            trash_calls,
            trash_outcomes,
            _folder: folder,
        }
    }

    /// What winit does between two waits: delivers events and lets the
    /// application idle. Then runs the UI pass that a window would show.
    fn step(&mut self) {
        while let Ok(event) = self.app.event_receiver.try_recv() {
            if self.hold_decodes && matches!(event, UserEvent::DecodeComplete(_))
                || self.hold_thumbnails && matches!(event, UserEvent::ThumbnailReady(_))
                || self.hold_probes && matches!(event, UserEvent::ProbeComplete { .. })
                || self.hold_clipboard
                    && matches!(
                        event,
                        UserEvent::ImageCopied { .. }
                            | UserEvent::PastedFilesSearched { .. }
                            | UserEvent::PasteDecoded { .. }
                    )
            {
                self.held.push(event);
            } else {
                self.app.handle_user_event(&HeadlessLoop, event);
            }
        }
        self.app.run_due_work(&HeadlessLoop);
        let status = gpu::OutputStatus {
            hdr: false,
            detail: String::new(),
            problem: None,
        };
        let shown = &mut self.panels;
        let draw = |_: &mut Viewer, frame: Option<gpu::UiFrame>, panels, _| {
            if let Some(mut frame) = frame {
                frame.textures_delta.clear();
            }
            *shown = panels;
            true
        };
        let view = (0.0, BackgroundMode::Black);
        assert!(self.app.show_ui(self.size, 1.0, &status, view, draw));
    }

    fn run_until(&mut self, what: &str, done: impl Fn(&Self) -> bool) {
        let deadline = Instant::now() + TIMEOUT;
        loop {
            self.step();
            if done(self) {
                return;
            }
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    fn event(&mut self, event: WindowEvent) {
        self.app.handle_window_event(&HeadlessLoop, event);
    }

    fn press_key(&mut self, code: KeyCode, repeat: bool) {
        self.key_event(code, repeat, false);
    }

    fn key_event(&mut self, code: KeyCode, repeat: bool, is_synthetic: bool) {
        self.key_state_event(code, ElementState::Pressed, repeat, is_synthetic);
    }

    fn release_key(&mut self, code: KeyCode) {
        self.key_state_event(code, ElementState::Released, false, false);
    }

    fn change_modifiers(&mut self, modifiers: ModifiersState) {
        self.event(WindowEvent::ModifiersChanged(modifiers.into()));
    }

    fn key_state_event(
        &mut self,
        code: KeyCode,
        state: ElementState,
        repeat: bool,
        is_synthetic: bool,
    ) {
        self.event(WindowEvent::KeyboardInput {
            device_id: None,
            event: KeyEvent {
                physical_key: PhysicalKey::Code(code),
                logical_key: Key::Character("".into()),
                text: None,
                location: KeyLocation::Standard,
                state,
                repeat,
                text_with_all_modifiers: None,
                key_without_modifiers: Key::Character("".into()),
            },
            is_synthetic,
        });
    }

    fn move_pointer(&mut self, position: PhysicalPosition<f64>) {
        self.event(WindowEvent::PointerMoved {
            device_id: None,
            position,
            primary: true,
            source: PointerSource::Mouse,
        });
    }

    /// The middle of a tile, while the strip is scrolled to its start.
    fn tile(&self, index: u8) -> PhysicalPosition<f64> {
        let panel = self.panels.first().expect("the strip shows");
        let x = panel.left + PANEL_PADDING.0 + TILE.0 / 2.0;
        PhysicalPosition::new(
            f64::from(x + f32::from(index) * (TILE.0 + TILE_GAP)),
            f64::from(panel.top + PANEL_PADDING.1 + TILE.1 / 2.0),
        )
    }

    fn click_tile(&mut self, index: u8) {
        let position = self.tile(index);
        self.move_pointer(position);
        self.step();
        for state in [ElementState::Pressed, ElementState::Released] {
            self.event(WindowEvent::PointerButton {
                device_id: None,
                state,
                position,
                primary: true,
                button: ButtonSource::Mouse(MouseButton::Left),
                is_macos_activation_click: false,
            });
        }
        self.step();
    }

    /// Turns the wheel over the strip and shows a few frames of its animation.
    fn wheel(&mut self, lines: f32) {
        let position = self.tile(1);
        self.move_pointer(position);
        self.event(WindowEvent::MouseWheel {
            device_id: None,
            delta: MouseScrollDelta::LineDelta(0.0, lines),
            phase: TouchPhase::Moved,
            source: ScrollSource::Wheel,
        });
        for _ in 0..5 {
            self.step();
        }
    }

    /// Scrolls until the last image is in view.
    fn scroll_to_end(&mut self) {
        self.wheel(-1000.0);
        self.run_until("the end of the strip", |headless| {
            headless.files_in_view().last().map(|file| &file.path) == headless.paths.last()
        });
    }

    /// Ends the slow decodes and thumbnails.
    fn release_held(&mut self) {
        self.hold_decodes = false;
        self.hold_thumbnails = false;
        self.hold_probes = false;
        self.hold_clipboard = false;
        for event in std::mem::take(&mut self.held) {
            self.app.handle_user_event(&HeadlessLoop, event);
        }
    }

    fn resize(&mut self, width: u32, height: u32) {
        self.size = PhysicalSize::new(width, height);
        self.event(WindowEvent::SurfaceResized(self.size));
        self.step();
    }

    /// Whether the strip is drawn at full opacity.
    fn strip_shows(&self) -> bool {
        self.app.gallery.visible
            && self
                .panels
                .iter()
                .any(|panel| panel.opacity >= 1.0 && panel.bottom - panel.top > TILE.1)
    }

    /// The files whose thumbnails were last requested.
    fn files_in_view(&self) -> &[ImageFile] {
        let gallery = &self.app.gallery;
        let (Some(listing), Some(range)) = (&gallery.listing, &gallery.last_visible_range) else {
            return &[];
        };
        &listing.files[range.clone()]
    }

    fn thumbnails_are_ready(&self) -> bool {
        let files = self.files_in_view();
        !files.is_empty()
            && files
                .iter()
                .all(|file| self.app.gallery.cache.is_ready(file))
    }

    /// Shows an image of the folder and waits until nothing is going on.
    fn show(&mut self, index: usize) {
        let path = self.paths[index].clone();
        self.app
            .select_path(path.clone(), Some(FolderDirection::Next));
        self.settle(&path);
    }

    fn settle(&mut self, shown: &Path) {
        self.run_until("the image and its neighbors", |headless| {
            headless.app.session.current_path() == Some(shown)
                && !headless.app.session.is_decode_busy()
                && (!headless.app.gallery.visible || headless.thumbnails_are_ready())
        });
    }

    /// Presses Delete and waits until the trash is asked to take the image.
    fn start_delete(&mut self) -> PathBuf {
        self.press_key(KeyCode::Delete, false);
        self.trash_calls.recv_timeout(TIMEOUT).unwrap()
    }

    /// Fails at `deadline` even if events never stop arriving.
    fn next_event(&self, deadline: Instant) -> UserEvent {
        let remaining = deadline.saturating_duration_since(Instant::now());
        assert!(!remaining.is_zero(), "timed out while events kept arriving");
        self.app.event_receiver.recv_timeout(remaining).unwrap()
    }

    /// Ends a move to the trash and handles its result, but nothing after it.
    fn finish_delete(&mut self, outcome: TrashResult) {
        self.trash_outcomes.send(outcome).unwrap();
        let deadline = Instant::now() + TIMEOUT;
        loop {
            let event = self.next_event(deadline);
            let finished = matches!(event, UserEvent::TrashComplete { .. });
            if self.hold_probes && matches!(event, UserEvent::ProbeComplete { .. }) {
                self.held.push(event);
                continue;
            }
            self.app.handle_user_event(&HeadlessLoop, event);
            if finished {
                return;
            }
        }
    }

    fn ui_is_due(&self) -> bool {
        self.app.ui.as_ref().unwrap().is_due(Instant::now())
    }

    /// Holds back the result of the running folder search, as if it was slow, until the UI
    /// rests while it shows the progress.
    fn rest_while_searching(&mut self) -> UserEvent {
        let deadline = Instant::now() + TIMEOUT;
        let found = loop {
            let event = self.next_event(deadline);
            if matches!(event, UserEvent::FolderNavigationComplete { .. }) {
                break event;
            }
            self.app.handle_user_event(&HeadlessLoop, event);
        };
        self.run_until("the UI to rest", |headless| !headless.ui_is_due());
        assert!(self.app.session.progress().is_some());
        found
    }

    fn listed(&self) -> Vec<&Path> {
        let listing = self.app.gallery.listing.as_ref().unwrap();
        assert_eq!(self.app.gallery.file_names.len(), listing.files.len());
        listing.files.iter().map(|file| &*file.path).collect()
    }

    /// Whether neither an image nor a thumbnail of `file` is in memory.
    fn is_forgotten(&mut self, file: &ImageFile) -> bool {
        let file = std::slice::from_ref(file);
        self.app.session.decoded_image(&file[0]).is_none()
            && self.app.gallery.cache.touch_and_find_missing(file) == file
    }

    fn shown(&self) -> &Path {
        self.app.session.current_path().expect("a shown image")
    }
}

/// A trash that removes test images, once it gets an outcome that says so.
fn fake_trash() -> (Trash, Receiver<PathBuf>, Sender<TrashResult>) {
    let (call_sender, calls) = mpsc::channel();
    let (outcome_sender, outcomes) = mpsc::channel::<TrashResult>();
    let outcomes = std::sync::Mutex::new(outcomes);
    let trash = Trash::new(move |path| {
        let _ = call_sender.send(path.to_path_buf());
        // The test may be over.
        let outcome = outcomes.lock().unwrap().recv();
        outcome.unwrap_or_else(|_| Err(::trash::into_unknown("the test ended")))?;
        std::fs::remove_file(path).unwrap();
        Ok(())
    });
    (trash, calls, outcome_sender)
}

pub(super) fn cli(toolbar: ToolbarMode) -> Cli {
    use clap::ValueEnum;

    let toolbar = toolbar.to_possible_value().unwrap();
    // With this output, gain map images keep their SDR image, as without a display.
    Cli::try_parse_from([
        "candela",
        "--output",
        "sdr",
        "--toolbar",
        toolbar.get_name(),
    ])
    .unwrap()
}

/// Makes a viewer with a UI but no window, which leaves the system's trash and file manager
/// alone.
fn make_headless(viewer: &mut Viewer) {
    viewer.revealer = Revealer::new(|_, _| {
        let error = std::io::Error::other("no file manager in this test");
        Err(reveal::RevealError::Launch(error))
    });
    viewer.trash = Trash::new(|_| Err(::trash::into_unknown("no trash in this test")));
    viewer.ui = Some(UiRuntime::new(1.0));
}

/// A window as the application builds it.
fn viewer(toolbar: ToolbarMode) -> Viewer {
    let mut viewer = Viewer::new(
        &cli(toolbar),
        DecodeLimits::from_memory_ceiling_mib(64),
        mib_to_bytes(64),
        CopyOrder::default(),
        HeadlessLoop.create_proxy(),
    )
    .unwrap();
    make_headless(&mut viewer);
    viewer
}

/// An application with one empty viewer. It has a cache of 64 MiB for all windows.
pub(super) fn application(cli: &Cli) -> Application<'_> {
    let mut application = Application {
        cli,
        closed_window_deletions: Vec::new(),
        closed_window_failures: Vec::new(),
        copy_order: CopyOrder::default(),
        decode_limits: DecodeLimits::from_memory_ceiling_mib(64),
        decoded_cache_bytes: mib_to_bytes(64),
        fatal_error: None,
        #[cfg(target_os = "macos")]
        finder_files: mpsc::channel().1,
        gpu_instance: None,
        probed_files: mpsc::channel(),
        proxy: HeadlessLoop.create_proxy(),
        viewers: Vec::new(),
    };
    make_headless(application.add_viewer().unwrap());
    application
}

#[test]
fn g_shows_the_strip_while_the_toolbar_is_hidden_or_idle() {
    // The pointer never moves, so an automatic toolbar is idle from the start.
    for toolbar in [ToolbarMode::Hidden, ToolbarMode::Auto] {
        let mut headless = Headless::open_folder(6, toolbar);
        assert_eq!(headless.panels, [], "{toolbar:?}");
        headless.press_key(KeyCode::KeyG, false);
        assert_eq!(headless.app.toolbar, ToolbarMode::Auto);
        headless.run_until("the strip", Headless::strip_shows);
        headless.run_until("its thumbnails", Headless::thumbnails_are_ready);
        assert_eq!(headless.files_in_view().len(), 6);
        // Holding the key does not toggle it again.
        headless.press_key(KeyCode::KeyG, true);
        assert!(headless.app.gallery.visible);

        // Hiding the toolbar hides the open strip. G brings back both.
        headless.press_key(KeyCode::KeyT, false);
        headless.press_key(KeyCode::KeyT, false);
        assert_eq!(headless.app.toolbar, ToolbarMode::Hidden);
        headless.run_until("the strip to hide", |headless| {
            // Only the toast about the mode may be left.
            !headless.strip_shows() && headless.panels.len() <= 1
        });
        headless.press_key(KeyCode::KeyG, false);
        headless.run_until("the strip again", Headless::strip_shows);

        // On a toolbar that shows, G closes it.
        headless.press_key(KeyCode::KeyG, false);
        assert!(!headless.app.gallery.visible);
        assert_eq!(headless.app.toolbar, ToolbarMode::Auto);
    }
}

#[test]
fn clicking_the_shown_tile_cancels_a_slow_open() {
    let mut headless = Headless::open_folder(8, ToolbarMode::Pinned);
    headless.press_key(KeyCode::KeyG, false);
    headless.run_until("the thumbnails", Headless::thumbnails_are_ready);
    // Clicking the shown image does nothing while no other one opens.
    headless.click_tile(0);
    assert!(!headless.app.session.is_opening());

    // Not a neighbor of the shown image, so it was not preloaded.
    headless.hold_decodes = true;
    headless.click_tile(4);
    assert!(headless.app.session.is_opening());
    assert_eq!(headless.shown(), headless.paths[0]);
    headless.run_until("the slow decode", |headless| {
        headless.held.iter().any(|event| {
            matches!(event, UserEvent::DecodeComplete(done) if done.path == headless.paths[4])
        })
    });
    assert!(headless.app.session.is_opening());

    headless.click_tile(0);
    assert!(!headless.app.session.is_opening());
    assert_eq!(headless.shown(), headless.paths[0]);
    // The canceled image must not take over when its decode ends.
    headless.release_held();
    headless.run_until("decoding to end", |headless| {
        !headless.app.session.is_decode_busy()
    });
    assert_eq!(headless.shown(), headless.paths[0]);
    assert_eq!(headless.app.current_folder_position(), Some((1, 8)));

    // Without a click back, the clicked image opens.
    headless.click_tile(4);
    headless.run_until("the clicked image", |headless| {
        headless.shown() == headless.paths[4]
    });
}

#[test]
fn scrolling_and_resizing_strand_no_thumbnail() {
    let mut headless = Headless::open_folder(60, ToolbarMode::Pinned);
    headless.press_key(KeyCode::KeyG, false);
    headless.run_until("the first thumbnails", |headless| {
        headless.thumbnails_are_ready() && !headless.app.session.is_decode_busy()
    });
    let first_view = headless.files_in_view().to_vec();

    // An image that is slow to open pauses the worker, and requests pile up.
    // It then fails, so nothing new is requested that could wake the worker.
    std::fs::write(&headless.paths[4], b"broken").unwrap();
    headless.hold_decodes = true;
    headless.click_tile(4);
    assert!(headless.app.session.is_opening());
    headless.wheel(-10.0);
    headless.resize(700, 500);
    headless.wheel(-10.0);
    headless.resize(SIZE.width, SIZE.height);
    headless.scroll_to_end();
    assert!(!headless.thumbnails_are_ready());
    headless.run_until("the slow decode", |headless| !headless.held.is_empty());
    assert!(!headless.thumbnails_are_ready());
    headless.release_held();
    headless.run_until("the last thumbnails", Headless::thumbnails_are_ready);
    assert_eq!(headless.shown(), headless.paths[0]);

    // Resizing goes back to the shown image. The queue is replaced while the
    // worker runs.
    headless.resize(2000, 1200);
    headless.wheel(-10.0);
    headless.resize(SIZE.width, SIZE.height);
    headless.run_until("the first thumbnails again", |headless| {
        headless.files_in_view() == first_view && headless.thumbnails_are_ready()
    });
    // Those that were only scrolled past are still made.
    for _ in 0..12 {
        headless.wheel(-5.0);
        headless.run_until("the thumbnails in between", Headless::thumbnails_are_ready);
    }
}

/// Overwrites a test image with one of another size, so that the test does
/// not depend on the clock. Returns the new version of the file.
fn overwrite(path: &Path) -> ImageFile {
    let mut image = b"P6\n6 4\n255\n".to_vec();
    image.resize(image.len() + 6 * 4 * 3, 200);
    std::fs::write(path, image).unwrap();
    ImageFile::inspect(path.to_path_buf()).unwrap()
}

#[test]
fn home_and_end_jump_to_the_ends_of_the_folder() {
    let mut headless = Headless::open_folder(5, ToolbarMode::Pinned);
    for (key, index) in [(KeyCode::End, 4), (KeyCode::Home, 0)] {
        headless.press_key(key, false);
        headless.run_until("the end of the folder", |headless| {
            headless.shown() == headless.paths[index] && !headless.app.session.is_opening()
        });
        let place = Some((index + 1, 5));
        assert_eq!(headless.app.current_folder_position(), place);

        // Already there, so nothing is opened again and no toast shows.
        let opened = headless.app.open_generation;
        headless.press_key(key, false);
        assert!(headless.app.session.is_opening());
        while headless.app.session.is_opening() {
            let event = headless.app.event_receiver.recv_timeout(TIMEOUT).unwrap();
            headless.app.handle_user_event(&HeadlessLoop, event);
        }
        assert_eq!(headless.app.open_generation, opened);
        assert_eq!(headless.app.session.take_notice(), None);
        assert_eq!(headless.shown(), headless.paths[index]);
    }
}

#[test]
fn a_search_that_ends_without_an_image_hides_its_progress() {
    let mut headless = Headless::open_folder(1, ToolbarMode::Hidden);
    let shown = headless.paths[0].clone();
    headless.settle(&shown);
    headless.press_key(KeyCode::End, false);
    let found = headless.rest_while_searching();

    headless.app.handle_user_event(&HeadlessLoop, found);
    assert!(headless.app.session.progress().is_none());
    // No notice asks for the pass that hides it.
    assert_eq!(headless.app.session.take_notice(), None);
    assert!(headless.ui_is_due());
}

#[test]
fn a_canceled_successor_search_hides_its_progress() {
    let mut headless = Headless::open_folder(2, ToolbarMode::Hidden);
    let shown = headless.paths[0].clone();
    headless.settle(&shown);
    headless.start_delete();
    headless.finish_delete(Ok(()));
    headless.app.run_due_work(&HeadlessLoop);
    let target = headless.app.session.search_target();
    assert_eq!(target, Some(FolderTarget::Successor));
    let found = headless.rest_while_searching();

    // A dropped file goes first, but its path has not arrived yet.
    let id = DataTransferId::from_raw(1);
    headless.app.pending_drop = Some(PendingDrop {
        id,
        fetch_serial: AsyncRequestSerial::get(),
        dropped: false,
        data: None,
    });
    headless.app.handle_file_dropped(id);
    assert!(headless.app.session.progress().is_none());
    assert_eq!(headless.app.session.take_notice(), None);
    assert!(headless.ui_is_due());
    // The late result changes nothing.
    headless.app.handle_user_event(&HeadlessLoop, found);
    assert!(!headless.app.session.is_opening());
}

#[test]
fn a_held_arrow_key_steps_even_if_folder_searches_are_slower_than_its_repeats() {
    for (key, opposite, start, stops) in [
        (KeyCode::ArrowRight, KeyCode::ArrowLeft, 0, [1, 2, 3, 4]),
        (KeyCode::ArrowLeft, KeyCode::ArrowRight, 4, [3, 2, 1, 0]),
    ] {
        // A new one each time, because the search that is replaced at the end
        // may report its result late.
        let mut headless = Headless::open_folder(6, ToolbarMode::Pinned);
        headless.show(start);
        for (step, index) in stops.into_iter().enumerate() {
            headless.press_key(key, step > 0);
            assert!(headless.app.session.search_target().is_some());
            loop {
                let event = headless.app.event_receiver.recv_timeout(TIMEOUT).unwrap();
                let found = matches!(event, UserEvent::FolderNavigationComplete { .. });
                if found {
                    // The next repeats come before the result is handled.
                    headless.press_key(key, true);
                    headless.press_key(key, true);
                }
                headless.app.handle_user_event(&HeadlessLoop, event);
                if found {
                    break;
                }
            }
            // The result was used, not discarded for another search.
            assert_eq!(headless.app.session.search_target(), None);
            // An image that is still being decoded does not stop the steps.
            let position = headless.app.navigation_position.as_ref();
            let position = position.or(headless.app.folder_position.as_ref());
            assert_eq!(position.unwrap().path, headless.paths[index]);
        }
        let last = headless.paths[stops[3]].clone();
        headless.settle(&last);

        // Unlike a repeat, a new press goes before a running search.
        headless.press_key(key, false);
        let running = headless.app.session.search_target();
        headless.press_key(opposite, true);
        assert_eq!(headless.app.session.search_target(), running);
        headless.press_key(opposite, false);
        assert_ne!(headless.app.session.search_target(), running);
        let back = headless.paths[stops[2]].clone();
        headless.settle(&back);
    }
}

const fn primary_modifier() -> ModifiersState {
    if cfg!(target_os = "macos") {
        ModifiersState::META
    } else {
        ModifiersState::CONTROL
    }
}

#[test]
fn rotating_never_leaves_the_image() {
    let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
    headless.show(1);
    let opened = headless.app.open_generation;
    let primary = primary_modifier();
    for key in [KeyCode::ArrowLeft, KeyCode::ArrowRight] {
        for modifiers in [primary, primary | ModifiersState::SHIFT] {
            headless.app.modifiers = modifiers;
            for (repeat, is_synthetic) in [(false, false), (true, false), (false, true)] {
                headless.key_event(key, repeat, is_synthetic);
                assert_eq!(headless.app.session.search_target(), None);
                assert_eq!(headless.app.session.take_notice(), None);
            }
        }
        headless.app.modifiers = ModifiersState::empty();
    }
    assert_eq!(headless.app.open_generation, opened);
    assert_eq!(headless.shown(), headless.paths[1]);
    headless.press_key(KeyCode::ArrowRight, false);
    assert!(headless.app.session.search_target().is_some());
}

#[test]
fn an_arrow_held_while_the_window_gets_the_focus_does_nothing() {
    let primary = primary_modifier();
    for (key, index) in [(KeyCode::ArrowLeft, 0), (KeyCode::ArrowRight, 2)] {
        for held in [primary, ModifiersState::empty()] {
            let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
            headless.show(1);
            let opened = headless.app.open_generation;
            // The order on Windows: held keys, then the modifiers.
            headless.key_event(key, false, true);
            assert_eq!(headless.app.session.search_target(), None, "{key:?}");
            headless.change_modifiers(held);
            assert_eq!(headless.app.open_generation, opened);

            // The key is still down, so its real repeats follow. A plain arrow
            // steps on with them, and a rotate shortcut needs a new press.
            headless.press_key(key, true);
            if held == primary {
                assert_eq!(headless.app.session.search_target(), None, "{key:?}");
                headless.change_modifiers(ModifiersState::empty());
                headless.press_key(key, false);
            }
            assert!(headless.app.session.search_target().is_some(), "{key:?}");
            let shown = headless.paths[index].clone();
            headless.settle(&shown);
        }
    }
}

#[test]
fn a_held_rotate_shortcut_never_navigates() {
    type Hold = fn(&mut Headless, KeyCode, ModifiersState);
    let primary = primary_modifier();
    // Each ends with the modifier released and the arrow still held.
    let holds: [(&str, Hold); 5] = [
        ("a shortcut", |headless, key, primary| {
            headless.change_modifiers(primary);
            headless.press_key(key, false);
            headless.press_key(key, true);
        }),
        ("an extra modifier", |headless, key, primary| {
            headless.change_modifiers(primary | ModifiersState::SHIFT);
            headless.press_key(key, false);
        }),
        (
            "a modifier reported after the arrow",
            |headless, key, primary| {
                headless.key_event(key, false, true);
                headless.change_modifiers(primary);
                headless.press_key(key, true);
            },
        ),
        ("a new focus", |headless, key, primary| {
            // The order on Windows.
            headless.key_event(key, false, true);
            headless.change_modifiers(primary);
            headless.event(WindowEvent::Focused(true));
        }),
        ("another arrow meanwhile", |headless, key, primary| {
            headless.change_modifiers(primary);
            headless.press_key(key, false);
            let other = match key {
                KeyCode::ArrowLeft => KeyCode::ArrowRight,
                _ => KeyCode::ArrowLeft,
            };
            // It navigates, and then only the first one is still held.
            headless.change_modifiers(ModifiersState::empty());
            headless.press_key(other, false);
            assert!(headless.app.session.search_target().is_some());
            headless.release_key(other);
            headless.show(1);
        }),
    ];
    for (key, index) in [(KeyCode::ArrowLeft, 0), (KeyCode::ArrowRight, 2)] {
        for (name, hold) in holds {
            let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
            headless.show(1);
            let searches = |headless: &Headless| headless.app.session.search_target().is_some();
            hold(&mut headless, key, primary);
            headless.change_modifiers(ModifiersState::empty());
            for _ in 0..3 {
                headless.press_key(key, true);
                assert!(!searches(&headless), "{key:?}, {name}");
            }

            headless.release_key(key);
            headless.press_key(key, false);
            assert!(searches(&headless), "{key:?}, {name}");
            let shown = headless.paths[index].clone();
            headless.settle(&shown);
        }
    }
}

#[test]
fn a_plain_hold_navigates_whatever_was_held_before() {
    let primary = primary_modifier();
    for (key, other, index) in [
        (KeyCode::ArrowLeft, KeyCode::ArrowRight, 0),
        (KeyCode::ArrowRight, KeyCode::ArrowLeft, 2),
    ] {
        // The first repeat after `start` must navigate.
        let navigates = |start: &dyn Fn(&mut Headless)| {
            let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
            headless.show(1);
            start(&mut headless);
            // Ends the search of a press, so that only the repeat counts.
            headless.show(1);
            headless.press_key(key, true);
            assert!(headless.app.session.search_target().is_some(), "{key:?}");
            let shown = headless.paths[index].clone();
            headless.settle(&shown);
        };
        let rotate = |headless: &mut Headless, key| {
            headless.change_modifiers(primary);
            headless.press_key(key, false);
            headless.change_modifiers(ModifiersState::empty());
        };
        navigates(&|headless| headless.press_key(key, false));
        // The release of the shortcut's arrow never arrived.
        navigates(&|headless| {
            rotate(headless, key);
            headless.press_key(key, false);
        });
        // The arrow was pressed for another window meanwhile.
        navigates(&|headless| {
            rotate(headless, key);
            headless.event(WindowEvent::Focused(false));
            headless.key_event(key, false, true);
            headless.event(WindowEvent::Focused(true));
        });
        // The other arrow is still held for its shortcut.
        navigates(&|headless| {
            rotate(headless, other);
            headless.press_key(key, false);
        });
    }
}

#[test]
fn only_the_shown_file_keeps_its_rotation() {
    let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
    let shown = headless.paths[0].clone();
    headless.settle(&shown);
    let kept_view_of = |headless: &mut Headless, index: usize| {
        let path = headless.paths[index].clone();
        let direction = Some(FolderDirection::Next);
        let install = headless.app.session.select_path(path, direction);
        headless.app.kept_view(&install.expect("a preloaded image"))
    };
    assert_eq!(kept_view_of(&mut headless, 1), gpu::KeptView::Nothing);
    assert_eq!(kept_view_of(&mut headless, 0), gpu::KeptView::Rotation);

    headless.hold_decodes = true;
    headless.press_key(KeyCode::F5, false);
    headless.run_until("the new decode", |headless| !headless.held.is_empty());
    let Some(UserEvent::DecodeComplete(reloaded)) = headless.held.pop() else {
        panic!("only decodes are held");
    };
    let DecodeEffect::Install(install) = headless.app.session.handle_decode_completion(*reloaded)
    else {
        panic!("the reloaded image should be ready to install");
    };
    assert_eq!(headless.app.kept_view(&install), gpu::KeptView::Rotation);

    // The welcome screen and a pasted image have no file.
    headless.app.install_image(install);
    headless.app.close_image();
    assert_eq!(kept_view_of(&mut headless, 0), gpu::KeptView::Nothing);
}

#[test]
fn home_end_reload_and_rotation_do_nothing_without_an_image() {
    let mut app = viewer(ToolbarMode::Pinned);
    for action in [
        KeyboardAction::RotateClockwise,
        KeyboardAction::RotateCounterClockwise,
        KeyboardAction::FirstImage,
        KeyboardAction::LastImage,
        KeyboardAction::Reload,
    ] {
        app.handle_keyboard_action(&HeadlessLoop, action);
        assert!(!app.session.is_opening());
        assert_eq!(app.session.take_notice(), None);
        assert_eq!(app.open_generation, 0);
    }
}

#[test]
fn reload_decodes_an_unchanged_file_again_and_retries_its_thumbnail() {
    let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
    headless.press_key(KeyCode::KeyG, false);
    headless.run_until("the thumbnails", |headless| {
        headless.thumbnails_are_ready() && !headless.app.session.is_decode_busy()
    });
    let file = headless.files_in_view()[0].clone();
    headless.app.gallery.cache.evict_path(&file.path);
    headless.app.gallery.cache.insert_failed(file.clone());

    headless.hold_decodes = true;
    headless.press_key(KeyCode::F5, false);
    assert!(headless.app.session.is_opening());
    let missing = headless
        .app
        .gallery
        .cache
        .touch_and_find_missing(std::slice::from_ref(&file));
    assert_eq!(missing, std::slice::from_ref(&file));
    headless.run_until("the new decode", |headless| {
        headless.held.iter().any(|event| {
            matches!(event, UserEvent::DecodeComplete(done)
                if done.path == file.path && matches!(done.purpose, DecodePurpose::Demand { .. }))
        })
    });
    headless.release_held();
    assert!(!headless.app.session.is_opening());
    assert_eq!(headless.app.session.take_notice(), None);
    assert_eq!(headless.shown(), file.path);
    headless.run_until("the thumbnail", Headless::thumbnails_are_ready);
    assert_eq!(headless.app.current_folder_position(), Some((1, 3)));
}

#[test]
fn an_overwritten_shown_file_updates_its_tile_when_it_is_shown_again() {
    for reload in [true, false] {
        let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
        headless.press_key(KeyCode::KeyG, false);
        headless.run_until("the thumbnails", Headless::thumbnails_are_ready);
        let path = headless.paths[0].clone();
        let file = overwrite(&path);
        if reload {
            headless.press_key(KeyCode::F5, false);
        } else {
            headless.app.select_path(path, None);
        }
        headless.run_until("the new image and its tile", |headless| {
            let image = headless.app.session.loaded_image().unwrap();
            image.dimensions == (6, 4)
                && headless.files_in_view().first() == Some(&file)
                && headless.thumbnails_are_ready()
        });
        assert_eq!(headless.app.current_folder_position(), Some((1, 3)));
    }
}

#[test]
fn a_failed_reload_keeps_the_image_and_reports_the_error() {
    let mut headless = Headless::open_folder(2, ToolbarMode::Pinned);
    std::fs::remove_file(&headless.paths[0]).unwrap();
    headless.press_key(KeyCode::F5, false);
    assert_eq!(
        headless.app.session.take_notice(),
        Some(Notice::error("Failed to open 000.ppm: not found"))
    );
    assert!(headless.app.session.has_loaded_image());
    assert_eq!(headless.shown(), headless.paths[0]);
}

#[test]
fn a_new_scale_factor_drops_thumbnails_of_the_old_size() {
    let mut headless = Headless::open_folder(4, ToolbarMode::Pinned);
    headless.hold_thumbnails = true;
    headless.press_key(KeyCode::KeyG, false);
    headless.run_until("all old thumbnails", |headless| headless.held.len() >= 4);
    let files = headless.files_in_view().to_vec();

    headless.app.handle_scale_factor_changed(2.0);
    headless.release_held();

    let missing = headless.app.gallery.cache.touch_and_find_missing(&files);
    assert_eq!(missing, files);
    // They are all made again.
    headless.run_until("the new thumbnails", Headless::thumbnails_are_ready);
}

/// Makes a test image white and keeps the size and time of its file.
fn whiten(path: &Path) {
    let modified = path.metadata().unwrap().modified().unwrap();
    let mut bytes = std::fs::read(path).unwrap();
    let pixels = bytes.len() - 4 * 4 * 3;
    bytes[pixels..].fill(255);
    std::fs::write(path, bytes).unwrap();
    let file = std::fs::File::options().write(true).open(path).unwrap();
    file.set_modified(modified).unwrap();
}

/// Whether the decoded image of `file` in memory is white.
fn is_white(headless: &Headless, file: &ImageFile) -> bool {
    let image = headless.app.session.decoded_image(file).unwrap();
    (image.store.coarse_pixels()[0] - 1.0).abs() < 0.01
}

#[test]
fn a_restored_file_shows_new_pixels_after_a_failed_reload() {
    let mut headless = Headless::open_folder(2, ToolbarMode::Pinned);
    headless.run_until("preloading", |headless| {
        !headless.app.session.is_decode_busy()
    });
    let path = headless.paths[0].clone();
    let away = path.with_extension("away");
    let before = ImageFile::inspect(path.clone()).unwrap();
    // This decode reads the old pixels, and its result is slow to arrive.
    headless.hold_decodes = true;
    headless.press_key(KeyCode::F5, false);
    headless.run_until("the old decode", |headless| headless.held.len() == 1);

    std::fs::rename(&path, &away).unwrap();
    headless.press_key(KeyCode::F5, false);
    assert_eq!(
        headless.app.session.take_notice(),
        Some(Notice::error("Failed to open 000.ppm: not found"))
    );
    whiten(&away);
    std::fs::rename(&away, &path).unwrap();
    assert_eq!(ImageFile::inspect(path.clone()), Some(before.clone()));
    headless.release_held();
    assert!(headless.app.session.decoded_image(&before).is_none());

    let next = Some(FolderDirection::Next);
    headless.app.select_path(path, next);
    assert!(headless.app.session.is_opening());
    headless.run_until("the restored image", |headless| {
        !headless.app.session.is_opening()
    });
    assert!(is_white(&headless, &before));
}

#[test]
fn a_reload_shows_new_pixels_even_if_size_and_time_stayed_the_same() {
    let mut headless = Headless::open_folder(2, ToolbarMode::Pinned);
    headless.run_until("preloading", |headless| {
        !headless.app.session.is_decode_busy()
    });
    let path = headless.paths[0].clone();
    let before = ImageFile::inspect(path.clone()).unwrap();
    // This decode reads the old pixels, and its result is slow to arrive.
    headless.hold_decodes = true;
    headless.press_key(KeyCode::F5, false);
    headless.run_until("the old decode", |headless| headless.held.len() == 1);

    whiten(&path);
    assert_eq!(ImageFile::inspect(path), Some(before.clone()));

    headless.press_key(KeyCode::F5, false);
    headless.run_until("the new decode", |headless| headless.held.len() == 2);
    let new = headless.held.pop().unwrap();
    headless.release_held();
    // The old result is neither shown nor kept for later.
    assert!(headless.app.session.is_opening());
    assert!(headless.app.session.decoded_image(&before).is_none());
    headless.app.handle_user_event(&HeadlessLoop, new);
    assert!(!headless.app.session.is_opening());
    assert!(is_white(&headless, &before));
}

#[test]
fn an_older_folder_listing_cannot_replace_a_newer_one() {
    let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
    headless.run_until("preloading", |headless| {
        !headless.app.session.is_decode_busy()
    });
    let path = headless.paths[0].clone();
    let list = |headless: &mut Headless| {
        headless.app.start_folder_listing(path.clone());
        let event = headless.app.event_receiver.recv_timeout(TIMEOUT).unwrap();
        assert!(matches!(event, UserEvent::FolderListingComplete { .. }));
        event
    };
    let older = list(&mut headless);
    let file = overwrite(&headless.paths[0]);
    std::fs::remove_file(&headless.paths[2]).unwrap();
    let newer = list(&mut headless);
    // The older scan ends last.
    for event in [newer, older] {
        headless.app.handle_user_event(&HeadlessLoop, event);
        let listing = headless.app.gallery.listing.as_ref().unwrap();
        assert_eq!(listing.files.len(), 2);
        assert_eq!(listing.files[0], file);
        assert_eq!(headless.app.current_folder_position(), Some((1, 2)));
    }
}

#[test]
fn deleting_an_image_shows_the_next_one_and_forgets_the_file() {
    let mut headless = Headless::open_folder(5, ToolbarMode::Pinned);
    headless.press_key(KeyCode::KeyG, false);
    headless.show(2);
    let deleted = headless.files_in_view()[2].clone();
    assert_eq!(deleted.path, headless.paths[2]);
    assert!(!headless.is_forgotten(&deleted));
    // This listing still sees the file, and ends after it is gone.
    headless.app.start_folder_listing(deleted.path.clone());
    let old_listing = headless.app.event_receiver.recv_timeout(TIMEOUT).unwrap();
    assert!(matches!(
        old_listing,
        UserEvent::FolderListingComplete { .. }
    ));

    assert_eq!(headless.start_delete(), headless.paths[2]);
    // The image stays until the trash has it, and is deleted only once.
    headless.press_key(KeyCode::Delete, false);
    headless.press_key(KeyCode::Delete, true);
    headless.step();
    assert_eq!(headless.shown(), headless.paths[2]);
    assert!(headless.trash_calls.try_recv().is_err());

    headless.finish_delete(Ok(()));
    assert_eq!(headless.app.session.take_notice(), None);
    headless.app.handle_user_event(&HeadlessLoop, old_listing);
    assert!(headless.is_forgotten(&deleted));
    let left = [0, 1, 3, 4].map(|index| headless.paths[index].clone());
    assert_eq!(headless.listed(), left);
    let next = headless.paths[3].clone();
    headless.settle(&next);
    // The toolbar is there, but no toast.
    assert_eq!(headless.panels.len(), 1);
    assert_eq!(headless.listed(), left);
    assert_eq!(headless.app.current_folder_position(), Some((3, 4)));
    assert!(headless.is_forgotten(&deleted));
    assert!(headless.trash_calls.try_recv().is_err());
    assert!(!headless.app.trash.is_busy());
}

#[test]
fn deleting_the_last_images_goes_back_and_then_to_the_welcome_screen() {
    let mut headless = Headless::open_folder(2, ToolbarMode::Pinned);
    headless.show(1);
    headless.start_delete();
    headless.finish_delete(Ok(()));
    let previous = headless.paths[0].clone();
    headless.settle(&previous);
    assert_eq!(headless.app.current_folder_position(), Some((1, 1)));

    headless.start_delete();
    headless.finish_delete(Ok(()));
    headless.run_until("the welcome screen", |headless| {
        !headless.app.session.has_loaded_image()
    });
    headless.step();
    // Neither the toolbar nor a toast.
    assert_eq!(headless.panels, []);
    assert_eq!(headless.app.session.current_path(), None);
    assert!(headless.app.gallery.listing.is_none());
    assert_eq!(headless.app.folder_position, None);
    assert!(!headless.app.session.is_opening());
    // There is nothing left to delete, reload or jump to.
    for key in [KeyCode::Delete, KeyCode::F5, KeyCode::Home, KeyCode::End] {
        headless.press_key(key, false);
        assert!(!headless.app.trash.is_busy());
        assert!(!headless.app.session.is_opening());
        assert_eq!(headless.app.session.take_notice(), None);
    }

    // Another image can be opened and deleted afterwards.
    overwrite(&headless.paths[1]);
    let path = headless.paths[1].clone();
    headless.app.select_path(path.clone(), None);
    headless.settle(&path);
    headless.run_until("its folder", |headless| {
        headless.app.current_folder_position() == Some((1, 1))
    });
    assert_eq!(headless.panels.len(), 1);
    assert_eq!(headless.start_delete(), path);
}

#[test]
fn an_image_that_cannot_be_deleted_stays_and_can_be_deleted_again() {
    let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
    headless.press_key(KeyCode::KeyG, false);
    headless.show(1);
    let file = headless.files_in_view()[1].clone();
    headless.start_delete();
    headless.finish_delete(Err(::trash::into_unknown("no trash")));
    assert_eq!(
        headless.app.session.take_notice(),
        Some(Notice::error("Failed to move 001.ppm to the trash"))
    );
    headless.step();
    assert_eq!(headless.shown(), headless.paths[1]);
    assert!(!headless.app.session.is_opening());
    assert_eq!(headless.listed(), headless.paths);
    assert!(!headless.is_forgotten(&file));

    assert_eq!(headless.start_delete(), headless.paths[1]);
    headless.finish_delete(Ok(()));
    let next = headless.paths[2].clone();
    headless.settle(&next);
}

#[test]
fn nothing_is_deleted_while_another_image_is_being_opened() {
    let mut headless = Headless::open_folder(6, ToolbarMode::Pinned);
    headless.settle(&headless.paths[0].clone());
    // While the folder is searched, and while the image is decoded.
    headless.press_key(KeyCode::End, false);
    assert!(headless.app.session.is_opening());
    headless.press_key(KeyCode::Delete, false);
    assert!(!headless.app.trash.is_busy());
    headless.hold_decodes = true;
    headless.run_until("the slow decode", |headless| !headless.held.is_empty());
    headless.press_key(KeyCode::Delete, false);
    assert!(!headless.app.trash.is_busy());
    headless.release_held();
    assert_eq!(headless.shown(), headless.paths[5]);
    assert_eq!(headless.start_delete(), headless.paths[5]);

    let mut app = viewer(ToolbarMode::Pinned);
    app.handle_keyboard_action(&HeadlessLoop, KeyboardAction::Delete);
    assert!(!app.trash.is_busy());
    assert_eq!(app.session.take_notice(), None);
}

#[test]
fn an_image_shown_since_then_stays_when_the_deleted_one_is_gone() {
    let mut headless = Headless::open_folder(5, ToolbarMode::Pinned);
    headless.press_key(KeyCode::KeyG, false);
    headless.show(1);
    let deleted = headless.files_in_view()[1].clone();
    headless.start_delete();
    // A neighbor, so the deleted image is preloaded for it as well.
    headless.show(2);
    assert!(!headless.is_forgotten(&deleted));
    // This listing still sees the deleted file.
    headless.app.start_folder_listing(headless.paths[2].clone());
    let old_listing = headless.app.event_receiver.recv_timeout(TIMEOUT).unwrap();
    assert!(matches!(
        old_listing,
        UserEvent::FolderListingComplete { .. }
    ));

    headless.finish_delete(Ok(()));
    assert_eq!(headless.app.session.take_notice(), None);
    assert!(headless.is_forgotten(&deleted));
    headless.app.handle_user_event(&HeadlessLoop, old_listing);
    let left = [0, 2, 3, 4].map(|index| headless.paths[index].clone());
    assert_eq!(headless.listed(), left);
    let shown = headless.paths[2].clone();
    headless.settle(&shown);
    headless.run_until("the new place", |headless| {
        headless.app.current_folder_position() == Some((2, 4))
    });
    assert_eq!(headless.shown(), shown);
    assert_eq!(headless.listed(), left);
    assert!(headless.is_forgotten(&deleted));
    assert_eq!(headless.panels.len(), 1);
}

#[test]
fn a_decode_that_ends_late_does_not_bring_back_a_deleted_image() {
    let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
    headless.press_key(KeyCode::KeyG, false);
    headless.show(0);
    let deleted = headless.files_in_view()[0].clone();
    headless.start_delete();
    // The reload has read the file before it is gone.
    headless.hold_decodes = true;
    headless.press_key(KeyCode::F5, false);
    headless.run_until("the slow decode", |headless| !headless.held.is_empty());
    headless.finish_delete(Ok(()));
    headless.release_held();
    assert!(headless.is_forgotten(&deleted));
    let next = headless.paths[1].clone();
    headless.settle(&next);
    assert!(headless.is_forgotten(&deleted));
    assert_eq!(headless.listed(), headless.paths[1..]);
}

#[test]
fn a_deleted_image_is_closed_if_its_successor_cannot_be_opened() {
    let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
    std::fs::write(&headless.paths[1], b"broken").unwrap();
    headless.start_delete();
    headless.finish_delete(Ok(()));
    headless.run_until("the welcome screen", |headless| {
        !headless.app.session.has_loaded_image()
    });
    // Navigation goes on behind the broken file.
    headless.press_key(KeyCode::ArrowRight, false);
    let next = headless.paths[2].clone();
    headless.settle(&next);
}

#[test]
fn quitting_waits_for_a_deletion_to_finish() {
    let mut headless = Headless::open_folder(1, ToolbarMode::Pinned);
    let path = headless.start_delete();
    headless.trash_outcomes.send(Ok(())).unwrap();
    headless.app.finish_deletions(TIMEOUT);
    assert!(!headless.app.trash.is_busy());
    assert!(!path.exists());
}

#[test]
fn quitting_does_not_wait_for_a_stalled_trash() {
    let mut headless = Headless::open_folder(1, ToolbarMode::Pinned);
    headless.start_delete();
    // Other events keep coming. The trash works again only much later, so
    // that this test fails, not hangs, without the timeout.
    let (events, outcomes) = (
        headless.app.event_sender.clone(),
        headless.trash_outcomes.clone(),
    );
    let (test_over, over) = mpsc::channel::<()>();
    std::thread::spawn(move || {
        let started = Instant::now();
        while started.elapsed() < Duration::from_secs(5) {
            events.send(UserEvent::GpuWorkReady);
            if over.recv_timeout(Duration::from_millis(1)) != Err(mpsc::RecvTimeoutError::Timeout) {
                return;
            }
        }
        let _ = outcomes.send(Err(::trash::into_unknown("too late")));
    });
    let started = Instant::now();
    headless.app.finish_deletions(Duration::from_millis(100));
    let waited = started.elapsed();
    drop(test_over);
    assert!(waited >= Duration::from_millis(100), "{waited:?}");
    assert!(waited < Duration::from_secs(3), "{waited:?}");
    assert!(headless.app.trash.is_busy());
}

#[test]
fn delete_held_while_the_window_gets_the_focus_deletes_nothing() {
    let mut headless = Headless::open_folder(1, ToolbarMode::Pinned);
    headless.key_event(KeyCode::Delete, false, true);
    assert!(!headless.app.trash.is_busy());
    // Other keys still act, and so does a new press.
    headless.key_event(KeyCode::KeyI, false, true);
    assert!(headless.app.info_visible);
    assert_eq!(headless.start_delete(), headless.paths[0]);
}

#[test]
fn nothing_is_deleted_while_dropped_files_are_looked_at() {
    let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
    let first = headless.paths[0].clone();
    headless.settle(&first);
    // Dropped, but their paths have not arrived.
    headless.app.pending_drop = Some(PendingDrop {
        id: DataTransferId::from_raw(1),
        fetch_serial: AsyncRequestSerial::get(),
        dropped: true,
        data: None,
    });
    headless.press_key(KeyCode::Delete, false);
    assert!(!headless.app.trash.is_busy());
    headless.app.pending_drop = None;

    // Without an extension, only the content tells that it is an image.
    let dropped = first.with_file_name("dropped");
    std::fs::copy(&first, &dropped).unwrap();
    headless.app.open_paths(vec![dropped.clone()]);
    headless.press_key(KeyCode::Delete, false);
    assert!(!headless.app.trash.is_busy());
    headless.settle(&dropped);

    // A deletion that ends meanwhile does not get in the way of the files.
    assert_eq!(headless.start_delete(), dropped);
    headless
        .app
        .open_paths(vec![first.with_file_name("missing"), {
            let other = first.with_file_name("other");
            std::fs::copy(&first, &other).unwrap();
            other
        }]);
    headless.hold_probes = true;
    headless.finish_delete(Ok(()));
    for _ in 0..3 {
        headless.step();
        assert_eq!(headless.shown(), dropped);
        assert!(!headless.app.session.is_opening());
    }
    headless.release_held();
    headless.settle(&first.with_file_name("other"));

    // Files without an image end the wait as well.
    headless
        .app
        .open_paths(vec![first.with_file_name("missing")]);
    headless.run_until("the check of the file", |headless| {
        !headless.app.has_incoming_files()
    });
    assert_eq!(headless.start_delete(), first.with_file_name("other"));
}

#[test]
fn a_key_that_leads_nowhere_does_not_close_a_folder_with_images() {
    // Right on the last image and Left on the first one, before the
    // replacement of the deleted image is known.
    for (deleted, key, replacement) in [(2, KeyCode::ArrowRight, 1), (0, KeyCode::ArrowLeft, 1)] {
        let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
        headless.show(deleted);
        headless.start_delete();
        headless.finish_delete(Ok(()));
        // Starts to look for the replacement.
        headless.app.run_due_work(&HeadlessLoop);
        assert!(headless.app.session.is_opening());
        headless.press_key(key, false);
        let replacement = headless.paths[replacement].clone();
        headless.run_until("the replacement", |headless| {
            assert!(headless.app.session.has_loaded_image());
            headless.shown() == replacement
        });
    }
}

#[test]
fn a_deleted_image_is_replaced_by_its_own_neighbor_after_a_failed_jump() {
    let mut headless = Headless::open_folder(5, ToolbarMode::Pinned);
    std::fs::write(&headless.paths[4], b"broken").unwrap();
    headless.press_key(KeyCode::End, false);
    headless.run_until("the failed jump", |headless| {
        !headless.app.session.is_opening()
    });
    assert_eq!(headless.shown(), headless.paths[0]);
    headless.start_delete();
    headless.finish_delete(Ok(()));
    let next = headless.paths[1].clone();
    headless.settle(&next);
}

/// Deletes the shown image and starts to look for its successor, whose lookup
/// has not been handled yet.
fn delete_and_search(headless: &mut Headless) {
    headless.start_delete();
    headless.finish_delete(Ok(()));
    headless.app.run_due_work(&HeadlessLoop);
    let target = headless.app.session.search_target();
    assert_eq!(target, Some(FolderTarget::Successor));
}

fn assert_never_closed(headless: &Headless) {
    assert!(headless.app.session.has_loaded_image());
}

#[test]
fn a_successor_that_is_deleted_as_well_gets_a_successor() {
    // The next image after the first one, and the previous before the last.
    for (deleted, left) in [(0, 2), (2, 0)] {
        for reported_late in [false, true] {
            let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
            headless.show(deleted);
            // Not the version that was preloaded, so it has to be decoded.
            overwrite(&headless.paths[1]);
            let successor = headless.paths[1].clone();
            let key = ImageKey::from_path(&successor).unwrap();
            headless.hold_decodes = true;
            delete_and_search(&mut headless);
            if reported_late {
                // Gone between the lookup and the open.
                loop {
                    let event = headless.app.event_receiver.recv_timeout(TIMEOUT).unwrap();
                    let found = matches!(event, UserEvent::FolderNavigationComplete { .. });
                    if found {
                        std::fs::remove_file(&successor).unwrap();
                    }
                    headless.app.handle_user_event(&HeadlessLoop, event);
                    if found {
                        break;
                    }
                }
                assert!(!headless.app.session.is_opening());
            } else {
                headless.run_until("the successor's decode", |headless| {
                    headless.held.iter().any(|event| {
                        matches!(event, UserEvent::DecodeComplete(done) if done.path == successor)
                    })
                });
                std::fs::remove_file(&successor).unwrap();
            }
            let report = |headless: &mut Headless| {
                headless.app.handle_trash_result(&successor, &key, Ok(()));
            };
            if !reported_late {
                report(&mut headless);
            }
            headless.release_held();
            let left = headless.paths[left].clone();
            headless.run_until("the last image", |headless| {
                assert_never_closed(headless);
                headless.shown() == left
            });
            if reported_late {
                report(&mut headless);
            }
            headless.settle(&left);
            assert_eq!(headless.listed(), [left]);
        }
    }
}

#[test]
fn files_that_arrive_go_before_the_successor_of_a_deleted_image() {
    for is_image in [true, false] {
        let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
        let first = headless.paths[0].clone();
        headless.settle(&first);
        let arrived = first.with_file_name("arrived");
        if is_image {
            std::fs::copy(&first, &arrived).unwrap();
        }
        delete_and_search(&mut headless);
        // The lookup ends before the check of the files does.
        headless.hold_probes = true;
        headless.app.open_paths(vec![arrived.clone()]);
        headless.run_until("the check of the files", |headless| {
            !headless.held.is_empty()
        });
        for _ in 0..20 {
            headless.step();
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(headless.shown(), first);
        assert!(headless.app.has_incoming_files());
        headless.release_held();
        // Without an image among them, the successor is shown after all.
        let expected = if is_image {
            arrived
        } else {
            headless.paths[1].clone()
        };
        headless.run_until("the image that arrived", |headless| {
            assert_never_closed(headless);
            assert!(headless.shown() == first || headless.shown() == expected);
            headless.shown() == expected
        });
    }
}

#[test]
fn a_drop_goes_before_the_successor_of_a_deleted_image() {
    let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
    let first = headless.paths[0].clone();
    headless.settle(&first);
    delete_and_search(&mut headless);
    let id = DataTransferId::from_raw(1);
    headless.app.pending_drop = Some(PendingDrop {
        id,
        fetch_serial: AsyncRequestSerial::get(),
        dropped: false,
        data: None,
    });
    headless.app.handle_file_dropped(id);
    for _ in 0..20 {
        headless.step();
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(headless.shown(), first);
    assert!(!headless.app.session.is_opening());
    // The drop came to nothing.
    headless.app.pending_drop = None;
    let next = headless.paths[1].clone();
    headless.settle(&next);
}

/// Stands in for the file manager. It hands on every file that it is asked to
/// show, and then waits for an outcome.
fn fake_revealer() -> (Revealer, Receiver<PathBuf>, Sender<RevealResult>) {
    let (call_sender, calls) = mpsc::channel();
    let (outcome_sender, outcomes) = mpsc::channel::<RevealResult>();
    let outcomes = std::sync::Mutex::new(outcomes);
    let revealer = Revealer::new(move |path, _| {
        // The test may be over.
        let _ = call_sender.send(path.to_path_buf());
        outcomes.lock().unwrap().recv().unwrap_or(Ok(()))
    });
    (revealer, calls, outcome_sender)
}

impl Headless {
    fn press_shift_o(&mut self, repeat: bool, is_synthetic: bool) {
        self.app.modifiers = ModifiersState::SHIFT;
        self.key_event(KeyCode::KeyO, repeat, is_synthetic);
        self.app.modifiers = ModifiersState::empty();
    }

    /// Replaces the shown image with one that has no file.
    fn show_pasted(&mut self) {
        let bytes = std::fs::read(&self.paths[0]).unwrap();
        let limits = self.app.clipboard.decode_limits;
        self.app.show_pasted_image(&PastedImage {
            image: xl_view::decode::decode_memory(&bytes, limits).unwrap(),
            encoded_bytes: 1,
            decode_time: Duration::ZERO,
        });
    }

    /// Handles events until the reveal has ended, without a UI pass that would
    /// take the notice.
    fn finish_reveal(&mut self) {
        while self.app.revealer.is_running() {
            let event = self.app.event_receiver.recv_timeout(TIMEOUT).unwrap();
            self.app.handle_user_event(&HeadlessLoop, event);
        }
    }
}

#[test]
fn shift_o_reveals_the_shown_file_and_reports_only_a_failure() {
    let mut headless = Headless::open_folder(6, ToolbarMode::Pinned);
    let first = headless.paths[0].clone();
    headless.settle(&first);
    let (revealer, calls, outcomes) = fake_revealer();
    headless.app.revealer = revealer;

    headless.press_shift_o(false, false);
    assert_eq!(calls.recv_timeout(TIMEOUT).unwrap(), first);
    // The window goes on while the file manager starts.
    headless.step();
    assert!(headless.app.revealer.is_running());
    outcomes.send(Ok(())).unwrap();
    headless.finish_reveal();
    assert_eq!(headless.app.session.take_notice(), None);

    let not_found = || std::io::Error::from(std::io::ErrorKind::NotFound);
    for (error, text) in [
        (
            reveal::RevealError::Launch(not_found()),
            "Failed to show 000.ppm in the file manager",
        ),
        (
            reveal::RevealError::File(not_found()),
            "Failed to show 000.ppm in the file manager: not found",
        ),
    ] {
        headless.press_shift_o(false, false);
        assert_eq!(calls.recv_timeout(TIMEOUT).unwrap(), first);
        outcomes.send(Err(error)).unwrap();
        headless.finish_reveal();
        let notice = headless.app.session.take_notice();
        assert_eq!(notice, Some(Notice::error(text)));
    }

    // Like copying the path, it is about the image on screen, not about the one
    // that is still being opened. That goes on.
    headless.hold_decodes = true;
    headless.press_key(KeyCode::End, false);
    headless.run_until("the slow decode", |headless| !headless.held.is_empty());
    headless.press_shift_o(false, false);
    assert_eq!(calls.recv_timeout(TIMEOUT).unwrap(), first);
    outcomes.send(Ok(())).unwrap();
    headless.finish_reveal();
    assert_eq!(headless.app.session.take_notice(), None);
    assert!(headless.app.session.is_opening());
    headless.release_held();
    assert_eq!(headless.shown(), headless.paths[5]);
}

#[test]
fn a_reveal_that_crashes_is_a_failure() {
    let mut headless = Headless::open_folder(1, ToolbarMode::Pinned);
    headless.app.revealer = Revealer::new(|_, _| panic!("a bug while showing the file"));
    headless.press_shift_o(false, false);
    headless.finish_reveal();
    assert_eq!(
        headless.app.session.take_notice(),
        Some(Notice::error("Failed to show 000.ppm in the file manager"))
    );
}

#[test]
fn nothing_is_revealed_without_a_file_or_for_held_keys() {
    let mut app = viewer(ToolbarMode::Pinned);
    app.handle_keyboard_action(&HeadlessLoop, KeyboardAction::RevealInFileManager);
    assert!(!app.revealer.is_running());
    assert_eq!(app.session.take_notice(), None);

    let mut headless = Headless::open_folder(1, ToolbarMode::Pinned);
    let (revealer, calls, _outcomes) = fake_revealer();
    headless.app.revealer = revealer;
    for (repeat, is_synthetic) in [(true, false), (false, true), (true, true)] {
        headless.press_shift_o(repeat, is_synthetic);
        assert!(!headless.app.revealer.is_running());
    }

    // A pasted image is in no folder.
    headless.show_pasted();
    assert!(headless.app.session.has_loaded_image());
    headless.press_shift_o(false, false);
    assert!(!headless.app.revealer.is_running());
    assert_eq!(headless.app.session.take_notice(), None);
    assert!(calls.try_recv().is_err());
}

#[test]
fn a_reveal_that_fails_too_late_shows_no_toast() {
    type Leave = fn(&mut Headless);
    let leave: [(&str, bool, Leave); 6] = [
        ("still shown", true, |_| {}),
        ("another image", false, |headless| headless.show(1)),
        ("a pasted image", false, Headless::show_pasted),
        ("no image", false, |headless| headless.app.close_image()),
        ("being deleted", false, |headless| {
            headless.start_delete();
        }),
        // The image itself is still on screen.
        ("deleted", false, |headless| {
            headless.start_delete();
            headless.finish_delete(Ok(()));
            assert_eq!(headless.shown(), headless.paths[0]);
        }),
    ];
    for (name, shows_toast, leave) in leave {
        let mut headless = Headless::open_folder(3, ToolbarMode::Pinned);
        let first = headless.paths[0].clone();
        headless.settle(&first);
        let (revealer, calls, outcomes) = fake_revealer();
        headless.app.revealer = revealer;
        headless.press_shift_o(false, false);
        assert_eq!(calls.recv_timeout(TIMEOUT).unwrap(), first);

        leave(&mut headless);
        assert_eq!(headless.app.session.take_notice(), None, "{name}");
        assert!(headless.app.revealer.is_running(), "{name}");
        let error = std::io::Error::from(std::io::ErrorKind::NotFound);
        outcomes
            .send(Err(reveal::RevealError::File(error)))
            .unwrap();
        headless.finish_reveal();
        let expected = Notice::error("Failed to show 000.ppm in the file manager: not found");
        assert_eq!(
            headless.app.session.take_notice(),
            shows_toast.then_some(expected),
            "{name}"
        );
    }
}
