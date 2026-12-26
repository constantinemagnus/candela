//! Drives the application with winit events but without a window or a GPU:
//! shortcuts, the UI, folder listings, decoding and thumbnails all run for
//! real. The strip's thumbnails must arrive whatever interrupts them.

use winit::cursor::{CustomCursor, CustomCursorSource};
use winit::error::{CreateWindowError, CustomCursorError};
use winit::event::{KeyEvent, PointerSource, ScrollSource};
use winit::event_loop::{DeviceEvents, EventLoopProxyProvider, OwnedDisplayHandle};
use winit::keyboard::{Key, KeyCode, KeyLocation, PhysicalKey};
use winit::monitor::MonitorHandle;
use winit::raw_window_handle::HasDisplayHandle;
use winit::window::Theme;

use super::super::*;
use crate::test_utils::TestTempDir;

const TIMEOUT: Duration = Duration::from_secs(20);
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
struct HeadlessLoop;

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
}

struct Headless {
    app: Application,
    size: PhysicalSize<u32>,
    /// The folder's images, in the strip's order.
    paths: Vec<PathBuf>,
    /// While set, finished decodes wait in `held`, as if they were slow.
    hold_decodes: bool,
    /// The same for finished thumbnails.
    hold_thumbnails: bool,
    held: Vec<UserEvent>,
    /// The panels of the last pass.
    panels: Vec<gpu::BlurPanel>,
    _folder: TestTempDir,
}

impl Headless {
    /// Shows the first of `count` small images in a folder.
    fn open_folder(count: usize, toolbar: ToolbarMode) -> Self {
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
        let mut headless = Self {
            app: application(toolbar),
            size: SIZE,
            paths,
            hold_decodes: false,
            hold_thumbnails: false,
            held: Vec::new(),
            panels: Vec::new(),
            _folder: folder,
        };
        headless.app.select_path(headless.paths[0].clone(), None);
        headless.run_until("the first image and its folder", |headless| {
            headless.app.session.has_loaded_image() && headless.app.gallery.listing.is_some()
        });
        headless
    }

    /// What winit does between two waits: delivers events and lets the
    /// application idle. Then runs the UI pass that a window would show.
    fn step(&mut self) {
        while let Ok(event) = self.app.event_receiver.try_recv() {
            if self.hold_decodes && matches!(event, UserEvent::DecodeComplete(_))
                || self.hold_thumbnails && matches!(event, UserEvent::ThumbnailReady(_))
            {
                self.held.push(event);
            } else {
                self.app.handle_user_event(&HeadlessLoop, event);
            }
        }
        self.app.about_to_wait(&HeadlessLoop);
        let status = gpu::OutputStatus {
            hdr: false,
            detail: String::new(),
            problem: None,
        };
        let shown = &mut self.panels;
        let draw = |_: &mut Application, frame: Option<gpu::UiFrame>, panels, _| {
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
        self.app
            .window_event(&HeadlessLoop, WindowId::from_raw(1), event);
    }

    fn press_key(&mut self, code: KeyCode, repeat: bool) {
        self.event(WindowEvent::KeyboardInput {
            device_id: None,
            event: KeyEvent {
                physical_key: PhysicalKey::Code(code),
                logical_key: Key::Character("".into()),
                text: None,
                location: KeyLocation::Standard,
                state: ElementState::Pressed,
                repeat,
                text_with_all_modifiers: None,
                key_without_modifiers: Key::Character("".into()),
            },
            is_synthetic: false,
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

    fn shown(&self) -> &Path {
        self.app.session.current_path().expect("a shown image")
    }
}

/// The application as `run` builds it, but with a UI and no window.
fn application(toolbar: ToolbarMode) -> Application {
    let (sender, event_receiver) = mpsc::channel();
    let event_sender = UserEventSender {
        sender,
        proxy: HeadlessLoop.create_proxy(),
    };
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let decode_sender = event_sender.clone();
    let coordinator = DecodeCoordinator::spawn(limits, move |completion| {
        decode_sender.send(UserEvent::DecodeComplete(Box::new(completion)));
    })
    .unwrap();
    let animation = AnimationController::spawn(limits, |_| {}).unwrap();
    Application {
        animation,
        applied_cursor: None,
        cursor_hide_deadline: None,
        cursor_position: None,
        cursor_visibility: CursorVisibility::Visible,
        display_change_pending: Arc::new(AtomicBool::new(false)),
        startup_diagnostics: StartupDiagnosticsState::Finished,
        fatal_error: None,
        event_receiver,
        event_sender: event_sender.clone(),
        file_picker_state: FilePickerState::Closed,
        folder_position: None,
        navigation_position: None,
        fullscreen: FullscreenState::Windowed,
        gallery: GalleryState::spawn(event_sender).unwrap(),
        gpu: None,
        gpu_options: gpu::GpuOptions {
            output_mode: crate::cli::OutputMode::Sdr,
            background: BackgroundMode::Black,
            diagnostics: false,
            memory_limit_bytes: 0,
        },
        info_visible: false,
        is_dragging: false,
        last_drag_position: None,
        modifiers: ModifiersState::empty(),
        pending_drop: None,
        open_generation: 0,
        present_retry_deadline: None,
        present_timeout_retries: 0,
        pinch_fit_block: None,
        primary_click: PrimaryClickTracker::default(),
        session: ImageSession::new(mib_to_bytes(64), coordinator, Rendition::Sdr),
        title_hdr_surface: None,
        toolbar,
        ui: Some(UiRuntime::new(1.0)),
        ui_cursor: None,
        window: None,
    }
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
fn home_end_and_reload_do_nothing_without_an_image() {
    let mut app = application(ToolbarMode::Pinned);
    for action in [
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

    headless.app.handle_scale_factor_changed(&HeadlessLoop, 2.0);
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
