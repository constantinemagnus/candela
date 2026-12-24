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
            if self.hold_decodes && matches!(event, UserEvent::DecodeComplete(_)) {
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

    /// Ends the slow decodes.
    fn release_decodes(&mut self) {
        self.hold_decodes = false;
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
    headless.release_decodes();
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
    headless.release_decodes();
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
