//! Opening and closing the context menu with winit events, and what its items
//! do.

use std::sync::atomic::AtomicUsize;

use winit::data_transfer::SendData;
use winit::event::PointerKind;

use super::clipboard::{IMAGE_PNG, copied_anything, gray_png, offer, take_copied};
use super::*;
use crate::app::context_menu::keyboard_action as menu_keyboard_action;
use crate::ui::context_menu::MenuAction;

/// Clear of every panel, with room for the menu and a submenu on the right.
const CANVAS: PhysicalPosition<f64> = PhysicalPosition::new(200.0, 150.0);
/// Also clear of the menu that was opened at `CANVAS`.
const ELSEWHERE: PhysicalPosition<f64> = PhysicalPosition::new(20.0, 400.0);

#[derive(Debug, Default)]
struct WakeUps(AtomicUsize);

impl EventLoopProxyProvider for WakeUps {
    fn wake_up(&self) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

impl Headless {
    fn button(&mut self, button: MouseButton, state: ElementState, at: PhysicalPosition<f64>) {
        self.event(WindowEvent::PointerButton {
            device_id: None,
            state,
            position: at,
            primary: true,
            button: ButtonSource::Mouse(button),
            is_macos_activation_click: false,
        });
    }

    /// Clicks without a UI pass in between or after it.
    fn click(&mut self, button: MouseButton, at: PhysicalPosition<f64>) {
        self.move_pointer(at);
        self.button(button, ElementState::Pressed, at);
        self.button(button, ElementState::Released, at);
    }

    fn menu_is_open(&self) -> bool {
        self.app.context_menu.is_some()
    }

    fn open_menu(&mut self, at: PhysicalPosition<f64>) {
        self.step();
        self.click(MouseButton::Right, at);
        assert!(self.menu_is_open(), "{at:?}");
        self.step();
    }

    /// Moves the pointer to an item, through its submenu. Returns where it is.
    fn point_at(&mut self, action: MenuAction) -> PhysicalPosition<f64> {
        let physical = |at: egui::Pos2| PhysicalPosition::new(f64::from(at.x), f64::from(at.y));
        let opener = self.app.context_menu.as_ref().unwrap().opener(action);
        if let Some(opener) = opener {
            self.move_pointer(physical(opener));
            self.step();
        }
        let item = self.app.context_menu.as_ref().unwrap().item(action);
        let item = physical(item.expect("an open submenu"));
        self.move_pointer(item);
        self.step();
        item
    }

    /// Opens the menu and clicks an item, up to the UI pass that sees it.
    fn choose(&mut self, action: MenuAction) {
        self.open_menu(CANVAS);
        let item = self.point_at(action);
        self.click(MouseButton::Left, item);
        self.step();
    }

    fn count_wake_ups(&mut self) -> Arc<WakeUps> {
        let wake_ups = Arc::new(WakeUps::default());
        self.app.event_sender.proxy = EventLoopProxy::new(Arc::clone(&wake_ups) as _);
        wake_ups
    }
}

fn with_menu(count: usize) -> Headless {
    let mut headless = Headless::open_folder(count, ToolbarMode::Hidden);
    let first = headless.paths[0].clone();
    headless.settle(&first);
    headless.open_menu(CANVAS);
    headless
}

fn middle(panel: &gpu::BlurPanel) -> PhysicalPosition<f64> {
    PhysicalPosition::new(
        f64::from(f32::midpoint(panel.left, panel.right)),
        f64::from(f32::midpoint(panel.top, panel.bottom)),
    )
}

#[test]
fn a_right_click_opens_the_menu_only_on_the_canvas() {
    let mut headless = Headless::open_folder(8, ToolbarMode::Pinned);
    headless.press_key(KeyCode::KeyG, false);
    headless.press_key(KeyCode::KeyI, false);
    headless.run_until("the strip", Headless::strip_shows);
    let tile = {
        // The sidebar is the first panel here.
        let bar = headless.panels[1];
        PhysicalPosition::new(f64::from(bar.left + 50.0), f64::from(bar.top + 30.0))
    };
    let toolbar = PhysicalPosition::new(tile.x, f64::from(headless.panels[1].bottom - 20.0));
    let over_ui = [middle(&headless.panels[0]), tile, toolbar];
    for at in over_ui {
        headless.click(MouseButton::Right, at);
        assert!(!headless.menu_is_open(), "{at:?}");
        headless.step();
    }
    // Other buttons do not open it either.
    for button in [MouseButton::Middle, MouseButton::Back] {
        headless.click(button, CANVAS);
        assert!(!headless.menu_is_open(), "{button:?}");
    }
    assert_eq!(headless.panels.len(), 2);
    headless.open_menu(CANVAS);
    assert_eq!(headless.panels.len(), 3);
    let menu = headless.panels[2];
    assert_eq!((menu.left, menu.top), (200.0, 150.0));

    // Elsewhere on the canvas, it opens there instead. Over a panel it closes.
    headless.open_menu(ELSEWHERE);
    assert_eq!(headless.panels.len(), 3);
    assert_eq!(
        (headless.panels[2].left, headless.panels[2].top),
        (20.0, 400.0)
    );
    for at in over_ui {
        headless.open_menu(CANVAS);
        headless.click(MouseButton::Right, at);
        assert!(!headless.menu_is_open(), "{at:?}");
        headless.step();
        assert_eq!(headless.panels.len(), 2);
    }
    // On the menu, the secondary button does nothing.
    headless.open_menu(CANVAS);
    let item = headless.point_at(MenuAction::Reload);
    headless.click(MouseButton::Right, item);
    headless.step();
    assert!(headless.menu_is_open());
    assert_eq!(headless.app.queued_menu_action, None);
}

#[test]
fn a_right_click_during_a_drag_opens_nothing() {
    let mut headless = Headless::open_folder(1, ToolbarMode::Hidden);
    headless.move_pointer(CANVAS);
    headless.button(MouseButton::Left, ElementState::Pressed, CANVAS);
    headless.click(MouseButton::Right, CANVAS);
    assert!(!headless.menu_is_open());
    assert!(headless.app.is_dragging);
}

#[test]
fn the_whole_welcome_screen_opens_the_menu() {
    let mut headless = Headless::open_folder(1, ToolbarMode::Pinned);
    headless.app.close_image();
    headless.step();
    // Beside the logo, on it and on the button below it.
    for (x, y) in [(200.0, 150.0), (600.0, 350.0), (600.0, 510.0)] {
        headless.open_menu(PhysicalPosition::new(x, y));
        assert_eq!(headless.panels.len(), 1);
        headless.press_key(KeyCode::Escape, false);
        headless.step();
        assert_eq!(headless.panels, []);
    }
    // The diagnostics pattern shows no UI.
    headless.app.gpu_options.diagnostics = true;
    headless.click(MouseButton::Right, CANVAS);
    assert!(!headless.menu_is_open());
}

#[test]
fn a_dismissing_click_does_nothing_else() {
    let mut headless = Headless::open_folder(8, ToolbarMode::Pinned);
    headless.press_key(KeyCode::KeyG, false);
    headless.run_until("the strip", Headless::strip_shows);
    let opened = headless.app.open_generation;
    let tile = headless.tile(3);
    // A click just before the menu opened does not count for a double click.
    headless.click(MouseButton::Left, ELSEWHERE);
    for has_pass in [false, true] {
        for at in [ELSEWHERE, tile] {
            headless.click(MouseButton::Right, CANVAS);
            if has_pass {
                headless.step();
            }
            headless.move_pointer(at);
            headless.button(MouseButton::Left, ElementState::Pressed, at);
            assert!(!headless.menu_is_open());
            assert!(!headless.app.is_dragging);
            headless.move_pointer(PhysicalPosition::new(at.x + 50.0, at.y));
            assert_eq!(headless.app.last_drag_position, None);
            headless.move_pointer(at);
            headless.button(MouseButton::Left, ElementState::Released, at);
            // The next click is the first one that counts.
            if at == ELSEWHERE {
                headless.click(MouseButton::Left, at);
                assert_eq!(headless.app.fullscreen, FullscreenState::Windowed);
            }
            headless.step();
            headless.step();
            assert!(!headless.app.session.is_opening());
            assert_eq!(headless.app.open_generation, opened);
        }
    }
    // Two clicks without a menu do count, and a drag starts again.
    headless.click(MouseButton::Left, ELSEWHERE);
    headless.click(MouseButton::Left, ELSEWHERE);
    assert_eq!(headless.app.fullscreen, FullscreenState::Fullscreen);
    headless.button(MouseButton::Left, ElementState::Pressed, ELSEWHERE);
    assert!(headless.app.is_dragging);
}

#[test]
fn escape_closes_the_menu_before_it_leaves_fullscreen() {
    let mut headless = with_menu(1);
    headless.app.fullscreen = FullscreenState::Fullscreen;
    headless.press_key(KeyCode::Escape, false);
    assert!(!headless.menu_is_open());
    assert_eq!(headless.app.fullscreen, FullscreenState::Fullscreen);
    // Holding the key does not leave it either.
    headless.press_key(KeyCode::Escape, true);
    headless.release_key(KeyCode::Escape);
    assert_eq!(headless.app.fullscreen, FullscreenState::Fullscreen);
    headless.step();
    assert_eq!(headless.panels, []);
    headless.press_key(KeyCode::Escape, false);
    assert_eq!(headless.app.fullscreen, FullscreenState::Windowed);
}

fn wheel(delta: MouseScrollDelta) -> WindowEvent {
    WindowEvent::MouseWheel {
        device_id: None,
        delta,
        phase: TouchPhase::Moved,
        source: ScrollSource::Wheel,
    }
}

fn pinch(delta: f64) -> WindowEvent {
    WindowEvent::PinchGesture {
        device_id: None,
        delta,
        phase: TouchPhase::Moved,
    }
}

fn pan(x: f32) -> WindowEvent {
    WindowEvent::PanGesture {
        device_id: None,
        delta: PhysicalPosition::new(x, 0.0),
        phase: TouchPhase::Moved,
    }
}

#[test]
fn whatever_changes_the_view_or_the_window_closes_the_menu() {
    type Change = fn(&mut Headless);
    let changes: [(&str, Change); 11] = [
        ("focus loss", |headless| {
            headless.event(WindowEvent::Focused(false));
        }),
        ("a resize", |headless| headless.resize(900, 700)),
        ("the wheel", |headless| {
            headless.event(wheel(MouseScrollDelta::LineDelta(0.0, 1.0)));
        }),
        ("a touchpad", |headless| {
            let delta = PhysicalPosition::new(0.0, 3.0);
            headless.event(wheel(MouseScrollDelta::PixelDelta(delta)));
        }),
        ("a pinch", |headless| headless.event(pinch(0.1))),
        ("a pan", |headless| headless.event(pan(4.0))),
        ("a shortcut", |headless| {
            headless.press_key(KeyCode::KeyI, false);
            assert!(headless.app.info_visible);
        }),
        ("another image", |headless| headless.show(1)),
        ("a reload", |headless| {
            let path = headless.app.session.reload().unwrap();
            headless.settle(&path);
        }),
        ("a pasted image", Headless::show_pasted),
        ("no image", |headless| headless.app.close_image()),
    ];
    for (name, change) in changes {
        let mut headless = with_menu(3);
        headless.move_pointer(ELSEWHERE);
        change(&mut headless);
        assert!(!headless.menu_is_open(), "{name}");
    }
}

#[test]
fn everything_else_leaves_the_menu_open() {
    let mut headless = with_menu(3);
    let menu = headless.panels[0];
    headless.move_pointer(ELSEWHERE);
    for event in [
        WindowEvent::Focused(true),
        WindowEvent::ModifiersChanged(ModifiersState::CONTROL.into()),
        WindowEvent::ModifiersChanged(ModifiersState::empty().into()),
        // Fingers that are put on a touchpad.
        wheel(MouseScrollDelta::LineDelta(0.0, 0.0)),
        wheel(MouseScrollDelta::PixelDelta(PhysicalPosition::new(
            0.0, 0.0,
        ))),
        pinch(0.0),
        pan(0.0),
        WindowEvent::PointerLeft {
            device_id: None,
            position: None,
            primary: true,
            kind: PointerKind::Mouse,
        },
    ] {
        let name = format!("{event:?}");
        headless.event(event);
        headless.step();
        assert!(headless.menu_is_open(), "{name}");
    }
    // A key without a function, and the release of any key.
    headless.press_key(KeyCode::KeyZ, false);
    headless.release_key(KeyCode::Escape);
    headless.move_pointer(middle(&menu));
    headless.event(wheel(MouseScrollDelta::LineDelta(0.0, 1.0)));
    headless.event(pinch(0.1));
    headless.step();
    assert!(headless.menu_is_open());
    assert_eq!(headless.panels[0], menu);
}

#[test]
fn the_cursor_stays_in_fullscreen_while_the_menu_is_open() {
    let mut headless = with_menu(1);
    headless.app.fullscreen = FullscreenState::Fullscreen;
    headless.move_pointer(ELSEWHERE);
    headless.step();
    let later = Instant::now() + FULLSCREEN_CURSOR_HIDE_DELAY;
    headless.app.hide_fullscreen_cursor_if_due(later);
    assert_eq!(headless.app.cursor_visibility, CursorVisibility::Visible);
    headless.press_key(KeyCode::Escape, false);
    headless.move_pointer(ELSEWHERE);
    headless.step();
    let later = Instant::now() + FULLSCREEN_CURSOR_HIDE_DELAY;
    headless.app.hide_fullscreen_cursor_if_due(later);
    assert_eq!(headless.app.cursor_visibility, CursorVisibility::Hidden);
}

#[test]
fn items_that_do_not_apply_are_disabled() {
    use MenuAction::{
        CloseWindow, CopyImage, CopyPath, Fullscreen, MoveToTrash, NewWindow, Paste, Reload, Reveal,
    };
    const VIEW: [MenuAction; 5] = [
        MenuAction::FitToWindow,
        MenuAction::ActualSize,
        MenuAction::RotateRight,
        MenuAction::RotateLeft,
        MenuAction::ResetView,
    ];
    let enabled = |headless: &Headless| {
        let disabled = headless.app.disabled_menu_actions();
        let mut actions = MenuAction::ALL.to_vec();
        actions.retain(|action| !disabled.contains(action));
        actions
    };
    let mut headless = with_menu(3);
    assert_eq!(enabled(&headless), MenuAction::ALL);

    // Like the Delete key while another image is being opened.
    headless.hold_decodes = true;
    headless.app.select_path(headless.paths[2].clone(), None);
    let disabled = headless.app.disabled_menu_actions();
    assert_eq!(disabled, [MoveToTrash]);
    headless.release_held();

    headless.show_pasted();
    headless.open_menu(CANVAS);
    let pasted: Vec<_> = [CopyImage, Paste]
        .into_iter()
        .chain(VIEW)
        .chain([Fullscreen, NewWindow, CloseWindow])
        .collect();
    assert_eq!(enabled(&headless), pasted);

    headless.app.close_image();
    headless.open_menu(CANVAS);
    assert_eq!(
        enabled(&headless),
        [Paste, Fullscreen, NewWindow, CloseWindow]
    );

    // A click on a disabled item neither acts nor closes the menu.
    for action in [CopyImage, CopyPath, Reload, Reveal, MoveToTrash] {
        let item = headless.point_at(action);
        headless.click(MouseButton::Left, item);
        headless.step();
        assert!(headless.menu_is_open(), "{action:?}");
        assert_eq!(headless.app.queued_menu_action, None, "{action:?}");
    }
    // The menu of the welcome screen starts from a file that did not open.
    std::fs::write(&headless.paths[1], b"broken").unwrap();
    headless.app.select_path(headless.paths[1].clone(), None);
    headless.run_until("the failure", |headless| !headless.app.session.is_opening());
    assert!(enabled(&headless).contains(&MenuAction::Next));
    // Nothing is worked out for a closed menu.
    headless.app.close_context_menu();
    assert_eq!(headless.app.disabled_menu_actions(), []);
}

#[test]
fn every_item_does_what_its_shortcut_says() {
    let mut headless = Headless::open_folder(3, ToolbarMode::Hidden);
    let first = headless.paths[0].clone();
    headless.settle(&first);
    for action in MenuAction::ALL {
        headless.choose(action);
        assert!(!headless.menu_is_open(), "{action:?}");
        let queued = headless.app.queued_menu_action.take();
        assert_eq!(queued, Some(menu_keyboard_action(action)));

        let mut modifiers = ModifiersState::empty();
        let mut code = None;
        for part in action.shortcut(false).split('+') {
            code = Some(match part {
                "Ctrl" => {
                    modifiers |= primary_modifier();
                    continue;
                }
                "Shift" => {
                    modifiers |= ModifiersState::SHIFT;
                    continue;
                }
                "C" => KeyCode::KeyC,
                "F" => KeyCode::KeyF,
                "N" => KeyCode::KeyN,
                "O" => KeyCode::KeyO,
                "Q" => KeyCode::KeyQ,
                "R" => KeyCode::KeyR,
                "V" => KeyCode::KeyV,
                "1" => KeyCode::Digit1,
                "←" => KeyCode::ArrowLeft,
                "→" => KeyCode::ArrowRight,
                "Home" => KeyCode::Home,
                "End" => KeyCode::End,
                "Del" => KeyCode::Delete,
                "F5" => KeyCode::F5,
                "F11" => KeyCode::F11,
                _ => panic!("{part}"),
            });
        }
        let key = PhysicalKey::Code(code.unwrap());
        let shortcut = keyboard_action(key, modifiers, FullscreenState::Windowed);
        assert_eq!(shortcut, queued, "{action:?}");

        // On macOS it is the same with the symbols of the modifiers, except
        // that it shows Cmd+Backspace, which deletes there as well.
        let expected = action
            .shortcut(false)
            .replace("Ctrl+Shift+", "⇧⌘")
            .replace("Ctrl+", "⌘")
            .replace("Shift+", "⇧")
            .replace("Del", "⌘⌫");
        assert_eq!(action.shortcut(true), expected);
    }
}

#[test]
fn the_items_act_on_the_shown_file() {
    let mut headless = Headless::open_folder(4, ToolbarMode::Hidden);
    let settle = |headless: &mut Headless, index: usize| {
        let path = headless.paths[index].clone();
        headless.settle(&path);
    };
    settle(&mut headless, 0);
    for (action, index) in [
        (MenuAction::Next, 1),
        (MenuAction::Last, 3),
        (MenuAction::Previous, 2),
        (MenuAction::First, 0),
    ] {
        headless.choose(action);
        headless.step();
        settle(&mut headless, index);
    }

    let opened = headless.app.open_generation;
    headless.choose(MenuAction::Reload);
    headless.step();
    assert_eq!(headless.app.open_generation, opened + 1);
    settle(&mut headless, 0);

    let (revealer, calls, outcomes) = fake_revealer();
    headless.app.revealer = revealer;
    headless.choose(MenuAction::Reveal);
    headless.step();
    assert_eq!(calls.recv_timeout(TIMEOUT).unwrap(), headless.paths[0]);
    outcomes.send(Ok(())).unwrap();
    headless.finish_reveal();

    headless.choose(MenuAction::Fullscreen);
    headless.step();
    assert_eq!(headless.app.fullscreen, FullscreenState::Fullscreen);

    headless.choose(MenuAction::MoveToTrash);
    headless.step();
    let deleted = headless.trash_calls.recv_timeout(TIMEOUT).unwrap();
    assert_eq!(deleted, headless.paths[0]);
    headless.finish_delete(Ok(()));
    settle(&mut headless, 1);
}

#[test]
fn the_window_items_work_with_and_without_an_image() {
    type Show = fn(&mut Headless);
    let states: [(&str, Show); 3] = [
        ("a file", |_| {}),
        ("a pasted image", Headless::show_pasted),
        ("the welcome screen", |headless| headless.app.close_image()),
    ];
    for (name, show) in states {
        let mut headless = Headless::open_folder(1, ToolbarMode::Hidden);
        let path = headless.paths[0].clone();
        headless.settle(&path);
        show(&mut headless);
        let shown = headless.app.session.current_path().map(Path::to_path_buf);
        let has_image = headless.app.session.has_loaded_image();
        let wake_ups = headless.count_wake_ups();
        for action in [MenuAction::NewWindow, MenuAction::CloseWindow] {
            let count = wake_ups.0.load(Ordering::Relaxed);
            headless.choose(action);
            assert!(headless.app.window_request.is_none(), "{name}: {action:?}");
            // The application handles requests before it runs the item, so the wake-up
            // must bring it back.
            assert_eq!(wake_ups.0.load(Ordering::Relaxed), count + 1);
            headless.app.run_due_work(&HeadlessLoop);
            let request = headless.app.window_request.take();
            let is_expected = match action {
                MenuAction::NewWindow => matches!(request, Some(WindowRequest::New)),
                _ => matches!(request, Some(WindowRequest::Close)),
            };
            assert!(is_expected, "{name}: {action:?} asked for {request:?}");
            // This window keeps what it shows until the application closes it.
            assert_eq!(headless.app.session.current_path(), shown.as_deref());
            assert_eq!(headless.app.session.has_loaded_image(), has_image);
        }
    }
}

#[test]
fn closing_a_window_from_its_menu_leaves_the_others() {
    let cli = cli(ToolbarMode::Auto);
    let mut application = application(&cli);
    application.add_headless();
    application.viewers[0].info_visible = true;
    let closed = &mut application.viewers[1];
    closed.open_context_menu(CANVAS);
    closed.queue_menu_action(MenuAction::CloseWindow);
    // What winit does after the wake-up.
    application.proxy_wake_up(&HeadlessLoop);
    application.handle_window_requests(&HeadlessLoop);
    assert_eq!(application.viewers.len(), 1);
    assert!(application.viewers[0].info_visible);
}

#[test]
fn the_clipboard_items_reach_the_clipboard() {
    let mut headless = Headless::open_folder(2, ToolbarMode::Hidden);
    let first = headless.paths[0].clone();
    headless.settle(&first);
    headless.choose(MenuAction::CopyPath);
    assert!(!copied_anything());
    headless.app.run_due_work(&HeadlessLoop);
    assert!(matches!(
        &take_copied()[..],
        [(TypeHint::Plaintext, SendData::String(text))] if *text == first.to_str().unwrap()
    ));

    headless.choose(MenuAction::CopyImage);
    headless.app.run_due_work(&HeadlessLoop);
    headless.handle_until(|_| copied_anything());
    assert!(matches!(&take_copied()[0].1, SendData::Uris(uris) if uris.len() == 1));

    // Also from the welcome screen.
    headless.app.close_image();
    offer(&[(IMAGE_PNG, &gray_png(5))]);
    headless.choose(MenuAction::Paste);
    headless.app.run_due_work(&HeadlessLoop);
    headless.deliver_fetch();
    headless.finish_paste();
    let image = headless.app.session.loaded_image().unwrap();
    assert_eq!(image.dimensions, (5, 2));
    assert_eq!(headless.app.session.current_path(), None);
}

#[test]
fn a_clicked_item_wakes_the_event_loop() {
    let mut headless = with_menu(1);
    let wake_ups = headless.count_wake_ups();
    let count = || wake_ups.0.load(Ordering::Relaxed);
    let item = headless.point_at(MenuAction::Paste);
    headless.click(MouseButton::Left, item);
    assert_eq!(count(), 0);
    // The pass that sees the click, as in a redraw. It has no event loop.
    headless.step();
    assert_eq!(count(), 1);
    assert_eq!(headless.app.queued_menu_action, Some(KeyboardAction::Paste));
    // Then winit comes back without other input. The clipboard is empty, and
    // the toast about that needs yet another round.
    headless.app.run_due_work(&HeadlessLoop);
    assert_eq!(headless.app.queued_menu_action, None);
    assert!(headless.app.ui.as_ref().unwrap().is_due(Instant::now()));
    headless.step();
    assert_eq!(headless.panels.len(), 1, "the toast");
    // Repeated passes do not act again.
    headless.step();
    assert_eq!(headless.app.queued_menu_action, None);
}

#[test]
fn a_clicked_item_never_acts_on_another_image() {
    let mut headless = Headless::open_folder(3, ToolbarMode::Hidden);
    let paths = headless.paths.clone();
    headless.settle(&paths[0]);
    // Another image is ready when a pass sees the click. The wake-up runs the
    // item first.
    headless.hold_decodes = true;
    headless.press_key(KeyCode::F5, false);
    headless.app.select_path(paths[2].clone(), None);
    headless.run_until("the decode", |headless| {
        headless
            .held
            .iter()
            .any(|event| matches!(event, UserEvent::DecodeComplete(done) if done.path == paths[2]))
    });
    headless.choose(MenuAction::CopyPath);
    for event in headless.held.drain(..) {
        headless.app.event_sender.send(event);
    }
    headless.app.handle_user_events(&HeadlessLoop);
    assert_eq!(headless.shown(), paths[2]);
    assert!(matches!(
        &take_copied()[0].1,
        SendData::String(text) if *text == paths[0].to_str().unwrap()
    ));
    headless.hold_decodes = false;
    headless.settle(&paths[2]);

    // An image that is shown in any other way drops the item.
    headless.choose(MenuAction::MoveToTrash);
    assert!(headless.app.queued_menu_action.is_some());
    let neighbor = headless.paths[1].clone();
    headless
        .app
        .select_path(neighbor.clone(), Some(FolderDirection::Next));
    assert_eq!(headless.shown(), neighbor, "a preloaded image");
    headless.step();
    assert!(!headless.app.trash.is_busy());

    // The same with a click that no pass has seen yet.
    headless.app.select_path(paths[0].clone(), None);
    headless.settle(&paths[0]);
    headless.open_menu(CANVAS);
    let item = headless.point_at(MenuAction::MoveToTrash);
    headless.click(MouseButton::Left, item);
    headless
        .app
        .select_path(paths[1].clone(), Some(FolderDirection::Next));
    headless.settle(&paths[1]);
    headless.step();
    assert!(!headless.app.trash.is_busy());
}

/// Winit may deliver several events before a UI pass, as on Wayland.
#[test]
fn events_before_one_pass_act_where_each_of_them_happened() {
    let mut headless = with_menu(1);
    let place = |headless: &Headless, action| {
        let menu = headless.app.context_menu.as_ref().unwrap();
        let at = menu.item(action).unwrap();
        PhysicalPosition::new(f64::from(at.x), f64::from(at.y))
    };
    let reveal = place(&headless, MenuAction::Reveal);
    let trash = place(&headless, MenuAction::MoveToTrash);

    // A press outside closes the menu, whatever the pointer does next.
    headless.move_pointer(ELSEWHERE);
    headless.button(MouseButton::Left, ElementState::Pressed, ELSEWHERE);
    headless.move_pointer(trash);
    headless.button(MouseButton::Left, ElementState::Released, trash);
    headless.step();
    assert!(!headless.menu_is_open());
    assert_eq!(headless.app.queued_menu_action, None);

    // The menu opens and moves to where the button went down.
    for at in [CANVAS, ELSEWHERE, CANVAS] {
        headless.move_pointer(at);
        headless.button(MouseButton::Right, ElementState::Pressed, at);
        headless.move_pointer(PhysicalPosition::new(700.0, 600.0));
        let released = PhysicalPosition::new(700.0, 600.0);
        headless.button(MouseButton::Right, ElementState::Released, released);
        headless.step();
        let menu = headless.panels[0];
        assert_eq!((f64::from(menu.left), f64::from(menu.top)), (at.x, at.y));
    }

    // Down on one item and up on another runs neither, and the menu stays.
    headless.move_pointer(reveal);
    headless.button(MouseButton::Left, ElementState::Pressed, reveal);
    headless.move_pointer(trash);
    headless.button(MouseButton::Left, ElementState::Released, trash);
    headless.step();
    assert!(headless.menu_is_open());
    assert_eq!(headless.app.queued_menu_action, None);

    headless.click(MouseButton::Left, reveal);
    headless.move_pointer(trash);
    headless.step();
    assert!(!headless.menu_is_open());
    assert_eq!(
        headless.app.queued_menu_action,
        Some(KeyboardAction::RevealInFileManager)
    );
}
