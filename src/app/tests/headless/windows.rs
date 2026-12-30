//! Several windows, which must not get in each other's way.

use super::clipboard::{IMAGE_PNG, gray_png, offer};
use super::*;

impl Application<'_> {
    /// Another window without a real one.
    pub(super) fn add_headless(&mut self) -> usize {
        make_headless(self.add_viewer().unwrap());
        self.viewers.len() - 1
    }

    pub(super) fn handle_events_until(&mut self, what: &str, done: impl Fn(&Self) -> bool) {
        let deadline = Instant::now() + TIMEOUT;
        while !done(self) {
            assert!(Instant::now() < deadline, "timed out waiting for {what}");
            self.proxy_wake_up(&HeadlessLoop);
            std::thread::sleep(Duration::from_millis(1));
        }
    }

    /// Lets a window show an image and start to delete it. The trash then waits for an
    /// outcome.
    fn start_delete(&mut self, index: usize, path: &Path) -> Sender<TrashResult> {
        let (trash, calls, outcomes) = fake_trash();
        self.viewers[index].trash = trash;
        self.viewers[index].select_path(path.to_path_buf(), None);
        self.handle_events_until("the image", |application| {
            application.viewers[index].session.current_path() == Some(path)
        });
        self.viewers[index].handle_keyboard_action(&HeadlessLoop, KeyboardAction::Delete);
        assert_eq!(calls.recv_timeout(TIMEOUT).unwrap(), path);
        outcomes
    }
}

#[test]
fn windows_share_nothing_but_the_cache_budget() {
    // One browses a selection with its strip open, and the other a folder of its own.
    let mut browsing = Headless::beside_folder(6, ToolbarMode::Pinned);
    let selected = [4, 1, 3].map(|index: usize| browsing.paths[index].clone());
    browsing.app.open_arguments(selected.to_vec());
    browsing.press_key(KeyCode::KeyG, false);
    browsing.settle(&selected[0]);
    let mut other = Headless::open_folder(3, ToolbarMode::Hidden);
    let shown = other.paths[0].clone();
    other.settle(&shown);

    // Neither the strip, the sidebar, the toolbar, the menu nor fullscreen is shared.
    assert!(!other.app.gallery.visible);
    browsing.press_key(KeyCode::KeyI, false);
    browsing.press_key(KeyCode::F11, false);
    browsing
        .app
        .open_context_menu(PhysicalPosition::new(300.0, 300.0));
    other.step();
    assert!(!other.app.info_visible);
    assert_eq!(other.app.fullscreen, FullscreenState::Windowed);
    assert!(other.app.context_menu.is_none());
    assert_eq!(other.app.toolbar, ToolbarMode::Hidden);
    assert_eq!(other.panels, []);
    browsing.app.close_context_menu();

    // A pasted image shows only where it was pasted, and ends no selection elsewhere.
    offer(&[(IMAGE_PNG, &gray_png(5))]);
    other
        .app
        .handle_keyboard_action(&HeadlessLoop, KeyboardAction::Paste);
    assert!(other.app.has_incoming_files());
    assert!(!browsing.app.has_incoming_files());
    other.deliver_fetch();
    other.finish_paste();
    let pasted = other.app.session.loaded_image().unwrap();
    assert_eq!(pasted.dimensions, (5, 2));
    assert_eq!(other.app.session.current_path(), None);
    browsing.step();
    assert_eq!(browsing.shown(), selected[0]);
    assert_eq!(browsing.listed(), selected);

    // Browsing goes on in the selection, and the pasted image stays.
    browsing.press_key(KeyCode::ArrowRight, false);
    browsing.settle(&selected[1]);
    assert_eq!(browsing.app.current_folder_position(), Some((2, 3)));
    other.step();
    assert_eq!(other.app.session.loaded_image().unwrap().dimensions, (5, 2));
    assert_eq!(other.app.session.current_path(), None);
}

#[test]
fn windows_divide_the_cache_budget_again_when_one_opens_or_closes() {
    let cli = cli(ToolbarMode::Auto);
    let mut application = application(&cli);
    let budgets = |application: &Application<'_>| -> Vec<u64> {
        let viewers = application.viewers.iter();
        viewers
            .map(|viewer| viewer.session.cache_budget() / BYTES_PER_MIB)
            .collect()
    };
    assert_eq!(budgets(&application), [64]);
    application.add_headless();
    assert_eq!(budgets(&application), [32, 32]);
    application.add_headless();
    application.add_headless();
    assert_eq!(budgets(&application), [16; 4]);
    application.remove_viewer(2);
    application.remove_viewer(0);
    assert_eq!(budgets(&application), [32, 32]);
    application.remove_viewer(1);
    assert_eq!(budgets(&application), [64]);
}

#[test]
fn keys_held_during_a_focus_change_open_and_close_no_window() {
    let mut headless = Headless::beside_folder(1, ToolbarMode::Auto);
    for key in [KeyCode::KeyN, KeyCode::KeyQ] {
        for (repeat, is_synthetic) in [(false, true), (true, false), (true, true)] {
            headless.key_event(key, repeat, is_synthetic);
            assert!(headless.app.window_request.is_none(), "{key:?}");
        }
    }
    headless.press_key(KeyCode::KeyN, false);
    assert!(matches!(
        headless.app.window_request,
        Some(WindowRequest::New)
    ));
    // Closing goes before opening, and an error before both.
    headless.press_key(KeyCode::KeyQ, false);
    headless.press_key(KeyCode::KeyN, false);
    assert!(matches!(
        headless.app.window_request,
        Some(WindowRequest::Close)
    ));
    headless.app.window_request = None;
    let error = std::io::Error::other("lost");
    headless.app.fail(RuntimeError::GpuBackgroundWork(error));
    headless.press_key(KeyCode::KeyQ, false);
    assert!(matches!(
        headless.app.window_request,
        Some(WindowRequest::Fail(_))
    ));
}

#[test]
fn a_window_closes_alone_and_its_error_shows_in_another() {
    let cli = cli(ToolbarMode::Auto);
    let mut application = application(&cli);
    application.add_headless();
    application.add_headless();

    // The open file picker belongs to its window, which stays until it is closed.
    application.viewers[1].file_picker_state = FilePickerState::Open;
    application.viewers[1].set_window_request(WindowRequest::Close);
    application.handle_window_requests(&HeadlessLoop);
    assert_eq!(application.viewers.len(), 3);
    application.viewers[1].file_picker_state = FilePickerState::Closed;
    application.viewers[1].set_window_request(WindowRequest::Close);
    application.handle_window_requests(&HeadlessLoop);
    assert_eq!(application.viewers.len(), 2);
    assert_eq!(application.viewers[1].session.take_notice(), None);

    let error = std::io::Error::other("lost");
    application.viewers[0].fail(RuntimeError::GpuBackgroundWork(error));
    application.handle_window_requests(&HeadlessLoop);
    assert_eq!(application.viewers.len(), 1);
    assert!(application.fatal_error.is_none());
    assert_eq!(
        application.viewers[0].session.take_notice(),
        Some(Notice::error(NEW_WINDOW_FAILURE))
    );
}

#[test]
fn closing_a_window_does_not_wait_for_its_deletion() {
    let folder = Headless::beside_folder(3, ToolbarMode::Auto);
    let cli = cli(ToolbarMode::Auto);
    let mut application = application(&cli);

    // While the trash is stuck, the window is gone and the other one goes on.
    application.add_headless();
    let outcomes = application.start_delete(1, &folder.paths[0]);
    let started = Instant::now();
    application.remove_viewer(1);
    assert!(started.elapsed() < TRASH_EXIT_TIMEOUT / 2);
    application.proxy_wake_up(&HeadlessLoop);
    assert_eq!(application.closed_window_deletions.len(), 1);

    // The other window tells what went wrong.
    let error = ::trash::into_unknown("no trash");
    outcomes.send(Err(error)).unwrap();
    application.handle_events_until("the failure", |application| {
        application.closed_window_deletions.is_empty()
    });
    assert_eq!(
        application.viewers[0].session.take_notice(),
        Some(Notice::error("Failed to move 000.ppm to the trash"))
    );
    assert!(folder.paths[0].exists());

    application.add_headless();
    let outcomes = application.start_delete(1, &folder.paths[1]);
    application.remove_viewer(1);
    outcomes.send(Ok(())).unwrap();
    application.handle_events_until("the deletion", |application| {
        application.closed_window_deletions.is_empty()
    });
    assert_eq!(application.viewers[0].session.take_notice(), None);
    assert!(!folder.paths[1].exists());

    // Only quitting waits, also for a window that is closed already.
    application.add_headless();
    let outcomes = application.start_delete(1, &folder.paths[2]);
    application.remove_viewer(1);
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(50));
        outcomes.send(Ok(())).unwrap();
    });
    application.shutdown(TIMEOUT);
    assert!(!folder.paths[2].exists());
}

#[test]
fn quitting_waits_for_the_stalled_deletions_of_all_windows_only_once() {
    let folder = Headless::beside_folder(3, ToolbarMode::Auto);
    let cli = cli(ToolbarMode::Auto);
    let mut application = application(&cli);
    application.add_headless();
    application.add_headless();
    // Kept, because the trash gives up when they are dropped.
    let stalled = [0, 1, 2].map(|index| application.start_delete(index, &folder.paths[index]));
    application.remove_viewer(2);
    let timeout = Duration::from_millis(400);
    let started = Instant::now();
    application.shutdown(timeout);
    let waited = started.elapsed();
    assert!(waited >= timeout, "{waited:?}");
    assert!(waited < 2 * timeout, "{waited:?}");
    drop(stalled);
}

#[test]
fn requested_data_reaches_the_window_that_asked_for_it() {
    let cli = cli(ToolbarMode::Auto);
    let mut application = application(&cli);
    application.add_headless();
    offer(&[(IMAGE_PNG, &gray_png(7))]);
    application.viewers[1].handle_keyboard_action(&HeadlessLoop, KeyboardAction::Paste);
    let (id, serial, data) = Headless::take_fetch();
    let received = |serial| WindowEvent::DataTransferReceived {
        id,
        serial,
        value: Arc::new(data.clone()),
    };

    // Winit names the window that had the focus, which is none of these here.
    let focused = WindowId::from_raw(1);
    let unknown = received(AsyncRequestSerial::get());
    assert!(application.recipient(focused, &unknown).is_none());
    application.window_event(&HeadlessLoop, focused, received(serial));
    application.handle_events_until("the pasted image", |application| {
        application.viewers[1].session.has_loaded_image()
    });
    assert!(!application.viewers[1].has_incoming_files());
    assert!(application.viewers[0].session.is_empty());
}
