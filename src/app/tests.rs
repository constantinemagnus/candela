use super::*;

mod headless;

/// Only macOS sends these files, but opening them needs nothing of it.
mod finder {
    use super::headless::{HeadlessLoop, TIMEOUT, application, cli};
    use super::*;
    use crate::test_utils::{TestTempDir, fixture_path};

    fn status_messages(application: &Application<'_>) -> Vec<Option<String>> {
        let viewers = application.viewers.iter();
        viewers
            .map(|viewer| viewer.session.status_message())
            .collect()
    }

    #[test]
    fn files_use_the_empty_window_first_and_never_replace_an_image() {
        let cli = cli(ToolbarMode::Auto);
        let mut application = application(&cli);
        let jxl = fixture_path("jxl/ramp-pq-1000.jxl");
        let opening_jxl = Some("Opening ramp-pq-1000.jxl…".to_owned());

        application.open_finder_files(vec![PathBuf::from("notes.txt"), jxl.clone(), jxl.clone()]);
        assert_eq!(status_messages(&application), vec![opening_jxl.clone(); 2]);

        application.open_finder_files(vec![jxl]);
        assert_eq!(status_messages(&application), vec![opening_jxl; 3]);
    }

    /// Its name does not tell, so the empty window looks at the content.
    #[test]
    fn files_without_a_known_name_are_looked_at_in_one_window() {
        let cli = cli(ToolbarMode::Auto);
        let mut application = application(&cli);
        application.open_finder_files(vec![PathBuf::from("notes.txt"), PathBuf::from("image")]);
        assert_eq!(status_messages(&application), [None]);
        assert!(application.viewers[0].has_incoming_files());
        assert!(!application.viewers[0].can_take_file());
    }

    #[test]
    fn files_without_a_known_name_open_beside_known_ones() {
        let folder = TestTempDir::new("candela-finder");
        let file = |name: &str, bytes: &[u8]| {
            let path = folder.path().join(name);
            std::fs::write(&path, bytes).unwrap();
            path
        };
        let gif = b"GIF89a\x01\x00\x01\x00";
        let known = file("known.gif", gif);
        let unnamed = file("photo", gif);
        let misnamed = file("image.bin", gif);
        let notes = file("notes.txt", b"plain text file, not an image");
        let opening = |name: &str| Some(format!("Opening {name}…"));

        let cli = cli(ToolbarMode::Auto);
        let mut application = application(&cli);
        application.open_finder_files(vec![
            unnamed.clone(),
            notes.clone(),
            known.clone(),
            misnamed.clone(),
        ]);
        // The known one does not wait for the others.
        assert_eq!(status_messages(&application), [opening("known.gif")]);
        // Only the results of the probe, because the broken images would close their opens.
        let probed = application.probed_files.1.recv_timeout(TIMEOUT).unwrap();
        assert_eq!(probed.images, [unnamed.clone(), misnamed]);
        application.probed_files.0.send(probed).unwrap();
        application.proxy_wake_up(&HeadlessLoop);
        assert_eq!(application.viewers.len(), 3);

        // Files that are no images open no window, and nothing is said about them.
        let mut application = super::headless::application(&cli);
        application.open_finder_files(vec![known.clone(), notes]);
        let probed = application.probed_files.1.recv_timeout(TIMEOUT).unwrap();
        assert_eq!(probed.images, Vec::<PathBuf>::new());
        application.probed_files.0.send(probed).unwrap();
        application.proxy_wake_up(&HeadlessLoop);
        assert_eq!(application.viewers.len(), 1);

        // Both kinds share one limit.
        let mut application = super::headless::application(&cli);
        let mut paths = vec![known; MAX_FILES_PER_OPEN - 1];
        paths.extend(vec![unnamed; 3]);
        application.open_finder_files(paths);
        assert_eq!(application.viewers.len(), MAX_FILES_PER_OPEN - 1);
        let ProbedFiles { images, opened } =
            application.probed_files.1.recv_timeout(TIMEOUT).unwrap();
        application.open_in_windows(images, opened);
        assert_eq!(application.viewers.len(), MAX_FILES_PER_OPEN);
        let newest = application.viewers.last_mut().unwrap();
        assert_eq!(
            newest.session.take_notice(),
            Some(Notice::info("Opened the first 10 of 12 images"))
        );
    }

    #[test]
    fn an_open_file_picker_keeps_its_window() {
        let cli = cli(ToolbarMode::Auto);
        let mut application = application(&cli);
        application.viewers[0].file_picker_state = FilePickerState::Open;

        application.open_finder_files(vec![fixture_path("jxl/ramp-pq-1000.jxl")]);
        assert_eq!(application.viewers.len(), 2);
        assert!(application.viewers[0].session.is_empty());
    }

    #[test]
    fn a_failed_window_takes_no_file() {
        let cli = cli(ToolbarMode::Auto);
        let mut application = application(&cli);
        let failed = &mut application.viewers[0];
        failed.fail(RuntimeError::GpuBackgroundWork(std::io::Error::other("")));

        application.open_finder_files(vec![fixture_path("jxl/ramp-pq-1000.jxl")]);
        assert_eq!(application.viewers.len(), 2);
        assert!(application.viewers[0].session.is_empty());
    }

    #[test]
    fn a_large_selection_opens_only_the_first_files() {
        let cli = cli(ToolbarMode::Auto);
        let mut application = application(&cli);
        let paths = vec![fixture_path("jxl/ramp-pq-1000.jxl"); MAX_FILES_PER_OPEN + 2];

        application.open_finder_files(paths);
        assert_eq!(application.viewers.len(), MAX_FILES_PER_OPEN);
        let newest = application.viewers.last_mut().unwrap();
        assert!(newest.session.take_notice().is_some());
    }
}

#[test]
#[cfg(target_os = "linux")]
fn wayland_display_is_accepted() {
    assert!(has_wayland_endpoint(Some(OsStr::new("wayland-0")), None));
}

#[test]
#[cfg(target_os = "linux")]
fn inherited_wayland_socket_is_accepted() {
    assert!(has_wayland_endpoint(None, Some(OsStr::new("3"))));
}

#[test]
#[cfg(target_os = "linux")]
fn missing_or_empty_wayland_endpoints_are_rejected() {
    assert!(!has_wayland_endpoint(None, None));
    assert!(!has_wayland_endpoint(Some(OsStr::new("")), None));
}

#[test]
fn fullscreen_cursor_hides_after_inactivity() {
    let now = Instant::now();
    assert_eq!(
        fullscreen_cursor_hide_deadline(FullscreenState::Fullscreen, false, now),
        Some(now + FULLSCREEN_CURSOR_HIDE_DELAY)
    );
}

#[test]
fn cursor_timeout_is_disabled_while_windowed_or_dragging() {
    let now = Instant::now();
    assert_eq!(
        fullscreen_cursor_hide_deadline(FullscreenState::Windowed, false, now),
        None
    );
    assert_eq!(
        fullscreen_cursor_hide_deadline(FullscreenState::Fullscreen, true, now),
        None
    );
}

#[test]
fn event_loop_uses_earliest_pending_deadline() {
    let now = Instant::now();
    let prefetch = now + Duration::from_millis(250);
    let cursor = now + FULLSCREEN_CURSOR_HIDE_DELAY;
    let ui = now + Duration::from_millis(8);
    assert_eq!(
        next_wake_deadline(Some(prefetch), Some(cursor), Some(ui)),
        Some(ui)
    );
    assert_eq!(
        next_wake_deadline(Some(prefetch), Some(cursor), None),
        Some(prefetch)
    );
    assert_eq!(next_wake_deadline(None, Some(cursor), None), Some(cursor));
    assert_eq!(next_wake_deadline(None, None, None), None);
}

#[test]
fn dropped_file_waits_for_both_drop_confirmation_and_transfer_data() {
    let mut pending = PendingDrop {
        id: DataTransferId::from_raw(1),
        fetch_serial: AsyncRequestSerial::get(),
        dropped: false,
        data: Some(PendingDropData::Paths(vec![PathBuf::from("image.jxl")])),
    };
    assert!(pending.take_ready_data().is_none());
    pending.dropped = true;
    assert!(matches!(
        pending.take_ready_data(),
        Some(PendingDropData::Paths(paths)) if paths == [Path::new("image.jxl")]
    ));

    let mut pending = PendingDrop {
        id: DataTransferId::from_raw(2),
        fetch_serial: AsyncRequestSerial::get(),
        dropped: true,
        data: None,
    };
    assert!(pending.take_ready_data().is_none());
    pending.data = Some(PendingDropData::Paths(Vec::new()));
    assert!(matches!(
        pending.take_ready_data(),
        Some(PendingDropData::Paths(paths)) if paths.is_empty()
    ));
}

#[test]
fn clicking_the_shown_tile_matters_only_while_another_image_opens() {
    use FolderDirection::{Next, Previous};
    for opening in [false, true] {
        assert_eq!(tile_direction(Some(5), 4, opening), Some(Previous));
        assert_eq!(tile_direction(Some(5), 6, opening), Some(Next));
        assert_eq!(tile_direction(None, 0, opening), Some(Next));
    }
    assert_eq!(tile_direction(Some(5), 5, false), None);
    assert!(tile_direction(Some(5), 5, true).is_some());
}

#[test]
fn toggling_the_strip_brings_back_a_hidden_toolbar() {
    use ToolbarMode::{Auto, Hidden, Pinned};
    for mode in [Auto, Pinned] {
        assert_eq!(toggled_gallery(false, mode), (true, mode));
        assert_eq!(toggled_gallery(true, mode), (false, mode));
    }
    // An open strip hides with the toolbar, so it is shown again, not closed.
    assert_eq!(toggled_gallery(false, Hidden), (true, Auto));
    assert_eq!(toggled_gallery(true, Hidden), (true, Auto));
}

#[test]
fn surface_timeout_retry_delay_backs_off_within_bounds() {
    assert_eq!(surface_timeout_retry_delay(0), Duration::from_millis(16));
    assert_eq!(surface_timeout_retry_delay(1), Duration::from_millis(32));
    assert_eq!(surface_timeout_retry_delay(2), Duration::from_millis(64));
    assert_eq!(surface_timeout_retry_delay(3), Duration::from_millis(128));
    assert_eq!(
        surface_timeout_retry_delay(4),
        MAX_SURFACE_TIMEOUT_RETRY_DELAY
    );
    assert_eq!(
        surface_timeout_retry_delay(99),
        MAX_SURFACE_TIMEOUT_RETRY_DELAY
    );
}
