use super::*;

mod headless;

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
        data: PendingDropData::Paths(vec![PathBuf::from("image.jxl")]),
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
        data: PendingDropData::Awaiting,
    };
    assert!(pending.take_ready_data().is_none());
    pending.data = PendingDropData::Paths(Vec::new());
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
