use std::time::{Duration, Instant};

use winit::cursor::CursorIcon;
use winit::dpi::PhysicalPosition;
use winit::keyboard::{KeyCode, ModifiersState, PhysicalKey};

pub(super) fn keyboard_action(
    key: PhysicalKey,
    modifiers: ModifiersState,
    fullscreen: FullscreenState,
) -> Option<KeyboardAction> {
    // Extra modifiers must not turn Shift+O into Open.
    if modifiers.shift_key() && key == PhysicalKey::Code(KeyCode::KeyO) {
        return (modifiers == ModifiersState::SHIFT).then_some(KeyboardAction::RevealInFileManager);
    }

    if let Some(action) = clipboard_action(key, modifiers, cfg!(target_os = "macos")) {
        return Some(action);
    }
    if let Some(action) = delete_action(key, modifiers, cfg!(target_os = "macos")) {
        return Some(action);
    }

    let plain = !(modifiers.control_key() || modifiers.alt_key() || modifiers.meta_key());

    match key {
        PhysicalKey::Code(KeyCode::Home) if plain => Some(KeyboardAction::FirstImage),
        PhysicalKey::Code(KeyCode::End) if plain => Some(KeyboardAction::LastImage),
        PhysicalKey::Code(KeyCode::F5) if plain => Some(KeyboardAction::Reload),
        PhysicalKey::Code(KeyCode::KeyF) => Some(KeyboardAction::Fit),
        PhysicalKey::Code(KeyCode::Digit1 | KeyCode::Numpad1) => Some(KeyboardAction::OneToOne),
        PhysicalKey::Code(KeyCode::Equal | KeyCode::NumpadAdd) => Some(KeyboardAction::ZoomIn),
        PhysicalKey::Code(KeyCode::Minus | KeyCode::NumpadSubtract) => {
            Some(KeyboardAction::ZoomOut)
        }
        PhysicalKey::Code(KeyCode::KeyO) => Some(KeyboardAction::Open),
        PhysicalKey::Code(KeyCode::KeyN) => Some(KeyboardAction::NewWindow),
        PhysicalKey::Code(KeyCode::KeyQ) => Some(KeyboardAction::CloseWindow),
        // Ctrl+W or Cmd+W. Without them, W pans.
        PhysicalKey::Code(KeyCode::KeyW) if modifiers.control_key() || modifiers.meta_key() => {
            Some(KeyboardAction::CloseWindow)
        }
        PhysicalKey::Code(KeyCode::BracketLeft) => Some(KeyboardAction::ExposureDown),
        PhysicalKey::Code(KeyCode::BracketRight) => Some(KeyboardAction::ExposureUp),
        PhysicalKey::Code(KeyCode::KeyR) => Some(KeyboardAction::ResetViewAndExposure),
        PhysicalKey::Code(KeyCode::KeyB) => Some(KeyboardAction::CycleBackground),
        PhysicalKey::Code(KeyCode::KeyG) => Some(KeyboardAction::ToggleGallery),
        PhysicalKey::Code(KeyCode::KeyI) => Some(KeyboardAction::ToggleMetadata),
        PhysicalKey::Code(KeyCode::KeyT) => Some(KeyboardAction::CycleToolbar),
        PhysicalKey::Code(KeyCode::F11 | KeyCode::Enter) => Some(KeyboardAction::ToggleFullscreen),
        PhysicalKey::Code(KeyCode::Escape) if fullscreen == FullscreenState::Fullscreen => {
            Some(KeyboardAction::LeaveFullscreen)
        }
        PhysicalKey::Code(KeyCode::KeyA) => Some(KeyboardAction::PanLeft),
        PhysicalKey::Code(KeyCode::KeyD) => Some(KeyboardAction::PanRight),
        PhysicalKey::Code(KeyCode::KeyW) => Some(KeyboardAction::PanUp),
        PhysicalKey::Code(KeyCode::KeyS) => Some(KeyboardAction::PanDown),
        PhysicalKey::Code(KeyCode::ArrowLeft | KeyCode::ArrowRight) => {
            arrow_action(key, modifiers, cfg!(target_os = "macos"))
        }
        PhysicalKey::Code(KeyCode::Space) => Some(KeyboardAction::TogglePlayback),
        PhysicalKey::Code(KeyCode::Comma) => Some(KeyboardAction::StepFrameBackward),
        PhysicalKey::Code(KeyCode::Period) => Some(KeyboardAction::StepFrameForward),
        _ => None,
    }
}

/// The modifier of most shortcuts: Command on macOS and Ctrl elsewhere.
const fn primary_modifier(macos: bool) -> ModifiersState {
    if macos {
        ModifiersState::META
    } else {
        ModifiersState::CONTROL
    }
}

/// Extra modifiers must not turn rotation into navigation.
fn arrow_action(
    key: PhysicalKey,
    modifiers: ModifiersState,
    macos: bool,
) -> Option<KeyboardAction> {
    let (navigate, rotate) = match key {
        PhysicalKey::Code(KeyCode::ArrowLeft) => (
            KeyboardAction::PreviousImage,
            KeyboardAction::RotateCounterClockwise,
        ),
        PhysicalKey::Code(KeyCode::ArrowRight) => {
            (KeyboardAction::NextImage, KeyboardAction::RotateClockwise)
        }
        _ => return None,
    };
    let primary = primary_modifier(macos);
    if modifiers.contains(primary) {
        (modifiers == primary).then_some(rotate)
    } else {
        Some(navigate)
    }
}

/// INVARIANT: Releasing the modifier must not let a held arrow navigate
/// (`a_held_rotate_shortcut_never_navigates`, `a_plain_hold_navigates_whatever_was_held_before`).
#[derive(Debug, Default)]
pub(super) struct RotatingArrows {
    left: bool,
    right: bool,
}

impl RotatingArrows {
    fn get_mut(&mut self, key: PhysicalKey) -> Option<&mut bool> {
        match key {
            PhysicalKey::Code(KeyCode::ArrowLeft) => Some(&mut self.left),
            PhysicalKey::Code(KeyCode::ArrowRight) => Some(&mut self.right),
            _ => None,
        }
    }

    /// Repeats and synthetic presses continue the current hold.
    pub(super) fn press(
        &mut self,
        key: PhysicalKey,
        modifiers: ModifiersState,
        continues_hold: bool,
    ) -> bool {
        self.get_mut(key).is_some_and(|rotating| {
            *rotating = has_primary_modifier(modifiers) || continues_hold && *rotating;
            *rotating
        })
    }

    /// An arrow held on focus may repeat after its modifier is released.
    pub(super) fn window_focused(&mut self, modifiers: ModifiersState) {
        let rotating = has_primary_modifier(modifiers);
        *self = Self {
            left: rotating,
            right: rotating,
        };
    }
}

fn has_primary_modifier(modifiers: ModifiersState) -> bool {
    modifiers.contains(primary_modifier(cfg!(target_os = "macos")))
}

/// Clipboard shortcuts require the primary modifier alone.
fn clipboard_action(
    key: PhysicalKey,
    modifiers: ModifiersState,
    macos: bool,
) -> Option<KeyboardAction> {
    let primary = primary_modifier(macos);
    match key {
        PhysicalKey::Code(KeyCode::KeyC) if modifiers == primary => Some(KeyboardAction::CopyImage),
        PhysicalKey::Code(KeyCode::KeyC) if modifiers == primary | ModifiersState::SHIFT => {
            Some(KeyboardAction::CopyPath)
        }
        PhysicalKey::Code(KeyCode::KeyV) if modifiers == primary => Some(KeyboardAction::Paste),
        _ => None,
    }
}

/// Mac laptops use Fn+Backspace for Delete, so also accept Cmd+Backspace.
/// Exclude Shift+Delete because it can imply permanent deletion.
fn delete_action(
    key: PhysicalKey,
    modifiers: ModifiersState,
    macos: bool,
) -> Option<KeyboardAction> {
    let deletes = match key {
        PhysicalKey::Code(KeyCode::Delete) => modifiers.is_empty(),
        PhysicalKey::Code(KeyCode::Backspace) => macos && modifiers == primary_modifier(macos),
        _ => false,
    };
    deletes.then_some(KeyboardAction::Delete)
}

fn is_double_click(previous: PrimaryPress, current: PrimaryPress) -> bool {
    const MAX_INTERVAL: Duration = Duration::from_millis(300);
    current.instant.saturating_duration_since(previous.instant) <= MAX_INTERVAL
        && !previous
            .position
            .zip(current.position)
            .is_some_and(|(previous, position)| {
                crossed_drag_threshold(previous, position, current.scale_factor)
            })
}

fn crossed_drag_threshold(
    origin: PhysicalPosition<f64>,
    current: PhysicalPosition<f64>,
    scale_factor: f64,
) -> bool {
    const DRAG_THRESHOLD_LOGICAL: f64 = 5.0;
    let delta_x = current.x - origin.x;
    let delta_y = current.y - origin.y;
    // Winit positions are physical, so scale the logical drag slop for HiDPI.
    let physical_threshold = DRAG_THRESHOLD_LOGICAL * scale_factor;
    delta_x.mul_add(delta_x, delta_y * delta_y) >= physical_threshold * physical_threshold
}

#[derive(Clone, Copy, Debug)]
struct PrimaryPress {
    instant: Instant,
    position: Option<PhysicalPosition<f64>>,
    scale_factor: f64,
}

// Keeps a completed first click while deciding whether the next press is a click or drag.
#[derive(Debug, Default)]
pub(super) struct PrimaryClickTracker {
    last_click: Option<PrimaryPress>,
    press: Option<PrimaryPress>,
}

impl PrimaryClickTracker {
    pub(super) fn press(
        &mut self,
        instant: Instant,
        position: Option<PhysicalPosition<f64>>,
        scale_factor: f64,
    ) {
        self.press = Some(PrimaryPress {
            instant,
            position,
            scale_factor,
        });
    }

    pub(super) fn move_to(&mut self, position: PhysicalPosition<f64>) {
        // Without an origin, any movement cancels rather than allowing a drag as a click.
        let crossed_threshold = self.press.is_some_and(|press| {
            press
                .position
                .is_none_or(|origin| crossed_drag_threshold(origin, position, press.scale_factor))
        });
        if crossed_threshold {
            self.cancel();
        }
    }

    pub(super) fn release(&mut self) -> bool {
        // Only a press that survived drag detection can complete the click sequence.
        let Some(press) = self.press.take() else {
            self.cancel();
            return false;
        };
        if self
            .last_click
            .is_some_and(|previous| is_double_click(previous, press))
        {
            self.last_click = None;
            true
        } else {
            self.last_click = Some(press);
            false
        }
    }

    pub(super) fn cancel(&mut self) {
        self.last_click = None;
        self.press = None;
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum FullscreenState {
    Windowed,
    Fullscreen,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum KeyboardAction {
    NewWindow,
    CloseWindow,
    Open,
    Fit,
    OneToOne,
    ZoomIn,
    ZoomOut,
    ExposureDown,
    ExposureUp,
    ResetViewAndExposure,
    CycleBackground,
    ToggleGallery,
    ToggleMetadata,
    CycleToolbar,
    ToggleFullscreen,
    LeaveFullscreen,
    PanLeft,
    PanRight,
    PanUp,
    PanDown,
    RotateClockwise,
    RotateCounterClockwise,
    PreviousImage,
    NextImage,
    FirstImage,
    LastImage,
    Reload,
    Delete,
    CopyImage,
    CopyPath,
    Paste,
    RevealInFileManager,
    TogglePlayback,
    StepFrameBackward,
    StepFrameForward,
}

impl KeyboardAction {
    pub(super) const fn allows_key_repeat(self) -> bool {
        matches!(
            self,
            Self::StepFrameBackward
                | Self::StepFrameForward
                | Self::PreviousImage
                | Self::NextImage
        )
    }

    /// INVARIANT: Windows reports held keys before modifiers on focus. Ignore synthetic arrows
    /// to prevent navigation (`an_arrow_held_while_the_window_gets_the_focus_does_nothing`).
    /// A window that opens or closes moves the focus, so one press of N or Q would open or
    /// close window after window (`keys_held_during_a_focus_change_open_and_close_no_window`).
    pub(super) const fn allows_synthetic_press(self) -> bool {
        !matches!(
            self,
            Self::NewWindow
                | Self::CloseWindow
                | Self::Delete
                | Self::CopyImage
                | Self::CopyPath
                | Self::Paste
                | Self::RevealInFileManager
                | Self::RotateClockwise
                | Self::RotateCounterClockwise
                | Self::PreviousImage
                | Self::NextImage
        )
    }
}

impl FullscreenState {
    pub(super) const fn toggled(self) -> Self {
        match self {
            Self::Windowed => Self::Fullscreen,
            Self::Fullscreen => Self::Windowed,
        }
    }
}

pub(super) fn image_cursor(has_image: bool, is_dragging: bool) -> CursorIcon {
    match (has_image, is_dragging) {
        (true, true) => CursorIcon::Grabbing,
        // Win32 has no predefined open/closed-hand cursors. Winit consequently
        // maps Grab to IDC_SIZEALL, so keep the normal arrow at rest.
        // https://github.com/rust-windowing/winit/issues/1043
        #[cfg(target_os = "windows")]
        (true, false) => CursorIcon::Default,
        #[cfg(not(target_os = "windows"))]
        (true, false) => CursorIcon::Grab,
        (false, _) => CursorIcon::Default,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keyboard_bindings_match_the_interaction_contract() {
        let bindings = [
            (KeyCode::KeyF, KeyboardAction::Fit),
            (KeyCode::Digit1, KeyboardAction::OneToOne),
            (KeyCode::Numpad1, KeyboardAction::OneToOne),
            (KeyCode::Equal, KeyboardAction::ZoomIn),
            (KeyCode::NumpadAdd, KeyboardAction::ZoomIn),
            (KeyCode::Minus, KeyboardAction::ZoomOut),
            (KeyCode::NumpadSubtract, KeyboardAction::ZoomOut),
            (KeyCode::KeyO, KeyboardAction::Open),
            (KeyCode::KeyN, KeyboardAction::NewWindow),
            (KeyCode::KeyQ, KeyboardAction::CloseWindow),
            (KeyCode::BracketLeft, KeyboardAction::ExposureDown),
            (KeyCode::BracketRight, KeyboardAction::ExposureUp),
            (KeyCode::KeyR, KeyboardAction::ResetViewAndExposure),
            (KeyCode::KeyB, KeyboardAction::CycleBackground),
            (KeyCode::KeyG, KeyboardAction::ToggleGallery),
            (KeyCode::KeyI, KeyboardAction::ToggleMetadata),
            (KeyCode::KeyT, KeyboardAction::CycleToolbar),
            (KeyCode::F11, KeyboardAction::ToggleFullscreen),
            (KeyCode::Enter, KeyboardAction::ToggleFullscreen),
            (KeyCode::KeyA, KeyboardAction::PanLeft),
            (KeyCode::KeyD, KeyboardAction::PanRight),
            (KeyCode::KeyW, KeyboardAction::PanUp),
            (KeyCode::KeyS, KeyboardAction::PanDown),
            (KeyCode::ArrowLeft, KeyboardAction::PreviousImage),
            (KeyCode::ArrowRight, KeyboardAction::NextImage),
            (KeyCode::Home, KeyboardAction::FirstImage),
            (KeyCode::End, KeyboardAction::LastImage),
            (KeyCode::F5, KeyboardAction::Reload),
            (KeyCode::Delete, KeyboardAction::Delete),
            (KeyCode::Space, KeyboardAction::TogglePlayback),
            (KeyCode::Comma, KeyboardAction::StepFrameBackward),
            (KeyCode::Period, KeyboardAction::StepFrameForward),
        ];
        for (key, expected) in bindings {
            assert_eq!(
                keyboard_action(
                    PhysicalKey::Code(key),
                    ModifiersState::empty(),
                    FullscreenState::Windowed,
                ),
                Some(expected),
            );
        }

        assert_eq!(
            keyboard_action(
                PhysicalKey::Code(KeyCode::KeyO),
                ModifiersState::CONTROL,
                FullscreenState::Windowed,
            ),
            Some(KeyboardAction::Open),
        );
        assert_eq!(
            keyboard_action(
                PhysicalKey::Code(KeyCode::KeyQ),
                ModifiersState::CONTROL,
                FullscreenState::Windowed,
            ),
            Some(KeyboardAction::CloseWindow),
        );
        for modifier in [ModifiersState::CONTROL, ModifiersState::META] {
            assert_eq!(
                keyboard_action(
                    PhysicalKey::Code(KeyCode::KeyW),
                    modifier,
                    FullscreenState::Windowed,
                ),
                Some(KeyboardAction::CloseWindow),
            );
        }
        assert_eq!(
            keyboard_action(
                PhysicalKey::Code(KeyCode::Escape),
                ModifiersState::empty(),
                FullscreenState::Fullscreen,
            ),
            Some(KeyboardAction::LeaveFullscreen),
        );
        assert_eq!(
            keyboard_action(
                PhysicalKey::Code(KeyCode::Escape),
                ModifiersState::empty(),
                FullscreenState::Windowed,
            ),
            None,
        );
    }

    #[test]
    fn only_steps_through_images_and_frames_repeat_while_a_key_is_held() {
        let primary = if cfg!(target_os = "macos") {
            ModifiersState::META
        } else {
            ModifiersState::CONTROL
        };
        let plain = ModifiersState::empty();
        for (key, modifiers, expected, repeats) in [
            (
                KeyCode::ArrowLeft,
                plain,
                KeyboardAction::PreviousImage,
                true,
            ),
            (KeyCode::ArrowRight, plain, KeyboardAction::NextImage, true),
            (
                KeyCode::Comma,
                plain,
                KeyboardAction::StepFrameBackward,
                true,
            ),
            (
                KeyCode::Period,
                plain,
                KeyboardAction::StepFrameForward,
                true,
            ),
            (KeyCode::Home, plain, KeyboardAction::FirstImage, false),
            (KeyCode::End, plain, KeyboardAction::LastImage, false),
            (KeyCode::F5, plain, KeyboardAction::Reload, false),
            (KeyCode::Delete, plain, KeyboardAction::Delete, false),
            (KeyCode::KeyC, primary, KeyboardAction::CopyImage, false),
            (KeyCode::KeyV, primary, KeyboardAction::Paste, false),
            (
                KeyCode::ArrowLeft,
                primary,
                KeyboardAction::RotateCounterClockwise,
                false,
            ),
            (
                KeyCode::ArrowRight,
                primary,
                KeyboardAction::RotateClockwise,
                false,
            ),
            (KeyCode::F11, plain, KeyboardAction::ToggleFullscreen, false),
            (KeyCode::Space, plain, KeyboardAction::TogglePlayback, false),
        ] {
            let action =
                keyboard_action(PhysicalKey::Code(key), modifiers, FullscreenState::Windowed);
            assert_eq!(action, Some(expected), "{key:?}");
            assert_eq!(expected.allows_key_repeat(), repeats, "{expected:?}");
        }
    }

    #[test]
    fn folder_jumps_reload_and_delete_need_the_plain_key() {
        let action = |key, modifiers| {
            keyboard_action(PhysicalKey::Code(key), modifiers, FullscreenState::Windowed)
        };
        for key in [KeyCode::Home, KeyCode::End, KeyCode::F5, KeyCode::Delete] {
            for modifiers in [
                ModifiersState::CONTROL,
                ModifiersState::ALT,
                ModifiersState::META,
                ModifiersState::CONTROL | ModifiersState::SHIFT,
            ] {
                assert_eq!(action(key, modifiers), None, "{key:?} {modifiers:?}");
            }
            // Only Delete also refuses Shift.
            let shifted = action(key, ModifiersState::SHIFT);
            assert_eq!(shifted.is_none(), key == KeyCode::Delete, "{key:?}");
            // Holding the key down acts once.
            let plain = action(key, ModifiersState::empty()).unwrap();
            assert!(!plain.allows_key_repeat());
        }
    }

    const CONTROL: ModifiersState = ModifiersState::CONTROL;
    const META: ModifiersState = ModifiersState::META;
    const SHIFT: ModifiersState = ModifiersState::SHIFT;
    const ALT: ModifiersState = ModifiersState::ALT;

    fn every_modifier_combination() -> impl Iterator<Item = ModifiersState> {
        (0..16_u8).map(|bits| {
            [CONTROL, META, SHIFT, ALT]
                .into_iter()
                .enumerate()
                .filter(|(index, _)| bits & (1 << index) != 0)
                .fold(ModifiersState::empty(), |all, (_, modifier)| all | modifier)
        })
    }

    #[test]
    fn arrow_keys_rotate_with_exactly_the_primary_modifier_and_navigate_without_it() {
        for modifiers in every_modifier_combination() {
            for (macos, primary) in [(false, CONTROL), (true, META)] {
                for (key, navigate, rotate) in [
                    (
                        KeyCode::ArrowLeft,
                        KeyboardAction::PreviousImage,
                        KeyboardAction::RotateCounterClockwise,
                    ),
                    (
                        KeyCode::ArrowRight,
                        KeyboardAction::NextImage,
                        KeyboardAction::RotateClockwise,
                    ),
                ] {
                    let expected = if modifiers == primary {
                        Some(rotate)
                    } else if modifiers.contains(primary) {
                        None
                    } else {
                        Some(navigate)
                    };
                    let key = PhysicalKey::Code(key);
                    let context = format!("{key:?} {modifiers:?} macos: {macos}");
                    assert_eq!(arrow_action(key, modifiers, macos), expected, "{context}");
                    if macos == cfg!(target_os = "macos") {
                        let action = keyboard_action(key, modifiers, FullscreenState::Windowed);
                        assert_eq!(action, expected, "{context}");
                    }
                }
            }
        }
        for rotate in [
            KeyboardAction::RotateClockwise,
            KeyboardAction::RotateCounterClockwise,
        ] {
            assert!(!rotate.allows_key_repeat());
            assert!(!rotate.allows_synthetic_press());
        }
        for navigate in [KeyboardAction::PreviousImage, KeyboardAction::NextImage] {
            assert!(navigate.allows_key_repeat());
            assert!(!navigate.allows_synthetic_press());
        }
    }

    #[test]
    fn clipboard_shortcuts_need_exactly_their_modifiers() {
        for modifiers in every_modifier_combination() {
            for (macos, primary) in [(false, CONTROL), (true, META)] {
                let copy = match modifiers {
                    _ if modifiers == primary => Some(KeyboardAction::CopyImage),
                    _ if modifiers == primary | SHIFT => Some(KeyboardAction::CopyPath),
                    _ => None,
                };
                let paste = (modifiers == primary).then_some(KeyboardAction::Paste);
                for (key, expected) in [
                    (KeyCode::KeyC, copy),
                    (KeyCode::KeyV, paste),
                    (KeyCode::KeyX, None),
                ] {
                    let key = PhysicalKey::Code(key);
                    let context = format!("{key:?} {modifiers:?} macos: {macos}");
                    assert_eq!(
                        clipboard_action(key, modifiers, macos),
                        expected,
                        "{context}"
                    );
                    if macos == cfg!(target_os = "macos") {
                        let action = keyboard_action(key, modifiers, FullscreenState::Windowed);
                        assert_eq!(action, expected, "{context}");
                    }
                }
            }
        }
        for action in [
            KeyboardAction::CopyImage,
            KeyboardAction::CopyPath,
            KeyboardAction::Paste,
            KeyboardAction::Delete,
        ] {
            assert!(!action.allows_key_repeat());
            assert!(!action.allows_synthetic_press());
        }
        assert!(KeyboardAction::ToggleMetadata.allows_synthetic_press());
    }

    #[test]
    fn delete_needs_no_modifier_and_backspace_exactly_command_on_macos() {
        for modifiers in every_modifier_combination() {
            for macos in [false, true] {
                for (key, deletes) in [
                    (KeyCode::Delete, modifiers.is_empty()),
                    (KeyCode::Backspace, macos && modifiers == META),
                    (KeyCode::KeyX, false),
                ] {
                    let expected = deletes.then_some(KeyboardAction::Delete);
                    let key = PhysicalKey::Code(key);
                    let context = format!("{key:?} {modifiers:?} macos: {macos}");
                    assert_eq!(delete_action(key, modifiers, macos), expected, "{context}");
                    if macos == cfg!(target_os = "macos") {
                        let action = keyboard_action(key, modifiers, FullscreenState::Windowed);
                        assert_eq!(action, expected, "{context}");
                    }
                }
            }
        }
        // Both keys share the action, so neither acts while it is held down or
        // if it was pressed for another window.
        assert!(!KeyboardAction::Delete.allows_key_repeat());
        assert!(!KeyboardAction::Delete.allows_synthetic_press());
    }

    #[test]
    fn shift_o_reveals_the_file_and_o_opens_another_one() {
        const SHIFT: ModifiersState = ModifiersState::SHIFT;
        let others = [
            ModifiersState::CONTROL,
            ModifiersState::ALT,
            ModifiersState::META,
        ];
        let action = |modifiers| {
            keyboard_action(
                PhysicalKey::Code(KeyCode::KeyO),
                modifiers,
                FullscreenState::Windowed,
            )
        };
        let reveal = KeyboardAction::RevealInFileManager;
        assert_eq!(action(SHIFT), Some(reveal));
        assert_eq!(action(ModifiersState::empty()), Some(KeyboardAction::Open));
        for other in others {
            assert_eq!(action(SHIFT | other), None, "{other:?}");
            assert_eq!(action(other), Some(KeyboardAction::Open), "{other:?}");
        }
        let all = others.into_iter().fold(SHIFT, |all, other| all | other);
        assert_eq!(action(all), None);
        assert!(!reveal.allows_key_repeat());
        assert!(!reveal.allows_synthetic_press());
    }

    #[test]
    fn fullscreen_requested_state_toggles_without_waiting_for_the_compositor() {
        assert_eq!(
            FullscreenState::Windowed.toggled(),
            FullscreenState::Fullscreen
        );
        assert_eq!(
            FullscreenState::Fullscreen.toggled(),
            FullscreenState::Windowed
        );
    }

    #[test]
    fn double_clicks_are_two_near_clicks_within_300_milliseconds() {
        let start = Instant::now();
        for (interval, distance, is_double_click) in [
            (299, 0.0, true),
            (300, 0.0, true),
            (301, 0.0, false),
            (299, 4.0, true),
            (299, 5.0, false),
        ] {
            let mut tracker = PrimaryClickTracker::default();
            tracker.press(start, Some(PhysicalPosition::new(0.0, 0.0)), 1.0);
            assert!(!tracker.release());
            tracker.press(
                start + Duration::from_millis(interval),
                Some(PhysicalPosition::new(distance, 0.0)),
                1.0,
            );
            assert_eq!(tracker.release(), is_double_click);
        }
    }

    #[test]
    fn primary_click_tracker_uses_logical_distance_from_the_press() {
        let start = Instant::now();
        let origin = PhysicalPosition::new(100.0, 100.0);
        let mut tracker = PrimaryClickTracker::default();
        tracker.press(start, Some(origin), 2.0);
        assert!(!tracker.release());

        tracker.press(start + Duration::from_millis(250), Some(origin), 2.0);
        tracker.move_to(PhysicalPosition::new(106.0, 107.0));
        assert!(tracker.release());
    }

    #[test]
    fn hovering_between_clicks_does_not_cancel_the_sequence() {
        let start = Instant::now();
        let origin = PhysicalPosition::new(100.0, 100.0);
        let mut tracker = PrimaryClickTracker::default();
        tracker.press(start, Some(origin), 1.0);
        assert!(!tracker.release());

        tracker.move_to(PhysicalPosition::new(500.0, 500.0));
        tracker.press(start + Duration::from_millis(250), Some(origin), 1.0);
        assert!(tracker.release());
    }

    #[test]
    fn unmatched_release_cancels_the_click_sequence() {
        let start = Instant::now();
        let origin = PhysicalPosition::new(100.0, 100.0);
        let mut tracker = PrimaryClickTracker::default();
        tracker.press(start, Some(origin), 1.0);
        assert!(!tracker.release());

        assert!(!tracker.release());
        tracker.press(start + Duration::from_millis(250), Some(origin), 1.0);
        assert!(!tracker.release());
    }

    #[test]
    fn drag_cancels_a_pending_double_click() {
        let start = Instant::now();
        let origin = PhysicalPosition::new(100.0, 100.0);
        let mut tracker = PrimaryClickTracker::default();
        tracker.press(start, Some(origin), 1.0);
        assert!(!tracker.release());

        tracker.press(start + Duration::from_millis(250), Some(origin), 1.0);
        tracker.move_to(PhysicalPosition::new(103.0, 104.0));
        assert!(!tracker.release());

        tracker.press(start + Duration::from_millis(275), Some(origin), 1.0);
        assert!(!tracker.release());
    }

    #[test]
    fn movement_without_a_press_origin_cancels_the_click_sequence() {
        let start = Instant::now();
        let origin = PhysicalPosition::new(100.0, 100.0);
        let mut tracker = PrimaryClickTracker::default();
        tracker.press(start, Some(origin), 1.0);
        assert!(!tracker.release());

        tracker.press(start + Duration::from_millis(250), None, 1.0);
        tracker.move_to(origin);
        assert!(!tracker.release());

        tracker.press(start + Duration::from_millis(275), Some(origin), 1.0);
        assert!(!tracker.release());
    }

    #[test]
    fn image_cursor_shows_pan_availability_and_drag_state() {
        assert_eq!(image_cursor(false, false), CursorIcon::Default);
        assert_eq!(image_cursor(false, true), CursorIcon::Default);
        #[cfg(target_os = "windows")]
        {
            assert_eq!(image_cursor(true, false), CursorIcon::Default);
            assert_eq!(image_cursor(true, true), CursorIcon::Grabbing);
        }
        #[cfg(not(target_os = "windows"))]
        {
            assert_eq!(image_cursor(true, false), CursorIcon::Grab);
            assert_eq!(image_cursor(true, true), CursorIcon::Grabbing);
        }
    }
}
