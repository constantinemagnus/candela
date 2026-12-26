//! When the canvas's context menu opens and closes, which of its items apply,
//! and how they reach the actions of their keyboard shortcuts.

use egui::Pos2;
use winit::dpi::PhysicalPosition;
use winit::event::{ButtonSource, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};

use super::Application;
use super::input::KeyboardAction;
use crate::ui::context_menu::{ContextMenu, MenuAction};

impl Application {
    /// Closes the menu if `event` ends it. Returns whether that is all that the
    /// event does.
    pub(super) fn dismiss_context_menu(&mut self, event: &WindowEvent) -> bool {
        let Some(menu) = self.context_menu.as_ref() else {
            return false;
        };
        let is_outside = |position| !menu.contains(self.menu_point(position));
        // Where the wheel or a gesture acts.
        let points_outside = || self.cursor_position.is_none_or(is_outside);
        let (closes, is_consumed) = match event {
            // INVARIANT: a press outside only closes the menu. Neither the UI
            // nor the image gets it, so it clicks nothing, starts no drag and
            // is no part of a double click
            // (`a_dismissing_click_does_nothing_else`). The secondary button
            // may open the menu again elsewhere.
            WindowEvent::PointerButton {
                state: ElementState::Pressed,
                position,
                button,
                ..
            } => (is_outside(*position), !is_secondary(button)),
            // A touchpad also reports a scroll of nothing when fingers are put
            // on it for a secondary click.
            WindowEvent::MouseWheel { delta, .. } => {
                (is_scrolling(*delta) && points_outside(), false)
            }
            WindowEvent::PinchGesture { delta, .. } => (*delta != 0.0 && points_outside(), false),
            WindowEvent::PanGesture { delta, .. } => (
                (delta.x != 0.0 || delta.y != 0.0) && points_outside(),
                false,
            ),
            // INVARIANT: before leaving fullscreen, which needs another press
            // (`escape_closes_the_menu_before_it_leaves_fullscreen`).
            WindowEvent::KeyboardInput { event, .. } => (
                event.state == ElementState::Pressed
                    && event.physical_key == PhysicalKey::Code(KeyCode::Escape),
                true,
            ),
            WindowEvent::Focused(false)
            | WindowEvent::SurfaceResized(_)
            | WindowEvent::ScaleFactorChanged { .. } => (true, false),
            _ => (false, false),
        };
        if !closes {
            return false;
        }
        self.close_context_menu();
        if is_consumed && matches!(event, WindowEvent::PointerButton { .. }) {
            self.primary_click.cancel();
            self.note_pointer_activity(std::time::Instant::now());
        }
        is_consumed
    }

    /// Whether `button` opens the menu. `ui_consumed` is whether the press went
    /// to the UI, such as over the toolbar. The welcome screen is all canvas,
    /// also where its logo and button are. A press during a drag of the image
    /// does nothing.
    pub(super) fn opens_context_menu(&self, button: &ButtonSource, ui_consumed: bool) -> bool {
        if !is_secondary(button) || self.is_dragging {
            return false;
        }
        if self.session.has_loaded_image() {
            !ui_consumed
        } else {
            // The diagnostics pattern has no UI.
            !self.gpu_options.diagnostics
        }
    }

    pub(super) fn open_context_menu(&mut self, position: PhysicalPosition<f64>) {
        self.primary_click.cancel();
        self.context_menu = Some(ContextMenu::new(self.menu_point(position)));
        self.request_ui_pass();
    }

    pub(super) fn close_context_menu(&mut self) {
        if self.context_menu.take().is_some() {
            self.request_ui_pass();
        }
    }

    /// Call this when another image is shown, or none.
    ///
    /// INVARIANT: an item acts only on the image that was shown when it was
    /// clicked (`a_clicked_item_never_acts_on_another_image`).
    pub(super) fn leave_context_menu(&mut self) {
        self.queued_menu_action = None;
        self.close_context_menu();
    }

    /// Runs a clicked item as soon as there is an event loop, which the
    /// clipboard needs.
    ///
    /// INVARIANT: the wake-up makes the loop go around once more after the
    /// action. Otherwise it could sleep with the action's toast and its UI pass
    /// still waiting (`a_clicked_item_wakes_the_event_loop`).
    pub(super) fn queue_menu_action(&mut self, action: MenuAction) {
        // One click acts once, also if egui repeats its pass.
        if self.context_menu.is_none() {
            return;
        }
        self.close_context_menu();
        self.queued_menu_action = Some(keyboard_action(action));
        self.event_sender.proxy.wake_up();
    }

    pub(super) fn run_queued_menu_action(&mut self, event_loop: &dyn ActiveEventLoop) {
        if let Some(action) = self.queued_menu_action.take() {
            self.handle_keyboard_action(event_loop, action);
        }
    }

    /// The items that would do nothing now. Empty while the menu is closed.
    pub(super) fn disabled_menu_actions(&self) -> Vec<MenuAction> {
        if self.context_menu.is_none() {
            return Vec::new();
        }
        let mut actions = MenuAction::ALL.to_vec();
        actions.retain(|action| !self.is_menu_action_enabled(*action));
        actions
    }

    fn is_menu_action_enabled(&self, action: MenuAction) -> bool {
        match action {
            MenuAction::Paste | MenuAction::Fullscreen => true,
            MenuAction::CopyImage => self.session.shown_pixels().is_some(),
            MenuAction::CopyPath | MenuAction::Reload | MenuAction::Reveal => {
                self.session.current_path().is_some()
            }
            MenuAction::MoveToTrash => {
                !self.has_incoming_files() && self.session.deletable_file().is_some()
            }
            MenuAction::FitToWindow
            | MenuAction::ActualSize
            | MenuAction::RotateRight
            | MenuAction::RotateLeft
            | MenuAction::ResetView => self.session.has_loaded_image(),
            // Like the toolbar's arrows, also at either end of the folder,
            // where images may have been added since.
            MenuAction::Previous | MenuAction::Next | MenuAction::First | MenuAction::Last => {
                self.session.can_navigate()
            }
        }
    }

    /// A position in the window, in the points of the UI.
    fn menu_point(&self, position: PhysicalPosition<f64>) -> Pos2 {
        let position = position.to_logical::<f32>(self.scale_factor());
        Pos2::new(position.x, position.y)
    }
}

const fn is_secondary(button: &ButtonSource) -> bool {
    matches!(button, ButtonSource::Mouse(MouseButton::Right))
}

fn is_scrolling(delta: MouseScrollDelta) -> bool {
    match delta {
        MouseScrollDelta::LineDelta(x, y) => x != 0.0 || y != 0.0,
        MouseScrollDelta::PixelDelta(delta) => delta.x != 0.0 || delta.y != 0.0,
        _ => false,
    }
}

/// The shortcut that does the same as a menu item.
pub(super) const fn keyboard_action(action: MenuAction) -> KeyboardAction {
    match action {
        MenuAction::CopyImage => KeyboardAction::CopyImage,
        MenuAction::CopyPath => KeyboardAction::CopyPath,
        MenuAction::Paste => KeyboardAction::Paste,
        MenuAction::FitToWindow => KeyboardAction::Fit,
        MenuAction::ActualSize => KeyboardAction::OneToOne,
        MenuAction::RotateRight => KeyboardAction::RotateClockwise,
        MenuAction::RotateLeft => KeyboardAction::RotateCounterClockwise,
        MenuAction::ResetView => KeyboardAction::ResetViewAndExposure,
        MenuAction::Fullscreen => KeyboardAction::ToggleFullscreen,
        MenuAction::Previous => KeyboardAction::PreviousImage,
        MenuAction::Next => KeyboardAction::NextImage,
        MenuAction::First => KeyboardAction::FirstImage,
        MenuAction::Last => KeyboardAction::LastImage,
        MenuAction::Reload => KeyboardAction::Reload,
        MenuAction::Reveal => KeyboardAction::RevealInFileManager,
        MenuAction::MoveToTrash => KeyboardAction::Delete,
    }
}
