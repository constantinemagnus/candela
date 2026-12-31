//! When the canvas's context menu opens and closes, which of its items apply,
//! and how they reach the actions of their keyboard shortcuts.

use egui::Pos2;
use winit::dpi::PhysicalPosition;
use winit::event::{ButtonSource, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};

use super::Viewer;
use super::input::KeyboardAction;
use crate::ui::context_menu::{ContextMenu, MenuAction};

impl Viewer {
    /// Return whether dismissing the menu consumes the event.
    pub(super) fn dismiss_context_menu(&mut self, event: &WindowEvent) -> bool {
        let Some(menu) = self.context_menu.as_ref() else {
            return false;
        };
        let is_outside = |position| !menu.contains(self.menu_point(position));
        let points_outside = || self.cursor_position.is_none_or(is_outside);
        let (closes, is_consumed) = match event {
            // INVARIANT: Consume outside presses to prevent click-through, except secondary presses
            // that can reopen the menu (`a_dismissing_click_does_nothing_else`).
            WindowEvent::PointerButton {
                state: ElementState::Pressed,
                position,
                button,
                ..
            } => (is_outside(*position), !is_secondary(button)),
            // Touchpads can emit zero scroll at the start of a secondary click.
            WindowEvent::MouseWheel { delta, .. } => {
                (is_scrolling(*delta) && points_outside(), false)
            }
            WindowEvent::PinchGesture { delta, .. } => (*delta != 0.0 && points_outside(), false),
            WindowEvent::PanGesture { delta, .. } => (
                (delta.x != 0.0 || delta.y != 0.0) && points_outside(),
                false,
            ),
            // INVARIANT: Escape dismisses the menu before leaving fullscreen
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

    /// The entire welcome screen counts as canvas, including its logo and button.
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

    /// INVARIANT: Clear queued actions when the image changes
    /// (`a_clicked_item_never_acts_on_another_image`).
    pub(super) fn leave_context_menu(&mut self) {
        self.queued_menu_action = None;
        self.close_context_menu();
    }

    /// INVARIANT: Clipboard actions need the event loop. Wake it so the next pass can show
    /// the action's toast (`a_clicked_item_wakes_the_event_loop`).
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
            MenuAction::Paste
            | MenuAction::Fullscreen
            | MenuAction::NewWindow
            | MenuAction::CloseWindow => true,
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
            // Keep navigation enabled at folder boundaries because new files may appear.
            MenuAction::Previous | MenuAction::Next | MenuAction::First | MenuAction::Last => {
                self.session.can_navigate()
            }
        }
    }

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
        MenuAction::NewWindow => KeyboardAction::NewWindow,
        MenuAction::CloseWindow => KeyboardAction::CloseWindow,
    }
}
