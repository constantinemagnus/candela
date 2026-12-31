//! The context menu of the image canvas and its submenus. The application opens
//! and closes it, because clicks on the canvas never reach egui.

use std::cell::{Cell, RefCell};

use egui::text::{LayoutJob, TextWrapping};
use egui::{
    Align2, Color32, Context, CornerRadius, Event, FontId, Frame, Id, LayerId, Margin, Order,
    PointerButton, Pos2, Rect, ScrollArea, Sense, TextStyle, Ui, Vec2, pos2, vec2,
};

use super::theme;
use super::theme::icons::bold as icons;
use super::view::{Action, Panel, Screen, ViewOutput, redo_pass_if_resized};

const WIDTH: f32 = 236.0;
const ROW_HEIGHT: f32 = 27.0;
const SEPARATOR_HEIGHT: f32 = 9.0;
const PADDING: i8 = 6;
const TEXT_PADDING: f32 = 10.0;
const SHORTCUT_GAP: f32 = 16.0;
/// Corner radius of a row, like the theme's widgets.
const ROW_RADIUS: u8 = 8;
const ARROW_SIZE: f32 = 12.0;
/// The menu keeps this far from the window's edges.
const EDGE: f32 = 4.0;
const SUBMENU_GAP: f32 = 2.0;
/// Allow overlap with the opener only if neither side has room for a usable submenu.
const MIN_SUBMENU_HEIGHT: f32 = 120.0;
const MENU: &str = "context-menu";
const VIEW_SUBMENU: &str = "context-menu-view";
const NAVIGATE_SUBMENU: &str = "context-menu-navigate";

/// What an item does. Each does the same as its keyboard shortcut.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MenuAction {
    CopyImage,
    CopyPath,
    Paste,
    FitToWindow,
    ActualSize,
    RotateRight,
    RotateLeft,
    ResetView,
    Fullscreen,
    Previous,
    Next,
    First,
    Last,
    Reload,
    Reveal,
    MoveToTrash,
    NewWindow,
    CloseWindow,
}

impl MenuAction {
    /// Every item, in the order of the menu.
    pub const ALL: [Self; 18] = [
        Self::CopyImage,
        Self::CopyPath,
        Self::Paste,
        Self::FitToWindow,
        Self::ActualSize,
        Self::RotateRight,
        Self::RotateLeft,
        Self::ResetView,
        Self::Fullscreen,
        Self::Previous,
        Self::Next,
        Self::First,
        Self::Last,
        Self::Reload,
        Self::Reveal,
        Self::MoveToTrash,
        Self::NewWindow,
        Self::CloseWindow,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::CopyImage => "Copy Image",
            Self::CopyPath => "Copy Path",
            Self::Paste => "Paste",
            Self::FitToWindow => "Fit to Window",
            Self::ActualSize => "Actual Size",
            Self::RotateRight => "Rotate Right",
            Self::RotateLeft => "Rotate Left",
            Self::ResetView => "Reset View",
            Self::Fullscreen => "Fullscreen",
            Self::Previous => "Previous",
            Self::Next => "Next",
            Self::First => "First",
            Self::Last => "Last",
            Self::Reload => "Reload",
            Self::Reveal if cfg!(target_os = "windows") => "Show in Explorer",
            Self::Reveal if cfg!(target_os = "macos") => "Show in Finder",
            Self::Reveal => "Show in Folder",
            Self::MoveToTrash => "Move to Trash",
            Self::NewWindow => "New Window",
            Self::CloseWindow => "Close Window",
        }
    }

    /// The shortcut as the platform writes it. A test checks it against the
    /// key bindings.
    pub const fn shortcut(self, macos: bool) -> &'static str {
        match self {
            Self::CopyImage if macos => "⌘C",
            Self::CopyImage => "Ctrl+C",
            Self::CopyPath if macos => "⇧⌘C",
            Self::CopyPath => "Ctrl+Shift+C",
            Self::Paste if macos => "⌘V",
            Self::Paste => "Ctrl+V",
            Self::FitToWindow => "F",
            Self::ActualSize => "1",
            Self::RotateRight if macos => "⌘→",
            Self::RotateRight => "Ctrl+→",
            Self::RotateLeft if macos => "⌘←",
            Self::RotateLeft => "Ctrl+←",
            Self::ResetView => "R",
            Self::Fullscreen => "F11",
            Self::Previous => "←",
            Self::Next => "→",
            Self::First => "Home",
            Self::Last => "End",
            Self::Reload => "F5",
            Self::Reveal if macos => "⇧O",
            Self::Reveal => "Shift+O",
            Self::MoveToTrash if macos => "⌘⌫",
            Self::MoveToTrash => "Del",
            Self::NewWindow => "N",
            Self::CloseWindow => "Q",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Submenu {
    View,
    Navigate,
}

impl Submenu {
    const fn label(self) -> &'static str {
        match self {
            Self::View => "View",
            Self::Navigate => "Navigate",
        }
    }

    const fn area(self) -> &'static str {
        match self {
            Self::View => VIEW_SUBMENU,
            Self::Navigate => NAVIGATE_SUBMENU,
        }
    }

    const fn entries(self) -> &'static [Entry] {
        match self {
            Self::View => &VIEW_ENTRIES,
            Self::Navigate => &NAVIGATE_ENTRIES,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Entry {
    Item(MenuAction),
    Submenu(Submenu),
    Separator,
}

const MENU_ENTRIES: [Entry; 13] = [
    Entry::Item(MenuAction::CopyImage),
    Entry::Item(MenuAction::CopyPath),
    Entry::Item(MenuAction::Paste),
    Entry::Separator,
    Entry::Submenu(Submenu::View),
    Entry::Submenu(Submenu::Navigate),
    Entry::Separator,
    Entry::Item(MenuAction::Reload),
    Entry::Item(MenuAction::Reveal),
    Entry::Item(MenuAction::MoveToTrash),
    Entry::Separator,
    Entry::Item(MenuAction::NewWindow),
    Entry::Item(MenuAction::CloseWindow),
];
const VIEW_ENTRIES: [Entry; 6] = [
    Entry::Item(MenuAction::FitToWindow),
    Entry::Item(MenuAction::ActualSize),
    Entry::Item(MenuAction::RotateRight),
    Entry::Item(MenuAction::RotateLeft),
    Entry::Item(MenuAction::ResetView),
    Entry::Item(MenuAction::Fullscreen),
];
const NAVIGATE_ENTRIES: [Entry; 4] = [
    Entry::Item(MenuAction::Previous),
    Entry::Item(MenuAction::Next),
    Entry::Item(MenuAction::First),
    Entry::Item(MenuAction::Last),
];

impl Entry {
    const fn height(self) -> f32 {
        match self {
            Self::Item(_) | Self::Submenu(_) => ROW_HEIGHT,
            Self::Separator => SEPARATOR_HEIGHT,
        }
    }

    /// A submenu without any item to click does not open.
    fn is_enabled(self, disabled: &[MenuAction]) -> bool {
        match self {
            Self::Item(action) => !disabled.contains(&action),
            Self::Submenu(submenu) => submenu
                .entries()
                .iter()
                .any(|entry| entry.is_enabled(disabled)),
            Self::Separator => false,
        }
    }
}

/// An open menu. The application drops it to close it, so a closed one costs
/// nothing.
pub struct ContextMenu {
    /// Where it was opened, in points.
    anchor: Pos2,
    submenu: Cell<Option<Submenu>>,
    /// The panels that the last pass drew, in points. `NOTHING` without one.
    menu_rect: Cell<Rect>,
    submenu_rect: Cell<Rect>,
    menu_targets: RefCell<Vec<Target>>,
    submenu_targets: RefCell<Vec<Target>>,
    /// The row that the primary button went down on, until it is released.
    pressed: Cell<Option<Entry>>,
}

impl ContextMenu {
    pub const fn new(anchor: Pos2) -> Self {
        Self {
            anchor,
            submenu: Cell::new(None),
            menu_rect: Cell::new(Rect::NOTHING),
            submenu_rect: Cell::new(Rect::NOTHING),
            menu_targets: RefCell::new(Vec::new()),
            submenu_targets: RefCell::new(Vec::new()),
            pressed: Cell::new(None),
        }
    }

    /// Whether `position`, in points, lies on the menu or its open submenu.
    pub fn contains(&self, position: Pos2) -> bool {
        self.menu_rect.get().contains(position) || self.submenu_rect.get().contains(position)
    }

    /// INVARIANT: Margins block clicks (`a_submenu_lets_no_click_through_to_the_menu_behind_it`)
    /// and hover (`a_submenu_lets_no_hover_through_to_the_menu_behind_it`) on covered rows.
    fn target_at(&self, position: Pos2) -> Option<Target> {
        let targets = if self.submenu_rect.get().contains(position) {
            self.submenu_targets.borrow()
        } else if self.menu_rect.get().contains(position) {
            self.menu_targets.borrow()
        } else {
            return None;
        };
        let mut targets = targets.iter();
        targets
            .find(|target| target.rect.contains(position))
            .copied()
    }

    /// INVARIANT: Match press and release on the same row using each event's position.
    /// Egui checks only the last position (`a_click_counts_only_for_the_row_under_it`).
    fn take_click(&self, ctx: &Context, disabled: &[MenuAction]) -> Option<Entry> {
        ctx.input(|input| {
            let mut clicked = None;
            for event in &input.events {
                let Event::PointerButton {
                    pos,
                    button: PointerButton::Primary,
                    pressed,
                    ..
                } = event
                else {
                    continue;
                };
                let target = self.target_at(*pos).filter(|target| target.enabled);
                let row = target.map(|target| target.entry);
                if *pressed {
                    self.pressed.set(row);
                } else if let Some(entry) = self.pressed.take()
                    && row == Some(entry)
                    && entry.is_enabled(disabled)
                {
                    clicked = Some(entry);
                    if matches!(entry, Entry::Item(_)) {
                        // It closes the menu, so later clicks are not for it.
                        break;
                    }
                }
            }
            clicked
        })
    }

    fn update_submenu(&self, ctx: &Context, menu: Rect, rows: &[Row]) -> Option<Submenu> {
        let open = self.submenu.get();
        // Process the click first. The next egui pass picks up any later pointer movement.
        let clicked = rows.iter().find(|row| row.clicked);
        let Some(row) = clicked.or_else(|| rows.iter().find(|row| row.hovered)) else {
            return open;
        };
        let wanted = match row.entry {
            Entry::Submenu(submenu) if row.enabled => {
                let size = panel_size(submenu.entries());
                let covers_row = place_submenu(row.rect, menu, size, ctx.content_rect())
                    .contains(row.rect.center());
                // Opening over the hovered row would block scrolling.
                if covers_row && !row.clicked {
                    return open;
                }
                Some(submenu)
            }
            _ => None,
        };
        if wanted == open {
            return open;
        }
        // The straight way to a submenu's lower items leads over other rows.
        let rect = self.submenu_rect.get();
        if open.is_some()
            && !row.clicked
            && ctx.input(|input| input.pointer.is_moving_towards_rect(&rect))
        {
            // Recheck after egui's 100 ms motion window even if the pointer stops.
            ctx.request_repaint();
            return open;
        }
        self.submenu.set(wanted);
        self.submenu_rect.set(Rect::NOTHING);
        wanted
    }
}

pub struct ContextMenuView<'a> {
    pub menu: &'a ContextMenu,
    pub disabled: &'a [MenuAction],
}

/// A row that was drawn, and where the pointer hits it.
#[derive(Clone, Copy, Debug)]
struct Target {
    entry: Entry,
    rect: Rect,
    enabled: bool,
}

struct Row {
    entry: Entry,
    rect: Rect,
    enabled: bool,
    hovered: bool,
    clicked: bool,
}

/// Draws the menu over `behind`, whose panels are in `out` already.
pub(super) fn show(
    ctx: &Context,
    behind: &Screen<'_>,
    view: &ContextMenuView<'_>,
    out: &mut ViewOutput,
) {
    let menu = view.menu;
    let window = ctx.content_rect();
    let clicked = menu.take_click(ctx, view.disabled);
    if let Some(Entry::Item(action)) = clicked {
        out.actions.push(Action::Menu(action));
    }
    // Use the same hit test as clicks because egui can hover through panel edges.
    let pointer = ctx.pointer_hover_pos();
    let hovered = pointer.and_then(|position| menu.target_at(position));
    let mut drawing = Drawing {
        ctx,
        on_image: matches!(behind, Screen::Image(_)),
        disabled: view.disabled,
        clicked,
        hovered: hovered.map(|target| target.entry),
        out,
    };
    let layer = |area| LayerId::new(Order::Foreground, Id::unique(area));

    let rect = place_menu(menu.anchor, panel_size(&MENU_ENTRIES), window);
    let drawn = (&menu.menu_rect, &menu.menu_targets);
    let rows = drawing.panel(MENU, rect, &MENU_ENTRIES, drawn, |rows| {
        menu.update_submenu(ctx, rect, rows)
    });
    // In front of a toolbar or a toast that appears while the menu is open.
    ctx.move_to_top(layer(MENU));
    let Some(submenu) = menu.submenu.get() else {
        return;
    };
    let rect = menu.menu_rect.get();
    let opener = rows
        .iter()
        .find(|row| row.entry == Entry::Submenu(submenu))
        .map_or(rect, |row| row.rect);
    let entries = submenu.entries();
    let rect = place_submenu(opener, rect, panel_size(entries), window);
    let drawn = (&menu.submenu_rect, &menu.submenu_targets);
    drawing.panel(submenu.area(), rect, entries, drawn, |_| None);
    // Keep the submenu above the menu even when a click raises the menu.
    ctx.set_sublayer(layer(MENU), layer(submenu.area()));
}

struct Drawing<'a> {
    ctx: &'a Context,
    on_image: bool,
    disabled: &'a [MenuAction],
    clicked: Option<Entry>,
    hovered: Option<Entry>,
    out: &'a mut ViewOutput,
}

impl Drawing<'_> {
    /// Replace the last pass's bounds and hit targets after layout. `Rect::NOTHING`
    /// marks a newly opened panel.
    fn panel(
        &mut self,
        area: &str,
        rect: Rect,
        entries: &[Entry],
        (drawn_rect, drawn_targets): (&Cell<Rect>, &RefCell<Vec<Target>>),
        open_submenu: impl FnOnce(&[Row]) -> Option<Submenu>,
    ) -> Vec<Row> {
        let frame = frame().fill(self.fill(rect));
        let inner = (rect.size() - frame.total_margin().sum()).max(Vec2::ZERO);
        let mut scroll_area = ScrollArea::vertical()
            .auto_shrink([false; 2])
            .min_scrolled_height(0.0);
        if drawn_rect.get() == Rect::NOTHING {
            // Not where it was scrolled to when it was last open.
            scroll_area = scroll_area.vertical_scroll_offset(0.0);
        }
        let area = egui::Area::new(Id::unique(area))
            .order(Order::Foreground)
            .fixed_pos(rect.min)
            .constrain(false)
            // Show it at once, like the blur behind it.
            .fade_in(false)
            .show(self.ctx, |ui| {
                let content = frame.show(ui, |ui| {
                    ui.set_width(inner.x);
                    ui.set_height(inner.y);
                    let content = scroll_area.show(ui, |ui| {
                        let (rows, targets) = self.rows(ui, inner, entries);
                        drawn_targets.replace(targets);
                        let open = open_submenu(&rows);
                        for row in &rows {
                            paint(ui, row, open);
                        }
                        rows
                    });
                    content.inner
                });
                content.inner
            });
        redo_pass_if_resized(self.ctx, &area.response);
        let rect = area.response.rect;
        drawn_rect.set(rect);
        self.out.panels.push(Panel {
            rect,
            corner_radius: theme::PANEL_CORNER_RADIUS,
            opacity: 1.0,
        });
        area.inner
    }

    /// Resolve row interactions before painting so the whole panel reflects the same input.
    fn rows(&self, ui: &mut Ui, inner: Vec2, entries: &[Entry]) -> (Vec<Row>, Vec<Target>) {
        let size = vec2(inner.x, rows_height(entries));
        let (content, _) = ui.allocate_exact_size(size, Sense::hover());
        let mut visible = ui.clip_rect();
        if size.y > inner.y {
            // The scroll bar lies over the rows and has its own clicks.
            let bar = ui.spacing().scroll;
            visible.max.x = content.right() - bar.bar_width - bar.bar_outer_margin;
        }
        let mut top = content.top();
        entries
            .iter()
            .map(|entry| {
                let size = vec2(content.width(), entry.height());
                let rect = Rect::from_min_size(pos2(content.left(), top), size);
                top = rect.bottom();
                let enabled = entry.is_enabled(self.disabled);
                let row = Row {
                    entry: *entry,
                    rect,
                    enabled,
                    // Moving over a line keeps the submenu open.
                    hovered: *entry != Entry::Separator && self.hovered == Some(*entry),
                    clicked: self.clicked == Some(*entry),
                };
                let target = Target {
                    entry: *entry,
                    rect: rect.intersect(visible),
                    enabled,
                };
                (row, target)
            })
            .unzip()
    }

    /// INVARIANT: The shader blurs only the image. Make the menu opaque over other UI and
    /// fade with it to hide underlying text (`the_menu_is_opaque_over_other_ui`).
    fn fill(&self, rect: Rect) -> Color32 {
        let covered = if self.on_image {
            let below = self.out.panels.iter();
            below
                .filter(|panel| panel.rect.intersects(rect))
                .map(|panel| panel.opacity)
                .fold(0.0, f32::max)
        } else {
            1.0
        };
        theme::PANEL.lerp_to_gamma(self.ctx.global_style().visuals.window_fill, covered)
    }
}

fn paint(ui: &Ui, row: &Row, open: Option<Submenu>) {
    let painter = ui.painter();
    let muted = theme::TEXT_LABEL.gamma_multiply(0.45);
    let color = |enabled_color| if row.enabled { enabled_color } else { muted };
    let is_open = open.is_some_and(|submenu| row.entry == Entry::Submenu(submenu));
    if row.enabled && (row.hovered || is_open) {
        let fill = ui.visuals().widgets.hovered.weak_bg_fill;
        painter.rect_filled(row.rect, CornerRadius::same(ROW_RADIUS), fill);
    }
    let text = row.rect.shrink2(vec2(TEXT_PADDING, 0.0));
    let label = match row.entry {
        Entry::Separator => {
            let stroke = ui.visuals().widgets.noninteractive.bg_stroke;
            painter.hline(text.x_range(), row.rect.center().y, stroke);
            return;
        }
        Entry::Submenu(submenu) => {
            painter.text(
                text.right_center(),
                Align2::RIGHT_CENTER,
                icons::CARET_RIGHT,
                FontId::new(ARROW_SIZE, icons::family()),
                color(theme::TEXT_LABEL),
            );
            submenu.label()
        }
        Entry::Item(action) => action.label(),
    };
    let font = TextStyle::Button.resolve(ui.style());
    let mut label_width = text.width();
    if let Entry::Item(action) = row.entry {
        let shortcut = painter.layout_no_wrap(
            action.shortcut(cfg!(target_os = "macos")).to_owned(),
            font.clone(),
            color(theme::TEXT_LABEL.gamma_multiply(0.8)),
        );
        let label = painter.layout_no_wrap(label.to_owned(), font.clone(), Color32::WHITE);
        if label.size().x + SHORTCUT_GAP + shortcut.size().x <= text.width() {
            let position = text.right_center() - vec2(shortcut.size().x, shortcut.size().y / 2.0);
            painter.galley(position, shortcut, muted);
        }
    } else {
        label_width -= ARROW_SIZE;
    }
    let mut job = LayoutJob::simple_singleline(label.to_owned(), font, color(theme::TEXT_VALUE));
    // Without any room, also with a negative width, this leaves only the "…".
    job.wrap = TextWrapping::truncate_at_width(label_width);
    let label = painter.layout_job(job);
    let position = text.left_center() - vec2(0.0, label.size().y / 2.0);
    painter.galley(position, label, muted);
}

fn rows_height(entries: &[Entry]) -> f32 {
    entries.iter().map(|entry| entry.height()).sum()
}

fn frame() -> Frame {
    theme::panel_frame().inner_margin(Margin::same(PADDING))
}

fn panel_size(entries: &[Entry]) -> Vec2 {
    let margin = frame().total_margin().sum();
    vec2(WIDTH, rows_height(entries) + margin.y)
}

/// Moves a panel at `position` into `room`, and shrinks one that is too large.
fn fit(position: Pos2, size: Vec2, room: Rect) -> Rect {
    let size = size.min(room.size()).max(Vec2::ZERO);
    let position = position.min(room.max - size).max(room.min);
    Rect::from_min_size(position, size)
}

/// Right of and below the pointer, or as near to that as the window allows.
fn place_menu(anchor: Pos2, size: Vec2, window: Rect) -> Rect {
    fit(anchor, size, window.shrink(EDGE))
}

/// Keep the opener clear so a second click cannot select an item. Overlap it only
/// when the window lacks space both beside the menu and above or below the opener.
fn place_submenu(opener: Rect, menu: Rect, size: Vec2, window: Rect) -> Rect {
    let room = window.shrink(EDGE);
    let right = menu.right() + SUBMENU_GAP;
    let left = menu.left() - SUBMENU_GAP - size.x;
    let top = opener.top() - frame().total_margin().top;
    if right + size.x <= room.right() {
        return fit(pos2(right, top), size, room);
    }
    if left >= room.left() {
        return fit(pos2(left, top), size, room);
    }
    // The opener may be scrolled out of the window.
    let split = |y: f32| y.min(room.bottom()).max(room.top());
    let below = room.with_min_y(split(opener.bottom()));
    let above = room.with_max_y(split(opener.top()));
    let space = if below.height() >= size.y.min(above.height()) {
        below
    } else {
        above
    };
    let position = pos2(opener.left() + TEXT_PADDING, opener.bottom());
    if space.height() < size.y.min(MIN_SUBMENU_HEIGHT) {
        return fit(position, size, room);
    }
    fit(position, size, space)
}

#[cfg(test)]
mod tests;
