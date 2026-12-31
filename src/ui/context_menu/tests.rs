use std::time::Duration;

use egui::{Event, Modifiers, PointerButton, RawInput, Shape, ViewportId};

use super::super::Notice;
use super::super::strip::{GalleryItem, GalleryItemState, GalleryView};
use super::super::view::{self, ImageView, OutputStatusLine, Toast};
use super::*;
use crate::cli::{BackgroundMode, ToolbarMode};
use crate::gpu::MAX_BLUR_PANELS;

const SIZE: Vec2 = vec2(1200.0, 800.0);
/// Clear of every panel, with room for the menu and a submenu on the right.
const CANVAS: Pos2 = pos2(200.0, 150.0);

/// Where tests find the rows of a drawn menu, in points.
impl ContextMenu {
    /// The middle of an item. `None` while its submenu is closed.
    pub fn item(&self, action: MenuAction) -> Option<Pos2> {
        self.row(Entry::Item(action))
    }

    /// The middle of the row that opens the submenu of an item.
    pub fn opener(&self, action: MenuAction) -> Option<Pos2> {
        let submenu = [Submenu::View, Submenu::Navigate]
            .into_iter()
            .find(|submenu| submenu.entries().contains(&Entry::Item(action)))?;
        self.row(Entry::Submenu(submenu))
    }

    fn row(&self, entry: Entry) -> Option<Pos2> {
        let open = self
            .submenu
            .get()
            .map_or(&[][..], |submenu| submenu.entries());
        [
            (&MENU_ENTRIES[..], self.menu_rect.get()),
            (open, self.submenu_rect.get()),
        ]
        .into_iter()
        .find_map(|(entries, rect)| {
            let index = entries.iter().position(|other| *other == entry)?;
            let top = rect.top() + frame().total_margin().top + rows_height(&entries[..index]);
            Some(pos2(rect.center().x, top + entry.height() / 2.0))
        })
    }
}

/// What lies behind the menu.
#[derive(Clone, Copy, Debug)]
enum Behind {
    Welcome,
    Image,
    /// With the sidebar, the strip and a toast.
    Everything,
}

struct Pass {
    out: ViewOutput,
    shapes: Vec<egui::epaint::ClippedShape>,
    repaint_delay: Duration,
}

/// Runs passes on a clock of its own.
struct Driver {
    ctx: Context,
    time: f64,
    size: Vec2,
    behind: Behind,
    disabled: Vec<MenuAction>,
}

impl Driver {
    fn new(size: Vec2, behind: Behind) -> Self {
        let ctx = Context::default();
        theme::install(&ctx);
        Self {
            ctx,
            time: 0.0,
            size,
            behind,
            disabled: Vec::new(),
        }
    }

    fn pass(&mut self, menu: Option<&ContextMenu>, events: Vec<Event>) -> Pass {
        self.time += 0.2;
        let items: Vec<_> = (0..20)
            .map(|_| GalleryItem {
                file_name: "image.jxl",
                state: GalleryItemState::Loading,
            })
            .collect();
        let everything = matches!(self.behind, Behind::Everything);
        let screen = match self.behind {
            Behind::Welcome => Screen::Welcome,
            Behind::Image | Behind::Everything => Screen::Image(ImageView {
                file_name: "image.jxl",
                position: Some((1, 20)),
                info_visible: everything,
                sections: &[],
                status: OutputStatusLine {
                    hdr_output: true,
                    detail: "600 nits peak",
                    warnings: &[],
                },
                exposure_stops: 0.0,
                background: BackgroundMode::Black,
                toolbar: if everything {
                    ToolbarMode::Pinned
                } else {
                    ToolbarMode::Hidden
                },
                gallery_visible: everything,
                gallery: everything.then_some(GalleryView {
                    items: &items,
                    active_index: Some(0),
                    scroll_to_active: false,
                }),
            }),
        };
        let notice = Notice::error("Failed to open image.jxl");
        let toast = everything.then_some(Toast {
            notice: &notice,
            age: Duration::from_secs(1),
        });
        let view = menu.map(|menu| ContextMenuView {
            menu,
            disabled: &self.disabled,
        });
        let with_menu = view.as_ref().map(|view| Screen::WithMenu(&screen, view));
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, self.size)),
            time: Some(self.time),
            events,
            ..RawInput::default()
        };
        let mut out = ViewOutput::default();
        let mut output = self.ctx.run_ui(input, |ui| {
            let pass = view::show(
                ui.ctx(),
                with_menu.as_ref().unwrap_or(&screen),
                toast.as_ref(),
                None,
            );
            // Like `UiRuntime::run`.
            out.actions.extend(pass.actions);
            out.panels = pass.panels;
        });
        output.textures_delta.clear();
        Pass {
            out,
            shapes: output.shapes,
            repaint_delay: output.viewport_output[&ViewportId::ROOT].repaint_delay,
        }
    }

    /// Lets the pointer rest at `position`.
    fn hover(&mut self, menu: &ContextMenu, position: Pos2) -> Pass {
        self.pass(Some(menu), vec![Event::PointerMoved(position)]);
        self.pass(Some(menu), Vec::new());
        self.pass(Some(menu), Vec::new())
    }

    fn click(&mut self, menu: &ContextMenu, position: Pos2) -> Pass {
        self.hover(menu, position);
        self.pass(Some(menu), vec![press(position), release(position)])
    }

    /// Opens the menu at `anchor`.
    fn open(&mut self, anchor: Pos2) -> ContextMenu {
        let menu = ContextMenu::new(anchor);
        self.pass(Some(&menu), Vec::new());
        menu
    }
}

fn button(button: PointerButton, pressed: bool, pos: Pos2) -> Event {
    Event::PointerButton {
        pos,
        button,
        pressed,
        modifiers: Modifiers::NONE,
    }
}

fn press(at: Pos2) -> Event {
    button(PointerButton::Primary, true, at)
}

fn release(at: Pos2) -> Event {
    button(PointerButton::Primary, false, at)
}

fn assert_inside(rect: Rect, window: Rect, case: &str) {
    assert!(window.expand(0.01).contains_rect(rect), "{case}: {rect:?}");
}

#[test]
fn the_menu_has_the_agreed_structure() {
    let titles = |entries: &[Entry]| -> Vec<&str> {
        entries
            .iter()
            .map(|entry| match entry {
                Entry::Item(action) => action.label(),
                Entry::Submenu(submenu) => submenu.label(),
                Entry::Separator => "-",
            })
            .collect()
    };
    let reveal = if cfg!(target_os = "windows") {
        "Show in Explorer"
    } else if cfg!(target_os = "macos") {
        "Show in Finder"
    } else {
        "Show in Folder"
    };
    assert_eq!(
        titles(&MENU_ENTRIES),
        [
            "Copy Image",
            "Copy Path",
            "Paste",
            "-",
            "View",
            "Navigate",
            "-",
            "Reload",
            reveal,
            "Move to Trash",
            "-",
            "New Window",
            "Close Window",
        ]
    );
    assert_eq!(
        titles(Submenu::View.entries()),
        [
            "Fit to Window",
            "Actual Size",
            "Rotate Right",
            "Rotate Left",
            "Reset View",
            "Fullscreen",
        ]
    );
    let navigate = titles(Submenu::Navigate.entries());
    assert_eq!(navigate, ["Previous", "Next", "First", "Last"]);

    let items: Vec<_> = MENU_ENTRIES
        .iter()
        .flat_map(|entry| match entry {
            Entry::Submenu(submenu) => submenu.entries(),
            _ => std::slice::from_ref(entry),
        })
        .filter_map(|entry| match entry {
            Entry::Item(action) => Some(*action),
            _ => None,
        })
        .collect();
    assert_eq!(items, MenuAction::ALL);
}

#[test]
fn a_line_keeps_the_window_items_apart_from_the_file_items() {
    let mut driver = Driver::new(SIZE, Behind::Image);
    let menu = driver.open(CANVAS);
    let row = |action| menu.item(action).unwrap();
    let (trash, new) = (row(MenuAction::MoveToTrash), row(MenuAction::NewWindow));
    assert!((new.y - trash.y - ROW_HEIGHT - SEPARATOR_HEIGHT).abs() < 0.01);
    // Nothing comes after them.
    let bottom = menu.menu_rect.get().bottom() - frame().total_margin().bottom;
    let close = row(MenuAction::CloseWindow);
    assert!((close.y + ROW_HEIGHT / 2.0 - bottom).abs() < 0.01);

    // The line itself does nothing.
    let line = pos2(trash.x, f32::midpoint(trash.y, new.y));
    let pass = driver.click(&menu, line);
    assert_eq!(pass.out.actions, []);
    assert!(!is_highlighted(&pass, line));
}

#[test]
fn every_label_and_shortcut_fits_and_has_its_glyphs() {
    let mut driver = Driver::new(SIZE, Behind::Image);
    driver.pass(None, Vec::new());
    let font = TextStyle::Button.resolve(&driver.ctx.global_style());
    let room = WIDTH - frame().total_margin().sum().x - 2.0 * TEXT_PADDING;
    driver.ctx.fonts_mut(|fonts| {
        for action in MenuAction::ALL {
            for macos in [false, true] {
                let mut width = SHORTCUT_GAP;
                for text in [action.label(), action.shortcut(macos)] {
                    assert!(fonts.has_glyphs(&font, text), "{text}");
                    let galley =
                        fonts.layout_no_wrap(text.to_owned(), font.clone(), Color32::WHITE);
                    width += galley.size().x;
                }
                assert!(width <= room, "{action:?}: {width} > {room}");
            }
        }
    });
}

#[test]
fn the_menu_stays_in_the_window_and_a_submenu_beside_it() {
    for size in [SIZE, vec2(480.0, 330.0), vec2(2560.0, 1440.0)] {
        let window = Rect::from_min_size(Pos2::ZERO, size);
        for x in [0.0, 10.0, size.x / 2.0, size.x - 10.0, size.x] {
            for y in [0.0, 10.0, size.y / 2.0, size.y - 10.0, size.y] {
                for opener in [MenuAction::FitToWindow, MenuAction::Previous] {
                    let case = format!("{size:?} at {x}, {y}, {opener:?}");
                    let mut driver = Driver::new(size, Behind::Image);
                    let menu = driver.open(pos2(x, y));
                    let rect = menu.menu_rect.get();
                    assert_inside(rect, window.shrink(EDGE), &case);
                    assert_eq!(rect.size(), panel_size(&MENU_ENTRIES), "{case}");
                    // At the pointer, or as near as possible.
                    let wanted = pos2(x, y).max(window.min + Vec2::splat(EDGE));
                    let moved = wanted - rect.min;
                    assert!(moved.x >= -0.01 && moved.y >= -0.01, "{case}: {rect:?}");
                    if moved.x > 0.01 {
                        assert!((rect.right() - (size.x - EDGE)).abs() < 0.01, "{case}");
                    }
                    if moved.y > 0.01 {
                        assert!((rect.bottom() - (size.y - EDGE)).abs() < 0.01, "{case}");
                    }

                    let row = menu.opener(opener).unwrap();
                    driver.hover(&menu, row);
                    let submenu = menu.submenu_rect.get();
                    assert_inside(submenu, window.shrink(EDGE), &case);
                    let fits_right = rect.right() + SUBMENU_GAP + submenu.width() <= size.x - EDGE;
                    if fits_right {
                        assert!(submenu.left() >= rect.right(), "{case}: {submenu:?}");
                    } else {
                        // Every one of these windows has room on the left then,
                        // or neither side has any.
                        let fits_left = rect.left() - SUBMENU_GAP - submenu.width() >= EDGE;
                        assert_eq!(submenu.right() <= rect.left(), fits_left, "{case}");
                    }
                    assert!(!submenu.contains(row), "{case}: {submenu:?}");
                }
            }
        }
    }
}

#[test]
fn a_submenu_flips_to_the_left_without_room_on_the_right() {
    let mut driver = Driver::new(SIZE, Behind::Image);
    for (x, is_right) in [(100.0, true), (SIZE.x - 300.0, false)] {
        let menu = driver.open(pos2(x, 100.0));
        driver.hover(&menu, menu.opener(MenuAction::FitToWindow).unwrap());
        let (rect, submenu) = (menu.menu_rect.get(), menu.submenu_rect.get());
        if is_right {
            assert!((submenu.left() - rect.right() - SUBMENU_GAP).abs() < 0.01);
        } else {
            assert!((rect.left() - submenu.right() - SUBMENU_GAP).abs() < 0.01);
        }
        // Its first item is level with the row that opened it.
        let first = menu.item(MenuAction::FitToWindow).unwrap();
        let opener = menu.opener(MenuAction::FitToWindow).unwrap();
        assert!((first.y - opener.y).abs() < 0.01);
    }
}

/// Clicks everything in one panel of the menu while scrolling through it.
/// Returns what was there.
fn explore(driver: &mut Driver, menu: &ContextMenu, entries: &[Entry]) -> Vec<Entry> {
    let submenu = menu.submenu.get();
    let mut found = Vec::new();
    // More steps than the rows are high.
    for _ in 0..15 {
        let drawn = match submenu {
            Some(_) => menu.submenu_rect.get(),
            None => menu.menu_rect.get(),
        };
        assert_inside(
            drawn,
            Rect::from_min_size(Pos2::ZERO, driver.size),
            "a panel",
        );
        let mut y = drawn.top() + 8.0;
        while y < drawn.bottom() - 7.0 {
            let pass = driver.click(menu, pos2(drawn.center().x, y));
            for action in pass.out.actions {
                let Action::Menu(action) = action else {
                    panic!("{action:?}");
                };
                if !found.contains(&Entry::Item(action)) {
                    found.push(Entry::Item(action));
                }
            }
            if menu.submenu.get() != submenu {
                let opened = menu.submenu.get().map(Entry::Submenu);
                found.extend(opened.filter(|entry| !found.contains(entry)));
                menu.submenu.set(submenu);
                menu.submenu_rect.set(Rect::NOTHING);
                driver.pass(Some(menu), vec![Event::PointerMoved(Pos2::ZERO)]);
            }
            y += 9.0;
        }
        if drawn.height() >= panel_size(entries).y {
            break;
        }
        let wheel = Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: vec2(0.0, -20.0),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers: Modifiers::NONE,
        };
        driver.pass(Some(menu), vec![Event::PointerMoved(drawn.center()), wheel]);
        for _ in 0..4 {
            driver.pass(Some(menu), Vec::new());
        }
    }
    found
}

#[test]
fn everything_can_be_reached_in_a_very_small_window() {
    for size in [
        vec2(260.0, 700.0),
        vec2(900.0, 100.0),
        vec2(200.0, 150.0),
        vec2(120.0, 60.0),
    ] {
        for submenu in [None, Some(Submenu::View), Some(Submenu::Navigate)] {
            let mut driver = Driver::new(size, Behind::Image);
            let menu = driver.open((size / 2.0).to_pos2());
            menu.submenu.set(submenu);
            driver.pass(Some(&menu), Vec::new());
            let entries = submenu.map_or(&MENU_ENTRIES[..], Submenu::entries);
            let found = explore(&mut driver, &menu, entries);
            for entry in entries.iter().filter(|entry| **entry != Entry::Separator) {
                assert!(found.contains(entry), "{size:?}: {entry:?} in {found:?}");
            }
        }
    }
}

#[test]
fn a_reopened_menu_starts_at_its_top() {
    let mut driver = Driver::new(vec2(200.0, 100.0), Behind::Image);
    let menu = driver.open(pos2(10.0, 10.0));
    let first = menu.menu_rect.get().center_top() + vec2(0.0, 20.0);
    explore(&mut driver, &menu, &MENU_ENTRIES);
    driver.pass(None, Vec::new());
    let menu = driver.open(pos2(10.0, 10.0));
    let actions = driver.click(&menu, first).out.actions;
    assert_eq!(actions, [Action::Menu(MenuAction::CopyImage)]);
}

#[test]
fn a_click_on_an_item_reports_it_once() {
    for action in MenuAction::ALL {
        let mut driver = Driver::new(SIZE, Behind::Everything);
        let menu = driver.open(CANVAS);
        if let Some(opener) = menu.opener(action) {
            assert_eq!(menu.item(action), None);
            driver.hover(&menu, opener);
        }
        let item = menu.item(action).unwrap();
        assert!(menu.contains(item));
        let pass = driver.click(&menu, item);
        assert_eq!(pass.out.actions, [Action::Menu(action)]);
    }
}

#[test]
fn a_disabled_item_is_muted_and_does_nothing() {
    let mut driver = Driver::new(SIZE, Behind::Image);
    driver.disabled = vec![MenuAction::CopyPath, MenuAction::ResetView];
    driver
        .disabled
        .extend(Submenu::Navigate.entries().iter().map(|entry| match entry {
            Entry::Item(action) => *action,
            _ => unreachable!("only items"),
        }));
    let menu = driver.open(CANVAS);
    driver.hover(&menu, menu.opener(MenuAction::ResetView).unwrap());
    for action in [MenuAction::CopyPath, MenuAction::ResetView] {
        if menu.item(action).is_none() {
            driver.hover(&menu, menu.opener(action).unwrap());
        }
        let row = menu.item(action).unwrap();
        let pass = driver.click(&menu, row);
        assert_eq!(pass.out.actions, [], "{action:?}");
        let colors = text_colors(&pass, row.y);
        assert_eq!(colors.len(), 2, "a label and its shortcut");
        let muted = theme::TEXT_LABEL.gamma_multiply(0.45);
        assert!(colors.iter().all(|color| *color == muted), "{colors:?}");
        assert!(!is_highlighted(&pass, row));
    }
    // An enabled one stands out from its shortcut and from disabled ones.
    let row = menu.item(MenuAction::CopyImage).unwrap();
    let pass = driver.hover(&menu, row);
    let colors = text_colors(&pass, row.y);
    assert!(colors.contains(&theme::TEXT_VALUE), "{colors:?}");
    assert!(colors[0] != colors[1], "{colors:?}");
    assert!(is_highlighted(&pass, row));
    // A submenu without anything to click stays closed.
    let navigate = menu.opener(MenuAction::Next).unwrap();
    driver.click(&menu, navigate);
    assert_eq!(menu.submenu.get(), None);
}

/// The colors of the texts in the row whose middle is at `y`.
fn text_colors(pass: &Pass, y: f32) -> Vec<Color32> {
    pass.shapes
        .iter()
        .filter_map(|clipped| match &clipped.shape {
            Shape::Text(text) if (text.visual_bounding_rect().center().y - y).abs() < 6.0 => {
                Some(text.galley.job.sections[0].format.color)
            }
            _ => None,
        })
        .collect()
}

fn is_highlighted(pass: &Pass, position: Pos2) -> bool {
    pass.shapes.iter().any(|clipped| match &clipped.shape {
        Shape::Rect(rect) => {
            rect.rect.contains(position) && rect.rect.height() <= ROW_HEIGHT && rect.fill.a() > 0
        }
        _ => false,
    })
}

#[test]
fn hovering_or_clicking_a_row_opens_its_submenu_and_other_rows_close_it() {
    let mut driver = Driver::new(SIZE, Behind::Image);
    let menu = driver.open(CANVAS);
    let view = menu.opener(MenuAction::ActualSize).unwrap();
    let navigate = menu.opener(MenuAction::Next).unwrap();
    driver.hover(&menu, view);
    assert_eq!(menu.submenu.get(), Some(Submenu::View));
    // Clicking it keeps it open, and nothing else happens.
    assert_eq!(driver.click(&menu, view).out.actions, []);
    assert_eq!(menu.submenu.get(), Some(Submenu::View));
    // It stays while the pointer is on it or off the menu.
    let pass = driver.hover(&menu, menu.item(MenuAction::ActualSize).unwrap());
    assert!(is_highlighted(&pass, view));
    driver.hover(&menu, pos2(5.0, 5.0));
    assert_eq!(menu.submenu.get(), Some(Submenu::View));

    let pass = driver.hover(&menu, navigate);
    assert_eq!(menu.submenu.get(), Some(Submenu::Navigate));
    assert!(is_highlighted(&pass, navigate));
    assert!(!is_highlighted(&pass, view));
    driver.hover(&menu, menu.item(MenuAction::Paste).unwrap());
    assert_eq!(menu.submenu.get(), None);
    assert!(!menu.contains(menu.menu_rect.get().right_center() + vec2(50.0, 0.0)));

    // A tap has no movement before it.
    let menu = driver.open(CANVAS);
    driver.click(&menu, navigate);
    assert_eq!(menu.submenu.get(), Some(Submenu::Navigate));
}

#[test]
fn the_straight_way_to_a_submenu_does_not_close_it() {
    let mut driver = Driver::new(SIZE, Behind::Image);
    let menu = driver.open(CANVAS);
    let from = menu.opener(MenuAction::Fullscreen).unwrap();
    driver.hover(&menu, from);
    let to = menu.item(MenuAction::Fullscreen).unwrap();
    // As fast as a hand moves, in passes of 10 ms.
    let mut crossed = false;
    for step in 1_u8..=20 {
        driver.time -= 0.19;
        let position = from.lerp(to, f32::from(step) / 20.0);
        driver.pass(Some(&menu), vec![Event::PointerMoved(position)]);
        let navigate = menu.opener(MenuAction::Next).unwrap();
        crossed |= menu.menu_rect.get().contains(position)
            && (position.y - navigate.y).abs() < ROW_HEIGHT / 2.0;
        assert_eq!(menu.submenu.get(), Some(Submenu::View), "{position:?}");
    }
    assert!(crossed, "the way leads over Navigate");

    // A pointer that stops on the way opens what it rests on.
    driver.hover(&menu, from);
    let navigate = menu.opener(MenuAction::Next).unwrap();
    for step in 1_u8..=5 {
        driver.time -= 0.19;
        let position = from.lerp(navigate + vec2(60.0, 0.0), f32::from(step) / 5.0);
        driver.pass(Some(&menu), vec![Event::PointerMoved(position)]);
    }
    assert_eq!(menu.submenu.get(), Some(Submenu::View));
    let mut passes = 0;
    while menu.submenu.get() == Some(Submenu::View) {
        passes += 1;
        assert!(passes < 10);
        let pass = driver.pass(Some(&menu), Vec::new());
        // It needs no other input for that.
        let is_open = menu.submenu.get() == Some(Submenu::View);
        assert!(!is_open || pass.repaint_delay < Duration::from_secs(1));
    }
    assert_eq!(menu.submenu.get(), Some(Submenu::Navigate));
}

#[test]
fn an_open_menu_repaints_only_after_input() {
    for behind in [Behind::Welcome, Behind::Image] {
        let mut driver = Driver::new(SIZE, behind);
        let menu = driver.open(CANVAS);
        driver.hover(&menu, menu.opener(MenuAction::ActualSize).unwrap());
        driver.hover(&menu, menu.item(MenuAction::ActualSize).unwrap());
        let settled = driver.pass(Some(&menu), Vec::new());
        let idle = driver.pass(Some(&menu), Vec::new());
        assert_eq!(idle.repaint_delay, Duration::MAX, "{behind:?}");
        assert!(idle.shapes == settled.shapes, "{behind:?}");
        // Nothing is left after closing it.
        driver.pass(None, Vec::new());
        driver.pass(None, Vec::new());
        let closed = driver.pass(None, Vec::new());
        assert_eq!(closed.repaint_delay, Duration::MAX, "{behind:?}");
        assert_eq!(closed.out.panels, []);
    }
}

#[test]
fn the_menu_and_a_submenu_are_frosted_beside_all_other_panels() {
    let mut driver = Driver::new(SIZE, Behind::Everything);
    let others = driver.pass(None, Vec::new()).out.panels;
    assert_eq!(others.len(), 3, "the sidebar, the toolbar and the toast");
    let menu = driver.open(CANVAS);
    let pass = driver.hover(&menu, menu.opener(MenuAction::ActualSize).unwrap());
    let panel = |rect| Panel {
        rect,
        corner_radius: theme::PANEL_CORNER_RADIUS,
        opacity: 1.0,
    };
    let mut expected = others;
    expected.push(panel(menu.menu_rect.get()));
    expected.push(panel(menu.submenu_rect.get()));
    assert_eq!(pass.out.panels, expected);
    assert_eq!(expected.len(), MAX_BLUR_PANELS);
}

/// The fill of the panel at `rect`.
fn fill_at(pass: &Pass, rect: Rect) -> Color32 {
    fn find(shape: &Shape, rect: Rect) -> Option<Color32> {
        match shape {
            // The shadow and the panel itself.
            Shape::Vec(shapes) => shapes.iter().find_map(|shape| find(shape, rect)),
            Shape::Rect(shape) => (shape.rect.expand(1.5).contains_rect(rect)
                && rect.expand(1.5).contains_rect(shape.rect))
            .then_some(shape.fill),
            _ => None,
        }
    }
    let mut shapes = pass.shapes.iter();
    let fill = shapes.find_map(|clipped| find(&clipped.shape, rect));
    fill.expect("the panel's background")
}

#[test]
fn the_menu_is_opaque_over_other_ui() {
    let cases = [
        (Behind::Image, CANVAS, false),
        (Behind::Everything, CANVAS, false),
        // Over the sidebar, and over the toolbar.
        (Behind::Everything, pos2(SIZE.x - 300.0, 100.0), true),
        (Behind::Everything, pos2(300.0, SIZE.y - 30.0), true),
        // The logo and the button are no panels.
        (Behind::Welcome, SIZE.to_pos2() / 2.0, true),
    ];
    for (behind, anchor, is_opaque) in cases {
        let mut driver = Driver::new(SIZE, behind);
        driver.pass(None, Vec::new());
        let menu = driver.open(anchor);
        let pass = driver.pass(Some(&menu), Vec::new());
        let fill = fill_at(&pass, menu.menu_rect.get());
        let case = format!("{behind:?} at {anchor:?}");
        if is_opaque {
            assert_eq!(fill, Color32::from_rgb(29, 29, 29), "{case}");
        } else {
            assert_eq!(fill, theme::PANEL, "{case}");
        }
        // It lies in front of all of it.
        let middle = menu.menu_rect.get().center();
        let front = driver.ctx.layer_id_at(middle).unwrap();
        assert_eq!(front.id, Id::unique(MENU), "{case}");
    }
}

#[test]
fn a_submenu_over_its_menu_is_opaque_and_stays_in_front() {
    let mut driver = Driver::new(vec2(300.0, 600.0), Behind::Image);
    let menu = driver.open(pos2(20.0, 20.0));
    driver.hover(&menu, menu.opener(MenuAction::Next).unwrap());
    let (rect, submenu) = (menu.menu_rect.get(), menu.submenu_rect.get());
    let overlap = rect.intersect(submenu);
    assert!(overlap.is_positive());
    // A click on the menu brings egui's areas to the front.
    let pass = driver.click(&menu, menu.opener(MenuAction::Next).unwrap());
    assert_eq!(fill_at(&pass, submenu), Color32::from_rgb(29, 29, 29));
    driver.pass(Some(&menu), Vec::new());
    let front = driver.ctx.layer_id_at(overlap.center()).unwrap();
    assert_eq!(front.id, Id::unique(NAVIGATE_SUBMENU));
}

/// Sends `events` before a single pass, and again with a pass after each.
/// Returns the items that ran, which must be the same.
fn run_events(
    disabled: &[MenuAction],
    opener: Option<MenuAction>,
    events: impl Fn(&ContextMenu) -> Vec<Event>,
) -> Vec<Action> {
    run_events_in(SIZE, CANVAS, disabled, opener, events)
}

/// The same in a window of `size`, with the menu opened at `anchor`.
fn run_events_in(
    size: Vec2,
    anchor: Pos2,
    disabled: &[MenuAction],
    opener: Option<MenuAction>,
    events: impl Fn(&ContextMenu) -> Vec<Event>,
) -> Vec<Action> {
    let [batched, single] = [true, false].map(|batched| {
        let mut driver = Driver::new(size, Behind::Image);
        driver.disabled = disabled.to_vec();
        let menu = driver.open(anchor);
        if let Some(opener) = opener {
            driver.hover(&menu, menu.opener(opener).unwrap());
        }
        let events = events(&menu);
        if batched {
            return driver.pass(Some(&menu), events).out.actions;
        }
        let mut actions = Vec::new();
        for event in events {
            actions.extend(driver.pass(Some(&menu), vec![event]).out.actions);
        }
        actions
    });
    assert_eq!(batched, single);
    batched
}

#[test]
fn a_click_counts_only_for_the_row_under_it() {
    use Event::PointerMoved;
    use MenuAction::{CopyPath, FitToWindow, MoveToTrash, Paste, ResetView, Reveal};
    let at = |menu: &ContextMenu, action| menu.item(action).unwrap();
    let ran = |action| vec![Action::Menu(action)];

    // The pointer moves on before the pass.
    let actions = run_events(&[], None, |menu| {
        let (a, b) = (at(menu, Reveal), at(menu, MoveToTrash));
        vec![PointerMoved(a), press(a), release(a), PointerMoved(b)]
    });
    assert_eq!(actions, ran(Reveal));
    // Down on one row and up on another runs neither, however near they are.
    for distance in [ROW_HEIGHT, 4.0] {
        let actions = run_events(&[], None, |menu| {
            let border = at(menu, Reveal) + vec2(0.0, ROW_HEIGHT / 2.0);
            let half = vec2(0.0, distance / 2.0);
            let (a, b) = (border - half, border + half);
            vec![PointerMoved(a), press(a), PointerMoved(b), release(b)]
        });
        assert_eq!(actions, [], "{distance}");
    }
    let actions = run_events(&[], None, |menu| {
        let (a, b) = (at(menu, Reveal), at(menu, MoveToTrash));
        vec![press(b), release(a), PointerMoved(b)]
    });
    assert_eq!(actions, []);
    // The pointer may leave the row in between.
    let actions = run_events(&[], None, |menu| {
        let (a, b) = (at(menu, Reveal), at(menu, MoveToTrash));
        vec![press(a), PointerMoved(b), PointerMoved(a), release(a)]
    });
    assert_eq!(actions, ran(Reveal));

    // A disabled row, on either end of the click.
    for is_press in [true, false] {
        let actions = run_events(&[CopyPath], None, |menu| {
            let (off, on) = (at(menu, CopyPath), at(menu, Paste));
            let (a, b) = if is_press { (off, on) } else { (on, off) };
            vec![press(a), release(b), PointerMoved(on)]
        });
        assert_eq!(actions, []);
    }
    let actions = run_events(&[CopyPath], None, |menu| {
        let (off, on) = (at(menu, CopyPath), at(menu, Paste));
        vec![press(off), release(off), PointerMoved(on)]
    });
    assert_eq!(actions, []);

    // Items of a submenu, also if the pointer then closes it.
    for next in [ResetView, MoveToTrash] {
        let actions = run_events(&[], Some(FitToWindow), |menu| {
            let (a, b) = (at(menu, FitToWindow), at(menu, next));
            vec![PointerMoved(a), press(a), release(a), PointerMoved(b)]
        });
        assert_eq!(actions, ran(FitToWindow));
        let actions = run_events(&[], Some(FitToWindow), |menu| {
            let (a, b) = (at(menu, FitToWindow), at(menu, next));
            vec![press(a), PointerMoved(b), release(b)]
        });
        assert_eq!(actions, []);
    }

    // Off the menu, and with the secondary button.
    for is_press in [true, false] {
        let actions = run_events(&[], None, |menu| {
            let (off, on) = (pos2(20.0, 20.0), at(menu, Reveal));
            let (a, b) = if is_press { (off, on) } else { (on, off) };
            vec![press(a), PointerMoved(on), release(b), PointerMoved(on)]
        });
        assert_eq!(actions, []);
    }
    let actions = run_events(&[], None, |menu| {
        let a = at(menu, Reveal);
        [true, false]
            .map(|pressed| button(PointerButton::Secondary, pressed, a))
            .to_vec()
    });
    assert_eq!(actions, []);
}

#[test]
fn a_click_on_a_muted_row_does_nothing_even_if_it_is_enabled_meanwhile() {
    let mut driver = Driver::new(SIZE, Behind::Image);
    driver.disabled = vec![MenuAction::MoveToTrash];
    let menu = driver.open(CANVAS);
    let row = menu.item(MenuAction::MoveToTrash).unwrap();
    driver.disabled.clear();
    let pass = driver.pass(Some(&menu), vec![press(row), release(row)]);
    assert_eq!(pass.out.actions, []);
    // The other way round, it does nothing either.
    driver.disabled = vec![MenuAction::MoveToTrash];
    let pass = driver.pass(Some(&menu), vec![press(row), release(row)]);
    assert_eq!(pass.out.actions, []);
}

#[test]
fn a_double_click_before_a_pass_runs_an_item_once() {
    let mut driver = Driver::new(SIZE, Behind::Image);
    let menu = driver.open(CANVAS);
    let a = menu.item(MenuAction::Reveal).unwrap();
    let b = menu.item(MenuAction::MoveToTrash).unwrap();
    for second in [a, b] {
        let events = vec![press(a), release(a), press(second), release(second)];
        let actions = driver.pass(Some(&menu), events).out.actions;
        assert_eq!(actions, [Action::Menu(MenuAction::Reveal)]);
    }
}

#[test]
fn a_submenu_follows_a_pointer_that_moves_on_before_the_pass() {
    let mut driver = Driver::new(SIZE, Behind::Image);
    let menu = driver.open(CANVAS);
    let view = menu.opener(MenuAction::ActualSize).unwrap();
    let navigate = menu.opener(MenuAction::Next).unwrap();
    let paste = menu.item(MenuAction::Paste).unwrap();
    // Over one row and then the other: only where it ends counts.
    let moves = [view, navigate].map(Event::PointerMoved).to_vec();
    assert_eq!(driver.pass(Some(&menu), moves).out.actions, []);
    assert_eq!(menu.submenu.get(), Some(Submenu::Navigate));
    let moves = [view, paste].map(Event::PointerMoved).to_vec();
    driver.pass(Some(&menu), moves);
    driver.pass(Some(&menu), Vec::new());
    assert_eq!(menu.submenu.get(), None);

    // A click opens the row that it was on, and then the pointer decides.
    for (end, submenu) in [
        (view, Some(Submenu::View)),
        (navigate, Some(Submenu::Navigate)),
        (paste, None),
    ] {
        let events = vec![
            Event::PointerMoved(view),
            press(view),
            release(view),
            Event::PointerMoved(end),
        ];
        let pass = driver.pass(Some(&menu), events);
        assert_eq!(pass.out.actions, []);
        assert_eq!(menu.submenu.get(), Some(Submenu::View));
        if end != view {
            assert!(pass.repaint_delay < Duration::from_secs(1));
        }
        driver.pass(Some(&menu), Vec::new());
        driver.pass(Some(&menu), Vec::new());
        assert_eq!(menu.submenu.get(), submenu);
    }
}

#[test]
fn the_scroll_bar_clicks_no_row() {
    let mut driver = Driver::new(vec2(200.0, 150.0), Behind::Image);
    let menu = driver.open(pos2(10.0, 10.0));
    let row = menu.item(MenuAction::CopyPath).unwrap();
    assert_eq!(driver.click(&menu, row).out.actions.len(), 1);
    let bar = pos2(menu.menu_rect.get().right() - 10.0, row.y);
    assert_eq!(driver.click(&menu, bar).out.actions, []);
    // A menu that fits has no bar there.
    let mut driver = Driver::new(SIZE, Behind::Image);
    let menu = driver.open(CANVAS);
    let row = menu.item(MenuAction::CopyPath).unwrap();
    let end = pos2(menu.menu_rect.get().right() - 10.0, row.y);
    assert_eq!(driver.click(&menu, end).out.actions.len(), 1);
}

#[test]
fn a_window_of_any_size_gives_finite_sizes() {
    // None at all, the menu's margins, its padding and its texts, each from
    // both sides.
    let lengths = [
        0.0, 1.0, 7.9, 8.0, 8.1, 21.9, 22.0, 22.1, 41.9, 42.0, 42.1, 53.9, 54.0, 54.1, 300.0,
    ];
    let is_valid = |size: Vec2| size.is_finite() && size.x >= 0.0 && size.y >= 0.0;
    for size in lengths
        .into_iter()
        .flat_map(|x| lengths.map(|y| vec2(x, y)))
    {
        let window = Rect::from_min_size(Pos2::ZERO, size);
        let menu = place_menu(size.to_pos2(), panel_size(&MENU_ENTRIES), window);
        assert!(is_valid(menu.size()), "{size:?}: {menu:?}");
        for opener in [menu, menu.translate(vec2(0.0, -500.0))] {
            let submenu = place_submenu(opener, menu, panel_size(&VIEW_ENTRIES), window);
            assert!(is_valid(submenu.size()), "{size:?}: {submenu:?}");
        }

        for submenu in [None, Some(Submenu::View), Some(Submenu::Navigate)] {
            let mut driver = Driver::new(size, Behind::Image);
            let menu = driver.open((size / 2.0).to_pos2());
            menu.submenu.set(submenu);
            for _ in 0..3 {
                let pass = driver.pass(Some(&menu), Vec::new());
                let panels = &pass.out.panels;
                assert_eq!(panels.len(), 1 + usize::from(submenu.is_some()));
                for panel in panels {
                    let is_finite = panel.rect.is_finite();
                    assert!(
                        is_finite && is_valid(panel.rect.size()),
                        "{size:?}: {panel:?}"
                    );
                }
                for targets in [&menu.menu_targets, &menu.submenu_targets] {
                    for target in targets.borrow().iter() {
                        assert!(!target.rect.any_nan(), "{size:?}: {target:?}");
                    }
                }
                for clipped in &pass.shapes {
                    if let Shape::Text(text) = &clipped.shape {
                        let is_valid = text.pos.is_finite() && is_valid(text.galley.size());
                        assert!(is_valid, "{size:?}: {text:?}");
                    }
                }
            }
        }
    }
}

/// Windows too narrow for a submenu beside the menu, which then covers a part
/// of it. The second one is also too low, so both scroll.
const NARROW: Vec2 = vec2(300.0, 600.0);
const NARROW_AND_LOW: Vec2 = vec2(260.0, 290.0);

/// Places on the open View submenu that are none of its enabled rows, each over
/// Move to Trash in the menu behind it. With what they are, the window and the
/// disabled items.
fn covered_places() -> [(&'static str, Vec2, Pos2, Vec<MenuAction>); 3] {
    [
        ("the padding", NARROW, pos2(40.0, 245.0), Vec::new()),
        (
            "a disabled row",
            NARROW,
            pos2(100.0, 245.0),
            vec![MenuAction::RotateLeft],
        ),
        (
            "the scroll bar",
            NARROW_AND_LOW,
            pos2(244.0, 235.0),
            Vec::new(),
        ),
    ]
}

/// Checks that `place` is where [`covered_places`] says.
fn assert_covers_the_menu(menu: &ContextMenu, place: Pos2, name: &str) {
    let trash = menu.item(MenuAction::MoveToTrash).unwrap();
    let row = Rect::from_center_size(
        trash,
        vec2(WIDTH - frame().total_margin().sum().x, ROW_HEIGHT),
    );
    assert!(row.contains(place), "{name}: {place:?} on {row:?}");
    let submenu = menu.submenu_rect.get();
    assert!(submenu.contains(place), "{name}: {place:?} on {submenu:?}");
}

#[test]
fn a_submenu_lets_no_click_through_to_the_menu_behind_it() {
    let opener = Some(MenuAction::FitToWindow);
    let anchor = pos2(20.0, 20.0);
    for (name, size, place, disabled) in covered_places() {
        // On the menu above the submenu, and on an enabled row of the submenu. The low window
        // moves the menu up.
        let (paste, first) = if size == NARROW {
            (pos2(100.0, 95.0), pos2(100.0, 165.0))
        } else {
            (pos2(100.0, 79.0), pos2(100.0, 149.0))
        };
        let run = |from: Pos2, to: Pos2| {
            run_events_in(size, anchor, &disabled, opener, |menu| {
                assert_covers_the_menu(menu, place, name);
                assert!((menu.item(MenuAction::Paste).unwrap().y - paste.y).abs() < 9.0);
                assert!((menu.item(MenuAction::FitToWindow).unwrap().y - first.y).abs() < 9.0);
                vec![
                    Event::PointerMoved(from),
                    press(from),
                    Event::PointerMoved(to),
                    release(to),
                ]
            })
        };
        assert_eq!(run(place, place), [], "{name}");
        // Between the panels, also on what is left of the covered row beside the submenu.
        assert_eq!(run(paste, paste), [Action::Menu(MenuAction::Paste)]);
        assert_eq!(run(first, first), [Action::Menu(MenuAction::FitToWindow)]);
        for (from, to) in [
            (place, paste),
            (paste, place),
            (place, first),
            (first, place),
            (paste, first),
            (first, paste),
        ] {
            assert_eq!(run(from, to), [], "{name}: {from:?} to {to:?}");
        }
        if size != NARROW {
            continue;
        }
        let trash = pos2(32.0, 245.0);
        let ran = [Action::Menu(MenuAction::MoveToTrash)];
        assert_eq!(run(trash, trash), ran);
        assert_eq!(run(place, trash), [], "{name}");
        // Down on the row beside the submenu and up on the part it covers.
        let mut driver = Driver::new(size, Behind::Image);
        driver.disabled.clone_from(&disabled);
        let menu = driver.open(anchor);
        driver.hover(&menu, menu.opener(MenuAction::FitToWindow).unwrap());
        let events = vec![press(trash), release(place)];
        assert_eq!(driver.pass(Some(&menu), events).out.actions, [], "{name}");
        // Resting on that row closes the submenu, which uncovers the rest.
        driver.hover(&menu, trash);
        assert_eq!(menu.submenu.get(), None);
        let events = vec![press(trash), release(place)];
        assert_eq!(driver.pass(Some(&menu), events).out.actions, ran, "{name}");
    }
}

/// No window has the scroll bar of a submenu over a row of the menu that can be clicked: where
/// a submenu scrolls, the longer menu does too, and its own scroll bar lies there. So this
/// puts the submenu of a low window over the menu of a high one, to test the hit test itself.
#[test]
fn the_scroll_bar_of_a_submenu_covers_the_menu_behind_it() {
    let anchor = pos2(20.0, 20.0);
    let open = |size| {
        let mut driver = Driver::new(size, Behind::Image);
        let menu = driver.open(anchor);
        driver.hover(&menu, menu.opener(MenuAction::FitToWindow).unwrap());
        (driver, menu)
    };
    let place = pos2(244.0, 245.0);
    let paste = pos2(100.0, 95.0);
    let first = pos2(100.0, 149.0);
    for (from, to) in [
        (place, place),
        (place, paste),
        (paste, place),
        (place, first),
        (first, place),
    ] {
        let (mut driver, menu) = open(NARROW);
        let (_, low) = open(NARROW_AND_LOW);
        // Without the submenu, a click there would move the file to the trash.
        menu.submenu_rect.set(Rect::NOTHING);
        let behind = menu.target_at(place).unwrap();
        assert_eq!(behind.entry, Entry::Item(MenuAction::MoveToTrash));
        assert!(behind.enabled);

        let submenu = low.submenu_rect.get();
        assert!(submenu.height() < panel_size(&VIEW_ENTRIES).y, "it scrolls");
        menu.submenu_rect.set(submenu);
        menu.submenu_targets.replace(low.submenu_targets.take());
        let target = |at| menu.target_at(at).map(|target| target.entry);
        assert_eq!(target(place), None);
        assert_eq!(target(paste), Some(Entry::Item(MenuAction::Paste)));
        assert_eq!(target(first), Some(Entry::Item(MenuAction::FitToWindow)));

        // All in one pass, because it draws the submenu of the high window again.
        let events = vec![
            Event::PointerMoved(from),
            press(from),
            Event::PointerMoved(to),
            release(to),
            Event::PointerMoved(place),
        ];
        let pass = driver.pass(Some(&menu), events);
        assert_eq!(pass.out.actions, [], "{from:?} to {to:?}");
        assert_eq!(menu.submenu.get(), Some(Submenu::View));
        assert!(!is_highlighted(&pass, place));
    }
}

#[test]
fn a_submenu_lets_no_hover_through_to_the_menu_behind_it() {
    let mut places = covered_places().to_vec();
    // Over Navigate, which would open its own submenu, near both edges.
    for (x, y) in [(38.0, 160.0), (41.0, 160.0), (100.0, 146.0)] {
        places.push(("the edge", NARROW, pos2(x, y), Vec::new()));
    }
    for (name, size, place, disabled) in places {
        let mut driver = Driver::new(size, Behind::Image);
        driver.disabled = disabled;
        let menu = driver.open(pos2(20.0, 20.0));
        driver.hover(&menu, menu.opener(MenuAction::FitToWindow).unwrap());
        let submenu = menu.submenu_rect.get();
        assert!(submenu.contains(place), "{name}: {place:?} on {submenu:?}");
        // Without any movement that could count as one towards the submenu.
        for _ in 0..3 {
            let pass = driver.hover(&menu, place);
            assert_eq!(menu.submenu.get(), Some(Submenu::View), "{name}");
            assert_eq!(menu.submenu_rect.get(), submenu, "{name}");
            assert!(!is_highlighted(&pass, place), "{name}: {place:?}");
        }
    }
}

#[test]
fn the_menu_is_where_its_panels_are_drawn() {
    let mut driver = Driver::new(NARROW, Behind::Image);
    let menu = driver.open(pos2(20.0, 20.0));
    let paste = menu.item(MenuAction::Paste).unwrap();
    for opener in [
        Some(MenuAction::FitToWindow),
        Some(MenuAction::Next),
        None,
        Some(MenuAction::FitToWindow),
    ] {
        let target = opener.map_or(paste, |opener| menu.opener(opener).unwrap());
        let pass = driver.hover(&menu, target);
        let panels: Vec<Rect> = pass.out.panels.iter().map(|panel| panel.rect).collect();
        assert_eq!(panels.len(), 1 + usize::from(opener.is_some()));
        for rect in &panels {
            // Its background and border fill it to the edge.
            fill_at(&pass, *rect);
        }
        // The same places as those that are not outside for the application,
        // and none of a submenu that is closed.
        for x in 0_u8..60 {
            for y in 0_u8..120 {
                let place = pos2(f32::from(x), f32::from(y)) * 5.0;
                let is_drawn = panels.iter().any(|rect| rect.contains(place));
                assert_eq!(menu.contains(place), is_drawn, "{opener:?}: {place:?}");
            }
        }
    }
    // One that opens elsewhere starts without the old places, and has only its
    // own after a pass.
    let old = menu.menu_rect.get().left_top() + vec2(1.0, 1.0);
    let menu = ContextMenu::new(pos2(60.0, 300.0));
    assert!(!menu.contains(old) && !menu.contains(pos2(100.0, 400.0)));
    // A click from before that pass hits nothing, also where the old rows were.
    let events = vec![press(paste), release(paste)];
    assert_eq!(driver.pass(Some(&menu), events).out.actions, []);
    assert!(!menu.contains(old) && menu.contains(pos2(100.0, 400.0)));
    let events = vec![press(paste), release(paste)];
    assert_eq!(driver.pass(Some(&menu), events).out.actions, []);
}
