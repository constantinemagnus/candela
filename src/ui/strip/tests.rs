//! Layout invariants of the strip, the toolbar, the sidebar and the toast.
//! They hold over many frames, window sizes and toolbar modes. Everything here
//! goes through `view::show` with synthetic input, without a window or a GPU.

use egui::epaint::ClippedShape;
use egui::{Event, LayerId, Order, Pos2, RawInput, Shape};

use super::super::Notice;
use super::super::view::{self, ImageView, OutputStatusLine, Screen, Toast, ViewOutput};
use super::*;
use crate::cli::{BackgroundMode, ToolbarMode};
use crate::gpu::MAX_BLUR_PANELS;

const SIZES: [Vec2; 4] = [
    vec2(500.0, 400.0),
    vec2(800.0, 600.0),
    vec2(1600.0, 900.0),
    vec2(2560.0, 1440.0),
];
/// Below this width the toolbar does not fit beside the open sidebar. It then
/// lies in front of it, see `toolbar_stays_in_front_of_a_newly_opened_sidebar`.
const MIN_WIDTH_BESIDE_SIDEBAR: f32 = 800.0;
/// `CHROME_IDLE` and `FADE` in view.rs, in seconds. The fade test fails when
/// they no longer match.
const CHROME_IDLE: f64 = 2.0;
const FADE: f64 = 0.25;
/// The previous, next, strip, info and pin buttons.
const BUTTON_COUNT: usize = 5;
const ITEM_COUNT: usize = 200;
const TOLERANCE: f32 = 0.5;

/// What the strip and the panels around it show.
#[derive(Clone, Copy, Debug)]
struct Case {
    size: Vec2,
    info_visible: bool,
    strip_open: bool,
    toolbar: ToolbarMode,
    active: usize,
}

impl Case {
    fn new(size: Vec2, info_visible: bool, strip_open: bool, toolbar: ToolbarMode) -> Self {
        Self {
            size,
            info_visible,
            strip_open,
            toolbar,
            active: 0,
        }
    }

    /// Every combination of window size, sidebar, strip and toolbar mode.
    fn all() -> impl Iterator<Item = Self> {
        SIZES.into_iter().flat_map(|size| {
            [false, true].into_iter().flat_map(move |info_visible| {
                [false, true].into_iter().flat_map(move |strip_open| {
                    [ToolbarMode::Auto, ToolbarMode::Pinned, ToolbarMode::Hidden]
                        .map(|toolbar| Self::new(size, info_visible, strip_open, toolbar))
                })
            })
        })
    }

    fn fits_beside_sidebar(self) -> bool {
        !self.info_visible || self.size.x >= MIN_WIDTH_BESIDE_SIDEBAR
    }

    /// A place on the image, clear of every panel.
    fn over_image(self) -> Pos2 {
        pos2(4.0, self.size.y / 2.0)
    }
}

/// One drawn frame.
struct Frame {
    out: ViewOutput,
    shapes: Vec<ClippedShape>,
    /// The toolbar's buttons, from left to right.
    buttons: Vec<Rect>,
}

impl Frame {
    /// The toolbar's panel, which also holds the strip.
    fn bar(&self, case: Case) -> Rect {
        self.out.panels[usize::from(case.info_visible)].rect
    }

    fn range(&self) -> Range<usize> {
        self.out.visible_thumbnail_range.clone().expect("a strip")
    }

    fn range_if_open(&self, case: Case) -> Option<Range<usize>> {
        case.strip_open.then(|| self.range())
    }

    /// The active tile, and the strip's visible part that clips it.
    fn active_tile(&self, case: Case) -> (Rect, Rect) {
        self.shapes
            .iter()
            .find_map(|clipped| match &clipped.shape {
                Shape::Rect(rect) if rect.stroke == Stroke::new(2.0, theme::ACCENT) => {
                    Some((rect.rect, clipped.clip_rect.intersect(self.bar(case))))
                }
                _ => None,
            })
            .expect("the active tile is drawn")
    }
}

/// Runs frames on a clock of its own.
struct Driver {
    ctx: Context,
    items: Vec<GalleryItem<'static>>,
    time: f64,
}

impl Driver {
    fn new() -> Self {
        let ctx = Context::default();
        theme::install(&ctx);
        let items = (0..ITEM_COUNT)
            .map(|_| GalleryItem {
                file_name: "image.jxl",
                state: GalleryItemState::Loading,
            })
            .collect();
        Self {
            ctx,
            items,
            time: 0.0,
        }
    }

    /// Runs one frame `after` seconds after the last one.
    fn frame(&mut self, case: Case, after: f64, events: Vec<Event>) -> Frame {
        self.frame_with(case, after, events, false, None)
    }

    fn frame_with(
        &mut self,
        case: Case,
        after: f64,
        events: Vec<Event>,
        scroll_to_active: bool,
        toast: Option<&Toast<'_>>,
    ) -> Frame {
        self.time += after;
        let screen = Screen::Image(ImageView {
            file_name: "image.jxl",
            position: Some((case.active + 1, ITEM_COUNT)),
            info_visible: case.info_visible,
            sections: &[],
            status: OutputStatusLine {
                hdr_output: true,
                detail: "600 nits peak",
                warnings: &[],
            },
            exposure_stops: 0.0,
            background: BackgroundMode::Black,
            toolbar: case.toolbar,
            gallery_visible: case.strip_open,
            gallery: case.strip_open.then_some(GalleryView {
                items: &self.items,
                active_index: Some(case.active),
                scroll_to_active,
            }),
        });
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, case.size)),
            time: Some(self.time),
            events,
            ..RawInput::default()
        };
        let mut out = ViewOutput::default();
        let mut output = self
            .ctx
            .run_ui(input, |ui| out = view::show(ui.ctx(), &screen, toast));
        output.textures_delta.clear();
        let mut frame = Frame {
            out,
            shapes: output.shapes,
            buttons: Vec::new(),
        };
        if frame.out.panels.len() > usize::from(case.info_visible) {
            frame.buttons = self.buttons(case, frame.bar(case));
        }
        frame
    }

    /// The clickable widgets of the last frame in `bar`, below the strip.
    fn buttons(&self, case: Case, bar: Rect) -> Vec<Rect> {
        let strip_height = if case.strip_open {
            tile_size(&self.ctx).y
        } else {
            0.0
        };
        let row = bar.with_min_y(bar.top() + strip_height).shrink(2.0);
        let layer = LayerId::new(Order::Foreground, Id::unique("toolbar"));
        let mut buttons: Vec<Rect> = self.ctx.viewport(|viewport| {
            viewport
                .prev_pass
                .widgets
                .get_layer(layer)
                .filter(|widget| widget.sense.senses_click() && row.contains_rect(widget.rect))
                .map(|widget| widget.rect)
                .collect()
        });
        buttons.sort_by(|a, b| a.left().total_cmp(&b.left()));
        buttons
    }

    /// Runs frames until every animation has ended. The pointer keeps moving
    /// over the image, so the toolbar stays.
    fn settle(&mut self, case: Case) -> Frame {
        let mut frame = self.frame(case, 0.1, vec![Event::PointerMoved(case.over_image())]);
        for step in 0_u8..30 {
            let nudge = vec2(f32::from(step % 2), 0.0);
            let moved = vec![Event::PointerMoved(case.over_image() + nudge)];
            frame = self.frame(case, 0.1, moved);
        }
        frame
    }
}

fn vertical_wheel(lines: f32) -> Event {
    Event::MouseWheel {
        unit: egui::MouseWheelUnit::Line,
        delta: vec2(0.0, lines),
        phase: egui::TouchPhase::Move,
        source: egui::MouseWheelSource::Unknown,
        modifiers: egui::Modifiers::NONE,
    }
}

#[test]
fn a_vertical_wheel_scrolls_the_strip_sideways_in_every_layout() {
    for case in Case::all().filter(|case| case.strip_open && case.toolbar != ToolbarMode::Hidden) {
        let mut driver = Driver::new();
        let start = driver.settle(case);
        let bar = start.bar(case);
        let (_, strip) = start.active_tile(case);
        let over_strip = pos2(strip.center().x, bar.top() + 20.0);
        driver.frame(case, 0.1, vec![Event::PointerMoved(over_strip)]);
        // The wheel scrolls smoothly over several frames.
        let mut scroll = |lines| {
            let mut frame = driver.frame(case, 0.1, vec![vertical_wheel(lines)]);
            for _ in 0..30 {
                frame = driver.frame(case, 0.1, Vec::new());
            }
            frame
        };
        let scrolled = scroll(-20.0);
        assert!(scrolled.range().start > start.range().start, "{case:?}");
        assert!(scrolled.range().end > start.range().end, "{case:?}");
        // Only the strip's content moves.
        assert_eq!(scrolled.bar(case), bar, "{case:?}");
        assert_eq!(scrolled.buttons, start.buttons, "{case:?}");
        assert_eq!(scroll(20.0).range(), start.range(), "{case:?}");
    }
}

#[test]
fn panels_fit_the_shader_and_never_overlap() {
    let notice = Notice::error("Failed to open image.jxl");
    let toast = Toast {
        notice: &notice,
        age: Duration::from_secs(1),
    };
    for case in Case::all() {
        let mut driver = Driver::new();
        driver.settle(case);
        let moved = vec![Event::PointerMoved(case.over_image())];
        let frame = driver.frame_with(case, 0.1, moved, false, Some(&toast));
        let rects: Vec<Rect> = frame.out.panels.iter().map(|panel| panel.rect).collect();
        // The strip shares the toolbar's panel, so it never adds one.
        let bar_shown = case.toolbar != ToolbarMode::Hidden;
        let expected = usize::from(case.info_visible) + usize::from(bar_shown) + 1;
        assert_eq!(rects.len(), expected, "{case:?}");
        assert!(rects.len() <= MAX_BLUR_PANELS, "{case:?}");
        let window = Rect::from_min_size(Pos2::ZERO, case.size).expand(TOLERANCE);
        for (index, rect) in rects.iter().enumerate() {
            if case.fits_beside_sidebar() {
                assert!(window.contains_rect(*rect), "{case:?}: {rects:?}");
            }
            for other in &rects[index + 1..] {
                let over_sidebar = case.info_visible && index == 0;
                if over_sidebar && !case.fits_beside_sidebar() {
                    continue;
                }
                let overlap = rect.shrink(TOLERANCE).intersects(*other);
                assert!(!overlap, "{case:?}: {rects:?}");
            }
        }
    }
}

#[test]
fn the_button_row_is_centered_in_its_panel() {
    for case in
        Case::all().filter(|case| case.toolbar != ToolbarMode::Hidden && case.fits_beside_sidebar())
    {
        let frame = Driver::new().settle(case);
        assert_eq!(frame.buttons.len(), BUTTON_COUNT, "{case:?}");
        let row = frame.buttons[0].union(frame.buttons[BUTTON_COUNT - 1]);
        let offset = row.center().x - frame.bar(case).center().x;
        assert!(offset.abs() <= 1.0, "{case:?}: {offset}");
    }
}

#[test]
fn the_active_tile_stays_in_view_when_the_window_is_resized() {
    for active in [0, 100, ITEM_COUNT - 1] {
        let mut driver = Driver::new();
        let case = |size, info_visible| Case {
            active,
            ..Case::new(size, info_visible, true, ToolbarMode::Pinned)
        };
        // Opening an image scrolls to it once. Later only a resize does.
        driver.frame_with(case(SIZES[0], false), 0.1, Vec::new(), true, None);
        for from in SIZES {
            for to in SIZES {
                for info_visible in [false, true] {
                    driver.settle(case(from, false));
                    let case = case(to, info_visible);
                    let frame = driver.settle(case);
                    let (tile, strip) = frame.active_tile(case);
                    let shown = tile.intersect(strip);
                    let message = format!("{from:?} to {case:?}: {tile:?} in {strip:?}");
                    // Beside the sidebar of the smallest window, the strip is
                    // narrower than a tile. The tile then fills it.
                    let width = tile.width().min(strip.width());
                    assert!(shown.width() >= width - TOLERANCE, "{message}");
                    assert!(shown.height() >= tile.height() - TOLERANCE, "{message}");
                    if case.fits_beside_sidebar() {
                        assert!(strip.width() > tile.width(), "{message}");
                    }
                }
            }
        }
    }
}

#[test]
fn the_toolbar_and_the_strip_hide_together_unless_pinned() {
    for case in Case::all().filter(|case| case.toolbar != ToolbarMode::Hidden) {
        let mut driver = Driver::new();
        let shown = driver.settle(case);
        let panel = shown.out.panels[usize::from(case.info_visible)];
        // The last pointer movement was in the last frame of `settle`.
        let before = driver.frame(case, CHROME_IDLE - 0.1, Vec::new());
        assert_eq!(before.out.panels, shown.out.panels, "{case:?}");
        // In small steps, past the end of the fade.
        let mut steps = Vec::new();
        for _ in 0..50 {
            steps.push(driver.frame(case, (FADE + 0.2) / 50.0, Vec::new()));
        }
        if case.toolbar == ToolbarMode::Pinned {
            for frame in steps {
                assert_eq!(frame.out.panels, shown.out.panels, "{case:?}");
                assert_eq!(frame.buttons, shown.buttons, "{case:?}");
            }
            continue;
        }
        let sidebar = usize::from(case.info_visible);
        let gone = steps.pop().unwrap();
        let fading = steps.iter().filter(|frame| {
            let bar = frame.out.panels.get(sidebar);
            bar.is_some_and(|bar| bar.opacity < 1.0)
        });
        // While it fades, the panel still holds both, at one opacity.
        let mut opacity = 1.0;
        for frame in fading.clone() {
            let bar = frame.out.panels[sidebar];
            assert!(bar.opacity < opacity, "{case:?}");
            opacity = bar.opacity;
            assert_eq!(bar.rect, panel.rect, "{case:?}");
            assert_eq!(frame.buttons, shown.buttons, "{case:?}");
            assert_eq!(frame.range_if_open(case), shown.range_if_open(case));
        }
        assert!(fading.count() > 10, "{case:?}");
        // Then only the sidebar is left.
        assert_eq!(gone.out.panels.len(), sidebar, "{case:?}");
        assert_eq!(gone.out.visible_thumbnail_range, None, "{case:?}");
        // A pointer movement brings both back.
        let back = driver.settle(case);
        assert_eq!(back.out.panels, shown.out.panels, "{case:?}");
        assert_eq!(back.range_if_open(case), shown.range_if_open(case));
    }
}
