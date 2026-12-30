//! Layout invariants of the strip, the toolbar, the sidebar and the toast.
//! They hold over many frames, window sizes and toolbar modes. Everything here
//! goes through `view::show` with synthetic input, without a window or a GPU.

use egui::epaint::ClippedShape;
use egui::{Event, LayerId, Order, Pos2, RawInput, Shape};

use super::super::view::{
    self, Action, ImageView, MARGIN, OutputStatusLine, Screen, Toast, ViewOutput,
};
use super::super::{InfoRow, InfoSection, InfoSectionKind, Notice, Progress};
use super::*;
use crate::APPLICATION_NAME;
use crate::cli::{BackgroundMode, ToolbarMode};
use crate::gpu::MAX_BLUR_PANELS;

const SIZES: [Vec2; 4] = [
    vec2(500.0, 400.0),
    vec2(800.0, 600.0),
    vec2(1600.0, 900.0),
    vec2(2560.0, 1440.0),
];
/// From this width on, the centered toolbar ends left of the open sidebar. Not
/// taken from view.rs, so that the tests notice when it changes there.
const MIN_WIDTH_BESIDE_TOOLBAR: f32 = 1468.0;
/// From this width on, a toast stays beside the open sidebar.
const MIN_WIDTH_BESIDE_TOAST: f32 = 800.0;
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

    /// Whether the sidebar ends above the bottom panel when both show.
    fn sidebar_ends_above_bar(self) -> bool {
        self.strip_open || self.size.x < MIN_WIDTH_BESIDE_TOOLBAR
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
    /// Physical pixels per point.
    scale: f32,
    /// The number of images in the toolbar.
    folder_size: usize,
    sections: Vec<InfoSection>,
    progress: Option<Progress>,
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
            scale: 1.0,
            folder_size: ITEM_COUNT,
            sections: Vec::new(),
            progress: None,
        }
    }

    fn with_sections(sections: Vec<InfoSection>) -> Self {
        Self {
            sections,
            ..Self::new()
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
            position: Some((case.active + 1, self.folder_size)),
            info_visible: case.info_visible,
            sections: &self.sections,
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
        let mut input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, case.size)),
            time: Some(self.time),
            events,
            ..RawInput::default()
        };
        let viewport = input.viewports.entry(input.viewport_id).or_default();
        viewport.native_pixels_per_point = Some(self.scale);
        let mut out = ViewOutput::default();
        let mut output = self.ctx.run_ui(input, |ui| {
            // Like `UiRuntime::run`.
            let mut pass = view::show(ui.ctx(), &screen, toast, self.progress.as_ref());
            pass.actions.splice(..0, out.actions.drain(..));
            out = pass;
        });
        output.textures_delta.clear();
        let mut frame = Frame {
            out,
            shapes: output.shapes,
            buttons: Vec::new(),
        };
        if frame.out.panels.len() > usize::from(case.info_visible) {
            frame.buttons = self.buttons(case, frame.bar(case));
        }
        frame.assert_blur_matches(case);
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

/// An operation that takes long enough to show.
fn still_opening(text: &str) -> Progress {
    Progress {
        text: text.to_owned(),
        age: Duration::from_secs(10),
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
        let frame = driver.frame_with(case, 0.1, moved.clone(), false, Some(&toast));
        let rects: Vec<Rect> = frame.out.panels.iter().map(|panel| panel.rect).collect();
        // Progress waits behind the notice, and then takes its place.
        driver.progress = Some(still_opening("Failed to open image.jxl"));
        let both = driver.frame_with(case, 0.1, moved.clone(), false, Some(&toast));
        assert_eq!(both.out.panels, frame.out.panels, "{case:?}");
        let progress = driver.frame_with(case, 0.1, moved, false, None);
        let places = |rects: &[Rect]| -> Vec<f32> { rects.iter().map(Rect::bottom).collect() };
        let progress: Vec<Rect> = progress.out.panels.iter().map(|panel| panel.rect).collect();
        assert_eq!(places(&progress), places(&rects), "{case:?}");
        // The strip shares the toolbar's panel, so it never adds one.
        let bar_shown = case.toolbar != ToolbarMode::Hidden;
        let expected = usize::from(case.info_visible) + usize::from(bar_shown) + 1;
        assert_eq!(rects.len(), expected, "{case:?}");
        assert!(rects.len() <= MAX_BLUR_PANELS, "{case:?}");
        let window = Rect::from_min_size(Pos2::ZERO, case.size).expand(TOLERANCE);
        for (index, rect) in rects.iter().enumerate() {
            let toast_fits = !case.info_visible || case.size.x >= MIN_WIDTH_BESIDE_TOAST;
            if toast_fits {
                assert!(window.contains_rect(*rect), "{case:?}: {rects:?}");
            }
            for other in &rects[index + 1..] {
                // The toast lies in front of the sidebar of a narrow window.
                let over_sidebar = case.info_visible && index == 0;
                let is_toast = rects.last() == Some(other);
                if over_sidebar && is_toast && !toast_fits {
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
    for case in Case::all().filter(|case| case.toolbar != ToolbarMode::Hidden) {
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
                    assert!(shown.width() >= tile.width() - TOLERANCE, "{message}");
                    assert!(shown.height() >= tile.height() - TOLERANCE, "{message}");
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

/// A section with `rows` rows of one line.
fn section(kind: InfoSectionKind, rows: usize) -> InfoSection {
    let row = |index| InfoRow::Text(format!("Label {index}"), format!("{kind:?} {index}"));
    InfoSection {
        kind,
        rows: (0..rows).map(row).collect(),
    }
}

/// More rows than any tested window has room for.
fn tall_sections() -> Vec<InfoSection> {
    vec![
        section(InfoSectionKind::Image, 60),
        section(InfoSectionKind::Capture, 60),
    ]
}

/// A drawn text and the area that clips it.
#[derive(Clone, Debug, PartialEq)]
struct DrawnText {
    text: String,
    rect: Rect,
    /// Where it paints, which can differ a little from `rect`.
    glyphs: Rect,
    clip: Rect,
}

impl Frame {
    fn sidebar(&self) -> Rect {
        self.out.panels[0].rect
    }

    /// The backgrounds of the panels with their borders, as they are painted,
    /// from back to front like `ViewOutput::panels`.
    fn drawn_panels(&self) -> Vec<Rect> {
        let radius = CornerRadius::from(theme::PANEL_CORNER_RADIUS);
        let panel = |clipped: &ClippedShape| match &clipped.shape {
            // The shadow and the panel itself.
            Shape::Vec(shapes) => match shapes.as_slice() {
                [Shape::Rect(_), Shape::Rect(panel)] if panel.corner_radius == radius => {
                    Some(panel.visual_bounding_rect())
                }
                _ => None,
            },
            _ => None,
        };
        self.shapes.iter().filter_map(panel).collect()
    }

    /// Every test checks this in each of its frames.
    fn assert_blur_matches(&self, case: Case) {
        let drawn = self.drawn_panels();
        let blurred: Vec<Rect> = self.out.panels.iter().map(|panel| panel.rect).collect();
        let matches = drawn.len() == blurred.len()
            && drawn.iter().zip(&blurred).all(|(drawn, blurred)| {
                (drawn.min - blurred.min).length() < 0.05
                    && (drawn.max - blurred.max).length() < 0.05
            });
        assert!(matches, "{case:?}: drawn {drawn:?}, blurred {blurred:?}");
    }

    /// Every drawn text, with the bounds of its glyphs. egui leaves out those
    /// that are scrolled out of view as a whole.
    fn texts(&self) -> Vec<DrawnText> {
        fn collect(shape: &Shape, clip: Rect, texts: &mut Vec<DrawnText>) {
            match shape {
                Shape::Vec(shapes) => shapes.iter().for_each(|shape| collect(shape, clip, texts)),
                Shape::Text(text) => texts.push(DrawnText {
                    text: text.galley.text().to_owned(),
                    rect: text.galley.rect.translate(text.pos.to_vec2()),
                    glyphs: text.galley.mesh_bounds.translate(text.pos.to_vec2()),
                    clip,
                }),
                _ => {}
            }
        }
        let mut texts = Vec::new();
        for clipped in &self.shapes {
            collect(&clipped.shape, clipped.clip_rect, &mut texts);
        }
        texts
    }

    /// The other panels lie beside the sidebar or below it.
    fn sidebar_texts(&self) -> Vec<DrawnText> {
        let mut texts = self.texts();
        texts.retain(|text| self.sidebar().contains(text.rect.center()));
        texts
    }

    fn sidebar_text(&self, text: &str) -> DrawnText {
        let mut texts = self.sidebar_texts().into_iter();
        let found = texts.find(|drawn| drawn.text == text);
        found.unwrap_or_else(|| panic!("no {text} in the sidebar"))
    }

    fn footer(&self) -> DrawnText {
        self.sidebar_text(APPLICATION_NAME)
    }
}

/// How tall the sidebar is with more content than fits.
fn sidebar_limit(size: Vec2, strip_open: bool, toolbar: ToolbarMode) -> f32 {
    let case = Case::new(size, true, strip_open, toolbar);
    let mut driver = Driver::with_sections(tall_sections());
    driver.settle(case).sidebar().height()
}

#[test]
fn a_sidebar_with_little_content_ends_below_its_footer() {
    for size in [vec2(500.0, 900.0), vec2(1600.0, 900.0)] {
        for scale in [1.0, 1.25, 2.0] {
            let case = Case::new(size, true, false, ToolbarMode::Pinned);
            let mut last_height = 0.0;
            let mut spaces = Vec::new();
            for rows in [1, 2, 8] {
                let mut driver = Driver::with_sections(vec![section(InfoSectionKind::Image, rows)]);
                driver.scale = scale;
                let frame = driver.settle(case);
                let sidebar = frame.sidebar();
                let last_row = frame.sidebar_text(&format!("Image {}", rows - 1)).rect;
                let footer = frame.footer();
                let message = format!("{case:?} {scale} {rows}: {sidebar:?} {footer:?}");
                assert!((sidebar.top() - MARGIN).abs() < TOLERANCE, "{message}");
                assert!((sidebar.right() - (size.x - MARGIN)).abs() < TOLERANCE);
                assert!(sidebar.height() > last_height, "{message}");
                last_height = sidebar.height();
                // Nothing is clipped.
                for text in frame.sidebar_texts() {
                    let clip = text.clip.expand(TOLERANCE);
                    assert!(clip.contains_rect(text.rect), "{message}: {text:?}");
                }
                assert!(footer.rect.top() > last_row.bottom(), "{message}");
                spaces.push(vec2(
                    footer.rect.top() - last_row.bottom(),
                    sidebar.bottom() - footer.rect.bottom(),
                ));
            }
            // The footer keeps its distance to the last row and to the
            // sidebar's end, however long the content is.
            let margin = theme::panel_frame().total_margin().bottom;
            for space in &spaces {
                assert!((*space - spaces[0]).length() < 1.0, "{size:?}: {spaces:?}");
                assert!(space.x < 40.0, "{size:?}: {spaces:?}");
                assert!((space.y - margin).abs() < 1.0, "{size:?}: {spaces:?}");
            }
        }
    }
}

#[test]
fn a_sidebar_with_much_content_scrolls_it_above_the_footer() {
    for (size, strip_open) in [
        (vec2(500.0, 600.0), false),
        (vec2(500.0, 600.0), true),
        (vec2(1600.0, 600.0), false),
        (vec2(1600.0, 600.0), true),
    ] {
        let case = Case::new(size, true, strip_open, ToolbarMode::Pinned);
        let mut driver = Driver::with_sections(tall_sections());
        let start = driver.settle(case);
        let sidebar = start.sidebar();
        let over_details = pos2(sidebar.center().x, start.footer().rect.top() - 40.0);
        driver.frame(case, 0.1, vec![Event::PointerMoved(over_details)]);
        let mut scrolled = driver.frame(case, 0.1, vec![vertical_wheel(-1000.0)]);
        for _ in 0..60 {
            scrolled = driver.frame(case, 0.1, Vec::new());
        }
        // The panel, the header and the footer stay, and only the details move.
        assert_eq!(scrolled.sidebar(), sidebar, "{case:?}");
        assert_eq!(scrolled.footer(), start.footer(), "{case:?}");
        let title = |frame: &Frame| frame.sidebar_text("Exposure");
        assert_eq!(title(&scrolled), title(&start), "{case:?}");
        let footer = start.footer().rect;
        let margin = theme::panel_frame().total_margin().bottom;
        let end = sidebar.bottom() - margin;
        assert!((footer.bottom() - end).abs() < 1.0, "{case:?}");
        // The first row is in view at the start, and the last one at the end.
        for (frame, row) in [(&start, "Image 0"), (&scrolled, "Capture 59")] {
            let row = frame.sidebar_text(row);
            assert!(row.clip.contains_rect(row.rect), "{case:?}: {row:?}");
            assert!(row.clip.bottom() < footer.top(), "{case:?}: {row:?}");
        }
    }
}

#[test]
fn the_sidebar_never_reaches_the_toolbar_or_the_strip() {
    for width in [
        140.0, 300.0, 414.0, 500.0, 640.0, 800.0, 1000.0, 1280.0, 1467.0, 1468.0, 2560.0,
    ] {
        for height in [60.0, 120.0, 180.0, 240.0, 320.0, 480.0, 720.0, 1440.0] {
            for strip_open in [false, true] {
                for sections in [Vec::new(), tall_sections()] {
                    let mut driver = Driver::with_sections(sections);
                    let size = vec2(width, height);
                    let case = Case::new(size, true, strip_open, ToolbarMode::Pinned);
                    let frame = driver.frame(case, 0.1, Vec::new());
                    let panels = &frame.out.panels;
                    let Some((bar, rest)) = panels.split_last() else {
                        panic!("{case:?}: no toolbar");
                    };
                    // Without room for any content, the sidebar stays away.
                    let end = if case.sidebar_ends_above_bar() {
                        bar.rect.top()
                    } else {
                        height
                    };
                    let room = end - 2.0 * MARGIN - theme::panel_frame().total_margin().sum().y;
                    assert_eq!(rest.len(), usize::from(room > 0.0), "{case:?}: {bar:?}");
                    let Some(sidebar) = rest.first() else {
                        continue;
                    };
                    let message = format!("{case:?}: {sidebar:?} {bar:?}");
                    let clears_below = sidebar.rect.bottom() <= bar.rect.top() - MARGIN + TOLERANCE;
                    let clears_beside = sidebar.rect.left() >= bar.rect.right() + TOLERANCE;
                    assert!(clears_below || clears_beside && !strip_open, "{message}");
                    assert!(
                        sidebar.rect.bottom() <= height - MARGIN + TOLERANCE,
                        "{message}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_sidebar_never_moves_the_toolbar_or_the_strip() {
    for width in (140_u16..=2600).step_by(20) {
        for strip_open in [false, true] {
            let case = |info_visible| {
                let size = vec2(f32::from(width), 600.0);
                Case::new(size, info_visible, strip_open, ToolbarMode::Pinned)
            };
            let mut driver = Driver::with_sections(tall_sections());
            let closed = driver.frame(case(false), 0.1, Vec::new());
            let bar = closed.bar(case(false));
            let offset = bar.center().x - f32::from(width) / 2.0;
            assert!(offset.abs() < TOLERANCE, "{:?}: {bar:?}", case(false));
            // Nor does closing it again.
            for info_visible in [true, false] {
                let case = case(info_visible);
                let frame = driver.frame(case, 0.1, Vec::new());
                assert_eq!(frame.bar(case), bar, "{case:?}");
                assert_eq!(frame.buttons, closed.buttons, "{case:?}");
                assert_eq!(frame.range_if_open(case), closed.range_if_open(case));
            }
        }
    }
}

#[test]
fn a_toast_moves_left_only_as_far_as_the_sidebar_needs() {
    for width in [800.0, 960.0, 1200.0, 1467.0, 1468.0, 2560.0] {
        for strip_open in [false, true] {
            let long = "Failed to open image.jxl ".repeat(10);
            for (text, is_progress) in [
                ("Opened", false),
                (&long, false),
                ("Still opening image.jxl…", true),
                (&long, true),
            ] {
                let notice = Notice::error(text);
                let toast = Toast {
                    notice: &notice,
                    age: Duration::from_secs(1),
                };
                let toast = (!is_progress).then_some(&toast);
                let place = |info_visible| {
                    let size = vec2(width, 600.0);
                    let case = Case::new(size, info_visible, strip_open, ToolbarMode::Pinned);
                    let mut driver = Driver::with_sections(tall_sections());
                    driver.progress = is_progress.then(|| still_opening(text));
                    let frame = driver.frame_with(case, 0.1, Vec::new(), false, toast);
                    let toast = frame.out.panels.last().unwrap().rect;
                    let sidebar = info_visible.then(|| frame.sidebar());
                    (toast, frame.bar(case), sidebar)
                };
                let (alone, _, _) = place(false);
                assert!((alone.center().x - width / 2.0).abs() < 1.0, "{alone:?}");
                let (beside, bar, sidebar) = place(true);
                let sidebar = sidebar.unwrap();
                let message = format!("{width} {strip_open} {text}: {beside:?} {sidebar:?}");
                assert!(beside.bottom() < bar.top(), "{message}");
                assert!(beside.left() >= MARGIN - TOLERANCE, "{message}");
                let limit = sidebar.left() - MARGIN;
                assert!(beside.right() <= limit + TOLERANCE, "{message}");
                if alone.right() <= limit {
                    assert_eq!(beside, alone, "{message}");
                } else {
                    assert!((beside.right() - limit).abs() < 1.0, "{message}");
                }
            }
        }
    }
}

#[test]
fn the_sidebar_uses_the_full_height_where_it_does_not_meet_the_toolbar() {
    // Displays of 1920 x 1080 and 3840 x 2160 pixels at twice the scale, and
    // both sides of the width where the two just fit beside each other.
    for (width, height, beside) in [
        (960.0, 540.0, false),
        (1467.0, 600.0, false),
        (1468.0, 600.0, true),
        (1920.0, 1080.0, true),
    ] {
        let size = vec2(width, height);
        let case = Case::new(size, true, false, ToolbarMode::Pinned);
        let frame = Driver::with_sections(tall_sections()).settle(case);
        let (sidebar, bar) = (frame.sidebar(), frame.bar(case));
        let message = format!("{size:?}: {sidebar:?} {bar:?}");
        if beside {
            assert!(
                sidebar.left() - bar.right() >= MARGIN - TOLERANCE,
                "{message}"
            );
            assert!(
                (sidebar.bottom() - (height - 12.0)).abs() < TOLERANCE,
                "{message}"
            );
        } else {
            // Not even the margin between them would fit.
            assert!(sidebar.left() - bar.right() < MARGIN, "{message}");
            assert!(
                (sidebar.bottom() - (bar.top() - 12.0)).abs() < TOLERANCE,
                "{message}"
            );
        }
        let full = height - 2.0 * MARGIN;
        let assert_height = |strip_open, toolbar, expected: f32| {
            let limit = sidebar_limit(size, strip_open, toolbar);
            let message = format!("{size:?} {strip_open} {toolbar:?}: {limit} {expected}");
            assert!((limit - expected).abs() < TOLERANCE, "{message}");
        };
        // Measured on the drawn toolbar rather than taken from its constants.
        let above = |strip_open| {
            let case = Case::new(size, true, strip_open, ToolbarMode::Pinned);
            Driver::new().settle(case).bar(case).top() - 2.0 * MARGIN
        };
        for toolbar in [ToolbarMode::Pinned, ToolbarMode::Auto] {
            assert_height(false, toolbar, if beside { full } else { above(false) });
            // The strip always counts.
            assert_height(true, toolbar, above(true));
        }
        // Without a toolbar there is no strip either.
        assert_height(false, ToolbarMode::Hidden, full);
        assert_height(true, ToolbarMode::Hidden, full);
    }
}

#[test]
fn the_sidebar_shows_as_soon_as_a_line_of_pixels_fits() {
    // The margins of the window and the sidebar's own frame take 54 points.
    // Above the toolbar, it is 57 more, and 77 for the strip in such a window.
    for (width, strip_open, last_without) in [
        (500.0, false, 111.0),
        (500.0, true, 188.0),
        (1200.0, false, 111.0),
        (1600.0, false, 54.0),
        (1600.0, true, 188.0),
    ] {
        for (height, count) in [(last_without, 1), (last_without + 1.0, 2)] {
            let size = vec2(width, height);
            let case = Case::new(size, true, strip_open, ToolbarMode::Pinned);
            let mut driver = Driver::with_sections(tall_sections());
            let panels = driver.frame(case, 0.1, Vec::new()).out.panels;
            assert_eq!(panels.len(), count, "{case:?}: {panels:?}");
        }
    }
}

#[test]
fn the_sidebar_keeps_its_height_while_the_toolbar_hides_by_itself() {
    for (width, strip_open) in [
        (600.0, false),
        (600.0, true),
        (1200.0, false),
        // Without the strip, the sidebar does not depend on the toolbar here.
        (1600.0, true),
    ] {
        let case = |toolbar| Case::new(vec2(width, 600.0), true, strip_open, toolbar);
        let mut driver = Driver::with_sections(tall_sections());
        let auto = case(ToolbarMode::Auto);
        let shown = driver.settle(auto);
        driver.frame(auto, CHROME_IDLE + 0.1, Vec::new());
        let gone = driver.frame(auto, FADE + 0.1, Vec::new());
        assert_eq!(gone.out.panels, [shown.out.panels[0]]);

        // A toolbar that is turned off makes room once it has faded out.
        let pinned = driver.settle(case(ToolbarMode::Pinned));
        let hidden = case(ToolbarMode::Hidden);
        let mut faded = 0;
        for _ in 0..40 {
            let frame = driver.frame(hidden, FADE / 20.0, Vec::new());
            if let [sidebar, bar] = frame.out.panels[..] {
                // Neither panel moves while the strip or the toolbar is seen.
                let [last_sidebar, last_bar] = pinned.out.panels[..] else {
                    panic!("the sidebar and the toolbar");
                };
                assert_eq!(sidebar.rect, last_sidebar.rect, "{width} {strip_open}");
                assert_eq!(bar.rect, last_bar.rect, "{width} {strip_open}");
                assert_eq!(frame.range_if_open(hidden), pinned.range_if_open(hidden));
                faded += 1;
            }
        }
        assert!(faded > 10);
        let grown = driver.settle(hidden);
        assert_eq!(grown.out.panels.len(), 1);
        assert!(grown.sidebar().height() > pinned.sidebar().height() + 50.0);
    }
}

#[test]
fn a_short_window_scrolls_the_sidebar_as_a_whole() {
    let case = Case::new(vec2(600.0, 260.0), true, false, ToolbarMode::Pinned);
    let mut driver = Driver::with_sections(tall_sections());
    let start = driver.settle(case);
    let sidebar = start.sidebar();
    let shows_footer = |frame: &Frame| {
        let texts = frame.sidebar_texts();
        let mut footer = texts.iter().filter(|text| text.text == APPLICATION_NAME);
        footer.any(|text| text.clip.contains_rect(text.rect))
    };
    assert!(!shows_footer(&start));
    // Over the header, because the details take the wheel first.
    let over_header = sidebar.center_top() + vec2(0.0, 20.0);
    driver.frame(case, 0.1, vec![Event::PointerMoved(over_header)]);
    let mut scrolled = driver.frame(case, 0.1, vec![vertical_wheel(-1000.0)]);
    for _ in 0..60 {
        scrolled = driver.frame(case, 0.1, Vec::new());
    }
    assert_eq!(scrolled.sidebar(), sidebar);
    assert!(shows_footer(&scrolled));
}

#[test]
fn the_first_frame_of_another_image_is_final() {
    let contents = || {
        [
            Vec::new(),
            tall_sections(),
            vec![section(InfoSectionKind::Image, 3)],
            vec![section(InfoSectionKind::Capture, 40)],
            vec![section(InfoSectionKind::Source, 7)],
            tall_sections(),
        ]
    };
    for (size, scale) in [
        (vec2(500.0, 500.0), 1.0),
        (vec2(640.0, 533.3), 1.5),
        (vec2(960.0, 540.0), 2.0),
        (vec2(1536.0, 864.0), 1.25),
    ] {
        for strip_open in [false, true] {
            let case = Case::new(size, true, strip_open, ToolbarMode::Pinned);
            let mut driver = Driver::new();
            driver.scale = scale;
            let mut heights = Vec::new();
            for sections in contents() {
                driver.sections = sections;
                // The frame that shows the new image is already right. No
                // later one moves anything.
                let first = driver.frame(case, 0.016, Vec::new());
                let message = format!("{case:?} {scale} image {}", heights.len());
                let sidebar = first.sidebar();
                let second = driver.frame(case, 0.016, Vec::new());
                assert_eq!(second.out.panels, first.out.panels, "{message}");
                assert_eq!(second.sidebar_texts(), first.sidebar_texts(), "{message}");
                heights.push(sidebar.height());
                // The next image comes while this one is scrolled down.
                let over_details = pos2(sidebar.center().x, first.footer().rect.top() - 40.0);
                driver.frame(case, 0.1, vec![Event::PointerMoved(over_details)]);
                driver.frame(case, 0.1, vec![vertical_wheel(-1000.0)]);
                for _ in 0..60 {
                    driver.frame(case, 0.1, Vec::new());
                }
            }
            // Few rows can already fill the smallest window.
            assert!(heights[0] < heights[2] && heights[2] <= heights[1]);
            assert!(
                strip_open || heights[2] < heights[1],
                "{case:?}: {heights:?}"
            );
        }
    }
}

#[test]
fn the_toolbar_fits_its_buttons_at_every_width() {
    for folder_size in [3, ITEM_COUNT, 123_456] {
        let mut driver = Driver::new();
        driver.folder_size = folder_size;
        for width in (140_u16..=1100).step_by(5) {
            for (info_visible, strip_open) in
                [(false, false), (true, false), (false, true), (true, true)]
            {
                let size = vec2(f32::from(width), 500.0);
                let case = Case::new(size, info_visible, strip_open, ToolbarMode::Pinned);
                let frame = driver.frame(case, 0.1, Vec::new());
                let bar = frame.bar(case);
                let message = format!("{case:?} {folder_size}: {bar:?} {:?}", frame.buttons);
                assert!(bar.left() >= MARGIN - TOLERANCE, "{message}");
                assert!(bar.right() <= size.x - MARGIN + TOLERANCE, "{message}");
                assert_eq!(frame.buttons.len(), BUTTON_COUNT, "{message}");
                for pair in frame.buttons.windows(2) {
                    assert!(pair[0].right() <= pair[1].left() + 0.1, "{message}");
                }
                // The icon of a button is 17 points wide.
                assert!(
                    frame.buttons.iter().all(|button| button.width() >= 17.0),
                    "{message}"
                );
            }
        }
    }
}

/// Runs frames and checks after each that the panels are drawn where they
/// belong, and not where they fitted in the last frame. `frame_with` compares
/// them with the blur.
struct Transition {
    driver: Driver,
    frames: usize,
}

impl Transition {
    fn frame(&mut self, case: Case, after: f64, events: Vec<Event>) -> Frame {
        let frame = self.driver.frame(case, after, events);
        self.frames += 1;
        let scale = self.driver.scale;
        // egui rounds the place of a panel to physical pixels.
        let tolerance = 1.0 / scale + 0.05;
        let sidebar = frame.sidebar();
        let message = format!("frame {}, {scale}, {case:?}: {sidebar:?}", self.frames);
        assert!((sidebar.top() - MARGIN).abs() < tolerance, "{message}");
        let right = case.size.x - MARGIN;
        assert!((sidebar.right() - right).abs() < tolerance, "{message}");
        let mut end = case.size.y - MARGIN;
        if frame.out.panels.len() > 1 {
            let bar = frame.bar(case);
            assert!((bar.bottom() - end).abs() < tolerance, "{message} {bar:?}");
            if case.sidebar_ends_above_bar() {
                end = bar.top() - MARGIN;
            }
        }
        assert!(sidebar.bottom() < end + tolerance, "{message}");
        frame
    }

    fn frames(&mut self, case: Case, count: usize, after: f64) {
        for _ in 0..count {
            self.frame(case, after, Vec::new());
        }
    }
}

#[test]
fn the_blur_matches_the_drawn_panels_while_they_change() {
    for sections in [
        || vec![section(InfoSectionKind::Image, 3)],
        tall_sections as fn() -> Vec<InfoSection>,
    ] {
        let driver = Driver::with_sections(sections());
        let mut transition = Transition { driver, frames: 0 };
        let case = |size, strip_open, toolbar| Case::new(size, true, strip_open, toolbar);
        let size = vec2(1600.0, 700.0);
        let pinned = case(size, false, ToolbarMode::Pinned);

        // Scrolling, in steps as short as those of a real display.
        let start = transition.frame(pinned, 0.1, Vec::new());
        let over_details = pos2(start.sidebar().center().x, start.footer().rect.top() - 30.0);
        transition.frame(pinned, 0.016, vec![Event::PointerMoved(over_details)]);
        for lines in [-3.0, -1000.0, 5.0] {
            transition.frame(pinned, 0.016, vec![vertical_wheel(lines)]);
            transition.frames(pinned, 40, 0.016);
        }

        // Resizing, past the width where the sidebar moves above the toolbar
        // and the heights where the sidebar shrinks and scrolls as a whole.
        for strip_open in [false, true] {
            for step in (0_u8..=100).chain((0..100).rev()) {
                let shrunk = vec2(f32::from(step) * 11.3, f32::from(step) * 4.7);
                let resized = case(size - shrunk, strip_open, ToolbarMode::Pinned);
                transition.frame(resized, 0.016, Vec::new());
            }
        }

        // Toggling the strip, and fading the toolbar out and in, on its own
        // and by turning it off, beside the sidebar and below it.
        for size in [size, vec2(620.0, 700.0)] {
            for strip_open in [true, false, true, false] {
                let toggled = case(size, strip_open, ToolbarMode::Pinned);
                transition.frames(toggled, 3, 0.016);
            }
            for strip_open in [false, true] {
                let [auto, pinned, hidden] =
                    [ToolbarMode::Auto, ToolbarMode::Pinned, ToolbarMode::Hidden]
                        .map(|toolbar| case(size, strip_open, toolbar));
                transition.frames(pinned, 20, 0.016);
                transition.frames(hidden, 30, 0.016);
                transition.frames(pinned, 30, 0.016);
                let moved = vec![Event::PointerMoved(auto.over_image())];
                transition.frame(auto, 0.016, moved);
                transition.frames(auto, 1, CHROME_IDLE);
                transition.frames(auto, 30, 0.016);
            }
        }

        // Moving to a display of another scale. The window keeps its size in
        // physical pixels.
        for strip_open in [false, true] {
            for scale in [1.25, 2.0, 1.5, 1.0, 1.75, 1.0] {
                transition.driver.scale = scale;
                let physical = vec2(1920.0, 1100.0);
                let moved = case(physical / scale, strip_open, ToolbarMode::Pinned);
                transition.frames(moved, 3, 0.016);
            }
        }
    }
}

/// What the toolbar's buttons do and say, from left to right, while it is
/// pinned.
const BUTTONS: [(Action, &str); BUTTON_COUNT] = [
    (Action::Previous, "Previous image (←)"),
    (Action::Next, "Next image (→)"),
    (Action::ToggleGallery, "Thumbnails (G)"),
    (Action::ToggleInfo, "Image info (I)"),
    (Action::ToggleToolbarPin, "Unpin toolbar (T)"),
];

impl Frame {
    /// The toolbar's texts and icons, without those of the strip.
    fn bar_texts(&self, case: Case) -> Vec<DrawnText> {
        let row = self.buttons[0].union(self.buttons[BUTTON_COUNT - 1]);
        let row = self.bar(case).intersect(row.expand2(vec2(100.0, 0.0)));
        let mut texts = self.texts();
        texts.retain(|text| row.contains(text.rect.center()));
        texts.sort_by(|a, b| a.glyphs.left().total_cmp(&b.glyphs.left()));
        texts
    }

    /// Everything in the toolbar is painted whole, in the bar and apart from
    /// the rest.
    fn assert_bar_is_whole(&self, case: Case, texts: &[DrawnText]) {
        let bar = self.bar(case);
        for text in texts {
            let message = format!("{case:?}: {text:?} in {bar:?}");
            assert!(text.glyphs.is_positive(), "{message}");
            assert!(text.clip.contains_rect(text.glyphs), "{message}");
            assert!(bar.contains_rect(text.glyphs), "{message}");
        }
        for pair in texts.windows(2) {
            let apart = pair[0].glyphs.right() <= pair[1].glyphs.left();
            assert!(apart, "{case:?}: {pair:?}");
        }
        // Each button has its icon, and the other texts lie between them.
        for button in &self.buttons {
            let touches = |text: &&DrawnText| text.glyphs.intersects(*button);
            let icons: Vec<_> = texts.iter().filter(touches).collect();
            assert_eq!(icons.len(), 1, "{case:?}: {button:?} {icons:?}");
            assert!(button.contains_rect(icons[0].glyphs), "{case:?}: {icons:?}");
        }
    }
}

#[test]
fn every_button_of_a_narrow_toolbar_works_and_is_drawn_whole() {
    for (info_visible, strip_open) in [(false, false), (true, false), (false, true), (true, true)] {
        for folder_size in [3, ITEM_COUNT, 123_456] {
            let mut driver = Driver::new();
            driver.folder_size = folder_size;
            let case = |width: u16| {
                let size = vec2(f32::from(width), 500.0);
                Case::new(size, info_visible, strip_open, ToolbarMode::Pinned)
            };
            // How many texts there are and how wide the buttons are. The widths
            // on both sides of each change are tried out.
            let mut layouts = Vec::new();
            let mut tried = vec![140, 1000];
            for width in 140..=1000 {
                let case = case(width);
                let frame = driver.frame(case, 0.1, Vec::new());
                let texts = frame.bar_texts(case);
                frame.assert_bar_is_whole(case, &texts);
                let layout = (texts.len(), frame.buttons[0].width());
                if layouts.last() != Some(&layout) {
                    if !layouts.is_empty() {
                        tried.extend([width - 1, width]);
                    }
                    layouts.push(layout);
                }
            }
            // With and without the name and the position, and with every
            // whole number of points between the icon and the button's edge.
            for count in BUTTON_COUNT..=BUTTON_COUNT + 2 {
                let found = layouts.iter().any(|layout| layout.0 == count);
                assert!(found, "{folder_size}: {layouts:?}");
            }
            assert!(layouts.len() > 8, "{layouts:?}");

            for width in tried {
                let case = case(width);
                let buttons = driver.settle(case).buttons;
                for (button, (action, hint)) in buttons.iter().zip(BUTTONS) {
                    // Just inside of either end, and in the middle.
                    let inside = button.shrink(1.0);
                    for point in [inside.left_center(), inside.right_center(), button.center()] {
                        let press = |pressed| Event::PointerButton {
                            pos: point,
                            button: egui::PointerButton::Primary,
                            pressed,
                            modifiers: egui::Modifiers::NONE,
                        };
                        driver.frame(case, 0.1, vec![Event::PointerMoved(point)]);
                        let clicked = driver.frame(case, 0.1, vec![press(true), press(false)]);
                        let message = format!("{case:?} {folder_size}: {point:?} {hint}");
                        assert_eq!(clicked.out.actions, [action], "{message}");
                    }
                    // Resting on it shows its hint. A click hides it until the
                    // pointer moves away and back.
                    let away = Event::PointerMoved(case.over_image());
                    driver.frame(case, 1.0, vec![away]);
                    driver.frame(case, 1.0, vec![Event::PointerMoved(button.center())]);
                    driver.frame(case, 1.0, Vec::new());
                    let rested = driver.frame(case, 1.0, Vec::new());
                    let texts = rested.texts();
                    let shown = texts.iter().any(|text| text.text == hint);
                    assert!(shown, "{case:?}: {hint}");
                }
            }
        }
    }
}
