//! The thumbnail strip: a horizontal row of the folder's images above the
//! toolbar's buttons, inside the toolbar's own frosted panel.

use std::ops::Range;
use std::time::Duration;

use egui::{
    Align, Align2, Color32, Context, CornerRadius, CursorIcon, FontId, Id, Image, Rect, ScrollArea,
    Sense, Stroke, StrokeKind, TextureHandle, Ui, Vec2, pos2, vec2,
};

use super::theme;
use super::theme::icons::bold as icons;
use super::view::Action;

/// A tile's height is this share of the window's height, within limits.
const TILE_HEIGHT_SHARE: f32 = 0.08;
const TILE_MIN_HEIGHT: f32 = 56.0;
/// A tile's width over its height.
const TILE_ASPECT: f32 = 1.4;
/// The largest tile in points. Thumbnails are made for this size, so a window
/// of any size can show them sharply and resizing it never makes new ones. A
/// test checks it against `tile_size`.
pub const MAX_TILE_SIZE: Vec2 = vec2(118.0, 84.0);
/// Horizontal gap between tiles.
pub(super) const TILE_GAP: f32 = 8.0;
/// Space on either side of the line between the strip and the buttons.
const SEPARATOR_SPACE: f32 = 4.0;
/// Corner radius of a tile, like the theme's widgets.
const TILE_RADIUS: u8 = 8;
const PLACEHOLDER_ICON_SIZE: f32 = 16.0;
/// Tiles on each side of the visible ones to request ahead of scrolling.
const PRELOAD_MARGIN: usize = 4;

#[derive(Clone, Copy)]
pub enum GalleryItemState<'a> {
    Loading,
    Ready(&'a TextureHandle),
    Failed,
}

#[derive(Clone, Copy)]
pub struct GalleryItem<'a> {
    pub file_name: &'a str,
    pub state: GalleryItemState<'a>,
}

/// Where the strip finds its images. It asks only for the tiles it draws, so a
/// large folder costs no more than a small one.
pub trait GalleryItems {
    fn count(&self) -> usize;
    /// `None` when `index` is not below `count`.
    fn item(&self, index: usize) -> Option<GalleryItem<'_>>;
}

pub struct GalleryView<'a> {
    pub items: &'a dyn GalleryItems,
    pub active_index: Option<usize>,
    pub scroll_to_active: bool,
}

/// Size of one tile in points, which follows the window's height.
pub(super) fn tile_size(ctx: &Context) -> Vec2 {
    let height =
        (ctx.content_rect().height() * TILE_HEIGHT_SHARE).clamp(TILE_MIN_HEIGHT, MAX_TILE_SIZE.y);
    vec2((height * TILE_ASPECT).round(), height)
}

/// How much taller the strip makes the toolbar: the tiles, the separator with
/// its space, and the theme's item spacing after each. A test checks it
/// against the drawn bar.
pub(super) fn added_height(ctx: &Context) -> f32 {
    tile_size(ctx).y + 2.0 * SEPARATOR_SPACE + 1.0 + 2.0 * 6.0
}

/// Whether the strip opened less than `time` ago. `open` is whether it is open
/// now. The toolbar then shows even while the pointer rests, so that opening
/// the strip with the keyboard shows it.
pub(super) fn just_opened(ctx: &Context, open: bool, time: Duration) -> bool {
    let id = Id::unique("gallery-strip-opened");
    let now = ctx.input(|i| i.time);
    let opened: Option<f64> = open.then(|| {
        ctx.data(|data| data.get_temp::<Option<f64>>(id))
            .flatten()
            .unwrap_or(now)
    });
    ctx.data_mut(|data| data.insert_temp(id, opened));
    let left = opened.map_or(0.0, |opened| time.as_secs_f64() - (now - opened));
    if left <= 0.0 {
        return false;
    }
    ctx.request_repaint_after(Duration::from_secs_f64(left));
    true
}

/// Draws the strip and the line below it. Returns the range of items in or
/// near view, whose thumbnails are needed.
#[expect(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)] // Tile indices are bounded by the folder size.
pub(super) fn show(
    ui: &mut Ui,
    gallery: &GalleryView<'_>,
    actions: &mut Vec<Action>,
) -> Range<usize> {
    let count = gallery.items.count();
    let tile_size = tile_size(ui.ctx());
    let pitch = tile_size.x + TILE_GAP;
    let width = (count as f32) * pitch - TILE_GAP;
    // The scroll offset is in points from the left. When the window or the
    // sidebar changes the size of the tiles or the strip, other images would
    // be in view.
    let size_id = Id::unique("gallery-strip-size");
    let size = vec2(pitch, ui.available_width());
    let last_size = ui.data_mut(|data| {
        let last = data.get_temp::<Vec2>(size_id);
        data.insert_temp(size_id, size);
        last
    });
    let resized = last_size.is_some_and(|last| last != size);
    // A plain mouse wheel only turns vertically.
    ui.style_mut().always_scroll_the_only_direction = true;
    let output = ScrollArea::horizontal()
        .id_salt("gallery-strip")
        .auto_shrink([false, true])
        .show_viewport(ui, |ui, viewport| {
            let (strip, _) = ui.allocate_exact_size(vec2(width, tile_size.y), Sense::hover());
            let tile_rect = |index: usize| {
                Rect::from_min_size(
                    pos2(strip.left() + (index as f32) * pitch, strip.top()),
                    tile_size,
                )
            };
            if (gallery.scroll_to_active || resized)
                && let Some(active) = gallery.active_index
            {
                ui.scroll_to_rect(tile_rect(active), Some(Align::Center));
            }
            let first = ((viewport.min.x / pitch).floor().max(0.0) as usize).min(count);
            let last = ((viewport.max.x / pitch).ceil().max(0.0) as usize).min(count);
            for index in first..last {
                let active = gallery.active_index == Some(index);
                if let Some(item) = gallery.items.item(index)
                    && tile(ui, tile_rect(index), index, &item, active)
                {
                    actions.push(Action::SelectImage(index));
                }
            }
            first.saturating_sub(PRELOAD_MARGIN)..(last + PRELOAD_MARGIN).min(count)
        });
    ui.add_space(SEPARATOR_SPACE);
    theme::separator(ui);
    ui.add_space(SEPARATOR_SPACE);
    output.inner
}

/// Draws one tile. Returns whether it was clicked.
fn tile(ui: &Ui, rect: Rect, index: usize, item: &GalleryItem<'_>, active: bool) -> bool {
    let response = ui
        .interact(
            rect,
            ui.scope_id().with(("gallery-tile", index)),
            Sense::click(),
        )
        .on_hover_cursor(CursorIcon::PointingHand)
        .on_hover_text(item.file_name);
    let painter = ui.painter();
    let radius = CornerRadius::same(TILE_RADIUS);
    let icon = |icon, color| {
        painter.text(
            rect.center(),
            Align2::CENTER_CENTER,
            icon,
            FontId::new(PLACEHOLDER_ICON_SIZE, icons::family()),
            color,
        );
    };
    theme::well(painter, rect);
    match item.state {
        GalleryItemState::Ready(texture) => {
            let inner = rect.shrink(2.0);
            let size = texture.resolution_vec2();
            let scale = (inner.size() / size).min_elem();
            Image::new(texture)
                .corner_radius(CornerRadius::same(TILE_RADIUS - 2))
                .paint_at(ui, Rect::from_center_size(inner.center(), size * scale));
        }
        GalleryItemState::Loading => icon(icons::IMAGE, theme::TEXT_LABEL.gamma_multiply(0.45)),
        GalleryItemState::Failed => icon(icons::WARNING, theme::WARNING.gamma_multiply(0.85)),
    }
    if active {
        painter.rect_stroke(
            rect,
            radius,
            Stroke::new(2.0, theme::ACCENT),
            StrokeKind::Inside,
        );
    } else if response.hovered() {
        painter.rect(
            rect,
            radius,
            Color32::from_white_alpha(20),
            // Stays visible on a bright image, unlike the fill.
            Stroke::new(1.5, theme::TEXT_LABEL),
            StrokeKind::Inside,
        );
    }
    response.clicked()
}

#[cfg(test)]
impl GalleryItems for Vec<GalleryItem<'_>> {
    fn count(&self) -> usize {
        self.len()
    }

    fn item(&self, index: usize) -> Option<GalleryItem<'_>> {
        self.get(index).copied()
    }
}

#[cfg(test)]
mod tests;
