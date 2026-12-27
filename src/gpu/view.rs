use winit::dpi::{PhysicalPosition, PhysicalSize};

const MIN_SCALE: f64 = 1.0 / 64.0;
const MAX_SCALE: f64 = 64.0;
const MAX_ZOOM_FROM_FIT: f64 = 16.0;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ViewMode {
    Fit,
    OneToOne,
    Manual,
}

/// How far the image is turned on screen, clockwise. The pixels and every image
/// position keep the orientation of the decoded image.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Rotation {
    #[default]
    None,
    Quarter,
    Half,
    ThreeQuarters,
}

impl Rotation {
    const fn clockwise(self) -> Self {
        match self {
            Self::None => Self::Quarter,
            Self::Quarter => Self::Half,
            Self::Half => Self::ThreeQuarters,
            Self::ThreeQuarters => Self::None,
        }
    }

    const fn counterclockwise(self) -> Self {
        self.clockwise().clockwise().clockwise()
    }

    /// The value of `Params.quarter_turns` in presentation.wgsl.
    pub const fn quarter_turns(self) -> u32 {
        match self {
            Self::None => 0,
            Self::Quarter => 1,
            Self::Half => 2,
            Self::ThreeQuarters => 3,
        }
    }

    /// Turns a distance in the window into the one along the image's own axes.
    ///
    /// INVARIANT: the same as `window_to_image` in presentation.wgsl. The
    /// offscreen test `rotated_images_show_every_pixel_in_its_place` compares
    /// the shader with pixels turned on the CPU.
    fn window_to_image(self, x: f64, y: f64) -> (f64, f64) {
        match self {
            Self::None => (x, y),
            Self::Quarter => (y, -x),
            Self::Half => (-x, -y),
            Self::ThreeQuarters => (-y, x),
        }
    }

    /// The width and height of a part of the window, along the image's own
    /// axes.
    pub const fn image_sides(self, (width, height): (u32, u32)) -> (u32, u32) {
        match self {
            Self::None | Self::Half => (width, height),
            Self::Quarter | Self::ThreeQuarters => (height, width),
        }
    }
}

/// What a newly installed image takes over from the view of the shown one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum KeptView {
    /// It is another image.
    Nothing,
    /// It is the same image, but fitted again.
    Rotation,
    /// It is the same image. If its size is the same too, zoom and pan stay.
    Everything,
}

/// Visible image region in image pixels, clamped to the image.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageBounds {
    pub left: f64,
    pub top: f64,
    pub right: f64,
    pub bottom: f64,
}

/// A part of the window in physical pixels. `right` and `bottom` are outside.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct WindowBounds {
    pub left: u32,
    pub top: u32,
    pub right: u32,
    pub bottom: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct ViewTransform {
    image: PhysicalSize<u32>,
    viewport: PhysicalSize<u32>,
    center: PhysicalPosition<f64>,
    scale: f64,
    mode: ViewMode,
    rotation: Rotation,
}

impl ViewTransform {
    pub fn fit(image: PhysicalSize<u32>, viewport: PhysicalSize<u32>) -> Self {
        let mut view = Self {
            image,
            viewport,
            center: PhysicalPosition::new(
                f64::from(image.width) / 2.0,
                f64::from(image.height) / 2.0,
            ),
            scale: 1.0,
            mode: ViewMode::Fit,
            rotation: Rotation::None,
        };
        view.refit();
        view
    }

    /// The view of an image that replaces the one shown in `previous`.
    pub fn replacing(
        previous: Option<Self>,
        kept: KeptView,
        image: PhysicalSize<u32>,
        viewport: PhysicalSize<u32>,
    ) -> Self {
        let mut view = Self::fit(image, viewport);
        match (kept, previous) {
            (KeptView::Everything, Some(previous)) if previous.image == image => return previous,
            (KeptView::Everything | KeptView::Rotation, Some(previous)) => {
                view.set_rotation(previous.rotation);
            }
            (KeptView::Nothing, _) | (_, None) => {}
        }
        view
    }

    pub fn rotation(self) -> Rotation {
        self.rotation
    }

    pub fn rotate_clockwise(&mut self) {
        self.set_rotation(self.rotation.clockwise());
    }

    pub fn rotate_counterclockwise(&mut self) {
        self.set_rotation(self.rotation.counterclockwise());
    }

    /// Fits the image again, without a rotation.
    pub fn reset(&mut self) {
        self.rotation = Rotation::None;
        self.set_fit();
    }

    /// Keeps the zoom mode and, unless the image is fitted, the scale and the
    /// image point in the middle of the window.
    fn set_rotation(&mut self, rotation: Rotation) {
        self.rotation = rotation;
        // The sides of the window along the image's axes may have changed.
        self.set_viewport(self.viewport);
    }

    /// The window's size along the image's own axes.
    fn image_viewport(&self) -> PhysicalSize<u32> {
        self.rotation.image_sides(self.viewport.into()).into()
    }

    /// How far a window position is from the middle of the window, along the
    /// image's own axes but in window pixels.
    fn offset_from_middle(&self, position: PhysicalPosition<f64>) -> (f64, f64) {
        self.rotation.window_to_image(
            position.x - f64::from(self.viewport.width) / 2.0,
            position.y - f64::from(self.viewport.height) / 2.0,
        )
    }

    /// The center to render from. At scale 1.0 it is snapped so image pixel
    /// centers land on screen pixel centers, and bilinear sampling copies
    /// pixels exactly instead of averaging neighbors.
    pub fn center(self) -> PhysicalPosition<f64> {
        if self.scale.to_bits() != 1.0_f64.to_bits() {
            return self.center;
        }
        let snap = |center: f64, viewport: u32| {
            let half_viewport = f64::from(viewport) / 2.0;
            (center - half_viewport).round() + half_viewport
        };
        let viewport = self.image_viewport();
        PhysicalPosition::new(
            snap(self.center.x, viewport.width),
            snap(self.center.y, viewport.height),
        )
    }

    pub fn scale(self) -> f64 {
        self.scale
    }

    /// The part of the image that is rendered.
    pub fn visible_image_bounds(self) -> ImageBounds {
        let center = self.center();
        let viewport = self.image_viewport();
        let half_width = f64::from(viewport.width) / self.scale / 2.0;
        let half_height = f64::from(viewport.height) / self.scale / 2.0;
        ImageBounds {
            left: (center.x - half_width).max(0.0),
            top: (center.y - half_height).max(0.0),
            right: (center.x + half_width).min(f64::from(self.image.width)),
            bottom: (center.y + half_height).min(f64::from(self.image.height)),
        }
    }

    /// The window pixels whose centers are inside the image. Its bounds are
    /// half-open along its own axes: a center exactly on the left or the top
    /// edge of the image is inside, one on the right or the bottom edge is not.
    pub fn covered_window(self) -> WindowBounds {
        let center = self.center();
        let viewport = self.image_viewport();
        let x = covered_axis(center.x, self.image.width, viewport.width, self.scale);
        let y = covered_axis(center.y, self.image.height, viewport.height, self.scale);
        // The same turns as in `Rotation::window_to_image`.
        let backwards = |(start, end): (u32, u32), side: u32| (side - end, side - start);
        let ((left, right), (top, bottom)) = match self.rotation {
            Rotation::None => (x, y),
            Rotation::Quarter => (backwards(y, viewport.height), x),
            Rotation::Half => (backwards(x, viewport.width), backwards(y, viewport.height)),
            Rotation::ThreeQuarters => (y, backwards(x, viewport.width)),
        };
        WindowBounds {
            left,
            top,
            right,
            bottom,
        }
    }

    pub fn set_viewport(&mut self, viewport: PhysicalSize<u32>) {
        self.viewport = viewport;
        if self.mode == ViewMode::Fit {
            self.refit();
        } else {
            self.clamp_center();
        }
    }

    pub fn set_fit(&mut self) {
        self.mode = ViewMode::Fit;
        self.refit();
    }

    pub fn set_one_to_one(&mut self) {
        self.mode = ViewMode::OneToOne;
        self.scale = 1.0;
        self.clamp_center();
    }

    /// Returns whether this zoom snapped to the fit stop.
    pub fn zoom_at(&mut self, cursor: PhysicalPosition<f64>, factor: f64) -> bool {
        if !factor.is_finite() || factor <= 0.0 {
            return false;
        }
        let old_scale = self.scale;
        let fit_scale = self.fit_scale();
        let requested_scale = old_scale * factor;
        // Make fit an exact zoom stop instead of skipping across its arbitrary scale.
        if (old_scale > fit_scale && requested_scale <= fit_scale)
            || (old_scale < fit_scale && requested_scale >= fit_scale)
        {
            self.set_fit();
            return true;
        }
        // Anchor on the rendered center, which is snapped at 1:1, so the
        // image point shown under the cursor stays there.
        let rendered_center = self.center();
        let (offset_x, offset_y) = self.offset_from_middle(cursor);
        let image_at_cursor = PhysicalPosition::new(
            rendered_center.x + offset_x / old_scale,
            rendered_center.y + offset_y / old_scale,
        );
        // Fit can already exceed the usual absolute limit for tiny images. Base the manual limit
        // on both values so the first zoom-in never makes a fitted image smaller.
        let maximum_scale = self.maximum_manual_scale().max(old_scale);
        // Keep fit reachable when a very large image needs a scale below the usual minimum.
        self.scale = requested_scale.clamp(MIN_SCALE.min(fit_scale), maximum_scale);
        self.center = PhysicalPosition::new(
            image_at_cursor.x - offset_x / self.scale,
            image_at_cursor.y - offset_y / self.scale,
        );
        self.mode = ViewMode::Manual;
        self.clamp_center();
        false
    }

    /// Keeps the zoom mode, so a fitted image still follows the window size and
    /// a 1:1 image the scale factor.
    pub fn pan_by(&mut self, delta_x: f64, delta_y: f64) {
        if !delta_x.is_finite() || !delta_y.is_finite() {
            return;
        }
        let (delta_x, delta_y) = self.rotation.window_to_image(delta_x, delta_y);
        self.center.x -= delta_x / self.scale;
        self.center.y -= delta_y / self.scale;
        self.clamp_center();
    }

    fn refit(&mut self) {
        self.scale = self.fit_scale();
        self.center = PhysicalPosition::new(
            f64::from(self.image.width) / 2.0,
            f64::from(self.image.height) / 2.0,
        );
    }

    fn fit_scale(&self) -> f64 {
        let viewport = self.image_viewport();
        let width_scale = f64::from(viewport.width.max(1)) / f64::from(self.image.width.max(1));
        let height_scale = f64::from(viewport.height.max(1)) / f64::from(self.image.height.max(1));
        width_scale.min(height_scale).max(f64::MIN_POSITIVE)
    }

    fn maximum_manual_scale(&self) -> f64 {
        MAX_SCALE.max(self.fit_scale() * MAX_ZOOM_FROM_FIT)
    }

    fn clamp_center(&mut self) {
        let viewport = self.image_viewport();
        self.center.x = clamp_axis(self.center.x, self.image.width, viewport.width, self.scale);
        self.center.y = clamp_axis(
            self.center.y,
            self.image.height,
            viewport.height,
            self.scale,
        );
    }
}

/// The first window pixel along one axis of the image that shows it, and the
/// first one after it that does not.
///
/// INVARIANT: windows and zoom steps often put the center of a pixel exactly on
/// an edge of the image, and f64 rounds that to either side. So both edges are
/// moved towards the start by more than the rounding error and far less than
/// anyone can see (`only_window_pixels_inside_the_image_are_covered`).
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // Clamped to the u32 side of the window.
fn covered_axis(center: f64, image: u32, viewport: u32, scale: f64) -> (u32, u32) {
    let (image, viewport) = (f64::from(image), f64::from(viewport));
    let rounding = 16.0 * f64::EPSILON * (viewport + image * scale);
    // How many pixels have their center before an edge at this position.
    let pixels_before = |edge: f64| (edge - rounding - 0.5).ceil().clamp(0.0, viewport) as u32;
    (
        pixels_before(viewport / 2.0 - center * scale),
        pixels_before(viewport / 2.0 + (image - center) * scale),
    )
}

fn clamp_axis(center: f64, image: u32, viewport: u32, scale: f64) -> f64 {
    let image = f64::from(image);
    let visible = f64::from(viewport) / scale;
    if visible >= image {
        image / 2.0
    } else {
        center.clamp(visible / 2.0, image - visible / 2.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_near(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-9, "{actual} != {expected}");
    }

    #[test]
    fn fit_letterboxes_without_cropping() {
        let view = ViewTransform::fit(PhysicalSize::new(4000, 2000), PhysicalSize::new(1000, 1000));
        assert_near(view.scale(), 0.25);
        assert_eq!(view.center(), PhysicalPosition::new(2000.0, 1000.0));
    }

    #[test]
    fn one_to_one_puts_image_pixels_on_screen_pixels() {
        // Screen pixel x samples center - viewport / 2 + x + 0.5, which is an
        // image pixel center only when center - viewport / 2 is whole.
        for (viewport, expected) in [
            (1023, PhysicalPosition::new(2000.5, 1500.5)),
            (1024, PhysicalPosition::new(2000.0, 1500.0)),
        ] {
            let mut view = ViewTransform::fit(
                PhysicalSize::new(4000, 3000),
                PhysicalSize::new(viewport, viewport),
            );
            view.set_one_to_one();
            assert_eq!(view.center(), expected, "{viewport}");
        }
    }

    #[test]
    fn one_to_one_pans_in_whole_pixels_but_keeps_sub_pixel_motion() {
        let mut view =
            ViewTransform::fit(PhysicalSize::new(4000, 3000), PhysicalSize::new(1024, 1024));
        view.set_one_to_one();
        view.pan_by(-0.3, 0.0);
        assert_eq!(view.center(), PhysicalPosition::new(2000.0, 1500.0));
        for _ in 0..3 {
            view.pan_by(-0.3, 0.0);
        }
        assert_eq!(view.center(), PhysicalPosition::new(2001.0, 1500.0));

        view.zoom_at(PhysicalPosition::new(512.0, 512.0), 2.0);
        view.pan_by(-0.6, 0.0);
        assert_near(view.center().x, 2001.3);
    }

    #[test]
    fn panning_keeps_fit_and_one_to_one() {
        let mut view =
            ViewTransform::fit(PhysicalSize::new(4000, 2000), PhysicalSize::new(1000, 1000));
        view.pan_by(30.0, 30.0);
        view.set_viewport(PhysicalSize::new(500, 500));
        assert_near(view.scale(), 0.125);

        view.set_one_to_one();
        view.pan_by(30.0, 30.0);
        assert_eq!(view.mode, ViewMode::OneToOne);
        assert_near(view.scale(), 1.0);
    }

    #[test]
    fn zooming_out_of_one_to_one_keeps_the_shown_point_under_the_cursor() {
        let mut view =
            ViewTransform::fit(PhysicalSize::new(4000, 3000), PhysicalSize::new(1023, 767));
        view.set_one_to_one();
        // The odd viewport snaps the rendered center half a pixel.
        assert_eq!(view.center(), PhysicalPosition::new(2000.5, 1500.5));

        view.zoom_at(PhysicalPosition::new(511.5, 383.5), 2.0);

        assert_near(view.scale(), 2.0);
        assert_eq!(view.center(), PhysicalPosition::new(2000.5, 1500.5));
    }

    #[test]
    fn cursor_centered_zoom_preserves_image_point() {
        let mut view =
            ViewTransform::fit(PhysicalSize::new(1000, 1000), PhysicalSize::new(1000, 1000));
        view.zoom_at(PhysicalPosition::new(750.0, 500.0), 2.0);
        assert_near(view.scale(), 2.0);
        assert_eq!(view.center(), PhysicalPosition::new(625.0, 500.0));
    }

    #[test]
    fn zoom_out_from_one_to_one_stops_at_fit() {
        let mut view =
            ViewTransform::fit(PhysicalSize::new(3000, 2000), PhysicalSize::new(1000, 1000));
        view.set_one_to_one();

        for _ in 0..4 {
            view.zoom_at(PhysicalPosition::new(500.0, 500.0), 0.8);
        }
        assert_near(view.scale(), 0.4096);

        assert!(view.zoom_at(PhysicalPosition::new(500.0, 500.0), 0.8));

        assert_near(view.scale(), 1.0 / 3.0);
        assert_eq!(view.center(), PhysicalPosition::new(1500.0, 1000.0));
        assert_eq!(view.mode, ViewMode::Fit);
    }

    #[test]
    fn zoom_in_stops_at_fit_when_starting_below_it() {
        let mut view =
            ViewTransform::fit(PhysicalSize::new(2000, 1000), PhysicalSize::new(1000, 1000));
        view.zoom_at(PhysicalPosition::new(500.0, 500.0), 0.5);
        assert_near(view.scale(), 0.25);

        assert!(view.zoom_at(PhysicalPosition::new(500.0, 500.0), 3.0));

        assert_near(view.scale(), 0.5);
        assert_eq!(view.mode, ViewMode::Fit);
    }

    #[test]
    fn zoom_can_continue_past_the_fit_stop() {
        let mut view =
            ViewTransform::fit(PhysicalSize::new(3000, 2000), PhysicalSize::new(1000, 1000));
        view.set_one_to_one();
        assert!(view.zoom_at(PhysicalPosition::new(500.0, 500.0), 0.3));
        assert_eq!(view.mode, ViewMode::Fit);

        assert!(!view.zoom_at(PhysicalPosition::new(500.0, 500.0), 0.8));

        assert_near(view.scale(), (1.0 / 3.0) * 0.8);
        assert_eq!(view.mode, ViewMode::Manual);
    }

    #[test]
    fn fit_stop_remains_reachable_below_the_usual_manual_minimum() {
        let mut view = ViewTransform::fit(
            PhysicalSize::new(100_000, 1000),
            PhysicalSize::new(1000, 1000),
        );
        view.set_one_to_one();

        for _ in 0..32 {
            view.zoom_at(PhysicalPosition::new(500.0, 500.0), 0.8);
            if view.mode == ViewMode::Fit {
                break;
            }
        }

        assert_near(view.scale(), 0.01);
        assert_eq!(view.mode, ViewMode::Fit);
    }

    #[test]
    fn tiny_fitted_image_zooms_in_without_shrinking() {
        let mut view = ViewTransform::fit(PhysicalSize::new(2, 3), PhysicalSize::new(600, 600));
        assert_near(view.scale(), 200.0);
        view.zoom_at(PhysicalPosition::new(300.0, 300.0), 1.25);
        assert_near(view.scale(), 250.0);
    }

    #[test]
    fn tiny_image_manual_zoom_is_limited_relative_to_fit() {
        let mut view = ViewTransform::fit(PhysicalSize::new(2, 3), PhysicalSize::new(600, 600));
        view.zoom_at(PhysicalPosition::new(300.0, 300.0), 100.0);
        assert_near(view.scale(), 3_200.0);
    }

    #[test]
    fn ordinary_image_keeps_the_absolute_manual_zoom_limit() {
        let mut view =
            ViewTransform::fit(PhysicalSize::new(1000, 1000), PhysicalSize::new(1000, 1000));
        view.zoom_at(PhysicalPosition::new(500.0, 500.0), 100.0);
        assert_near(view.scale(), MAX_SCALE);
    }

    #[test]
    fn zoom_in_never_shrinks_after_a_manual_viewport_change() {
        let mut view = ViewTransform::fit(PhysicalSize::new(2, 3), PhysicalSize::new(600, 600));
        view.zoom_at(PhysicalPosition::new(300.0, 300.0), 10.0);
        assert_near(view.scale(), 2_000.0);
        view.set_viewport(PhysicalSize::new(60, 60));
        view.zoom_at(PhysicalPosition::new(30.0, 30.0), 2.0);
        assert_near(view.scale(), 2_000.0);
    }

    #[test]
    fn pan_clamps_at_edges_but_keeps_them_visible() {
        let mut view =
            ViewTransform::fit(PhysicalSize::new(2000, 1000), PhysicalSize::new(1000, 1000));
        view.set_one_to_one();
        view.pan_by(10_000.0, 0.0);
        assert_near(view.center().x, 500.0);
        view.pan_by(-10_000.0, 0.0);
        assert_near(view.center().x, 1500.0);
    }

    #[test]
    fn non_finite_pan_is_ignored() {
        let mut view =
            ViewTransform::fit(PhysicalSize::new(2000, 1000), PhysicalSize::new(1000, 1000));
        view.set_one_to_one();
        let center = view.center();
        let mode = view.mode;

        for (delta_x, delta_y) in [
            (f64::NAN, 0.0),
            (0.0, f64::NAN),
            (f64::INFINITY, 0.0),
            (0.0, f64::NEG_INFINITY),
        ] {
            view.pan_by(delta_x, delta_y);
            assert_eq!(view.center(), center);
            assert_eq!(view.mode, mode);
        }
    }

    #[test]
    fn one_to_one_keeps_physical_scale_across_monitors() {
        let window = winit::dpi::LogicalSize::new(800.0, 600.0);
        let mut view = ViewTransform::fit(PhysicalSize::new(4000, 3000), window.to_physical(1.0));
        view.set_one_to_one();
        view.pan_by(-400.0, -300.0);
        view.set_one_to_one();
        let center = view.center();

        for factor in [1.5, 2.0, 1.0] {
            view.set_viewport(window.to_physical(factor));
            assert_eq!(view.mode, ViewMode::OneToOne);
            assert_eq!(view.scale().to_bits(), 1.0_f64.to_bits());
            assert_eq!(view.center(), center);
        }

        view.set_viewport(PhysicalSize::new(3800, 2800));
        assert_eq!(view.center(), PhysicalPosition::new(2100.0, 1600.0));
        assert_eq!(view.scale().to_bits(), 1.0_f64.to_bits());
    }

    #[test]
    fn one_to_one_preserves_the_current_image_center_on_repeated_presses() {
        let mut view =
            ViewTransform::fit(PhysicalSize::new(4000, 3000), PhysicalSize::new(1000, 1000));
        view.zoom_at(PhysicalPosition::new(500.0, 500.0), 8.0);
        view.pan_by(-400.0, -300.0);
        let center = view.center();

        for _ in 0..2 {
            view.set_one_to_one();
            assert_eq!(view.mode, ViewMode::OneToOne);
            assert_eq!(view.scale().to_bits(), 1.0_f64.to_bits());
            assert_eq!(view.center(), center);
        }
    }

    #[test]
    fn visible_bounds_are_clamped_to_the_image() {
        let mut view =
            ViewTransform::fit(PhysicalSize::new(2000, 1000), PhysicalSize::new(1000, 1000));
        assert_eq!(
            view.visible_image_bounds(),
            ImageBounds {
                left: 0.0,
                top: 0.0,
                right: 2000.0,
                bottom: 1000.0,
            }
        );
        view.set_one_to_one();
        assert_eq!(
            view.visible_image_bounds(),
            ImageBounds {
                left: 500.0,
                top: 0.0,
                right: 1500.0,
                bottom: 1000.0,
            }
        );
        // An odd height puts the exact center between two pixels.
        let mut view =
            ViewTransform::fit(PhysicalSize::new(8192, 1535), PhysicalSize::new(2048, 512));
        view.set_one_to_one();
        assert_near(view.visible_image_bounds().top, 512.0);
        assert_near(view.visible_image_bounds().bottom, 1024.0);
    }

    /// Compares with exact fractions. An edge that is exactly on the center of a
    /// window pixel is the case that f64 alone gets wrong.
    #[test]
    fn only_window_pixels_inside_the_image_are_covered() {
        // Fitted into the first window and zoomed in so many steps of the
        // keyboard. Then the window gets its final size, and the view is panned
        // to the start or to the end of the image or stays in its middle.
        let check = |image: (u32, u32), fitted: (u32, u32), steps: u32, window: (u32, u32)| {
            let mut ties = 0;
            for (rotation, pan) in ROTATIONS
                .into_iter()
                .flat_map(|rotation| [-1_i8, 0, 1].map(|pan| (rotation, pan)))
            {
                let [fitted, viewport] = [fitted, window].map(|size| rotation.image_sides(size));
                let mut view = rotated(ViewTransform::fit(image.into(), fitted.into()), rotation);
                for _ in 0..steps {
                    let middle = (f64::from(fitted.0) / 2.0, f64::from(fitted.1) / 2.0);
                    view.zoom_at(middle.into(), 1.25);
                }
                view.set_viewport(viewport.into());
                // 1:1 is snapped to whole pixels.
                if (view.scale() - 1.0).abs() < 1e-9 {
                    continue;
                }
                // Along the image's axes, whatever the rotation.
                let far = f64::from(pan) * 1e12;
                view.center = PhysicalPosition::new(view.center.x + far, view.center.y + far);
                view.clamp_center();

                let covered = view.covered_window();
                let x = (covered.left, covered.right);
                let y = (covered.top, covered.bottom);
                let turned = |(start, end), side| (side - end, side - start);
                let actual = match rotation {
                    Rotation::None => [x, y],
                    Rotation::Quarter => [y, turned(x, viewport.0)],
                    Rotation::Half => [turned(x, viewport.0), turned(y, viewport.1)],
                    Rotation::ThreeQuarters => [turned(y, viewport.1), x],
                };

                // The scale is numerator / denominator.
                let [image_x, image_y, fitted_x, fitted_y] =
                    [image.0, image.1, fitted.0, fitted.1].map(i128::from);
                let (fitted_x, fitted_y) = match rotation {
                    Rotation::None | Rotation::Half => (fitted_x, fitted_y),
                    Rotation::Quarter | Rotation::ThreeQuarters => (fitted_y, fitted_x),
                };
                let (numerator, denominator) = if fitted_x * image_y < fitted_y * image_x {
                    (fitted_x, image_x)
                } else {
                    (fitted_y, image_y)
                };
                let numerator = numerator * 5_i128.pow(steps);
                let denominator = denominator * 4_i128.pow(steps);
                let sides = [(image_x, window.0), (image_y, window.1)];
                for ((side, window), actual) in sides.into_iter().zip(actual) {
                    // Twice the distance from the start of the window to the
                    // center of its first pixel, to the image and to its end,
                    // times the denominator.
                    let window = i128::from(window);
                    let free = window * denominator - side * numerator;
                    let start = match pan {
                        -1 if free < 0 => 0,
                        1 if free < 0 => 2 * free,
                        _ => free,
                    };
                    let expected = [start, start + 2 * side * numerator].map(|edge| {
                        let distance = edge - denominator;
                        let first = -(-distance).div_euclid(2 * denominator);
                        if distance % (2 * denominator) == 0 && (0..window).contains(&first) {
                            ties += 1;
                        }
                        u32::try_from(first.clamp(0, window)).unwrap()
                    });
                    assert_eq!(
                        actual,
                        expected.into(),
                        "{image:?} fitted into {fitted:?}, {steps} steps, {viewport:?}, \
                         {rotation:?}, {pan}"
                    );
                }
            }
            ties
        };

        let mut ties = 0;
        // An f32 distance is rounded into the image beside its last pixel.
        ties += check((1_000, 1_000), (1_201, 808), 0, (1_201, 808));
        ties += check((33_554_433, 1), (512, 41), 1, (801, 41));
        // The last window pixel is 0.00002 pixels inside.
        ties += check((512, 509), (240, 227), 8, (1_362, 40));
        assert!(ties >= 24, "{ties}");
        for image_x in [1, 3, 7, 24, 100, 375, 1_000, 4_608, 8_000_000] {
            for image_y in [1, 10, 21, 640, 1_001] {
                for fitted in [(300, 201), (512, 512), (808, 1_201)] {
                    for steps in 0..5 {
                        for grown in [0, 1, 289] {
                            // A fitted image would be fitted again.
                            let grown = if steps == 0 { 0 } else { grown };
                            let window = (fitted.0 + grown, fitted.1 + 2 * grown);
                            ties += check((image_x, image_y), fitted, steps, window);
                        }
                    }
                }
            }
        }
        assert!(ties > 1_000, "{ties}");
    }

    #[test]
    fn manual_zoom_survives_monitor_scale_changes() {
        let mut view = ViewTransform::fit(PhysicalSize::new(100, 100), PhysicalSize::new(800, 600));
        view.zoom_at(PhysicalPosition::new(400.0, 300.0), 2.0);
        let scale = view.scale();
        view.set_viewport(PhysicalSize::new(1200, 900));
        assert_near(view.scale(), scale);
    }

    /// Where an image point is in a copy of the image whose pixels are turned.
    fn turned_point(
        rotation: Rotation,
        image: PhysicalSize<u32>,
        (x, y): (f64, f64),
    ) -> (f64, f64) {
        let (width, height) = (f64::from(image.width), f64::from(image.height));
        match rotation {
            Rotation::None => (x, y),
            Rotation::Quarter => (height - y, x),
            Rotation::Half => (width - x, height - y),
            Rotation::ThreeQuarters => (y, width - x),
        }
    }

    fn rotated(mut view: ViewTransform, rotation: Rotation) -> ViewTransform {
        while view.rotation() != rotation {
            view.rotate_clockwise();
        }
        view
    }

    const ROTATIONS: [Rotation; 4] = [
        Rotation::None,
        Rotation::Quarter,
        Rotation::Half,
        Rotation::ThreeQuarters,
    ];

    #[test]
    fn fit_uses_the_sides_of_the_rotated_image() {
        let image = PhysicalSize::new(4000, 1000);
        let mut view = ViewTransform::fit(image, PhysicalSize::new(1000, 500));
        for (rotation, scale) in [
            (Rotation::None, 0.25),
            (Rotation::Quarter, 0.125),
            (Rotation::Half, 0.25),
            (Rotation::ThreeQuarters, 0.125),
            (Rotation::None, 0.25),
        ] {
            assert_eq!(view.rotation(), rotation);
            assert_eq!(view.mode, ViewMode::Fit);
            assert_near(view.scale(), scale);
            assert_eq!(view.center(), PhysicalPosition::new(2000.0, 500.0));
            view.rotate_clockwise();
        }
        view = ViewTransform::fit(image, PhysicalSize::new(1000, 500));
        view.rotate_counterclockwise();
        assert_eq!(view.rotation(), Rotation::ThreeQuarters);
        view.rotate_clockwise();
        assert_eq!(view.rotation(), Rotation::None);
    }

    /// Everything the user does must feel as if the file itself was turned.
    #[test]
    fn a_rotated_view_moves_like_one_of_a_turned_image() {
        type Step = fn(&mut ViewTransform);
        let image = PhysicalSize::new(4000, 1000);
        let viewport = PhysicalSize::new(1000, 600);
        let steps: [(&str, Step); 12] = [
            ("fit", ViewTransform::set_fit),
            ("1:1", ViewTransform::set_one_to_one),
            ("pan at 1:1", |view| view.pan_by(-120.0, 70.0)),
            ("pan past the top left", |view| view.pan_by(1e6, 1e6)),
            ("pan past the bottom right", |view| view.pan_by(-1e6, -1e6)),
            ("pan back", |view| view.pan_by(333.0, 45.0)),
            ("zoom in at the cursor", |view| {
                view.zoom_at(PhysicalPosition::new(900.0, 50.0), 2.5);
            }),
            ("pan while zoomed", |view| view.pan_by(-31.0, 17.0)),
            ("resize", |view| {
                view.set_viewport(PhysicalSize::new(800, 700));
            }),
            ("zoom out at the cursor", |view| {
                view.zoom_at(PhysicalPosition::new(100.0, 650.0), 0.6);
            }),
            ("zoom out to the fit stop", |view| {
                assert!(view.zoom_at(PhysicalPosition::new(10.0, 20.0), 0.001));
            }),
            ("resize while fitted", |view| {
                view.set_viewport(PhysicalSize::new(640, 480));
            }),
        ];
        for rotation in ROTATIONS {
            let mut view = rotated(ViewTransform::fit(image, viewport), rotation);
            let turned: PhysicalSize<u32> = rotation.image_sides(image.into()).into();
            let mut model = ViewTransform::fit(turned, viewport);
            for (name, step) in steps {
                step(&mut view);
                step(&mut model);
                assert_eq!(view.mode, model.mode, "{rotation:?}, {name}");
                assert_near(view.scale(), model.scale());
                let near = |point: (f64, f64), expected: (f64, f64)| {
                    let (x, y) = turned_point(rotation, image, point);
                    assert!(
                        (x - expected.0).abs() < 1e-6 && (y - expected.1).abs() < 1e-6,
                        "{rotation:?}, {name}: ({x}, {y}) != {expected:?}"
                    );
                };
                near(view.center().into(), model.center().into());
                // The tiles that are loaded cover exactly what is visible.
                let (shown, expected) = (view.visible_image_bounds(), model.visible_image_bounds());
                let (left, top) = turned_point(rotation, image, (shown.left, shown.top));
                let (right, bottom) = turned_point(rotation, image, (shown.right, shown.bottom));
                assert_near(left.min(right), expected.left);
                assert_near(left.max(right), expected.right);
                assert_near(top.min(bottom), expected.top);
                assert_near(top.max(bottom), expected.bottom);
            }
        }
    }

    #[test]
    fn rotating_keeps_the_zoom_and_the_point_in_the_middle() {
        let image = PhysicalSize::new(4000, 3000);
        let fitted = ViewTransform::fit(image, PhysicalSize::new(1000, 600));
        let mut one_to_one = fitted;
        one_to_one.set_one_to_one();
        let mut manual = fitted;
        manual.zoom_at(PhysicalPosition::new(500.0, 300.0), 8.0);
        for mut view in [one_to_one, manual] {
            view.pan_by(-200.0, 100.0);
            let before = view;
            for _ in 0..4 {
                view.rotate_clockwise();
                assert_eq!(view.mode, before.mode);
                assert_near(view.scale(), before.scale());
                assert_eq!(view.center(), before.center());
            }
            assert_eq!(view.rotation(), Rotation::None);

            // At the edge, the longer side of the window moves the view.
            view.pan_by(1e6, 1e6);
            view.rotate_clockwise();
            let bounds = view.visible_image_bounds();
            assert_near(bounds.left, 200.0 / view.scale());
            assert_near(bounds.right, 800.0 / view.scale());
            assert_near(bounds.top, 0.0);
            assert_near(bounds.bottom, 1000.0 / view.scale());
        }
    }

    #[test]
    fn only_a_reset_ends_the_rotation() {
        let viewport = PhysicalSize::new(1000, 500);
        let mut view = ViewTransform::fit(PhysicalSize::new(4000, 1000), viewport);
        view.rotate_clockwise();
        view.set_one_to_one();
        view.set_fit();
        view.set_viewport(viewport);
        assert_eq!(view.rotation(), Rotation::Quarter);
        assert_near(view.scale(), 0.125);

        view.set_one_to_one();
        view.reset();
        assert_eq!(view.rotation(), Rotation::None);
        assert_eq!(view.mode, ViewMode::Fit);
        assert_near(view.scale(), 0.25);
    }

    #[test]
    fn a_replacement_takes_over_what_is_kept_of_the_view() {
        let viewport = PhysicalSize::new(1000, 500);
        let image = PhysicalSize::new(4000, 1000);
        let mut shown = rotated(ViewTransform::fit(image, viewport), Rotation::Quarter);
        shown.set_one_to_one();
        shown.pan_by(0.0, 300.0);
        let replace = |kept, image| ViewTransform::replacing(Some(shown), kept, image, viewport);

        let other = replace(KeptView::Nothing, image);
        assert_eq!(other.rotation(), Rotation::None);
        assert_near(other.scale(), 0.25);

        let reloaded = replace(KeptView::Rotation, image);
        assert_eq!(reloaded.rotation(), Rotation::Quarter);
        assert_eq!(reloaded.mode, ViewMode::Fit);
        assert_near(reloaded.scale(), 0.125);

        let swapped = replace(KeptView::Everything, image);
        assert_eq!(swapped.rotation(), Rotation::Quarter);
        assert_eq!(swapped.mode, ViewMode::OneToOne);
        assert_eq!(swapped.center(), shown.center());

        // Zoom and pan mean nothing in an image of another size.
        let resized = replace(KeptView::Everything, PhysicalSize::new(2000, 1000));
        assert_eq!(resized.rotation(), Rotation::Quarter);
        assert_eq!(resized.mode, ViewMode::Fit);
        assert_near(resized.scale(), 0.25);

        let first = ViewTransform::replacing(None, KeptView::Rotation, image, viewport);
        assert_eq!(first.rotation(), Rotation::None);
    }
}
