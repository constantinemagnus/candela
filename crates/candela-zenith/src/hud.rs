#![forbid(unsafe_code)]

//! egui HUD: welcome screen, bottom control bar, `I` info panel.
//!
//! Floating `Area`s only (egui 0.38 panels need a parent `Ui`); no spinners or
//! other animations, so an idle viewer waiting on a worker never repaints.

use xl_view::zenith_viewer::{Background, MAX_EXPOSURE_STOPS};
use zenith_egui::egui::{self, Align2, Color32, RichText};
use zenith_sdk::Window;

use crate::app::CandelaApp;
use crate::cache::MAX_NEIGHBOURS;
use crate::guest_mem_mib;

const BACKGROUNDS: [Background; 4] = [
    Background::Black,
    Background::MiddleGray,
    Background::White,
    Background::Checkerboard,
];
const ERROR_COLOR: Color32 = Color32::from_rgb(255, 120, 110);
const HDR_COLOR: Color32 = Color32::from_rgb(255, 196, 64);

fn panel_frame(ctx: &egui::Context) -> egui::Frame {
    egui::Frame::window(&ctx.global_style()).inner_margin(8.0)
}

impl CandelaApp {
    pub(crate) fn ui(&mut self, ctx: &egui::Context, win: &Window) {
        if self.renderer.has_image() {
            self.control_bar(ctx, win);
            if self.show_info {
                self.info_panel(ctx);
            }
        } else {
            self.welcome(ctx);
        }
    }

    fn welcome(&mut self, ctx: &egui::Context) {
        egui::Area::new(egui::Id::unique("welcome"))
            .anchor(Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                panel_frame(ctx).show(ui, |ui| {
                    ui.vertical_centered(|ui| {
                        ui.heading(RichText::new("Candela").size(32.0));
                        ui.label("HDR/SDR image viewer");
                        ui.add_space(8.0);
                        if ui.button("Open (O)").clicked() {
                            self.open_picker();
                        }
                        ui.add_space(4.0);
                        ui.small("or drop an image onto the window");
                        if let Some(name) = self.loading_name() {
                            ui.add_space(6.0);
                            ui.label(format!("Loading {name}…"));
                        }
                        if let Some(err) = &self.error {
                            ui.add_space(6.0);
                            ui.colored_label(ERROR_COLOR, err);
                        }
                    });
                });
            });
    }

    fn control_bar(&mut self, ctx: &egui::Context, win: &Window) {
        egui::Area::new(egui::Id::unique("control-bar"))
            .anchor(Align2::CENTER_BOTTOM, [0.0, -10.0])
            .show(ctx, |ui| {
                panel_frame(ctx).show(ui, |ui| {
                    if let Some(err) = &self.error {
                        ui.colored_label(ERROR_COLOR, err);
                    }
                    ui.horizontal(|ui| {
                        let at = self.folder.index();
                        let len = self.folder.len();
                        if ui
                            .add_enabled(at.is_some_and(|i| i > 0), egui::Button::new("◀ Prev"))
                            .clicked()
                        {
                            self.navigate(win, -1);
                        }
                        if ui
                            .add_enabled(
                                at.is_some_and(|i| i + 1 < len),
                                egui::Button::new("Next ▶"),
                            )
                            .clicked()
                        {
                            self.navigate(win, 1);
                        }
                        ui.separator();
                        let name = self.installed_name.as_deref().unwrap_or("-");
                        ui.label(RichText::new(name).strong());
                        if let Some(i) = self.installed_index.filter(|_| len > 0) {
                            ui.label(format!("{} / {len}", i + 1));
                        }
                        if let Some(meta) = self.renderer.image_meta() {
                            ui.label(format!("{}×{}", meta.logical_width, meta.logical_height));
                            if meta.hdr_source {
                                ui.label(RichText::new("HDR").color(HDR_COLOR).strong());
                            } else {
                                ui.label(RichText::new("SDR").weak());
                            }
                        }
                        if let Some(pending) = self.loading_name() {
                            if Some(pending) == self.installed_name.as_deref() {
                                ui.label(RichText::new("loading…").weak());
                            } else {
                                ui.label(RichText::new(format!("loading {pending}…")).weak());
                            }
                        }
                        ui.separator();
                        self.exposure_slider(ui);
                        self.background_combo(ui);
                        ui.separator();
                        let (fit, one) = self
                            .renderer
                            .view()
                            .map_or((false, false), |v| (v.is_fit(), v.is_one_to_one()));
                        if ui.selectable_label(fit, "Fit").clicked() {
                            self.fit();
                        }
                        if ui.selectable_label(one, "1:1").clicked() {
                            self.one_to_one();
                        }
                        if ui.button("Open").clicked() {
                            self.open_picker();
                        }
                        if ui.selectable_label(self.show_info, "Info").clicked() {
                            self.show_info = !self.show_info;
                        }
                    });
                });
            });
    }

    fn exposure_slider(&mut self, ui: &mut egui::Ui) {
        let mut ev = self.renderer.exposure_stops();
        let r = ui
            .add(
                egui::Slider::new(&mut ev, -MAX_EXPOSURE_STOPS..=MAX_EXPOSURE_STOPS)
                    .step_by(0.05)
                    .fixed_decimals(2)
                    .suffix(" EV"),
            )
            .on_hover_text("[ / ] adjust, \\ or double-click resets");
        if r.double_clicked() {
            self.renderer.set_exposure(0.0);
        } else if r.changed() {
            self.renderer.set_exposure(ev);
        }
    }

    fn background_combo(&mut self, ui: &mut egui::Ui) {
        let mut bg = self.renderer.background();
        egui::ComboBox::from_id_salt("background")
            .selected_text(bg.label())
            .show_ui(ui, |ui| {
                for b in BACKGROUNDS {
                    ui.selectable_value(&mut bg, b, b.label());
                }
            });
        if bg != self.renderer.background() {
            self.renderer.set_background(bg);
        }
    }

    fn info_panel(&mut self, ctx: &egui::Context) {
        egui::Area::new(egui::Id::unique("info")).anchor(Align2::RIGHT_TOP, [-10.0, 10.0]).show(ctx, |ui| {
            panel_frame(ctx).show(ui, |ui| {
                ui.set_max_width(320.0);
                egui::Grid::new("info-grid").num_columns(2).spacing([12.0, 4.0]).show(ui, |ui| {
                    let mut row = |k: &str, v: String| {
                        ui.label(RichText::new(k).weak());
                        ui.label(v);
                        ui.end_row();
                    };
                    row("File", self.installed_name.clone().unwrap_or_else(|| "-".into()));
                    if let Some(pending) = self.loading_name()
                        && Some(pending) != self.installed_name.as_deref()
                    {
                        row("Loading", pending.to_owned());
                    }
                    if let Some(i) = self.installed_index {
                        row("Folder", format!("{} / {}", i + 1, self.folder.len()));
                    }
                    if let Some(m) = self.renderer.image_meta() {
                        row("Size", format!("{} × {}", m.logical_width, m.logical_height));
                        if (m.upload_width, m.upload_height) != (m.logical_width, m.logical_height) {
                            row("Texture", format!("{} × {}", m.upload_width, m.upload_height));
                        }
                        row("Source", if m.hdr_source { "HDR".into() } else { "SDR".into() });
                        if m.source_peak_nits > 0.0 {
                            row("Peak", format!("{:.0} nits", m.source_peak_nits));
                        }
                        row("Color", m.color_summary.clone());
                        row("Range", m.dynamic_range_label.clone());
                    }
                    if let Some(v) = self.renderer.view() {
                        row("Zoom", format!("{:.1}%", v.scale() * 100.0));
                    }
                    row("Exposure", format!("{:+.2} EV", self.renderer.exposure_stops()));
                    row("Background", self.renderer.background().label().to_string());
                    if let Some(l) = &self.last_load {
                        row(
                            "Timing",
                            format!(
                                "read {:.1} · decode {:.1} · upload {:.1} ms (total {:.1})",
                                l.read_ms, l.decode_ms, l.upload_ms, l.total_ms
                            ),
                        );
                    }
                    row(
                        "Workers",
                        format!("{} ({} prefetch)", self.worker_count(), self.prefetch_worker_count()),
                    );
                    let (textures, vram) = self.gpu_cache_usage();
                    row(
                        "GPU cache",
                        format!(
                            "{textures} / {} textures · {:.1} / {:.0} MiB",
                            MAX_NEIGHBOURS + 1,
                            vram as f64 / (1024.0 * 1024.0),
                            self.gpu_budget_bytes as f64 / (1024.0 * 1024.0)
                        ),
                    );
                    row(
                        "Memory",
                        format!(
                            "UI {:.1} MiB · budget {:.0} MiB",
                            guest_mem_mib(),
                            self.budget_bytes as f64 / (1024.0 * 1024.0)
                        ),
                    );
                    row("Max texture", self.max_texture_dim.to_string());
                });
                ui.add_space(4.0);
                ui.small("←/→ prev/next · +/− zoom · 0/F fit · 1 1:1 · [ ] \\ exposure · B bg · I info · O open · Q quit");
            });
        });
    }
}
