use super::{Desktop, ImportDraft};
use crate::{
    dataset::Dataset,
    error::fault,
    open_scene, pixel, query, rect,
    scene::{Camera, Scale, Scene, SeaLevel, Style},
    Location,
};
use egui::{Color32, Context, Ui};
use glam::Vec3;

impl Desktop {
    pub(super) fn controls(&mut self, ctx: &Context) {
        egui::SidePanel::left("terrain-controls")
            .resizable(true)
            .default_width(318.)
            .min_width(252.)
            .show(ctx, |ui| {
                ui.add_space(5.);
                ui.heading("Height Map Viewer");
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Open cache…").clicked() {
                        if let Some(path) = rfd::FileDialog::new().pick_folder() {
                            let result = Dataset::open(&path, false).and_then(|d| {
                                let scene = Scene::new(&d)?;
                                self.install(d, scene)
                            });
                            self.note(result);
                        }
                    }
                    if ui
                        .add_enabled(self.import.is_none(), egui::Button::new("Import PNGs…"))
                        .clicked()
                    {
                        self.import_dialog = true;
                    }
                });
                ui.horizontal(|ui| {
                    if ui.button("Open scene…").clicked() {
                        if let Some(path) = rfd::FileDialog::new()
                            .add_filter("Scene", &["json"])
                            .pick_file()
                        {
                            let result = open_scene(&Location {
                                scene: Some(path),
                                ..Default::default()
                            })
                            .and_then(|(d, s)| self.install(d, s));
                            self.note(result);
                        }
                    }
                    if let Some(loaded) = &self.loaded {
                        if ui.button("Save scene…").clicked() {
                            if let Some(path) = rfd::FileDialog::new()
                                .set_file_name("scene.json")
                                .add_filter("Scene", &["json"])
                                .save_file()
                            {
                                let result = loaded.scene.save(&path);
                                self.note(result);
                            }
                        }
                    }
                });
                if let Some(task) = &self.import {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        if ui.button("Cancel import").clicked() {
                            task.cancelled
                                .store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                    });
                }
                if !self.status.is_empty() && !(self.error && self.import_dialog) {
                    ui.colored_label(
                        if self.error {
                            Color32::LIGHT_RED
                        } else {
                            Color32::LIGHT_BLUE
                        },
                        &self.status,
                    );
                }
                egui::ScrollArea::vertical().show(ui, |ui| self.terrain_controls(ui));
            });
        if self.import_dialog {
            self.raw_dialog(ctx);
        }
    }

    fn raw_dialog(&mut self, ctx: &Context) {
        let mut open = true;
        egui::Window::new("Import PNGs")
            .collapsible(false)
            .open(&mut open)
            .show(ctx, |ui| {
                ui.label("Drop the height PNG first, then drop any mask PNGs.");
                if ui.button("Select height PNG…").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Grayscale PNG", &["png"])
                        .pick_file()
                    {
                        self.import_draft.height = Some(path);
                        self.note(Ok(()));
                    }
                }
                if let Some(path) = &self.import_draft.height {
                    ui.label(format!("Height: {}", path.display()));
                }
                ui.separator();
                if ui.button("Add mask PNGs…").clicked() {
                    if let Some(paths) = rfd::FileDialog::new()
                        .add_filter("PNG masks", &["png"])
                        .pick_files()
                    {
                        for path in paths {
                            self.import_draft.add_mask(path);
                        }
                        self.note(Ok(()));
                    }
                }
                let mut remove = None;
                egui::ScrollArea::vertical()
                    .max_height(240.)
                    .show(ui, |ui| {
                        for (i, mask) in self.import_draft.masks.iter_mut().enumerate() {
                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::TextEdit::singleline(&mut mask.name).desired_width(120.),
                                );
                                ui.checkbox(&mut mask.match_at_least, "At least");
                                ui.add(egui::DragValue::new(&mut mask.match_value));
                                ui.label(
                                    mask.path.file_name().unwrap_or_default().to_string_lossy(),
                                )
                                .on_hover_text(mask.path.display().to_string());
                                if ui.small_button("Remove").clicked() {
                                    remove = Some(i);
                                }
                            });
                        }
                    });
                if let Some(i) = remove {
                    self.import_draft.masks.remove(i);
                }
                if self.error && !self.status.is_empty() {
                    ui.colored_label(Color32::LIGHT_RED, &self.status);
                }
                ui.horizontal(|ui| {
                    if ui
                        .add_enabled(
                            self.import_draft.height.is_some() && self.import.is_none(),
                            egui::Button::new("Open"),
                        )
                        .clicked()
                    {
                        if let Some(inputs) = self.import_draft.inputs() {
                            self.start_import(inputs, Location::default());
                            self.import_dialog = self.import.is_none();
                        }
                    }
                    let has_files =
                        self.import_draft.height.is_some() || !self.import_draft.masks.is_empty();
                    if ui
                        .add_enabled(
                            has_files && self.import.is_none(),
                            egui::Button::new("Clear list"),
                        )
                        .clicked()
                    {
                        self.import_draft = ImportDraft::default();
                        self.note(Ok(()));
                    }
                });
            });
        self.import_dialog &= open;
    }

    fn terrain_controls(&mut self, ui: &mut Ui) {
        let Some(loaded) = &mut self.loaded else {
            return;
        };
        let d = &loaded.terrain.dataset;
        let scene = &mut loaded.scene;
        let mut result = None;
        ui.separator();
        ui.label(format!(
            "{} × {} · {}-bit grayscale",
            d.manifest.width, d.manifest.height, d.manifest.height_bits
        ));
        ui.label(format!(
            "Scale: {} · {:.0} × {:.0} m",
            scene.scale.preset, scene.scale.width_m, scene.scale.depth_m
        ));
        let coarse = self.lod.tiles_by_level.keys().any(|&level| level > 0);
        let slope = if coarse {
            "Overview slope is approximate"
        } else {
            "Full-resolution slope"
        };
        let detail = match (self.lod.settled, self.lod.detail_factor > 1.) {
            (false, true) => "Streaming detail… (tile budget limited)",
            (false, false) => "Streaming terrain detail…",
            (true, true) => "Tile budget limits overview detail",
            (true, false) => "Terrain detail ready",
        };
        ui.add(egui::Label::new(slope).truncate());
        ui.add(egui::Label::new(detail).truncate());
        ui.collapsing("World scale", |ui| {
            let mut s = scene.scale.clone();
            let mut changed = false;
            for (label, value) in [
                ("Width", &mut s.width_m),
                ("Depth", &mut s.depth_m),
                ("Height range", &mut s.elevation_range_m),
                ("Height offset", &mut s.elevation_offset_m),
            ] {
                ui.horizontal(|ui| {
                    ui.label(label);
                    changed |= ui
                        .add(egui::DragValue::new(value).speed(1.).suffix(" m"))
                        .changed();
                });
            }
            if ui.button("Reset to default scale").clicked() {
                s = Scale::default();
                changed = true;
            } else if changed && !s.preset.ends_with(" (edited)") {
                s.preset.push_str(" (edited)");
            }
            if changed {
                match s.validate() {
                    Ok(()) => {
                        scene.camera.target_elevation_m *=
                            (s.elevation_range_m / scene.scale.elevation_range_m) as f32;
                        scene.scale = s;
                    }
                    Err(e) => result = Some(Err(e)),
                }
            }
        });
        ui.separator();
        ui.horizontal(|ui| {
            if ui.button("Fit map").clicked() {
                let r = [0, 0, d.manifest.width, d.manifest.height];
                result =
                    Some(
                        scene
                            .camera
                            .fit_rect(d, &scene.scale, r, 0.65, scene.style.exaggeration),
                    );
            }
            if ui.button("Top-down").clicked() {
                scene.camera.pitch_deg = -90.;
                scene.camera.yaw_deg = 0.;
            }
            if ui.button("Reset view").clicked() {
                result = Some(Camera::fit(d, &scene.scale).map(|camera| scene.camera = camera));
            }
        });
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.go_to)
                    .hint_text("x,y")
                    .desired_width(88.),
            );
            ui.add(
                egui::DragValue::new(&mut self.go_distance)
                    .speed(10.)
                    .range(0.01..=1e15)
                    .suffix(" m"),
            );
            if ui.button("Go to pixel").clicked() {
                result = Some(
                    pixel(&self.go_to)
                        .map_err(|e| fault("INVALID_ARGUMENT", e))
                        .and_then(|p| {
                            scene.camera.go_to(d, &scene.scale, p)?;
                            scene.camera.distance_m = self.go_distance;
                            self.inspect = Some(p);
                            Ok(())
                        }),
                );
            }
        });
        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.region)
                    .hint_text("left,top,right,bottom")
                    .desired_width(143.),
            );
            if ui.button("Fit region").clicked() {
                result = Some(
                    rect(&self.region)
                        .map_err(|e| fault("INVALID_ARGUMENT", e))
                        .and_then(|r| {
                            scene.camera.fit_rect(
                                d,
                                &scene.scale,
                                r,
                                0.65,
                                scene.style.exaggeration,
                            )
                        }),
                );
            }
        });
        ui.collapsing("Navigation controls", |ui| {
            ui.label("Left-drag: orbit terrain • Middle-drag: pan");
            ui.label("Wheel: zoom toward cursor • Click: inspect");
            ui.label("Right-drag: look • Hold right + WASD/QE: fly • Shift: faster");
        });
        ui.separator();
        ui.heading("Slope");
        ui.horizontal(|ui| {
            let s = &mut scene.style;
            ui.add(
                egui::DragValue::new(&mut s.slope_min_deg)
                    .range(0. ..=s.slope_max_deg - 0.1)
                    .suffix("°"),
            );
            for color in &mut s.slope_colors {
                ui.color_edit_button_rgb(color);
            }
            ui.add(
                egui::DragValue::new(&mut s.slope_max_deg)
                    .range(s.slope_min_deg + 0.1..=90.)
                    .suffix("°"),
            );
        });
        ui.horizontal(|ui| {
            ui.add(
                egui::DragValue::new(&mut scene.style.exaggeration)
                    .speed(0.03)
                    .range(0.01..=100.)
                    .prefix("Vertical ×"),
            );
            if ui.small_button("Reset slope colors").clicked() {
                let defaults = Style::new(std::iter::empty());
                scene.style.slope_min_deg = defaults.slope_min_deg;
                scene.style.slope_max_deg = defaults.slope_max_deg;
                scene.style.slope_colors = defaults.slope_colors;
            }
        });
        ui.separator();
        ui.horizontal(|ui| {
            let water = &mut scene.style.sea_level;
            let max = SeaLevel::MAX_ABS_ELEVATION_M;
            ui.checkbox(&mut water.enabled, "Sea level");
            ui.add_enabled(
                water.enabled,
                egui::DragValue::new(&mut water.elevation_m)
                    .range(-max..=max)
                    .speed(1.)
                    .suffix(" m"),
            );
        });
        if !scene.style.overlays.is_empty() {
            ui.separator();
            ui.heading("Overlays");
            ui.checkbox(
                &mut scene.style.thin_features,
                "Show thin features (presence at a distance)",
            );
            if self.overview.is_some() {
                ui.label("Building the presence overview…");
            }
            for overlay in &mut scene.style.overlays {
                ui.horizontal(|ui| {
                    ui.checkbox(&mut overlay.visible, &overlay.name);
                    ui.color_edit_button_rgb(&mut overlay.color);
                });
                ui.horizontal(|ui| {
                    if ui
                        .checkbox(&mut overlay.match_at_least, "At least")
                        .changed()
                        && overlay.match_at_least
                    {
                        scene.style.thin_features = true;
                    }
                    ui.add(egui::DragValue::new(&mut overlay.match_value));
                });
                ui.add(egui::Slider::new(&mut overlay.opacity, 0. ..=1.).text("Opacity"));
            }
        }
        ui.separator();
        ui.heading("Pixel inspector");
        if let Some(p) = self.inspect {
            let s = &scene.scale;
            let signature = (
                p,
                [
                    s.width_m,
                    s.depth_m,
                    s.elevation_range_m,
                    s.elevation_offset_m,
                ],
                scene.style.overlays.iter().map(|l| l.rule()).collect(),
            );
            if self.inspect_signature.as_ref() != Some(&signature) {
                self.inspect_signature = Some(signature);
                self.inspect_text = match query::probe(d, &scene.scale, &scene.style, p) {
                    Ok(p) => {
                        let mut lines = vec![
                            format!("({}, {}) · raw {}", p.pixel[0], p.pixel[1], p.raw_height),
                            format!(
                                "{:.3} m elevation · {:.3}° slope",
                                p.elevation_m, p.slope_deg
                            ),
                        ];
                        for m in p.masks {
                            let alpha = if m.alpha == 255 {
                                String::new()
                            } else {
                                format!(", alpha {}", m.alpha)
                            };
                            lines.push(format!(
                                "{}: {}{}{}",
                                m.name,
                                m.raw,
                                alpha,
                                if m.matches { " (match)" } else { "" }
                            ));
                        }
                        lines.join("\n")
                    }
                    Err(e) => format!("{e:#}"),
                };
            }
            ui.label(&self.inspect_text);
        } else {
            ui.label("Click terrain or go to a source pixel.");
        }
        if let Some(result) = result {
            self.note(result);
        }
    }

    pub(super) fn navigate(&mut self, ui: &Ui, response: &egui::Response, dt: f32) {
        use egui::{Key, PointerButton as Button};
        let Some(loaded) = &mut self.loaded else {
            return;
        };
        let d = &loaded.terrain.dataset;
        let scene = &mut loaded.scene;
        let rect = response.rect;
        let aspect = (rect.width() / rect.height()).max(0.01);
        let spacing = d.spacing(&scene.scale);
        let size = [d.manifest.width, d.manifest.height];
        let exaggeration = scene.style.exaggeration;
        let eye = scene
            .camera
            .projection(d, &scene.scale, &scene.style, aspect)
            .1;
        let ndc = |p: egui::Pos2| {
            [
                2. * (p.x - rect.left()) / rect.width() - 1.,
                1. - 2. * (p.y - rect.top()) / rect.height(),
            ]
        };
        let (pointer, delta, wheel, fly, movement, shift) = ui.input(|i| {
            let axis = |positive, negative| {
                i.key_down(positive) as u8 as f32 - i.key_down(negative) as u8 as f32
            };
            (
                i.pointer.interact_pos(),
                i.pointer.delta(),
                i.smooth_scroll_delta.y,
                i.pointer.button_down(Button::Secondary)
                    && (response.hovered()
                        || response.dragged_by(Button::Secondary)
                        || i.pointer.press_origin().is_some_and(|p| rect.contains(p))),
                [
                    axis(Key::D, Key::A),
                    axis(Key::E, Key::Q),
                    axis(Key::W, Key::S),
                ],
                i.modifiers.shift,
            )
        });
        let scale = &scene.scale;
        let hit = |position: egui::Pos2, camera: &Camera| {
            query::pick(
                d,
                scale,
                exaggeration,
                eye,
                camera.ray(ndc(position), aspect),
            )
        };
        let c = &mut scene.camera;
        if response.clicked_by(Button::Primary) {
            if let Some(position) = pointer {
                match hit(position, c) {
                    Ok(Some(p)) => {
                        self.inspect = Some(p.pixel);
                        self.go_to = format!("{},{}", p.pixel[0], p.pixel[1]);
                    }
                    Ok(None) => {}
                    Err(e) => {
                        self.status = format!("{e:#}");
                        self.error = true;
                    }
                }
            }
        }
        if response.drag_started_by(Button::Primary) {
            loaded.orbit = ui
                .input(|i| i.pointer.press_origin())
                .and_then(|pos| hit(pos, c).ok().flatten())
                .map(|hit| c.begin_orbit(hit.point, spacing, exaggeration));
        }
        if response.dragged_by(Button::Primary) {
            c.orbit(
                loaded.orbit.as_ref(),
                [delta.x * 0.25, -delta.y * 0.25],
                spacing,
                exaggeration,
                size,
            );
        } else if response.dragged_by(Button::Middle) {
            let forward = c.forward();
            let right = c.right();
            let meters =
                c.distance_m * 2. * (c.vertical_fov_deg.to_radians() * 0.5).tan() / rect.height();
            let target = c.target(spacing, exaggeration)
                + (-right * delta.x + forward.cross(right) * delta.y) * meters;
            c.set_target(target, spacing, exaggeration, size);
        } else if fly {
            if response.dragged_by(Button::Secondary) {
                c.yaw_deg = (c.yaw_deg - delta.x * 0.18).rem_euclid(360.);
                c.pitch_deg = (c.pitch_deg + delta.y * 0.18).clamp(-89.9, 89.9);
            }
            let forward = c.forward();
            let step = (c.right() * movement[0] + Vec3::Y * movement[1] + forward * movement[2])
                .normalize_or_zero();
            let speed = (c.distance_m * 0.7).max(spacing[0].min(spacing[1]) as f32 * 2.)
                * if shift { 4. } else { 1. };
            c.set_target(
                eye + step * speed * dt + forward * c.distance_m,
                spacing,
                exaggeration,
                size,
            );
            if step != Vec3::ZERO {
                self.window.request_redraw();
            }
        } else if wheel != 0. && response.hovered() {
            let distance = (c.distance_m * (-wheel * 0.0035).exp()).clamp(0.01, 1e15);
            let anchor = pointer
                .and_then(|p| hit(p, c).ok().flatten())
                .map_or(c.target(spacing, exaggeration), |p| p.point);
            let new_eye = eye + (anchor - eye) * (1. - distance / c.distance_m);
            c.distance_m = distance;
            c.set_target(
                new_eye + c.forward() * distance,
                spacing,
                exaggeration,
                size,
            );
        }
    }
}
