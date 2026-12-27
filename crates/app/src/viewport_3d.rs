//! Lienzo interactivo 3D mediante `egui::PaintCallback` y `glow` (`Scene3D`).

use crate::state::AppState;
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Vec2 as EguiVec2};
use glam::{Vec2, Vec3};
use renderer::{Scene3D, SurfaceUpload};
use std::sync::{Arc, Mutex};

const BG_COLOR: Color32 = Color32::from_rgb(16, 19, 25);
const LABEL_COLOR: Color32 = Color32::from_rgb(190, 204, 222);

pub fn show_viewport_3d(
    ctx: &egui::Context,
    state: &mut AppState,
    scene: &Option<Arc<Mutex<Scene3D>>>,
    gl_context: &Option<Arc<eframe::glow::Context>>,
) {
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE.fill(BG_COLOR))
        .show(ctx, |ui| {
            let (rect, response) =
                ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());

            // 1. Interacción orbital / pan / zoom
            if response.double_clicked() {
                state.camera_3d.reset();
            }
            if response.dragged() {
                let d = response.drag_delta();
                let delta = Vec2::new(d.x, d.y);
                let shift = ctx.input(|i| i.modifiers.shift);
                let secondary_or_middle = response.dragged_by(egui::PointerButton::Secondary)
                    || response.dragged_by(egui::PointerButton::Middle);

                if shift || secondary_or_middle {
                    state.camera_3d.pan(delta, rect.height());
                } else {
                    state.camera_3d.orbit(delta);
                }
            }
            if response.hovered() {
                let scroll_y = ctx.input(|i| i.smooth_scroll_delta.y);
                let zoom_delta = ctx.input(|i| i.zoom_delta());
                let factor = if (zoom_delta - 1.0).abs() > 1e-4 {
                    zoom_delta
                } else if scroll_y.abs() > 0.0 {
                    1.0018_f32.powf(scroll_y)
                } else {
                    1.0
                };
                if (factor - 1.0).abs() > 1e-5 {
                    state.camera_3d.zoom(factor);
                }
            }

            // 2. Recalcular mallas 3D sucias y subir a GPU bajo demanda
            state.update_caches_3d();
            if state.gpu_surfaces_dirty {
                if let (Some(scene_arc), Some(gl)) = (scene, gl_context) {
                    let isolate_inter =
                        state.lab3d.intersection.enabled && state.lab3d.intersection.isolate_curve;
                    let isolate_vol =
                        state.lab3d.volume.enabled && state.lab3d.volume.isolate_block;
                    let isolate = isolate_inter || isolate_vol;
                    let ghost = (state.lab3d.intersection.enabled
                        && state.lab3d.intersection.ghost_surfaces)
                        || (state.lab3d.volume.enabled && state.lab3d.volume.show_block);

                    let mut uploads: Vec<SurfaceUpload<'_>> = Vec::new();
                    if !isolate {
                        for s in state.surfaces.iter().filter(|s| s.visible) {
                            let alpha = if ghost { s.alpha.min(0.28) } else { s.alpha };
                            uploads.push(SurfaceUpload {
                                mesh: &s.cached_mesh,
                                color: [
                                    s.color[0] as f32 / 255.0,
                                    s.color[1] as f32 / 255.0,
                                    s.color[2] as f32 / 255.0,
                                ],
                                alpha,
                                force_solid: false,
                            });
                        }
                    }

                    // Mallas didácticas del Laboratorio 3D (plano tangente, corte, cortinas, volumen)
                    for (mesh, color, alpha) in &state.lab3d.overlay_meshes {
                        uploads.push(SurfaceUpload {
                            mesh,
                            color: *color,
                            alpha: *alpha,
                            force_solid: true,
                        });
                    }

                    if let Ok(mut guard) = scene_arc.lock() {
                        guard.upload_surfaces(gl, &uploads);
                        guard.upload_overlay_lines(gl, &state.lab3d.overlay_lines);
                    }
                    state.gpu_surfaces_dirty = false;
                }
            }

            // 3. Renderizado 3D con `egui_glow::CallbackFn`
            if let Some(scene_arc) = scene.clone() {
                let camera = state.camera_3d;
                let aspect = rect.width() / rect.height().max(1.0);
                let color_mode = state.color_mode_3d;
                let show_axes = state.show_axes;
                let show_grid = state.show_grid;

                let callback = egui::PaintCallback {
                    rect,
                    callback: Arc::new(eframe::egui_glow::CallbackFn::new(move |_info, painter| {
                        if let Ok(guard) = scene_arc.lock() {
                            guard.paint(
                                painter.gl(),
                                &camera,
                                aspect,
                                color_mode,
                                show_axes,
                                show_grid,
                            );
                        }
                    })),
                };
                ui.painter().add(callback);
            } else {
                ui.painter().text(
                    rect.center(),
                    Align2::CENTER_CENTER,
                    "Contexto OpenGL/WebGL2 no disponible",
                    FontId::proportional(16.0),
                    Color32::from_rgb(255, 120, 120),
                );
            }

            // 4. Etiquetas proyectadas de los ejes X / Y / Z
            let painter = ui.painter_at(rect);
            if state.show_axes {
                let vp = Vec2::new(rect.width(), rect.height());
                let font = FontId::monospace(13.0);
                for (pos, label, color) in [
                    (Vec3::new(5.85, 0.0, 0.0), "X", Color32::from_rgb(242, 95, 95)),
                    (Vec3::new(0.0, 5.85, 0.0), "Y", Color32::from_rgb(95, 224, 120)),
                    (Vec3::new(0.0, 0.0, 5.0), "Z", Color32::from_rgb(95, 168, 250)),
                ] {
                    if let Some(p) = state.camera_3d.project_to_screen(pos, vp) {
                        let screen_pos = Pos2::new(rect.min.x + p.x, rect.min.y + p.y);
                        if rect.contains(screen_pos) {
                            painter.text(
                                screen_pos,
                                Align2::CENTER_CENTER,
                                label,
                                font.clone(),
                                color,
                            );
                        }
                    }
                }
            }

            // 5. HUD inferior de controles
            draw_3d_hud(&painter, rect);
        });
}

fn draw_3d_hud(painter: &egui::Painter, rect: Rect) {
    let text = "Arrastrar: orbitar  ·  Shift/Der: pan  ·  Rueda: zoom  ·  Doble clic: reset";
    let font = FontId::monospace(11.0);
    let galley = painter.layout_no_wrap(text.to_string(), font, LABEL_COLOR);
    let pad = EguiVec2::new(8.0, 4.0);
    let box_size = galley.size() + pad * 2.0;
    let box_rect = Rect::from_min_size(
        Pos2::new(
            rect.max.x - box_size.x - 10.0,
            rect.max.y - box_size.y - 10.0,
        ),
        box_size,
    );
    painter.rect_filled(
        box_rect,
        4.0,
        Color32::from_rgba_unmultiplied(15, 18, 24, 210),
    );
    painter.galley(box_rect.min + pad, galley, LABEL_COLOR);
}
