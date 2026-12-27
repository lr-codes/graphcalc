//! Lienzo interactivo 2D: rejilla adaptativa, curvas, rectángulos de Riemann y tangente/secante.

use crate::state::AppState;
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, Vec2};
use glam::DVec2;
use math_core::{DualEnv, EvalEnv};
use renderer::{compute_adaptive_grid, format_axis_label, Camera2D};

const BG_COLOR: Color32 = Color32::from_rgb(19, 22, 28);
const MINOR_GRID_COLOR: Color32 = Color32::from_rgb(31, 36, 46);
const MAJOR_GRID_COLOR: Color32 = Color32::from_rgb(47, 54, 68);
const AXIS_COLOR: Color32 = Color32::from_rgb(148, 163, 184);
const LABEL_COLOR: Color32 = Color32::from_rgb(180, 192, 210);

pub fn show_viewport_2d(ctx: &egui::Context, state: &mut AppState) {
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE.fill(BG_COLOR))
        .show(ctx, |ui| {
            let (rect, response) =
                ui.allocate_exact_size(ui.available_size(), Sense::click_and_drag());
            let vp_size = DVec2::new(rect.width() as f64, rect.height() as f64);

            // 1. Interacción de cámara (pan, zoom centrado en cursor, doble clic para reset)
            if response.double_clicked() {
                state.camera_2d.reset();
            }
            if response.dragged() {
                let delta = response.drag_delta();
                state
                    .camera_2d
                    .pan_screen_delta(DVec2::new(delta.x as f64, delta.y as f64));
            }
            if response.hovered() {
                let scroll_y = ctx.input(|i| i.smooth_scroll_delta.y);
                let zoom_delta = ctx.input(|i| i.zoom_delta());
                let factor = if (zoom_delta - 1.0).abs() > 1e-4 {
                    zoom_delta as f64
                } else if scroll_y.abs() > 0.0 {
                    (1.0018_f64).powf(scroll_y as f64)
                } else {
                    1.0
                };
                if (factor - 1.0).abs() > 1e-6 {
                    let cursor_pos = response
                        .hover_pos()
                        .map(|p| DVec2::new((p.x - rect.min.x) as f64, (p.y - rect.min.y) as f64))
                        .unwrap_or(vp_size * 0.5);
                    state
                        .camera_2d
                        .zoom_at_screen_pos(factor, cursor_pos, vp_size);
                }
            }

            // 2. Actualizar cachés bajo demanda según dominio visible
            let (world_min, world_max) = state.camera_2d.visible_world_bounds(vp_size);
            state.update_caches_2d(world_min.x, world_max.x, world_min.y, world_max.y, vp_size.x);

            // 3. Dibujo en Painter con recorte al viewport
            let painter = ui.painter_at(rect);

            if state.show_grid {
                draw_adaptive_grid(&painter, rect, &state.camera_2d, vp_size, world_min, world_max);
            }
            if state.show_axes {
                draw_axes_and_labels(&painter, rect, &state.camera_2d, vp_size, world_min, world_max);
            }

            // 4. Integral de área (región sombreada + rectángulos/trapecios de Riemann)
            if state.integral.enabled {
                draw_integral_overlay(&painter, rect, state, vp_size);
            }

            // 5. Curvas 2D
            for curve in &state.curves {
                if !curve.visible {
                    continue;
                }
                let color = Color32::from_rgb(curve.color[0], curve.color[1], curve.color[2]);
                let stroke = Stroke::new(2.2_f32, color);
                for segment in &curve.cached_segments {
                    let pts: Vec<Pos2> = segment
                        .iter()
                        .map(|p| to_pos2(&state.camera_2d, rect, vp_size, p.x, p.y))
                        .collect();
                    if pts.len() >= 2 {
                        painter.add(Shape::line(pts, stroke));
                    }
                }
            }

            // 6. Intersecciones 2D y raíces
            if state.intersections_2d.enabled && !state.intersections_2d.points.is_empty() {
                draw_intersections_2d_overlay(
                    &painter,
                    rect,
                    state,
                    vp_size,
                    response.hover_pos(),
                );
            }

            // 7. Recta tangente y secante
            if state.tangent.enabled {
                draw_tangent_overlay(&painter, rect, state, vp_size, world_min, world_max);
            }

            // 7. HUD de coordenadas del cursor
            if let Some(pos) = response.hover_pos() {
                let local = DVec2::new((pos.x - rect.min.x) as f64, (pos.y - rect.min.y) as f64);
                let w = state.camera_2d.screen_to_world(local, vp_size);
                draw_cursor_hud(&painter, rect, w);
            }
        });
}

#[inline]
fn to_pos2(camera: &Camera2D, rect: Rect, vp_size: DVec2, x: f64, y: f64) -> Pos2 {
    let s = camera.world_to_screen(DVec2::new(x, y), vp_size);
    Pos2::new(rect.min.x + s.x as f32, rect.min.y + s.y as f32)
}

fn draw_adaptive_grid(
    painter: &egui::Painter,
    rect: Rect,
    camera: &Camera2D,
    vp_size: DVec2,
    world_min: DVec2,
    world_max: DVec2,
) {
    let spacing = compute_adaptive_grid(camera.pixels_per_unit, 75.0);

    // Líneas menores
    let minor_stroke = Stroke::new(1.0_f32, MINOR_GRID_COLOR);
    let ix0 = (world_min.x / spacing.minor).floor() as i64;
    let ix1 = (world_max.x / spacing.minor).ceil() as i64;
    if ix1 - ix0 < 400 {
        for i in ix0..=ix1 {
            let x = (i as f64) * spacing.minor;
            let p = to_pos2(camera, rect, vp_size, x, 0.0);
            painter.line_segment(
                [Pos2::new(p.x, rect.min.y), Pos2::new(p.x, rect.max.y)],
                minor_stroke,
            );
        }
    }
    let iy0 = (world_min.y / spacing.minor).floor() as i64;
    let iy1 = (world_max.y / spacing.minor).ceil() as i64;
    if iy1 - iy0 < 400 {
        for i in iy0..=iy1 {
            let y = (i as f64) * spacing.minor;
            let p = to_pos2(camera, rect, vp_size, 0.0, y);
            painter.line_segment(
                [Pos2::new(rect.min.x, p.y), Pos2::new(rect.max.x, p.y)],
                minor_stroke,
            );
        }
    }

    // Líneas mayores
    let major_stroke = Stroke::new(1.0_f32, MAJOR_GRID_COLOR);
    let mx0 = (world_min.x / spacing.major).floor() as i64;
    let mx1 = (world_max.x / spacing.major).ceil() as i64;
    for i in mx0..=mx1 {
        let x = (i as f64) * spacing.major;
        let p = to_pos2(camera, rect, vp_size, x, 0.0);
        painter.line_segment(
            [Pos2::new(p.x, rect.min.y), Pos2::new(p.x, rect.max.y)],
            major_stroke,
        );
    }
    let my0 = (world_min.y / spacing.major).floor() as i64;
    let my1 = (world_max.y / spacing.major).ceil() as i64;
    for i in my0..=my1 {
        let y = (i as f64) * spacing.major;
        let p = to_pos2(camera, rect, vp_size, 0.0, y);
        painter.line_segment(
            [Pos2::new(rect.min.x, p.y), Pos2::new(rect.max.x, p.y)],
            major_stroke,
        );
    }
}

fn draw_axes_and_labels(
    painter: &egui::Painter,
    rect: Rect,
    camera: &Camera2D,
    vp_size: DVec2,
    world_min: DVec2,
    world_max: DVec2,
) {
    let origin = to_pos2(camera, rect, vp_size, 0.0, 0.0);
    let axis_stroke = Stroke::new(1.6_f32, AXIS_COLOR);

    if origin.y >= rect.min.y && origin.y <= rect.max.y {
        painter.line_segment(
            [Pos2::new(rect.min.x, origin.y), Pos2::new(rect.max.x, origin.y)],
            axis_stroke,
        );
    }
    if origin.x >= rect.min.x && origin.x <= rect.max.x {
        painter.line_segment(
            [Pos2::new(origin.x, rect.min.y), Pos2::new(origin.x, rect.max.y)],
            axis_stroke,
        );
    }

    let spacing = compute_adaptive_grid(camera.pixels_per_unit, 75.0);
    let font = FontId::monospace(11.0);

    // Etiquetas en eje X (si el eje queda fuera de pantalla, se fijan en el borde)
    let x_label_y = origin.y.clamp(rect.min.y + 14.0, rect.max.y - 16.0);
    let mx0 = (world_min.x / spacing.major).floor() as i64;
    let mx1 = (world_max.x / spacing.major).ceil() as i64;
    for i in mx0..=mx1 {
        if i == 0 {
            continue;
        }
        let x = (i as f64) * spacing.major;
        let p = to_pos2(camera, rect, vp_size, x, 0.0);
        if p.x > rect.min.x + 16.0 && p.x < rect.max.x - 16.0 {
            let text = format_axis_label(x, spacing.major);
            painter.text(
                Pos2::new(p.x, x_label_y + 4.0),
                Align2::CENTER_TOP,
                text,
                font.clone(),
                LABEL_COLOR,
            );
        }
    }

    // Etiquetas en eje Y
    let y_label_x = origin.x.clamp(rect.min.x + 36.0, rect.max.x - 8.0);
    let my0 = (world_min.y / spacing.major).floor() as i64;
    let my1 = (world_max.y / spacing.major).ceil() as i64;
    for i in my0..=my1 {
        if i == 0 {
            continue;
        }
        let y = (i as f64) * spacing.major;
        let p = to_pos2(camera, rect, vp_size, 0.0, y);
        if p.y > rect.min.y + 12.0 && p.y < rect.max.y - 12.0 {
            let text = format_axis_label(y, spacing.major);
            painter.text(
                Pos2::new(y_label_x - 6.0, p.y),
                Align2::RIGHT_CENTER,
                text,
                font.clone(),
                LABEL_COLOR,
            );
        }
    }
}

fn draw_integral_overlay(
    painter: &egui::Painter,
    rect: Rect,
    state: &AppState,
    vp_size: DVec2,
) {
    let Some(expr) = state
        .curves
        .get(state.integral.curve_index)
        .and_then(|c| c.explicit_compiled())
    else {
        return;
    };

    // 1. Región sombreada suave bajo la curva
    if state.integral.show_shaded_exact && (state.integral.b - state.integral.a).abs() > 0.0 {
        let params = state.params_for(expr);
        let (lo, hi) = if state.integral.a <= state.integral.b {
            (state.integral.a, state.integral.b)
        } else {
            (state.integral.b, state.integral.a)
        };
        let steps = 160usize;
        let dx = (hi - lo) / (steps as f64);
        for i in 0..steps {
            let x0 = lo + (i as f64) * dx;
            let x1 = x0 + dx;
            let y0 = expr.eval(&EvalEnv::x(x0).with_params(&params));
            let y1 = expr.eval(&EvalEnv::x(x1).with_params(&params));
            if !y0.is_finite() || !y1.is_finite() {
                continue;
            }
            let positive = (y0 + y1) >= 0.0;
            let fill = if positive {
                Color32::from_rgba_unmultiplied(79, 195, 247, 36)
            } else {
                Color32::from_rgba_unmultiplied(255, 112, 67, 36)
            };
            let poly = vec![
                to_pos2(&state.camera_2d, rect, vp_size, x0, 0.0),
                to_pos2(&state.camera_2d, rect, vp_size, x0, y0),
                to_pos2(&state.camera_2d, rect, vp_size, x1, y1),
                to_pos2(&state.camera_2d, rect, vp_size, x1, 0.0),
            ];
            painter.add(Shape::convex_polygon(poly, fill, Stroke::NONE));
        }
    }

    // 2. Rectángulos / trapecios de Riemann
    for q in &state.integral.quads {
        let positive = (q.y0_top + q.y1_top) >= 0.0;
        let (fill, border) = if positive {
            (
                Color32::from_rgba_unmultiplied(79, 195, 247, 65),
                Color32::from_rgba_unmultiplied(129, 212, 250, 190),
            )
        } else {
            (
                Color32::from_rgba_unmultiplied(255, 112, 67, 65),
                Color32::from_rgba_unmultiplied(255, 138, 101, 190),
            )
        };

        // Si un trapecio cruza el eje X (signos opuestos), dividir en dos triángulos convexos
        if q.y0_top * q.y1_top < 0.0 {
            let t = q.y0_top.abs() / (q.y0_top.abs() + q.y1_top.abs());
            let xm = q.x0 + t * (q.x1 - q.x0);
            let tri1 = vec![
                to_pos2(&state.camera_2d, rect, vp_size, q.x0, 0.0),
                to_pos2(&state.camera_2d, rect, vp_size, q.x0, q.y0_top),
                to_pos2(&state.camera_2d, rect, vp_size, xm, 0.0),
            ];
            let tri2 = vec![
                to_pos2(&state.camera_2d, rect, vp_size, xm, 0.0),
                to_pos2(&state.camera_2d, rect, vp_size, q.x1, q.y1_top),
                to_pos2(&state.camera_2d, rect, vp_size, q.x1, 0.0),
            ];
            painter.add(Shape::convex_polygon(tri1, fill, Stroke::new(1.0_f32, border)));
            painter.add(Shape::convex_polygon(tri2, fill, Stroke::new(1.0_f32, border)));
        } else {
            let poly = vec![
                to_pos2(&state.camera_2d, rect, vp_size, q.x0, 0.0),
                to_pos2(&state.camera_2d, rect, vp_size, q.x0, q.y0_top),
                to_pos2(&state.camera_2d, rect, vp_size, q.x1, q.y1_top),
                to_pos2(&state.camera_2d, rect, vp_size, q.x1, 0.0),
            ];
            painter.add(Shape::convex_polygon(poly, fill, Stroke::new(1.0_f32, border)));
        }
    }
}

fn draw_tangent_overlay(
    painter: &egui::Painter,
    rect: Rect,
    state: &AppState,
    vp_size: DVec2,
    world_min: DVec2,
    world_max: DVec2,
) {
    let Some(expr) = state
        .curves
        .get(state.tangent.curve_index)
        .and_then(|c| c.explicit_compiled())
    else {
        return;
    };

    let params = state.params_for(expr);
    let x0 = state.tangent.x0;
    let d = expr.eval_dual(&DualEnv::dx(x0).with_params(&params));
    if !d.val.is_finite() || !d.der.is_finite() {
        return;
    }

    // Recta tangente: y = d.val + d.der * (x - x0)
    let y_left = d.val + d.der * (world_min.x - x0);
    let y_right = d.val + d.der * (world_max.x - x0);
    let p_left = to_pos2(&state.camera_2d, rect, vp_size, world_min.x, y_left);
    let p_right = to_pos2(&state.camera_2d, rect, vp_size, world_max.x, y_right);
    painter.line_segment(
        [p_left, p_right],
        Stroke::new(2.0_f32, Color32::from_rgb(255, 213, 79)),
    );

    // Recta secante opcional + triángulo (Δx, Δy)
    if state.tangent.show_secant {
        let x1 = x0 + state.tangent.dx;
        let y1 = expr.eval(&EvalEnv::x(x1).with_params(&params));
        if y1.is_finite() {
            let slope = (y1 - d.val) / (x1 - x0);
            let sy_left = d.val + slope * (world_min.x - x0);
            let sy_right = d.val + slope * (world_max.x - x0);
            painter.line_segment(
                [
                    to_pos2(&state.camera_2d, rect, vp_size, world_min.x, sy_left),
                    to_pos2(&state.camera_2d, rect, vp_size, world_max.x, sy_right),
                ],
                Stroke::new(1.5_f32, Color32::from_rgb(240, 98, 146)),
            );

            // Catetos Δx y Δy
            let p0 = to_pos2(&state.camera_2d, rect, vp_size, x0, d.val);
            let p_corner = to_pos2(&state.camera_2d, rect, vp_size, x1, d.val);
            let p1 = to_pos2(&state.camera_2d, rect, vp_size, x1, y1);
            let guide = Stroke::new(1.2_f32, Color32::from_rgba_unmultiplied(240, 98, 146, 180));
            painter.line_segment([p0, p_corner], guide);
            painter.line_segment([p_corner, p1], guide);
            painter.circle_filled(p1, 4.5, Color32::from_rgb(240, 98, 146));
        }
    }

    // Punto de tangencia (x0, f(x0))
    let p0 = to_pos2(&state.camera_2d, rect, vp_size, x0, d.val);
    painter.circle_filled(p0, 5.5, Color32::from_rgb(255, 213, 79));
    painter.circle_stroke(p0, 5.5, Stroke::new(1.5_f32, BG_COLOR));
}

fn draw_intersections_2d_overlay(
    painter: &egui::Painter,
    rect: Rect,
    state: &AppState,
    vp_size: DVec2,
    hover_pos: Option<Pos2>,
) {
    let font = FontId::monospace(11.0);
    for item in &state.intersections_2d.points {
        let pos = to_pos2(&state.camera_2d, rect, vp_size, item.point.x, item.point.y);
        if !rect.contains(pos) {
            continue;
        }

        let fill = if item.is_root {
            Color32::from_rgb(129, 230, 165)
        } else {
            Color32::from_rgb(255, 213, 79)
        };
        let is_hovered = hover_pos.is_some_and(|hp| hp.distance(pos) <= 14.0);
        let radius = if is_hovered { 6.5_f32 } else { 4.8_f32 };

        painter.circle_filled(pos, radius, fill);
        painter.circle_stroke(pos, radius, Stroke::new(1.5_f32, BG_COLOR));

        if state.intersections_2d.show_labels || is_hovered {
            let text = if is_hovered {
                format!(
                    "{}\n({:.5}, {:.5})",
                    item.label, item.point.x, item.point.y
                )
            } else {
                format!("({:.3}, {:.3})", item.point.x, item.point.y)
            };
            let galley = painter.layout_no_wrap(text, font.clone(), Color32::WHITE);
            let pad = Vec2::new(5.0, 3.0);
            let box_size = galley.size() + pad * 2.0;
            let anchor = Pos2::new(pos.x + 8.0, pos.y - box_size.y - 6.0);
            let clamped = Pos2::new(
                anchor.x.clamp(rect.min.x + 4.0, rect.max.x - box_size.x - 4.0),
                anchor.y.clamp(rect.min.y + 4.0, rect.max.y - box_size.y - 4.0),
            );
            let box_rect = Rect::from_min_size(clamped, box_size);
            painter.rect_filled(
                box_rect,
                4.0,
                Color32::from_rgba_unmultiplied(15, 18, 24, 225),
            );
            painter.rect_stroke(
                box_rect,
                4.0,
                Stroke::new(1.0_f32, fill),
                egui::StrokeKind::Inside,
            );
            painter.galley(box_rect.min + pad, galley, Color32::WHITE);
        }
    }
}

fn draw_cursor_hud(painter: &egui::Painter, rect: Rect, world: DVec2) {
    let text = format!("x = {:.4},  y = {:.4}", world.x, world.y);
    let font = FontId::monospace(12.0);
    let galley = painter.layout_no_wrap(text, font, LABEL_COLOR);
    let pad = Vec2::new(8.0, 4.0);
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
