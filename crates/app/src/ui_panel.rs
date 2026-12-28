//! Panel lateral de expresiones 2D/3D, sliders dinámicos y controles didácticos.

use crate::state::{AppState, CurveKind, PanelTab, SurfaceKind, ViewMode};
use eframe::egui::{self, Color32, RichText, Stroke};
use math_core::{DualEnv, EvalEnv, RiemannMethod};
use renderer::{ColorMode3D, ProjectionMode};

/// Tarjeta destacada de alto contraste para mostrar resultados numéricos claros.
pub fn result_card(ui: &mut egui::Ui, title: &str, rows: &[(&str, String, Color32)]) {
    ui.add_space(6.0);
    egui::Frame::NONE
        .fill(Color32::from_rgb(20, 25, 34))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(56, 70, 92)))
        .corner_radius(6.0)
        .inner_margin(egui::Margin::symmetric(10, 8))
        .show(ui, |ui| {
            ui.label(
                RichText::new(title)
                    .small()
                    .strong()
                    .color(Color32::from_rgb(148, 163, 184)),
            );
            ui.add_space(4.0);
            for (label, value, color) in rows {
                ui.horizontal(|ui| {
                    ui.label(
                        RichText::new(*label)
                            .size(13.0)
                            .color(Color32::from_rgb(203, 213, 225)),
                    );
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(value)
                                .monospace()
                                .size(15.0)
                                .strong()
                                .color(*color),
                        );
                    });
                });
            }
        });
}

/// Dibuja una fila limpia de intervalo matemático: `var: [ min , max ]`.
pub fn interval_row(ui: &mut egui::Ui, var: &str, min: &mut f64, max: &mut f64) -> bool {
    let mut changed = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new(format!("{var}: [")).monospace().small());
        let drag_min = egui::DragValue::new(min)
            .speed(0.1)
            .max_decimals(3)
            .min_decimals(1);
        if ui.add_sized([74.0, 20.0], drag_min).changed() {
            if *min >= *max {
                *max = *min + 0.1;
            }
            changed = true;
        }
        ui.label(RichText::new(",").monospace().small());
        let drag_max = egui::DragValue::new(max)
            .speed(0.1)
            .max_decimals(3)
            .min_decimals(1);
        if ui.add_sized([74.0, 20.0], drag_max).changed() {
            if *max <= *min {
                *min = *max - 0.1;
            }
            changed = true;
        }
        ui.label(RichText::new("]").monospace().small());
    });
    changed
}

pub fn show_side_panel(ctx: &egui::Context, state: &mut AppState) {
    egui::SidePanel::left("expressions_panel")
        .default_width(400.0)
        .min_width(340.0)
        .max_width(640.0)
        .resizable(true)
        .show(ctx, |ui| {
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.heading(RichText::new("GraphCalc").strong());
                ui.add_space(8.0);
                ui.selectable_value(&mut state.mode, ViewMode::Mode2D, "  2D  ");
                ui.selectable_value(&mut state.mode, ViewMode::Mode3D, "  3D  ");

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Reset").on_hover_text("Resetear cámara").clicked() {
                        match state.mode {
                            ViewMode::Mode2D => state.camera_2d.reset(),
                            ViewMode::Mode3D => state.camera_3d.reset(),
                        }
                    }
                });
            });
            ui.add_space(6.0);

            // Pestañas principales para mantener el menú limpio y organizado
            let calc_active = match state.mode {
                ViewMode::Mode2D => {
                    state.integral.enabled
                        || state.tangent.enabled
                        || (state.intersections_2d.enabled && !state.intersections_2d.points.is_empty())
                }
                ViewMode::Mode3D => {
                    state.lab3d.intersection.enabled
                        || state.lab3d.volume.enabled
                        || state.lab3d.tangent.enabled
                        || state.lab3d.slice.enabled
                }
            };
            let calc_label = if calc_active { "Cálculo •" } else { "Cálculo" };

            ui.columns(4, |cols| {
                cols[0].vertical_centered_justified(|ui| {
                    ui.selectable_value(&mut state.panel_tab, PanelTab::Formulas, "Fórmulas");
                });
                cols[1].vertical_centered_justified(|ui| {
                    ui.selectable_value(&mut state.panel_tab, PanelTab::Calculus, calc_label);
                });
                cols[2].vertical_centered_justified(|ui| {
                    ui.selectable_value(&mut state.panel_tab, PanelTab::Learn, "Aprender");
                });
                cols[3].vertical_centered_justified(|ui| {
                    ui.selectable_value(&mut state.panel_tab, PanelTab::View, "Vista");
                });
            });
            ui.separator();
            ui.add_space(4.0);

            egui::ScrollArea::vertical().show(ui, |ui| match state.panel_tab {
                PanelTab::Formulas => {
                    match state.mode {
                        ViewMode::Mode2D => show_curves_section(ui, state),
                        ViewMode::Mode3D => show_surfaces_section(ui, state),
                    }
                    if !state.sliders.is_empty() {
                        ui.add_space(10.0);
                        show_sliders_section(ui, state);
                    }
                }
                PanelTab::Calculus => match state.mode {
                    ViewMode::Mode2D => {
                        show_intersections_2d_section(ui, state);
                        ui.add_space(10.0);
                        show_integral_section(ui, state);
                        ui.add_space(10.0);
                        show_tangent_section(ui, state);
                    }
                    ViewMode::Mode3D => {
                        crate::lab3d::show_lab3d_panel(ui, state);
                    }
                },
                PanelTab::Learn => {
                    crate::learn::show_learn_panel(ui, state);
                }
                PanelTab::View => {
                    if state.mode == ViewMode::Mode3D {
                        show_3d_render_options(ui, state);
                        ui.add_space(10.0);
                    }
                    show_view_options(ui, state);
                }
            });
        });
}

fn show_curves_section(ui: &mut egui::Ui, state: &mut AppState) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("Curvas 2D").strong());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button("+ (x(t), y(t))").clicked() {
                state.add_parametric_curve("2 * cos(t)", "2 * sin(t)");
            }
            if ui.small_button("+ f(x)").clicked() {
                state.add_explicit_curve("cos(x)");
            }
        });
    });

    let mut to_remove: Option<usize> = None;
    let mut needs_slider_sync = false;

    for (idx, curve) in state.curves.iter_mut().enumerate() {
        egui::Frame::group(ui.style())
            .inner_margin(egui::Margin::same(8))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui.checkbox(&mut curve.visible, "").changed() {
                        if curve.visible {
                            curve.dirty = true;
                        }
                        needs_slider_sync = true;
                    }
                    ui.color_edit_button_srgb(&mut curve.color)
                        .on_hover_text("Cambiar color de la curva");

                    let kind_badge = match curve.kind {
                        CurveKind::Explicit {
                            is_implicit: true, ..
                        } => "F(x,y)=0",
                        CurveKind::Explicit {
                            is_implicit: false, ..
                        } => "y=f(x)",
                        CurveKind::Parametric { .. } => "C(t)",
                    };
                    ui.add(
                        egui::TextEdit::singleline(&mut curve.name)
                            .desired_width(150.0)
                            .hint_text("Nombre..."),
                    );
                    ui.label(RichText::new(kind_badge).small().weak());

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("x").on_hover_text("Eliminar").clicked() {
                            to_remove = Some(idx);
                        }
                    });
                });

                let mut expr_changed = false;
                match &mut curve.kind {
                    CurveKind::Explicit { expr_text, .. } => {
                        let resp = ui.add(
                            egui::TextEdit::singleline(expr_text)
                                .desired_width(f32::INFINITY)
                                .font(egui::TextStyle::Monospace)
                                .hint_text("ej. sin(x) + 0.5x"),
                        );
                        if resp.changed() {
                            expr_changed = true;
                        }
                    }
                    CurveKind::Parametric {
                        x_text,
                        y_text,
                        t_min,
                        t_max,
                        ..
                    } => {
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("x(t)=").monospace().small());
                            if ui
                                .add(
                                    egui::TextEdit::singleline(x_text)
                                        .desired_width(f32::INFINITY)
                                        .font(egui::TextStyle::Monospace),
                                )
                                .changed()
                            {
                                expr_changed = true;
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("y(t)=").monospace().small());
                            if ui
                                .add(
                                    egui::TextEdit::singleline(y_text)
                                        .desired_width(f32::INFINITY)
                                        .font(egui::TextStyle::Monospace),
                                )
                                .changed()
                            {
                                expr_changed = true;
                            }
                        });
                        if interval_row(ui, "t", t_min, t_max) {
                            curve.dirty = true;
                        }
                    }
                }

                if expr_changed {
                    curve.recompile();
                    needs_slider_sync = true;
                }

                match &curve.kind {
                    CurveKind::Explicit {
                        compiled: Err(err), ..
                    } => {
                        ui.label(
                            RichText::new(err)
                                .small()
                                .color(Color32::from_rgb(255, 110, 110)),
                        );
                    }
                    CurveKind::Parametric {
                        compiled_x,
                        compiled_y,
                        ..
                    } => {
                        if let Err(err) = compiled_x {
                            ui.label(
                                RichText::new(format!("x(t): {err}"))
                                    .small()
                                    .color(Color32::from_rgb(255, 110, 110)),
                            );
                        }
                        if let Err(err) = compiled_y {
                            ui.label(
                                RichText::new(format!("y(t): {err}"))
                                    .small()
                                    .color(Color32::from_rgb(255, 110, 110)),
                            );
                        }
                    }
                    _ => {}
                }
            });
    }

    if let Some(idx) = to_remove {
        state.remove_curve(idx);
        state.intersections_2d.dirty = true;
    } else if needs_slider_sync {
        state.sync_sliders();
        state.integral.dirty = true;
        state.intersections_2d.dirty = true;
    }
}

fn show_intersections_2d_section(ui: &mut egui::Ui, state: &mut AppState) {
    let count = state.intersections_2d.points.len();
    let header = if state.intersections_2d.enabled && count > 0 {
        format!("Intersecciones 2D ({count})")
    } else {
        "Intersecciones 2D".to_string()
    };

    egui::CollapsingHeader::new(RichText::new(header).strong())
        .default_open(true)
        .show(ui, |ui| {
            let mut dirty = false;
            ui.horizontal(|ui| {
                if ui
                    .checkbox(&mut state.intersections_2d.enabled, "Detectar")
                    .changed()
                {
                    dirty = true;
                }
                ui.checkbox(&mut state.intersections_2d.show_labels, "Etiquetas");
                if ui
                    .checkbox(&mut state.intersections_2d.show_roots, "Raíces (eje X)")
                    .changed()
                {
                    dirty = true;
                }
            });

            if dirty {
                state.intersections_2d.dirty = true;
            }

            if !state.intersections_2d.enabled {
                return;
            }

            if state.intersections_2d.points.is_empty() {
                ui.label(
                    RichText::new("No hay intersecciones visibles entre las curvas activas.")
                        .small()
                        .weak(),
                );
                return;
            }

            // Botón rápido para usar las 2 primeras intersecciones como límites [a, b] de la integral
            let curve_intersections: Vec<f64> = state
                .intersections_2d
                .points
                .iter()
                .filter(|p| !p.is_root)
                .map(|p| p.point.x)
                .collect();
            if curve_intersections.len() >= 2 {
                if ui
                    .small_button("Usar 2 primeras como [a, b] de la integral")
                    .clicked()
                {
                    state.integral.a = curve_intersections[0];
                    state.integral.b = curve_intersections[1];
                    state.integral.enabled = true;
                    state.integral.dirty = true;
                }
            }

            let mut center_target: Option<(f64, f64)> = None;
            egui::Frame::group(ui.style()).show(ui, |ui| {
                egui::ScrollArea::vertical()
                    .id_salt("intersections_2d_list")
                    .max_height(150.0)
                    .show(ui, |ui| {
                        for item in &state.intersections_2d.points {
                            let dot_color = if item.is_root {
                                Color32::from_rgb(129, 230, 165)
                            } else {
                                Color32::from_rgb(255, 213, 79)
                            };
                            ui.horizontal(|ui| {
                                let (r, _) = ui.allocate_exact_size(
                                    egui::vec2(8.0, 8.0),
                                    egui::Sense::hover(),
                                );
                                ui.painter().circle_filled(r.center(), 4.0, dot_color);
                                ui.monospace(format!(
                                    "({:.4}, {:.4})",
                                    item.point.x, item.point.y
                                ));
                                ui.label(RichText::new(&item.label).small().weak());
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if ui
                                            .small_button("Ir")
                                            .on_hover_text("Centrar vista en este punto")
                                            .clicked()
                                        {
                                            center_target = Some((item.point.x, item.point.y));
                                        }
                                    },
                                );
                            });
                        }
                    });
            });

            if let Some((x, y)) = center_target {
                state.camera_2d.center = glam::DVec2::new(x, y);
            }
        });
}

fn show_surfaces_section(ui: &mut egui::Ui, state: &mut AppState) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("Superficies 3D").strong());
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.small_button("+ r(u,v)").clicked() {
                state.add_parametric_surface(
                    "2 * sin(v) * cos(u)",
                    "2 * sin(v) * sin(u)",
                    "2 * cos(v)",
                );
            }
            if ui.small_button("+ F=0").on_hover_text("Superficie implícita F(x,y,z)=0").clicked() {
                state.add_explicit_surface("x^2 + y^2 = z^2");
            }
            if ui.small_button("+ z=f").on_hover_text("Superficie explícita z=f(x,y)").clicked() {
                state.add_explicit_surface("0.15 * (x^2 - y^2)");
            }
        });
    });

    let mut to_remove: Option<usize> = None;
    let mut needs_slider_sync = false;
    let mut gpu_dirty = false;
    let mut color_picked = false;

    for (idx, surface) in state.surfaces.iter_mut().enumerate() {
        egui::Frame::group(ui.style())
            .inner_margin(egui::Margin::same(8))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui.checkbox(&mut surface.visible, "").changed() {
                        if surface.visible {
                            surface.dirty = true;
                        }
                        gpu_dirty = true;
                    }
                    if ui
                        .color_edit_button_srgb(&mut surface.color)
                        .on_hover_text("Cambiar color de la superficie")
                        .changed()
                    {
                        gpu_dirty = true;
                        color_picked = true;
                    }

                    let kind_badge = match surface.kind {
                        SurfaceKind::Explicit {
                            is_implicit: true, ..
                        } => "F(x,y,z)=0",
                        SurfaceKind::Explicit {
                            is_implicit: false, ..
                        } => "z=f(x,y)",
                        SurfaceKind::Parametric { .. } => "r(u,v)",
                    };
                    ui.add(
                        egui::TextEdit::singleline(&mut surface.name)
                            .desired_width(165.0)
                            .hint_text("Nombre..."),
                    );
                    ui.label(RichText::new(kind_badge).small().weak());

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("x").on_hover_text("Eliminar").clicked() {
                            to_remove = Some(idx);
                        }
                    });
                });

                let mut expr_changed = false;
                match &mut surface.kind {
                    SurfaceKind::Explicit {
                        expr_text,
                        is_implicit,
                        x_min,
                        x_max,
                        y_min,
                        y_max,
                        z_min,
                        z_max,
                        resolution,
                        ..
                    } => {
                        if ui
                            .add(
                                egui::TextEdit::singleline(expr_text)
                                    .desired_width(f32::INFINITY)
                                    .font(egui::TextStyle::Monospace)
                                    .hint_text("ej. sin(x)*cos(y) o x^2+y^2=z^2"),
                            )
                            .changed()
                        {
                            expr_changed = true;
                        }
                        if interval_row(ui, "x", x_min, x_max) {
                            surface.dirty = true;
                        }
                        if interval_row(ui, "y", y_min, y_max) {
                            surface.dirty = true;
                        }
                        if *is_implicit {
                            if interval_row(ui, "z", z_min, z_max) {
                                surface.dirty = true;
                            }
                            let mut r = (*resolution).clamp(12, 44);
                            if ui.add(egui::Slider::new(&mut r, 12..=44).text("Vóxeles")).changed() {
                                *resolution = r;
                                surface.dirty = true;
                            }
                        } else if ui
                            .add(egui::Slider::new(resolution, 16..=120).text("Malla"))
                            .changed()
                        {
                            surface.dirty = true;
                        }
                    }
                    SurfaceKind::Parametric {
                        x_text,
                        y_text,
                        z_text,
                        u_min,
                        u_max,
                        v_min,
                        v_max,
                        resolution,
                        ..
                    } => {
                        for (lbl, txt) in [("x=", x_text), ("y=", y_text), ("z=", z_text)] {
                            ui.horizontal(|ui| {
                                ui.label(RichText::new(lbl).monospace().small());
                                if ui
                                    .add(
                                        egui::TextEdit::singleline(txt)
                                            .desired_width(f32::INFINITY)
                                            .font(egui::TextStyle::Monospace),
                                    )
                                    .changed()
                                {
                                    expr_changed = true;
                                }
                            });
                        }
                        if interval_row(ui, "u", u_min, u_max) {
                            surface.dirty = true;
                        }
                        if interval_row(ui, "v", v_min, v_max) {
                            surface.dirty = true;
                        }
                        if ui
                            .add(egui::Slider::new(resolution, 16..=100).text("Malla"))
                            .changed()
                        {
                            surface.dirty = true;
                        }
                    }
                }

                if ui
                    .add(egui::Slider::new(&mut surface.alpha, 0.15..=1.0).text("Opacidad"))
                    .changed()
                {
                    gpu_dirty = true;
                }

                if expr_changed {
                    surface.recompile();
                    needs_slider_sync = true;
                    gpu_dirty = true;
                }

                match &surface.kind {
                    SurfaceKind::Explicit {
                        compiled: Err(err), ..
                    } => {
                        ui.label(
                            RichText::new(err)
                                .small()
                                .color(Color32::from_rgb(255, 110, 110)),
                        );
                    }
                    SurfaceKind::Parametric {
                        compiled_x,
                        compiled_y,
                        compiled_z,
                        ..
                    } => {
                        for (lbl, res) in [("x", compiled_x), ("y", compiled_y), ("z", compiled_z)]
                        {
                            if let Err(err) = res {
                                ui.label(
                                    RichText::new(format!("{lbl}(u,v): {err}"))
                                        .small()
                                        .color(Color32::from_rgb(255, 110, 110)),
                                );
                            }
                        }
                    }
                    _ => {}
                }
            });
    }

    if let Some(idx) = to_remove {
        state.remove_surface(idx);
    } else {
        if needs_slider_sync {
            state.sync_sliders();
        }
        if color_picked {
            state.color_mode_3d = ColorMode3D::Solid;
        }
        if gpu_dirty {
            state.gpu_surfaces_dirty = true;
        }
    }
}

fn show_3d_render_options(ui: &mut egui::Ui, state: &mut AppState) {
    egui::CollapsingHeader::new(RichText::new("Renderizado 3D").strong())
        .default_open(true)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Color:");
                let mode_name = |m: ColorMode3D| match m {
                    ColorMode3D::HeightZ => "Altura (Z)",
                    ColorMode3D::Slope => "Pendiente |grad f|",
                    ColorMode3D::Solid => "Color sólido",
                };
                egui::ComboBox::from_id_salt("color_mode_3d")
                    .selected_text(mode_name(state.color_mode_3d))
                    .show_ui(ui, |ui| {
                        for m in [ColorMode3D::HeightZ, ColorMode3D::Slope, ColorMode3D::Solid] {
                            ui.selectable_value(&mut state.color_mode_3d, m, mode_name(m));
                        }
                    });
            });

            ui.horizontal(|ui| {
                ui.label("Proyección:");
                ui.selectable_value(
                    &mut state.camera_3d.projection,
                    ProjectionMode::Perspective,
                    "Perspectiva",
                );
                ui.selectable_value(
                    &mut state.camera_3d.projection,
                    ProjectionMode::Orthographic,
                    "Ortográfica",
                );
            });
        });
}

pub(crate) fn show_sliders_section(ui: &mut egui::Ui, state: &mut AppState) {
    egui::CollapsingHeader::new(RichText::new("Parámetros (Sliders)").strong())
        .default_open(true)
        .show(ui, |ui| {
            let mut changed = false;
            for slider in &mut state.sliders {
                ui.horizontal(|ui| {
                    let play_label = if slider.playing { "⏸" } else { "▶" };
                    if ui.small_button(play_label).clicked() {
                        slider.playing = !slider.playing;
                    }
                    ui.label(RichText::new(format!("{} =", slider.name)).monospace());
                    let range = slider.min..=slider.max;
                    if ui
                        .add(egui::Slider::new(&mut slider.value, range).fixed_decimals(2))
                        .changed()
                    {
                        changed = true;
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Rango:").small().weak());
                    ui.add(egui::DragValue::new(&mut slider.min).speed(0.1));
                    ui.label(RichText::new("..").small().weak());
                    ui.add(egui::DragValue::new(&mut slider.max).speed(0.1));
                });
            }
            if changed {
                state.mark_all_dirty();
            }
        });
}

fn show_integral_section(ui: &mut egui::Ui, state: &mut AppState) {
    egui::CollapsingHeader::new(RichText::new("Integral de área (Riemann)").strong())
        .default_open(true)
        .show(ui, |ui| {
            let mut dirty = false;
            if ui
                .checkbox(&mut state.integral.enabled, "Mostrar integral")
                .changed()
            {
                dirty = true;
            }

            if !state.integral.enabled {
                return;
            }

            let explicit_curves: Vec<(usize, String)> = state
                .curves
                .iter()
                .enumerate()
                .filter(|(_, c)| matches!(c.kind, CurveKind::Explicit { is_implicit: false, .. }))
                .map(|(i, c)| (i, c.label()))
                .collect();

            if explicit_curves.is_empty() {
                ui.label(RichText::new("Añade una función y = f(x).").weak());
                return;
            }

            if !explicit_curves
                .iter()
                .any(|(i, _)| *i == state.integral.curve_index)
            {
                state.integral.curve_index = explicit_curves[0].0;
                dirty = true;
            }

            let selected_label = explicit_curves
                .iter()
                .find(|(i, _)| *i == state.integral.curve_index)
                .map(|(_, l)| l.as_str())
                .unwrap_or("");

            egui::ComboBox::from_id_salt("integral_curve_select")
                .selected_text(selected_label)
                .width(ui.available_width())
                .show_ui(ui, |ui| {
                    for (i, label) in &explicit_curves {
                        if ui
                            .selectable_value(&mut state.integral.curve_index, *i, label)
                            .changed()
                        {
                            dirty = true;
                        }
                    }
                });

            if interval_row(ui, "x", &mut state.integral.a, &mut state.integral.b) {
                dirty = true;
            }

            ui.horizontal(|ui| {
                ui.label("Método:");
                let method_name = |m: RiemannMethod| match m {
                    RiemannMethod::Left => "Izquierda",
                    RiemannMethod::Right => "Derecha",
                    RiemannMethod::Midpoint => "Punto medio",
                    RiemannMethod::Trapezoid => "Trapecios",
                };
                egui::ComboBox::from_id_salt("riemann_method_select")
                    .selected_text(method_name(state.integral.method))
                    .show_ui(ui, |ui| {
                        for m in [
                            RiemannMethod::Left,
                            RiemannMethod::Right,
                            RiemannMethod::Midpoint,
                            RiemannMethod::Trapezoid,
                        ] {
                            if ui
                                .selectable_value(&mut state.integral.method, m, method_name(m))
                                .changed()
                            {
                                dirty = true;
                            }
                        }
                    });
            });

            if ui
                .add(egui::Slider::new(&mut state.integral.n, 1..=200).text("n"))
                .changed()
            {
                dirty = true;
            }

            ui.checkbox(
                &mut state.integral.show_shaded_exact,
                "Sombrear área bajo la curva",
            );

            if dirty {
                state.integral.dirty = true;
            }

            if state.integral.exact_value.is_finite() && state.integral.riemann_value.is_finite() {
                let err = (state.integral.riemann_value - state.integral.exact_value).abs();
                result_card(
                    ui,
                    "RESULTADO DE LA INTEGRAL",
                    &[
                        (
                            "Exacta (Gauss-Legendre)",
                            format!("{:.6}", state.integral.exact_value),
                            Color32::from_rgb(79, 195, 247),
                        ),
                        (
                            &format!("Riemann (n={})", state.integral.n),
                            format!("{:.6}", state.integral.riemann_value),
                            Color32::from_rgb(255, 213, 79),
                        ),
                        (
                            "Error absoluto |Δ|",
                            format!("{err:.6}"),
                            Color32::from_rgb(240, 130, 130),
                        ),
                    ],
                );
            }
        });
}

fn show_tangent_section(ui: &mut egui::Ui, state: &mut AppState) {
    egui::CollapsingHeader::new(RichText::new("Derivada y recta tangente").strong())
        .default_open(false)
        .show(ui, |ui| {
            ui.checkbox(&mut state.tangent.enabled, "Mostrar tangente");
            if !state.tangent.enabled {
                return;
            }

            let explicit_curves: Vec<(usize, String)> = state
                .curves
                .iter()
                .enumerate()
                .filter(|(_, c)| matches!(c.kind, CurveKind::Explicit { is_implicit: false, .. }))
                .map(|(i, c)| (i, c.label()))
                .collect();

            if explicit_curves.is_empty() {
                ui.label(RichText::new("Añade una función y = f(x).").weak());
                return;
            }

            if !explicit_curves
                .iter()
                .any(|(i, _)| *i == state.tangent.curve_index)
            {
                state.tangent.curve_index = explicit_curves[0].0;
            }

            let selected_label = explicit_curves
                .iter()
                .find(|(i, _)| *i == state.tangent.curve_index)
                .map(|(_, l)| l.as_str())
                .unwrap_or("");

            egui::ComboBox::from_id_salt("tangent_curve_select")
                .selected_text(selected_label)
                .width(ui.available_width())
                .show_ui(ui, |ui| {
                    for (i, label) in &explicit_curves {
                        ui.selectable_value(&mut state.tangent.curve_index, *i, label);
                    }
                });

            ui.add(egui::Slider::new(&mut state.tangent.x0, -10.0..=10.0).text("x₀"));
            ui.checkbox(&mut state.tangent.show_secant, "Mostrar recta secante (Δx)");
            if state.tangent.show_secant {
                ui.add(
                    egui::Slider::new(&mut state.tangent.dx, 0.01..=3.0)
                        .logarithmic(true)
                        .text("Δx"),
                );
            }

            if let Some(expr) = state
                .curves
                .get(state.tangent.curve_index)
                .and_then(|c| c.explicit_compiled())
            {
                let params = state.params_for(expr);
                let d = expr.eval_dual(&DualEnv::dx(state.tangent.x0).with_params(&params));
                if d.val.is_finite() && d.der.is_finite() {
                    let mut rows = vec![
                        ("f(x₀)", format!("{:.6}", d.val), Color32::from_rgb(79, 195, 247)),
                        ("f'(x₀) (tangente)", format!("{:.6}", d.der), Color32::from_rgb(255, 213, 79)),
                    ];
                    if state.tangent.show_secant {
                        let y1 = expr.eval(
                            &EvalEnv::x(state.tangent.x0 + state.tangent.dx)
                                .with_params(&params),
                        );
                        let secant_slope = (y1 - d.val) / state.tangent.dx;
                        rows.push((
                            "Pendiente secante",
                            format!("{:.6}", secant_slope),
                            Color32::from_rgb(240, 98, 146),
                        ));
                    }
                    result_card(ui, "DERIVADA EN x₀", &rows);
                }
            }
        });
}

fn show_view_options(ui: &mut egui::Ui, state: &mut AppState) {
    egui::Frame::group(ui.style())
        .inner_margin(egui::Margin::same(10))
        .show(ui, |ui| {
            ui.label(RichText::new("Opciones de vista").strong());
            ui.add_space(4.0);
            ui.checkbox(&mut state.show_grid, "Mostrar rejilla");
            ui.checkbox(&mut state.show_axes, "Mostrar ejes");
        });
}
