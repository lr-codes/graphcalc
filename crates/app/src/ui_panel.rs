//! Panel lateral de expresiones, sliders dinámicos y controles didácticos de cálculo 2D.

use crate::state::{AppState, CurveKind};
use eframe::egui::{self, Color32, RichText};
use math_core::{DualEnv, EvalEnv, RiemannMethod};

pub fn show_side_panel(ctx: &egui::Context, state: &mut AppState) {
    egui::SidePanel::left("expressions_panel")
        .default_width(310.0)
        .min_width(260.0)
        .resizable(true)
        .show(ctx, |ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                ui.heading(RichText::new("GraphCalc 2D").strong());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.button("Reset vista").clicked() {
                        state.camera.reset();
                    }
                });
            });
            ui.separator();

            egui::ScrollArea::vertical().show(ui, |ui| {
                show_curves_section(ui, state);
                ui.add_space(8.0);
                if !state.sliders.is_empty() {
                    show_sliders_section(ui, state);
                    ui.add_space(8.0);
                }
                show_integral_section(ui, state);
                ui.add_space(8.0);
                show_tangent_section(ui, state);
                ui.add_space(8.0);
                show_view_options(ui, state);
            });
        });
}

fn show_curves_section(ui: &mut egui::Ui, state: &mut AppState) {
    ui.horizontal(|ui| {
        ui.label(RichText::new("Expresiones").strong());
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
        let color = Color32::from_rgb(curve.color[0], curve.color[1], curve.color[2]);

        egui::Frame::group(ui.style())
            .inner_margin(egui::Margin::same(6))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    if ui.checkbox(&mut curve.visible, "").changed() && curve.visible {
                        curve.dirty = true;
                    }
                    let (rect, _) =
                        ui.allocate_exact_size(egui::vec2(10.0, 10.0), egui::Sense::hover());
                    ui.painter().circle_filled(rect.center(), 5.0, color);

                    let title = match curve.kind {
                        CurveKind::Explicit { .. } => format!("y = f{}(x)", curve.id),
                        CurveKind::Parametric { .. } => format!("C{}(t)", curve.id),
                    };
                    ui.label(RichText::new(title).small().weak());

                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("✕").on_hover_text("Eliminar").clicked() {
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
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("t ∈").small());
                            if ui
                                .add(egui::DragValue::new(t_min).speed(0.1).prefix("["))
                                .changed()
                            {
                                curve.dirty = true;
                            }
                            if ui
                                .add(egui::DragValue::new(t_max).speed(0.1).suffix("]"))
                                .changed()
                            {
                                curve.dirty = true;
                            }
                        });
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
    } else if needs_slider_sync {
        state.sync_sliders();
        state.integral.dirty = true;
    }
}

fn show_sliders_section(ui: &mut egui::Ui, state: &mut AppState) {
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

            // Selector de curva explícita
            let explicit_curves: Vec<(usize, String)> = state
                .curves
                .iter()
                .enumerate()
                .filter(|(_, c)| matches!(c.kind, CurveKind::Explicit { .. }))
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

            ui.horizontal(|ui| {
                ui.label("a:");
                if ui
                    .add(egui::DragValue::new(&mut state.integral.a).speed(0.05))
                    .changed()
                {
                    dirty = true;
                }
                ui.label("b:");
                if ui
                    .add(egui::DragValue::new(&mut state.integral.b).speed(0.05))
                    .changed()
                {
                    dirty = true;
                }
            });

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
                ui.add_space(4.0);
                egui::Frame::group(ui.style()).show(ui, |ui| {
                    ui.monospace(format!("Riemann (n={}): {:.6}", state.integral.n, state.integral.riemann_value));
                    ui.monospace(format!("Exacta (GL):     {:.6}", state.integral.exact_value));
                    ui.monospace(format!("Error |Δ|:       {err:.6}"));
                });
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
                .filter(|(_, c)| matches!(c.kind, CurveKind::Explicit { .. }))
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
                    ui.add_space(4.0);
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        ui.monospace(format!("f(x₀)  = {:.6}", d.val));
                        ui.monospace(format!("f'(x₀) = {:.6}", d.der));
                        if state.tangent.show_secant {
                            let y1 = expr.eval(
                                &EvalEnv::x(state.tangent.x0 + state.tangent.dx)
                                    .with_params(&params),
                            );
                            let secant_slope = (y1 - d.val) / state.tangent.dx;
                            ui.monospace(format!("Secante = {:.6}", secant_slope));
                        }
                    });
                }
            }
        });
}

fn show_view_options(ui: &mut egui::Ui, state: &mut AppState) {
    egui::CollapsingHeader::new(RichText::new("Vista").strong())
        .default_open(false)
        .show(ui, |ui| {
            ui.checkbox(&mut state.show_grid, "Mostrar rejilla adaptativa");
            ui.checkbox(&mut state.show_axes, "Mostrar ejes X / Y");
        });
}
