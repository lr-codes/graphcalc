//! Punto de entrada nativo y WebAssembly de GraphCalc con `eframe` + `egui`.

mod state;
mod ui_panel;
mod viewport_2d;

use eframe::egui;
use state::AppState;

struct GraphCalcApp {
    state: AppState,
}

impl GraphCalcApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        Self {
            state: AppState::default(),
        }
    }
}

impl eframe::App for GraphCalcApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let dt = ctx.input(|i| i.stable_dt as f64).min(0.1);
        if self.state.step_animations(dt) {
            ctx.request_repaint();
        }

        ui_panel::show_side_panel(ctx, &mut self.state);
        viewport_2d::show_viewport_2d(ctx, &mut self.state);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("GraphCalc — Calculadora Gráfica 2D/3D")
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([720.0, 480.0]),
        ..Default::default()
    };

    eframe::run_native(
        "GraphCalc",
        options,
        Box::new(|cc| Ok(Box::new(GraphCalcApp::new(cc)))),
    )
}

#[cfg(target_arch = "wasm32")]
fn main() {
    use eframe::wasm_bindgen::JsCast as _;

    let web_options = eframe::WebOptions::default();

    wasm_bindgen_futures::spawn_local(async {
        let document = eframe::web_sys::window()
            .expect("No window")
            .document()
            .expect("No document");

        let canvas = document
            .get_element_by_id("graphcalc_canvas")
            .expect("Failed to find graphcalc_canvas")
            .dyn_into::<eframe::web_sys::HtmlCanvasElement>()
            .expect("graphcalc_canvas was not an HtmlCanvasElement");

        let start_result = eframe::WebRunner::new()
            .start(
                canvas,
                web_options,
                Box::new(|cc| Ok(Box::new(GraphCalcApp::new(cc)))),
            )
            .await;

        if let Some(loading_el) = document.get_element_by_id("loading_overlay") {
            match start_result {
                Ok(_) => {
                    loading_el.remove();
                }
                Err(e) => {
                    loading_el.set_inner_html(&format!(
                        "<p>No se pudo iniciar GraphCalc (WebGL2 requerido): {e:?}</p>"
                    ));
                }
            }
        }
    });
}
