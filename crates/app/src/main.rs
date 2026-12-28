//! Punto de entrada nativo y WebAssembly de GraphCalc con `eframe` + `egui` + `glow`.

mod lab3d;
mod learn;
mod state;
mod ui_panel;
mod viewport_2d;
mod viewport_3d;

use eframe::egui;
use renderer::Scene3D;
use state::{AppState, ViewMode};
use std::sync::{Arc, Mutex};

struct GraphCalcApp {
    state: AppState,
    scene_3d: Option<Arc<Mutex<Scene3D>>>,
    gl_context: Option<Arc<eframe::glow::Context>>,
}

impl GraphCalcApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());

        let gl_context = cc.gl.clone();
        let scene_3d = gl_context.as_ref().and_then(|gl| {
            Scene3D::new(gl)
                .map(|s| Arc::new(Mutex::new(s)))
                .ok()
        });

        Self {
            state: AppState::default(),
            scene_3d,
            gl_context,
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
        match self.state.mode {
            ViewMode::Mode2D => viewport_2d::show_viewport_2d(ctx, &mut self.state),
            ViewMode::Mode3D => viewport_3d::show_viewport_3d(
                ctx,
                &mut self.state,
                &self.scene_3d,
                &self.gl_context,
            ),
        }
    }

    fn on_exit(&mut self, gl: Option<&eframe::glow::Context>) {
        if let (Some(gl), Some(scene_arc)) = (gl, &self.scene_3d) {
            if let Ok(mut guard) = scene_arc.lock() {
                guard.destroy(gl);
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("GraphCalc — Calculadora Gráfica 2D/3D")
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([720.0, 480.0]),
        depth_buffer: 24,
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

    let web_options = eframe::WebOptions {
        depth_buffer: 24,
        ..Default::default()
    };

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
