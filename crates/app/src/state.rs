//! Estado global de la aplicación, gestión de expresiones, sliders y caché con dirty flags.

use math_core::{
    build_riemann_quads, compile, integrate_expr_1d, riemann_expr_1d, sample_function_2d,
    sample_parametric_2d, CompiledExpr, Point2D, RiemannMethod, RiemannQuad,
};
use renderer::Camera2D;

pub const PALETTE: [[u8; 3]; 8] = [
    [79, 195, 247],  // Celeste
    [255, 138, 101], // Coral
    [129, 199, 132], // Verde
    [206, 147, 216], // Violeta
    [255, 213, 79],  // Ámbar
    [77, 208, 225],  // Cian
    [240, 98, 146],  // Rosa
    [174, 213, 129], // Lima
];

/// Tipo de curva 2D editable por el usuario.
pub enum CurveKind {
    Explicit {
        expr_text: String,
        compiled: Result<CompiledExpr, String>,
    },
    Parametric {
        x_text: String,
        y_text: String,
        t_min: f64,
        t_max: f64,
        compiled_x: Result<CompiledExpr, String>,
        compiled_y: Result<CompiledExpr, String>,
    },
}

/// Curva registrada en la escena 2D con caché de geometría muestreada.
pub struct CurveEntry {
    pub id: usize,
    pub visible: bool,
    pub color: [u8; 3],
    pub kind: CurveKind,
    pub cached_segments: Vec<Vec<Point2D>>,
    pub cached_domain: (f64, f64),
    pub dirty: bool,
}

impl CurveEntry {
    pub fn new_explicit(id: usize, expr_text: impl Into<String>, color: [u8; 3]) -> Self {
        let text = expr_text.into();
        let compiled = compile(&text).map_err(|e| e.to_string());
        Self {
            id,
            visible: true,
            color,
            kind: CurveKind::Explicit {
                expr_text: text,
                compiled,
            },
            cached_segments: Vec::new(),
            cached_domain: (f64::NAN, f64::NAN),
            dirty: true,
        }
    }

    pub fn new_parametric(
        id: usize,
        x_text: impl Into<String>,
        y_text: impl Into<String>,
        t_min: f64,
        t_max: f64,
        color: [u8; 3],
    ) -> Self {
        let xt = x_text.into();
        let yt = y_text.into();
        let compiled_x = compile(&xt).map_err(|e| e.to_string());
        let compiled_y = compile(&yt).map_err(|e| e.to_string());
        Self {
            id,
            visible: true,
            color,
            kind: CurveKind::Parametric {
                x_text: xt,
                y_text: yt,
                t_min,
                t_max,
                compiled_x,
                compiled_y,
            },
            cached_segments: Vec::new(),
            cached_domain: (f64::NAN, f64::NAN),
            dirty: true,
        }
    }

    pub fn recompile(&mut self) {
        match &mut self.kind {
            CurveKind::Explicit {
                expr_text,
                compiled,
            } => {
                *compiled = compile(expr_text).map_err(|e| e.to_string());
            }
            CurveKind::Parametric {
                x_text,
                y_text,
                compiled_x,
                compiled_y,
                ..
            } => {
                *compiled_x = compile(x_text).map_err(|e| e.to_string());
                *compiled_y = compile(y_text).map_err(|e| e.to_string());
            }
        }
        self.dirty = true;
    }

    pub fn label(&self) -> String {
        match &self.kind {
            CurveKind::Explicit { expr_text, .. } => format!("f{}(x) = {expr_text}", self.id),
            CurveKind::Parametric { x_text, y_text, .. } => {
                format!("C{}(t) = ({x_text}, {y_text})", self.id)
            }
        }
    }

    pub fn explicit_compiled(&self) -> Option<&CompiledExpr> {
        match &self.kind {
            CurveKind::Explicit {
                compiled: Ok(expr), ..
            } => Some(expr),
            _ => None,
        }
    }
}

/// Parámetro dinámico con slider interactivo y animación opcional.
pub struct ParamSlider {
    pub name: String,
    pub value: f64,
    pub min: f64,
    pub max: f64,
    pub playing: bool,
    pub speed: f64,
}

impl ParamSlider {
    pub fn new(name: String) -> Self {
        Self {
            name,
            value: 1.0,
            min: -5.0,
            max: 5.0,
            playing: false,
            speed: 1.0,
        }
    }
}

/// Configuración y caché del visualizador didáctico de integral de área (Riemann).
pub struct IntegralConfig {
    pub enabled: bool,
    pub curve_index: usize,
    pub a: f64,
    pub b: f64,
    pub n: usize,
    pub method: RiemannMethod,
    pub show_shaded_exact: bool,
    pub riemann_value: f64,
    pub exact_value: f64,
    pub quads: Vec<RiemannQuad>,
    pub dirty: bool,
}

impl Default for IntegralConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            curve_index: 0,
            a: 0.0,
            b: 3.14159265,
            n: 12,
            method: RiemannMethod::Midpoint,
            show_shaded_exact: true,
            riemann_value: 0.0,
            exact_value: 0.0,
            quads: Vec::new(),
            dirty: true,
        }
    }
}

/// Configuración del visualizador didáctico de derivada, recta tangente y secante.
pub struct TangentConfig {
    pub enabled: bool,
    pub curve_index: usize,
    pub x0: f64,
    pub show_secant: bool,
    pub dx: f64,
}

impl Default for TangentConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            curve_index: 0,
            x0: 1.0,
            show_secant: false,
            dx: 0.8,
        }
    }
}

/// Estado principal de GraphCalc.
pub struct AppState {
    pub camera: Camera2D,
    pub curves: Vec<CurveEntry>,
    pub sliders: Vec<ParamSlider>,
    pub integral: IntegralConfig,
    pub tangent: TangentConfig,
    pub show_grid: bool,
    pub show_axes: bool,
    next_id: usize,
}

impl Default for AppState {
    fn default() -> Self {
        let mut state = Self {
            camera: Camera2D::default(),
            curves: Vec::new(),
            sliders: Vec::new(),
            integral: IntegralConfig::default(),
            tangent: TangentConfig::default(),
            show_grid: true,
            show_axes: true,
            next_id: 1,
        };

        // Curvas iniciales de demostración
        state.add_explicit_curve("a * sin(x) + 0.15 * x^2");
        let mut parametric = CurveEntry::new_parametric(
            state.next_id,
            "2 * cos(t)",
            "2 * sin(t)",
            0.0,
            std::f64::consts::TAU,
            PALETTE[1],
        );
        parametric.visible = false;
        state.next_id += 1;
        state.curves.push(parametric);

        state.sync_sliders();
        state
    }
}

impl AppState {
    pub fn add_explicit_curve(&mut self, expr: &str) {
        let color = PALETTE[(self.next_id - 1) % PALETTE.len()];
        let entry = CurveEntry::new_explicit(self.next_id, expr, color);
        self.next_id += 1;
        self.curves.push(entry);
        self.sync_sliders();
    }

    pub fn add_parametric_curve(&mut self, x_expr: &str, y_expr: &str) {
        let color = PALETTE[(self.next_id - 1) % PALETTE.len()];
        let entry = CurveEntry::new_parametric(
            self.next_id,
            x_expr,
            y_expr,
            0.0,
            std::f64::consts::TAU,
            color,
        );
        self.next_id += 1;
        self.curves.push(entry);
        self.sync_sliders();
    }

    pub fn remove_curve(&mut self, index: usize) {
        if index < self.curves.len() {
            self.curves.remove(index);
            if self.integral.curve_index >= self.curves.len() {
                self.integral.curve_index = self.curves.len().saturating_sub(1);
            }
            if self.tangent.curve_index >= self.curves.len() {
                self.tangent.curve_index = self.curves.len().saturating_sub(1);
            }
            self.integral.dirty = true;
            self.sync_sliders();
        }
    }

    /// Marca todas las curvas y el cálculo de integral como sucios (e.g., al mover un slider).
    pub fn mark_all_dirty(&mut self) {
        for c in &mut self.curves {
            c.dirty = true;
        }
        self.integral.dirty = true;
    }

    /// Sincroniza la lista de sliders con los parámetros detectados en todas las expresiones.
    pub fn sync_sliders(&mut self) {
        let mut needed: Vec<String> = Vec::new();
        for curve in &self.curves {
            match &curve.kind {
                CurveKind::Explicit {
                    compiled: Ok(expr), ..
                } => {
                    for p in expr.params() {
                        if !needed.contains(p) {
                            needed.push(p.clone());
                        }
                    }
                }
                CurveKind::Parametric {
                    compiled_x,
                    compiled_y,
                    ..
                } => {
                    if let Ok(ex) = compiled_x {
                        for p in ex.params() {
                            if !needed.contains(p) {
                                needed.push(p.clone());
                            }
                        }
                    }
                    if let Ok(ey) = compiled_y {
                        for p in ey.params() {
                            if !needed.contains(p) {
                                needed.push(p.clone());
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // Mantener sliders existentes que siguen usándose
        self.sliders.retain(|s| needed.contains(&s.name));
        for name in needed {
            if !self.sliders.iter().any(|s| s.name == name) {
                self.sliders.push(ParamSlider::new(name));
            }
        }
    }

    /// Construye el slice de valores de parámetros en el orden esperado por `expr`.
    pub fn params_for(&self, expr: &CompiledExpr) -> Vec<f64> {
        expr.params()
            .iter()
            .map(|name| {
                self.sliders
                    .iter()
                    .find(|s| &s.name == name)
                    .map(|s| s.value)
                    .unwrap_or(1.0)
            })
            .collect()
    }

    /// Avanza los sliders que estén en modo animación. Devuelve `true` si alguno cambió.
    pub fn step_animations(&mut self, dt_secs: f64) -> bool {
        let mut changed = false;
        for slider in &mut self.sliders {
            if slider.playing && slider.max > slider.min {
                slider.value += slider.speed * dt_secs;
                if slider.value > slider.max {
                    slider.value = slider.min + (slider.value - slider.max);
                } else if slider.value < slider.min {
                    slider.value = slider.max - (slider.min - slider.value);
                }
                changed = true;
            }
        }
        if changed {
            self.mark_all_dirty();
        }
        changed
    }

    /// Recalcula únicamente las mallas/curvas sucias o cuyo dominio visible haya cambiado.
    pub fn update_caches(&mut self, x_min: f64, x_max: f64, y_span: f64, viewport_width_px: f64) {
        let samples = ((viewport_width_px * 1.5) as usize).clamp(300, 2400);

        // Precomputar los valores de parámetros para evitar problemas de borrow con self.curves
        let sliders_snapshot: Vec<(String, f64)> = self
            .sliders
            .iter()
            .map(|s| (s.name.clone(), s.value))
            .collect();

        let resolve_params = |expr: &CompiledExpr| -> Vec<f64> {
            expr.params()
                .iter()
                .map(|name| {
                    sliders_snapshot
                        .iter()
                        .find(|(n, _)| n == name)
                        .map(|(_, v)| *v)
                        .unwrap_or(1.0)
                })
                .collect()
        };

        for curve in &mut self.curves {
            if !curve.visible {
                continue;
            }
            match &curve.kind {
                CurveKind::Explicit { compiled, .. } => {
                    let domain_changed = (curve.cached_domain.0 - x_min).abs()
                        > (x_max - x_min) * 1e-4
                        || (curve.cached_domain.1 - x_max).abs() > (x_max - x_min) * 1e-4
                        || !curve.cached_domain.0.is_finite();

                    if curve.dirty || domain_changed {
                        if let Ok(expr) = compiled {
                            let params = resolve_params(expr);
                            curve.cached_segments =
                                sample_function_2d(expr, x_min, x_max, samples, y_span, &params);
                        } else {
                            curve.cached_segments.clear();
                        }
                        curve.cached_domain = (x_min, x_max);
                        curve.dirty = false;
                    }
                }
                CurveKind::Parametric {
                    t_min,
                    t_max,
                    compiled_x,
                    compiled_y,
                    ..
                } => {
                    if curve.dirty {
                        if let (Ok(ex), Ok(ey)) = (compiled_x, compiled_y) {
                            let px = resolve_params(ex);
                            let py = resolve_params(ey);
                            curve.cached_segments =
                                sample_parametric_2d(ex, ey, *t_min, *t_max, 800, &px, &py);
                        } else {
                            curve.cached_segments.clear();
                        }
                        curve.dirty = false;
                    }
                }
            }
        }

        if self.integral.enabled && self.integral.dirty {
            if let Some(expr) = self
                .curves
                .get(self.integral.curve_index)
                .and_then(|c| c.explicit_compiled())
            {
                let params = resolve_params(expr);
                self.integral.riemann_value = riemann_expr_1d(
                    expr,
                    self.integral.a,
                    self.integral.b,
                    self.integral.n,
                    self.integral.method,
                    &params,
                );
                self.integral.exact_value =
                    integrate_expr_1d(expr, self.integral.a, self.integral.b, &params);
                self.integral.quads = build_riemann_quads(
                    expr,
                    self.integral.a,
                    self.integral.b,
                    self.integral.n,
                    self.integral.method,
                    &params,
                );
            } else {
                self.integral.quads.clear();
                self.integral.riemann_value = f64::NAN;
                self.integral.exact_value = f64::NAN;
            }
            self.integral.dirty = false;
        }
    }
}
