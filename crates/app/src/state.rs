//! Estado global de la aplicación 2D/3D, gestión de expresiones, sliders y caché con dirty flags.

use crate::lab3d::Lab3DState;
use math_core::{
    build_riemann_quads, compile, compile_equation, find_polyline_intersections, find_x_intercepts,
    integrate_expr_1d, refine_explicit_intersection, riemann_expr_1d, sample_function_2d,
    sample_implicit_2d, sample_implicit_3d, sample_parametric_2d, sample_surface_explicit,
    sample_surface_parametric, CompiledExpr, Point2D, RiemannMethod, RiemannQuad, SurfaceMesh, Var,
};
use renderer::{Camera2D, Camera3D, ColorMode3D};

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

/// Modo de visualización activo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewMode {
    Mode2D,
    Mode3D,
}

/// Pestaña activa del panel lateral izquierdo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PanelTab {
    Formulas,
    Calculus,
    Learn,
    View,
}

/// Subpestaña temática dentro de «Aprender».
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LearnCategory {
    Calculus,
    Topology,
    Odes,
    DiffGeo,
}

/// Tipo de curva 2D editable por el usuario.
pub enum CurveKind {
    Explicit {
        expr_text: String,
        is_implicit: bool,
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
    pub name: String,
    pub visible: bool,
    pub color: [u8; 3],
    pub kind: CurveKind,
    pub cached_segments: Vec<Vec<Point2D>>,
    pub cached_domain: (f64, f64),
    pub cached_domain_y: (f64, f64),
    pub dirty: bool,
}

fn compile_curve_2d(text: &str) -> (bool, Result<CompiledExpr, String>) {
    if let Some((lhs, rhs)) = text.split_once('=') {
        if lhs.trim().eq_ignore_ascii_case("y") && !rhs.contains('=') {
            if let Ok(expr) = compile(rhs) {
                if !expr.uses_var(Var::Y) {
                    return (false, Ok(expr));
                }
            }
        }
        return (true, compile_equation(text).map_err(|e| e.to_string()));
    }
    match compile(text) {
        Ok(expr) => {
            let is_imp = expr.uses_var(Var::Y);
            (is_imp, Ok(expr))
        }
        Err(e) => (false, Err(e.to_string())),
    }
}

impl CurveEntry {
    pub fn new_explicit(id: usize, expr_text: impl Into<String>, color: [u8; 3]) -> Self {
        let text = expr_text.into();
        let (is_implicit, compiled) = compile_curve_2d(&text);
        Self {
            id,
            name: format!("Curva {id}"),
            visible: true,
            color,
            kind: CurveKind::Explicit {
                expr_text: text,
                is_implicit,
                compiled,
            },
            cached_segments: Vec::new(),
            cached_domain: (f64::NAN, f64::NAN),
            cached_domain_y: (f64::NAN, f64::NAN),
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
            name: format!("Paramétrica {id}"),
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
            cached_domain_y: (f64::NAN, f64::NAN),
            dirty: true,
        }
    }

    pub fn recompile(&mut self) {
        match &mut self.kind {
            CurveKind::Explicit {
                expr_text,
                is_implicit,
                compiled,
            } => {
                let (imp, res) = compile_curve_2d(expr_text);
                *is_implicit = imp;
                *compiled = res;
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
        if !self.name.trim().is_empty() {
            return self.name.clone();
        }
        match &self.kind {
            CurveKind::Explicit {
                expr_text,
                is_implicit,
                ..
            } => {
                if *is_implicit {
                    format!("F{}: {expr_text}", self.id)
                } else {
                    format!("f{}(x) = {expr_text}", self.id)
                }
            }
            CurveKind::Parametric { x_text, y_text, .. } => {
                format!("C{}(t) = ({x_text}, {y_text})", self.id)
            }
        }
    }

    pub fn explicit_compiled(&self) -> Option<&CompiledExpr> {
        match &self.kind {
            CurveKind::Explicit {
                is_implicit: false,
                compiled: Ok(expr),
                ..
            } => Some(expr),
            _ => None,
        }
    }
}

/// Tipo de superficie 3D editable por el usuario.
pub enum SurfaceKind {
    Explicit {
        expr_text: String,
        is_implicit: bool,
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        z_min: f64,
        z_max: f64,
        resolution: usize,
        compiled: Result<CompiledExpr, String>,
    },
    Parametric {
        x_text: String,
        y_text: String,
        z_text: String,
        u_min: f64,
        u_max: f64,
        v_min: f64,
        v_max: f64,
        resolution: usize,
        compiled_x: Result<CompiledExpr, String>,
        compiled_y: Result<CompiledExpr, String>,
        compiled_z: Result<CompiledExpr, String>,
    },
}

fn compile_surface_3d(text: &str) -> (bool, Result<CompiledExpr, String>) {
    if let Some((lhs, rhs)) = text.split_once('=') {
        if lhs.trim().eq_ignore_ascii_case("z") && !rhs.contains('=') {
            if let Ok(expr) = compile(rhs) {
                if !expr.uses_var(Var::Z) {
                    return (false, Ok(expr));
                }
            }
        }
        return (true, compile_equation(text).map_err(|e| e.to_string()));
    }
    match compile(text) {
        Ok(expr) => {
            let is_imp = expr.uses_var(Var::Z);
            (is_imp, Ok(expr))
        }
        Err(e) => (false, Err(e.to_string())),
    }
}

/// Superficie 3D registrada con caché de malla y flag de recálculo.
pub struct SurfaceEntry {
    pub id: usize,
    pub name: String,
    pub visible: bool,
    pub color: [u8; 3],
    pub alpha: f32,
    pub kind: SurfaceKind,
    pub cached_mesh: SurfaceMesh,
    pub dirty: bool,
}

impl SurfaceEntry {
    pub fn new_explicit(id: usize, expr_text: impl Into<String>, color: [u8; 3]) -> Self {
        let text = expr_text.into();
        let (is_implicit, compiled) = compile_surface_3d(&text);
        Self {
            id,
            name: format!("Superficie {id}"),
            visible: true,
            color,
            alpha: 1.0,
            kind: SurfaceKind::Explicit {
                expr_text: text,
                is_implicit,
                x_min: -4.0,
                x_max: 4.0,
                y_min: -4.0,
                y_max: 4.0,
                z_min: -4.0,
                z_max: 4.0,
                resolution: if is_implicit { 34 } else { 64 },
                compiled,
            },
            cached_mesh: SurfaceMesh::default(),
            dirty: true,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_parametric(
        id: usize,
        x_text: impl Into<String>,
        y_text: impl Into<String>,
        z_text: impl Into<String>,
        u_min: f64,
        u_max: f64,
        v_min: f64,
        v_max: f64,
        color: [u8; 3],
    ) -> Self {
        let xt = x_text.into();
        let yt = y_text.into();
        let zt = z_text.into();
        let compiled_x = compile(&xt).map_err(|e| e.to_string());
        let compiled_y = compile(&yt).map_err(|e| e.to_string());
        let compiled_z = compile(&zt).map_err(|e| e.to_string());
        Self {
            id,
            name: format!("Paramétrica {id}"),
            visible: true,
            color,
            alpha: 1.0,
            kind: SurfaceKind::Parametric {
                x_text: xt,
                y_text: yt,
                z_text: zt,
                u_min,
                u_max,
                v_min,
                v_max,
                resolution: 56,
                compiled_x,
                compiled_y,
                compiled_z,
            },
            cached_mesh: SurfaceMesh::default(),
            dirty: true,
        }
    }

    pub fn recompile(&mut self) {
        match &mut self.kind {
            SurfaceKind::Explicit {
                expr_text,
                is_implicit,
                resolution,
                compiled,
                ..
            } => {
                let was_implicit = *is_implicit;
                let (imp, res) = compile_surface_3d(expr_text);
                *is_implicit = imp;
                *compiled = res;
                if imp && !was_implicit && *resolution > 40 {
                    *resolution = 34;
                }
            }
            SurfaceKind::Parametric {
                x_text,
                y_text,
                z_text,
                compiled_x,
                compiled_y,
                compiled_z,
                ..
            } => {
                *compiled_x = compile(x_text).map_err(|e| e.to_string());
                *compiled_y = compile(y_text).map_err(|e| e.to_string());
                *compiled_z = compile(z_text).map_err(|e| e.to_string());
            }
        }
        self.dirty = true;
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

/// Punto de intersección 2D detectado entre dos curvas visibles (o raíz con el eje X).
#[derive(Debug, Clone)]
pub struct Intersection2D {
    pub point: Point2D,
    pub label: String,
    pub is_root: bool,
}

/// Configuración y caché del detector de intersecciones 2D.
pub struct Intersections2DConfig {
    pub enabled: bool,
    pub show_labels: bool,
    pub show_roots: bool,
    pub points: Vec<Intersection2D>,
    pub dirty: bool,
}

impl Default for Intersections2DConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            show_labels: true,
            show_roots: false,
            points: Vec::new(),
            dirty: true,
        }
    }
}

/// Estado principal de GraphCalc (2D + 3D).
pub struct AppState {
    pub mode: ViewMode,
    pub panel_tab: PanelTab,
    pub learn_category: LearnCategory,
    pub camera_2d: Camera2D,
    pub camera_3d: Camera3D,
    pub color_mode_3d: ColorMode3D,
    pub curves: Vec<CurveEntry>,
    pub surfaces: Vec<SurfaceEntry>,
    pub gpu_surfaces_dirty: bool,
    pub sliders: Vec<ParamSlider>,
    pub integral: IntegralConfig,
    pub tangent: TangentConfig,
    pub intersections_2d: Intersections2DConfig,
    pub lab3d: Lab3DState,
    pub show_grid: bool,
    pub show_axes: bool,
    next_id: usize,
}

impl Default for AppState {
    fn default() -> Self {
        let mut state = Self {
            mode: ViewMode::Mode2D,
            panel_tab: PanelTab::Formulas,
            learn_category: LearnCategory::Calculus,
            camera_2d: Camera2D::default(),
            camera_3d: Camera3D::default(),
            color_mode_3d: ColorMode3D::HeightZ,
            curves: Vec::new(),
            surfaces: Vec::new(),
            gpu_surfaces_dirty: true,
            sliders: Vec::new(),
            integral: IntegralConfig::default(),
            tangent: TangentConfig::default(),
            intersections_2d: Intersections2DConfig::default(),
            lab3d: Lab3DState::default(),
            show_grid: true,
            show_axes: true,
            next_id: 1,
        };

        // Curvas 2D iniciales
        state.add_explicit_curve("a * sin(x) + 0.15 * x^2");
        if let Some(c) = state.curves.last_mut() {
            c.name = "Onda seno".to_string();
        }
        let mut parametric_2d = CurveEntry::new_parametric(
            state.next_id,
            "2 * cos(t)",
            "2 * sin(t)",
            0.0,
            std::f64::consts::TAU,
            PALETTE[1],
        );
        parametric_2d.name = "Círculo".to_string();
        parametric_2d.visible = false;
        state.next_id += 1;
        state.curves.push(parametric_2d);

        // Superficies 3D iniciales
        state.add_explicit_surface("2 * sin(sqrt(x^2 + y^2) * a) / (1 + 0.15 * (x^2 + y^2))");
        if let Some(s) = state.surfaces.last_mut() {
            s.name = "Onda radial".to_string();
        }
        let mut torus = SurfaceEntry::new_parametric(
            state.next_id,
            "(2.2 + 0.75 * cos(v)) * cos(u)",
            "(2.2 + 0.75 * cos(v)) * sin(u)",
            "0.75 * sin(v)",
            0.0,
            std::f64::consts::TAU,
            0.0,
            std::f64::consts::TAU,
            PALETTE[1],
        );
        torus.name = "Toro".to_string();
        torus.visible = false;
        state.next_id += 1;
        state.surfaces.push(torus);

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

    pub fn add_explicit_surface(&mut self, expr: &str) {
        let color = PALETTE[(self.next_id - 1) % PALETTE.len()];
        let entry = SurfaceEntry::new_explicit(self.next_id, expr, color);
        self.next_id += 1;
        self.surfaces.push(entry);
        self.gpu_surfaces_dirty = true;
        self.sync_sliders();
    }

    pub fn add_parametric_surface(&mut self, x_expr: &str, y_expr: &str, z_expr: &str) {
        let color = PALETTE[(self.next_id - 1) % PALETTE.len()];
        let entry = SurfaceEntry::new_parametric(
            self.next_id,
            x_expr,
            y_expr,
            z_expr,
            0.0,
            std::f64::consts::TAU,
            0.0,
            std::f64::consts::PI,
            color,
        );
        self.next_id += 1;
        self.surfaces.push(entry);
        self.gpu_surfaces_dirty = true;
        self.sync_sliders();
    }

    pub fn remove_surface(&mut self, index: usize) {
        if index < self.surfaces.len() {
            self.surfaces.remove(index);
            self.gpu_surfaces_dirty = true;
            self.sync_sliders();
        }
    }

    /// Marca todas las curvas 2D, superficies 3D y el cálculo de integral como sucios.
    pub fn mark_all_dirty(&mut self) {
        for c in &mut self.curves {
            c.dirty = true;
        }
        for s in &mut self.surfaces {
            s.dirty = true;
        }
        self.gpu_surfaces_dirty = true;
        self.integral.dirty = true;
        self.intersections_2d.dirty = true;
        self.lab3d.dirty = true;
    }

    /// Sincroniza la lista de sliders con los parámetros detectados en curvas 2D y superficies 3D.
    pub fn sync_sliders(&mut self) {
        let mut needed: Vec<String> = Vec::new();
        let mut push_params = |expr: &CompiledExpr| {
            for p in expr.params() {
                if !needed.contains(p) {
                    needed.push(p.clone());
                }
            }
        };

        for curve in &self.curves {
            match &curve.kind {
                CurveKind::Explicit {
                    compiled: Ok(expr), ..
                } => push_params(expr),
                CurveKind::Parametric {
                    compiled_x,
                    compiled_y,
                    ..
                } => {
                    if let Ok(ex) = compiled_x {
                        push_params(ex);
                    }
                    if let Ok(ey) = compiled_y {
                        push_params(ey);
                    }
                }
                _ => {}
            }
        }

        for surface in &self.surfaces {
            match &surface.kind {
                SurfaceKind::Explicit {
                    compiled: Ok(expr), ..
                } => push_params(expr),
                SurfaceKind::Parametric {
                    compiled_x,
                    compiled_y,
                    compiled_z,
                    ..
                } => {
                    if let Ok(ex) = compiled_x {
                        push_params(ex);
                    }
                    if let Ok(ey) = compiled_y {
                        push_params(ey);
                    }
                    if let Ok(ez) = compiled_z {
                        push_params(ez);
                    }
                }
                _ => {}
            }
        }

        self.sliders.retain(|s| needed.contains(&s.name));
        for name in needed {
            if !self.sliders.iter().any(|s| s.name == name) {
                self.sliders.push(ParamSlider::new(name));
            }
        }
    }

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

    /// Recalcula únicamente las curvas 2D sucias o cuyo dominio visible haya cambiado.
    pub fn update_caches_2d(
        &mut self,
        x_min: f64,
        x_max: f64,
        y_min: f64,
        y_max: f64,
        viewport_width_px: f64,
    ) {
        let y_span = (y_max - y_min).abs();
        let samples = ((viewport_width_px * 1.5) as usize).clamp(300, 2400);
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

        let mut any_curve_rebuilt = false;
        for curve in &mut self.curves {
            if !curve.visible {
                continue;
            }
            match &curve.kind {
                CurveKind::Explicit {
                    is_implicit,
                    compiled,
                    ..
                } => {
                    let domain_changed = (curve.cached_domain.0 - x_min).abs()
                        > (x_max - x_min) * 1e-4
                        || (curve.cached_domain.1 - x_max).abs() > (x_max - x_min) * 1e-4
                        || !curve.cached_domain.0.is_finite()
                        || (*is_implicit
                            && ((curve.cached_domain_y.0 - y_min).abs() > y_span * 1e-4
                                || (curve.cached_domain_y.1 - y_max).abs() > y_span * 1e-4
                                || !curve.cached_domain_y.0.is_finite()));

                    if curve.dirty || domain_changed {
                        if let Ok(expr) = compiled {
                            let params = resolve_params(expr);
                            if *is_implicit {
                                curve.cached_segments = sample_implicit_2d(
                                    expr, x_min, x_max, y_min, y_max, 140, 100, &params,
                                );
                            } else {
                                curve.cached_segments =
                                    sample_function_2d(expr, x_min, x_max, samples, y_span, &params);
                            }
                        } else {
                            curve.cached_segments.clear();
                        }
                        curve.cached_domain = (x_min, x_max);
                        curve.cached_domain_y = (y_min, y_max);
                        curve.dirty = false;
                        any_curve_rebuilt = true;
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
                        any_curve_rebuilt = true;
                    }
                }
            }
        }

        if self.intersections_2d.enabled && (self.intersections_2d.dirty || any_curve_rebuilt) {
            self.intersections_2d.points.clear();
            let dedup_tol = ((x_max - x_min).abs() * 0.008).clamp(1e-4, 0.05);
            let visible_indices: Vec<usize> = self
                .curves
                .iter()
                .enumerate()
                .filter(|(_, c)| c.visible && !c.cached_segments.is_empty())
                .map(|(i, _)| i)
                .collect();

            // Intersecciones entre cada par de curvas visibles
            for a_pos in 0..visible_indices.len() {
                for b_pos in (a_pos + 1)..visible_indices.len() {
                    let ia = visible_indices[a_pos];
                    let ib = visible_indices[b_pos];
                    let ca = &self.curves[ia];
                    let cb = &self.curves[ib];
                    let raw = find_polyline_intersections(
                        &ca.cached_segments,
                        &cb.cached_segments,
                        dedup_tol,
                    );
                    let pair_label = format!("{} y {}", ca.label(), cb.label());

                    let exp_a = ca.explicit_compiled();
                    let exp_b = cb.explicit_compiled();

                    for pt in raw {
                        let refined = if let (Some(fa), Some(fb)) = (exp_a, exp_b) {
                            let pa = resolve_params(fa);
                            let pb = resolve_params(fb);
                            refine_explicit_intersection(fa, fb, pt.x, &pa, &pb).unwrap_or(pt)
                        } else {
                            pt
                        };
                        self.intersections_2d.points.push(Intersection2D {
                            point: refined,
                            label: pair_label.clone(),
                            is_root: false,
                        });
                    }
                }
            }

            // Raíces opcionales (cortes con el eje X)
            if self.intersections_2d.show_roots {
                for &idx in &visible_indices {
                    let c = &self.curves[idx];
                    let roots = if let Some(expr) = c.explicit_compiled() {
                        let p = resolve_params(expr);
                        find_x_intercepts(&c.cached_segments, Some((expr, &p)), dedup_tol)
                    } else {
                        find_x_intercepts(&c.cached_segments, None, dedup_tol)
                    };
                    let lbl = format!("{} (eje X)", c.label());
                    for pt in roots {
                        self.intersections_2d.points.push(Intersection2D {
                            point: pt,
                            label: lbl.clone(),
                            is_root: true,
                        });
                    }
                }
            }

            self.intersections_2d.dirty = false;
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

    /// Recalcula únicamente las mallas 3D marcadas como sucias.
    pub fn update_caches_3d(&mut self) {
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

        let inter_needed = if self.lab3d.intersection.enabled {
            Some((
                self.lab3d.intersection.surface_a,
                self.lab3d.intersection.surface_b,
            ))
        } else {
            None
        };
        let vol_needed = if self.lab3d.volume.enabled {
            Some((
                self.lab3d.volume.surface_a,
                if self.lab3d.volume.between_two {
                    Some(self.lab3d.volume.surface_b)
                } else {
                    None
                },
            ))
        } else {
            None
        };

        let mut any_rebuilt = false;
        for (idx, surface) in self.surfaces.iter_mut().enumerate() {
            let needed_for_inter = inter_needed.is_some_and(|(a, b)| idx == a || idx == b);
            let needed_for_vol =
                vol_needed.is_some_and(|(a, b_opt)| idx == a || b_opt == Some(idx));
            if (!surface.visible && !needed_for_inter && !needed_for_vol) || !surface.dirty {
                continue;
            }
            match &surface.kind {
                SurfaceKind::Explicit {
                    is_implicit,
                    x_min,
                    x_max,
                    y_min,
                    y_max,
                    z_min,
                    z_max,
                    resolution,
                    compiled,
                    ..
                } => {
                    if let Ok(expr) = compiled {
                        let params = resolve_params(expr);
                        if *is_implicit {
                            surface.cached_mesh = sample_implicit_3d(
                                expr,
                                *x_min,
                                *x_max,
                                *y_min,
                                *y_max,
                                *z_min,
                                *z_max,
                                (*resolution).min(44),
                                &params,
                            );
                        } else {
                            surface.cached_mesh = sample_surface_explicit(
                                expr,
                                *x_min,
                                *x_max,
                                *y_min,
                                *y_max,
                                *resolution,
                                *resolution,
                                &params,
                            );
                        }
                    } else {
                        surface.cached_mesh = SurfaceMesh::default();
                    }
                }
                SurfaceKind::Parametric {
                    u_min,
                    u_max,
                    v_min,
                    v_max,
                    resolution,
                    compiled_x,
                    compiled_y,
                    compiled_z,
                    ..
                } => {
                    if let (Ok(ex), Ok(ey), Ok(ez)) = (compiled_x, compiled_y, compiled_z) {
                        let px = resolve_params(ex);
                        let py = resolve_params(ey);
                        let pz = resolve_params(ez);
                        surface.cached_mesh = sample_surface_parametric(
                            ex,
                            ey,
                            ez,
                            *u_min,
                            *u_max,
                            *v_min,
                            *v_max,
                            *resolution,
                            *resolution,
                            &px,
                            &py,
                            &pz,
                        );
                    } else {
                        surface.cached_mesh = SurfaceMesh::default();
                    }
                }
            }
            surface.dirty = false;
            any_rebuilt = true;
        }

        if any_rebuilt {
            self.gpu_surfaces_dirty = true;
            self.lab3d.dirty = true;
        }
        if self.lab3d.dirty {
            self.lab3d.recompute(&self.surfaces, &self.sliders);
            self.gpu_surfaces_dirty = true;
        }
    }
}
