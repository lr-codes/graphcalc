//! Laboratorio de cálculo multivariable 3D:
//! - Plano tangente, vector normal y gradiente ∇f
//! - Derivadas parciales con plano de corte y tangente
//! - Intersección de dos superficies (S1 ∩ S2), modo aislado e integral de línea con cortina
//! - Volumen e integral doble bajo una superficie o entre dos superficies

use crate::state::{AppState, ParamSlider, SurfaceEntry, SurfaceKind};
use crate::ui_panel::{interval_row, result_card};
use eframe::egui::{self, Color32, RichText};
use math_core::{
    build_curtain_from_segments, build_slice_plane_mesh, build_tangent_plane_general,
    build_tangent_plane_mesh, build_volume_block_explicit, build_volume_walls_mesh, compile,
    compute_mesh_volume_and_block, curve_3d_arc_length, line_integral_over_segments,
    sample_intersection_meshes, sample_slice_curve_3d, volume_between_surfaces,
    volume_under_surface, CompiledExpr, DualEnv, SurfaceMesh,
};
use renderer::{push_arrow_3d, OverlayLine};

pub struct Tangent3DConfig {
    pub enabled: bool,
    pub surface_idx: usize,
    pub x0: f64,
    pub y0: f64,
    pub z0_seed: f64,
    pub u0: f64,
    pub v0: f64,
    pub plane_size: f32,
    pub show_normal: bool,
    /// Vector de máxima subida sobre el plano tangente: `(fx, fy, fx^2 + fy^2)` desde `P0`.
    pub show_ascent_on_surface: bool,
    /// Proyección del gradiente `grad f = (fx, fy)` en el plano `z = 0`.
    pub show_gradient: bool,
    pub point: [f64; 3],
    pub normal: [f64; 3],
    pub grad_mag: f64,
    pub fx: f64,
    pub fy: f64,
    pub fz: f64,
}

impl Default for Tangent3DConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            surface_idx: 0,
            x0: 1.0,
            y0: 0.5,
            z0_seed: 1.0,
            u0: 0.8,
            v0: 0.8,
            plane_size: 1.4,
            show_normal: true,
            show_ascent_on_surface: true,
            show_gradient: true,
            point: [f64::NAN; 3],
            normal: [0.0, 0.0, 1.0],
            grad_mag: f64::NAN,
            fx: f64::NAN,
            fy: f64::NAN,
            fz: f64::NAN,
        }
    }
}

pub struct PartialSliceConfig {
    pub enabled: bool,
    pub surface_idx: usize,
    /// En explícita/implícita: `true` fija `y = slice_val` (∂/∂x), `false` fija `x = slice_val` (∂/∂y).
    /// En paramétrica r(u, v): `true` fija `v = slice_val` (curva en u, ∂r/∂u), `false` fija `u = slice_val` (curva en v, ∂r/∂v).
    pub fix_y: bool,
    pub slice_val: f64,
    pub point_val: f64,
    pub z_val: f64,
    pub partial_deriv: f64,
    /// Vector derivada parcial `∂r/∂u` o `∂r/∂v` para superficies paramétricas.
    pub partial_vec: [f64; 3],
    pub point_3d: [f64; 3],
}

impl Default for PartialSliceConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            surface_idx: 0,
            fix_y: true,
            slice_val: 0.5,
            point_val: 1.0,
            z_val: f64::NAN,
            partial_deriv: f64::NAN,
            partial_vec: [f64::NAN; 3],
            point_3d: [f64::NAN; 3],
        }
    }
}

pub struct IntersectionConfig {
    pub enabled: bool,
    pub surface_a: usize,
    pub surface_b: usize,
    /// Oculta las superficies originales para inspeccionar únicamente la curva de intersección.
    pub isolate_curve: bool,
    /// Vuelve semitransparentes las superficies para ver mejor la intersección.
    pub ghost_surfaces: bool,
    pub integrand_text: String,
    pub integrand_compiled: Result<CompiledExpr, String>,
    pub show_curtain: bool,
    pub segments: Vec<([f32; 3], [f32; 3])>,
    pub arc_length: f64,
    pub line_integral: f64,
}

impl Default for IntersectionConfig {
    fn default() -> Self {
        let integrand_text = "z".to_string();
        let integrand_compiled = compile(&integrand_text).map_err(|e| e.to_string());
        Self {
            enabled: false,
            surface_a: 0,
            surface_b: 1,
            isolate_curve: false,
            ghost_surfaces: true,
            integrand_text,
            integrand_compiled,
            show_curtain: false,
            segments: Vec::new(),
            arc_length: 0.0,
            line_integral: 0.0,
        }
    }
}

pub struct VolumeConfig {
    pub enabled: bool,
    pub between_two: bool,
    pub surface_a: usize,
    pub surface_b: usize,
    pub x_min: f64,
    pub x_max: f64,
    pub y_min: f64,
    pub y_max: f64,
    /// Renderizar el volumen como bloque 3D sólido/translúcido completo (tapas + paredes).
    pub show_block: bool,
    pub block_resolution: usize,
    pub block_color: [u8; 3],
    pub block_alpha: f32,
    pub isolate_block: bool,
    pub show_walls: bool,
    pub signed_value: f64,
    pub abs_value: f64,
}

impl Default for VolumeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            between_two: false,
            surface_a: 0,
            surface_b: 1,
            x_min: -2.0,
            x_max: 2.0,
            y_min: -2.0,
            y_max: 2.0,
            show_block: true,
            block_resolution: 72,
            block_color: [72, 200, 245],
            block_alpha: 0.72,
            isolate_block: false,
            show_walls: false,
            signed_value: f64::NAN,
            abs_value: f64::NAN,
        }
    }
}

/// Estado del laboratorio multivariable 3D con cachés de geometría overlay.
pub struct Lab3DState {
    pub tangent: Tangent3DConfig,
    pub slice: PartialSliceConfig,
    pub intersection: IntersectionConfig,
    pub volume: VolumeConfig,
    pub dirty: bool,
    /// Mallas translúcidas sólidas: `(malla, color_rgb, alpha)`.
    pub overlay_meshes: Vec<(SurfaceMesh, [f32; 3], f32)>,
    /// Segmentos y flechas 3D coloreadas.
    pub overlay_lines: Vec<OverlayLine>,
}

impl Default for Lab3DState {
    fn default() -> Self {
        Self {
            tangent: Tangent3DConfig::default(),
            slice: PartialSliceConfig::default(),
            intersection: IntersectionConfig::default(),
            volume: VolumeConfig::default(),
            dirty: true,
            overlay_meshes: Vec::new(),
            overlay_lines: Vec::new(),
        }
    }
}

fn resolve_params(expr: &CompiledExpr, sliders: &[ParamSlider]) -> Vec<f64> {
    expr.params()
        .iter()
        .map(|name| {
            sliders
                .iter()
                .find(|s| &s.name == name)
                .map(|s| s.value)
                .unwrap_or(1.0)
        })
        .collect()
}

fn explicit_surface_info(surface: &SurfaceEntry) -> Option<(&CompiledExpr, f64, f64, f64, f64)> {
    match &surface.kind {
        SurfaceKind::Explicit {
            is_implicit: false,
            x_min,
            x_max,
            y_min,
            y_max,
            compiled: Ok(expr),
            ..
        } => Some((expr, *x_min, *x_max, *y_min, *y_max)),
        _ => None,
    }
}

impl Lab3DState {
    /// Recalcula las geometrías y magnitudes numéricas del laboratorio 3D cuando `dirty == true`.
    pub fn recompute(&mut self, surfaces: &[SurfaceEntry], sliders: &[ParamSlider]) {
        if !self.dirty {
            return;
        }
        self.overlay_meshes.clear();
        self.overlay_lines.clear();

        // 1. Plano tangente, normal y gradiente ∇f (funciona con TODAS las superficies: explícita, implícita, paramétrica)
        if self.tangent.enabled {
            self.tangent.point = [f64::NAN; 3];
            self.tangent.grad_mag = f64::NAN;
            if let Some(surface) = surfaces.get(self.tangent.surface_idx) {
                match &surface.kind {
                    SurfaceKind::Explicit {
                        is_implicit: false,
                        compiled: Ok(expr),
                        ..
                    } => {
                        let params = resolve_params(expr, sliders);
                        let (z0, fx, fy) =
                            expr.gradient_2d(self.tangent.x0, self.tangent.y0, &params);
                        if z0.is_finite() && fx.is_finite() && fy.is_finite() {
                            let len = (fx * fx + fy * fy + 1.0).sqrt();
                            self.tangent.point = [self.tangent.x0, self.tangent.y0, z0];
                            self.tangent.normal = [-fx / len, -fy / len, 1.0 / len];
                            self.tangent.fx = fx;
                            self.tangent.fy = fy;
                            self.tangent.fz = 0.0;
                            self.tangent.grad_mag = (fx * fx + fy * fy).sqrt();

                            let p0 = [self.tangent.x0 as f32, self.tangent.y0 as f32, z0 as f32];
                            let plane = build_tangent_plane_mesh(
                                p0[0],
                                p0[1],
                                p0[2],
                                fx as f32,
                                fy as f32,
                                self.tangent.plane_size,
                            );
                            self.overlay_meshes.push((plane, [1.0, 0.82, 0.25], 0.45));

                            if self.tangent.show_normal {
                                let n_unit = glam::Vec3::new(
                                    self.tangent.normal[0] as f32,
                                    self.tangent.normal[1] as f32,
                                    self.tangent.normal[2] as f32,
                                ) * 1.4;
                                let tip = (glam::Vec3::from(p0) + n_unit).to_array();
                                push_arrow_3d(
                                    &mut self.overlay_lines,
                                    p0,
                                    tip,
                                    [1.0, 0.85, 0.25, 1.0],
                                );
                            }

                            if self.tangent.show_ascent_on_surface {
                                // Dirección de máxima subida pegada al plano tangente: (fx, fy, fx^2 + fy^2)
                                let ascent = glam::Vec3::new(
                                    fx as f32,
                                    fy as f32,
                                    (fx * fx + fy * fy) as f32,
                                );
                                if ascent.length() > 1e-5 {
                                    let vis = ascent.normalize_or_zero()
                                        * (ascent.length().clamp(0.7, 2.0));
                                    let tip = (glam::Vec3::from(p0) + vis).to_array();
                                    push_arrow_3d(
                                        &mut self.overlay_lines,
                                        p0,
                                        tip,
                                        [0.30, 0.95, 0.65, 1.0],
                                    );
                                }
                            }

                            if self.tangent.show_gradient {
                                let g_base = [p0[0], p0[1], 0.01];
                                let g_vec = glam::Vec3::new(fx as f32, fy as f32, 0.0);
                                let g_len = g_vec.length();
                                let g_vis = if g_len > 3.5 {
                                    g_vec / g_len * 3.5
                                } else {
                                    g_vec
                                };
                                let g_tip = [g_base[0] + g_vis.x, g_base[1] + g_vis.y, 0.01];
                                push_arrow_3d(
                                    &mut self.overlay_lines,
                                    g_base,
                                    g_tip,
                                    [0.98, 0.38, 0.62, 1.0],
                                );
                                self.overlay_lines.push(OverlayLine {
                                    a: [p0[0], p0[1], 0.0],
                                    b: p0,
                                    color: [0.98, 0.38, 0.62, 0.28],
                                });
                            }
                        }
                    }
                    SurfaceKind::Explicit {
                        is_implicit: true,
                        compiled: Ok(expr),
                        ..
                    } => {
                        let params = resolve_params(expr, sliders);
                        // Proyección de Newton-Raphson de (x0, y0, z0_seed) sobre la superficie F(x,y,z) = 0
                        let mut px = self.tangent.x0;
                        let mut py = self.tangent.y0;
                        let mut pz = self.tangent.z0_seed;
                        for _ in 0..8 {
                            let (val, fx, fy, fz) = expr.gradient_3d(px, py, pz, &params);
                            let g2 = fx * fx + fy * fy + fz * fz;
                            if !val.is_finite() || !g2.is_finite() || g2 < 1e-12 {
                                break;
                            }
                            let step = val / g2;
                            px -= step * fx;
                            py -= step * fy;
                            pz -= step * fz;
                            if val.abs() < 1e-8 {
                                break;
                            }
                        }
                        let (val, fx, fy, fz) = expr.gradient_3d(px, py, pz, &params);
                        let g_len = (fx * fx + fy * fy + fz * fz).sqrt();
                        if val.is_finite() && g_len.is_finite() && g_len > 1e-8 {
                            let n = [fx / g_len, fy / g_len, fz / g_len];
                            self.tangent.point = [px, py, pz];
                            self.tangent.normal = n;
                            self.tangent.fx = fx;
                            self.tangent.fy = fy;
                            self.tangent.fz = fz;
                            self.tangent.grad_mag = g_len;

                            let p0 = [px as f32, py as f32, pz as f32];
                            let nf = [n[0] as f32, n[1] as f32, n[2] as f32];
                            let plane =
                                build_tangent_plane_general(p0, nf, self.tangent.plane_size);
                            self.overlay_meshes.push((plane, [1.0, 0.82, 0.25], 0.45));

                            if self.tangent.show_normal {
                                let tip = (glam::Vec3::from(p0) + glam::Vec3::from(nf) * 1.4)
                                    .to_array();
                                push_arrow_3d(
                                    &mut self.overlay_lines,
                                    p0,
                                    tip,
                                    [1.0, 0.85, 0.25, 1.0],
                                );
                            }
                            if self.tangent.show_gradient {
                                let g_vec = glam::Vec3::new(fx as f32, fy as f32, fz as f32);
                                let g_vis = if g_vec.length() > 3.0 {
                                    g_vec.normalize_or_zero() * 3.0
                                } else {
                                    g_vec
                                };
                                let tip = (glam::Vec3::from(p0) + g_vis).to_array();
                                push_arrow_3d(
                                    &mut self.overlay_lines,
                                    p0,
                                    tip,
                                    [0.98, 0.38, 0.62, 1.0],
                                );
                            }
                        }
                    }
                    SurfaceKind::Parametric {
                        compiled_x: Ok(ex),
                        compiled_y: Ok(ey),
                        compiled_z: Ok(ez),
                        ..
                    } => {
                        let px = resolve_params(ex, sliders);
                        let py = resolve_params(ey, sliders);
                        let pz = resolve_params(ez, sliders);
                        let u0 = self.tangent.u0;
                        let v0 = self.tangent.v0;

                        let xu = ex.eval_dual(&DualEnv::du_uv(u0, v0).with_params(&px));
                        let yu = ey.eval_dual(&DualEnv::du_uv(u0, v0).with_params(&py));
                        let zu = ez.eval_dual(&DualEnv::du_uv(u0, v0).with_params(&pz));

                        let xv = ex.eval_dual(&DualEnv::dv_uv(u0, v0).with_params(&px));
                        let yv = ey.eval_dual(&DualEnv::dv_uv(u0, v0).with_params(&py));
                        let zv = ez.eval_dual(&DualEnv::dv_uv(u0, v0).with_params(&pz));

                        if xu.val.is_finite() && yu.val.is_finite() && zu.val.is_finite() {
                            let cx = yu.der * zv.der - zu.der * yv.der;
                            let cy = zu.der * xv.der - xu.der * zv.der;
                            let cz = xu.der * yv.der - yu.der * xv.der;
                            let area = (cx * cx + cy * cy + cz * cz).sqrt();

                            if area.is_finite() && area > 1e-8 {
                                let n = [cx / area, cy / area, cz / area];
                                self.tangent.point = [xu.val, yu.val, zu.val];
                                self.tangent.normal = n;
                                self.tangent.fx = cx;
                                self.tangent.fy = cy;
                                self.tangent.fz = cz;
                                self.tangent.grad_mag = area;

                                let p0 = [xu.val as f32, yu.val as f32, zu.val as f32];
                                let nf = [n[0] as f32, n[1] as f32, n[2] as f32];
                                let plane =
                                    build_tangent_plane_general(p0, nf, self.tangent.plane_size);
                                self.overlay_meshes.push((plane, [1.0, 0.82, 0.25], 0.45));

                                if self.tangent.show_normal {
                                    let tip =
                                        (glam::Vec3::from(p0) + glam::Vec3::from(nf) * 1.4)
                                            .to_array();
                                    push_arrow_3d(
                                        &mut self.overlay_lines,
                                        p0,
                                        tip,
                                        [1.0, 0.85, 0.25, 1.0],
                                    );
                                }
                                if self.tangent.show_gradient {
                                    // Vectores tangentes r_u y r_v en P0
                                    let ru = glam::Vec3::new(
                                        xu.der as f32,
                                        yu.der as f32,
                                        zu.der as f32,
                                    )
                                    .normalize_or_zero()
                                        * 1.3;
                                    let rv = glam::Vec3::new(
                                        xv.der as f32,
                                        yv.der as f32,
                                        zv.der as f32,
                                    )
                                    .normalize_or_zero()
                                        * 1.3;
                                    push_arrow_3d(
                                        &mut self.overlay_lines,
                                        p0,
                                        (glam::Vec3::from(p0) + ru).to_array(),
                                        [0.98, 0.38, 0.62, 1.0],
                                    );
                                    push_arrow_3d(
                                        &mut self.overlay_lines,
                                        p0,
                                        (glam::Vec3::from(p0) + rv).to_array(),
                                        [0.30, 0.90, 0.98, 1.0],
                                    );
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // 2. Derivadas parciales: funciona con TODAS las superficies (explícita, implícita y paramétrica)
        if self.slice.enabled {
            self.slice.z_val = f64::NAN;
            self.slice.partial_deriv = f64::NAN;
            self.slice.partial_vec = [f64::NAN; 3];
            self.slice.point_3d = [f64::NAN; 3];

            if let Some(surface) = surfaces.get(self.slice.surface_idx) {
                match &surface.kind {
                    SurfaceKind::Explicit {
                        is_implicit: false,
                        x_min,
                        x_max,
                        y_min,
                        y_max,
                        compiled: Ok(expr),
                        ..
                    } => {
                        let params = resolve_params(expr, sliders);
                        let (lo, hi) = if self.slice.fix_y {
                            (*x_min, *x_max)
                        } else {
                            (*y_min, *y_max)
                        };
                        let slice_plane = build_slice_plane_mesh(
                            self.slice.fix_y,
                            self.slice.slice_val as f32,
                            lo as f32,
                            hi as f32,
                            -3.5,
                            3.5,
                        );
                        self.overlay_meshes
                            .push((slice_plane, [0.35, 0.78, 0.98], 0.22));

                        let curve_segs = sample_slice_curve_3d(
                            expr,
                            self.slice.fix_y,
                            self.slice.slice_val,
                            lo,
                            hi,
                            140,
                            &params,
                        );
                        for (a, b) in curve_segs {
                            self.overlay_lines.push(OverlayLine {
                                a,
                                b,
                                color: [0.25, 0.95, 1.0, 1.0],
                            });
                        }

                        let (px, py) = if self.slice.fix_y {
                            (self.slice.point_val, self.slice.slice_val)
                        } else {
                            (self.slice.slice_val, self.slice.point_val)
                        };
                        let (z, fx, fy) = expr.gradient_2d(px, py, &params);
                        let slope = if self.slice.fix_y { fx } else { fy };
                        self.slice.z_val = z;
                        self.slice.partial_deriv = slope;
                        self.slice.point_3d = [px, py, z];

                        if z.is_finite() && slope.is_finite() {
                            let p0 = [px as f32, py as f32, z as f32];
                            let dir = if self.slice.fix_y {
                                glam::Vec3::new(1.0, 0.0, slope as f32)
                            } else {
                                glam::Vec3::new(0.0, 1.0, slope as f32)
                            }
                            .normalize_or_zero();
                            let a = (glam::Vec3::from(p0) - dir * 1.4).to_array();
                            let b = (glam::Vec3::from(p0) + dir * 1.6).to_array();
                            push_arrow_3d(&mut self.overlay_lines, a, b, [1.0, 0.62, 0.20, 1.0]);
                        }
                    }
                    SurfaceKind::Explicit {
                        is_implicit: true,
                        x_min,
                        x_max,
                        y_min,
                        y_max,
                        z_min,
                        z_max,
                        compiled: Ok(expr),
                        ..
                    } => {
                        let params = resolve_params(expr, sliders);
                        let (lo, hi) = if self.slice.fix_y {
                            (*x_min, *x_max)
                        } else {
                            (*y_min, *y_max)
                        };
                        let slice_plane = build_slice_plane_mesh(
                            self.slice.fix_y,
                            self.slice.slice_val as f32,
                            lo as f32,
                            hi as f32,
                            *z_min as f32,
                            *z_max as f32,
                        );
                        let cut_segs =
                            sample_intersection_meshes(&surface.cached_mesh, &slice_plane);
                        self.overlay_meshes
                            .push((slice_plane, [0.35, 0.78, 0.98], 0.22));
                        for &(a, b) in &cut_segs {
                            self.overlay_lines.push(OverlayLine {
                                a,
                                b,
                                color: [0.25, 0.95, 1.0, 1.0],
                            });
                        }

                        // Elegir el punto de corte más cercano a point_val en la curva de corte
                        if let Some(best) = cut_segs
                            .iter()
                            .map(|(a, b)| {
                                [
                                    0.5 * (a[0] + b[0]),
                                    0.5 * (a[1] + b[1]),
                                    0.5 * (a[2] + b[2]),
                                ]
                            })
                            .min_by(|p, q| {
                                let dp = if self.slice.fix_y {
                                    (p[0] as f64 - self.slice.point_val).abs()
                                } else {
                                    (p[1] as f64 - self.slice.point_val).abs()
                                };
                                let dq = if self.slice.fix_y {
                                    (q[0] as f64 - self.slice.point_val).abs()
                                } else {
                                    (q[1] as f64 - self.slice.point_val).abs()
                                };
                                dp.total_cmp(&dq)
                            })
                        {
                            let (_, fx, fy, fz) = expr.gradient_3d(
                                best[0] as f64,
                                best[1] as f64,
                                best[2] as f64,
                                &params,
                            );
                            self.slice.point_3d =
                                [best[0] as f64, best[1] as f64, best[2] as f64];
                            self.slice.z_val = best[2] as f64;
                            if fz.abs() > 1e-8 && fx.is_finite() && fy.is_finite() && fz.is_finite()
                            {
                                let slope = if self.slice.fix_y { -fx / fz } else { -fy / fz };
                                self.slice.partial_deriv = slope;
                                let dir = if self.slice.fix_y {
                                    glam::Vec3::new(1.0, 0.0, slope as f32)
                                } else {
                                    glam::Vec3::new(0.0, 1.0, slope as f32)
                                }
                                .normalize_or_zero();
                                let a = (glam::Vec3::from(best) - dir * 1.4).to_array();
                                let b = (glam::Vec3::from(best) + dir * 1.6).to_array();
                                push_arrow_3d(
                                    &mut self.overlay_lines,
                                    a,
                                    b,
                                    [1.0, 0.62, 0.20, 1.0],
                                );
                            }
                        }
                    }
                    SurfaceKind::Parametric {
                        u_min,
                        u_max,
                        v_min,
                        v_max,
                        compiled_x: Ok(ex),
                        compiled_y: Ok(ey),
                        compiled_z: Ok(ez),
                        ..
                    } => {
                        // Curva coordenada sobre r(u, v):
                        // fix_y == true => fijar v = slice_val, variar u (curva u y vector ∂r/∂u)
                        // fix_y == false => fijar u = slice_val, variar v (curva v y vector ∂r/∂v)
                        let px = resolve_params(ex, sliders);
                        let py = resolve_params(ey, sliders);
                        let pz = resolve_params(ez, sliders);

                        let (lo, hi) = if self.slice.fix_y {
                            (*u_min, *u_max)
                        } else {
                            (*v_min, *v_max)
                        };
                        let samples = 140usize;
                        let step = (hi - lo) / ((samples - 1) as f64);
                        let mut prev: Option<[f32; 3]> = None;

                        for i in 0..samples {
                            let t = lo + (i as f64) * step;
                            let (u, v) = if self.slice.fix_y {
                                (t, self.slice.slice_val)
                            } else {
                                (self.slice.slice_val, t)
                            };
                            let env_x = math_core::EvalEnv::uv(u, v).with_params(&px);
                            let env_y = math_core::EvalEnv::uv(u, v).with_params(&py);
                            let env_z = math_core::EvalEnv::uv(u, v).with_params(&pz);
                            let x = ex.eval(&env_x);
                            let y = ey.eval(&env_y);
                            let z = ez.eval(&env_z);
                            if x.is_finite() && y.is_finite() && z.is_finite() {
                                let p = [x as f32, y as f32, z as f32];
                                if let Some(a) = prev {
                                    self.overlay_lines.push(OverlayLine {
                                        a,
                                        b: p,
                                        color: [0.25, 0.95, 1.0, 1.0],
                                    });
                                }
                                prev = Some(p);
                            } else {
                                prev = None;
                            }
                        }

                        // Vector derivada parcial exacta en (u0, v0)
                        let (u0, v0) = if self.slice.fix_y {
                            (self.slice.point_val, self.slice.slice_val)
                        } else {
                            (self.slice.slice_val, self.slice.point_val)
                        };
                        let (dx, dy, dz) = if self.slice.fix_y {
                            (
                                ex.eval_dual(&DualEnv::du_uv(u0, v0).with_params(&px)),
                                ey.eval_dual(&DualEnv::du_uv(u0, v0).with_params(&py)),
                                ez.eval_dual(&DualEnv::du_uv(u0, v0).with_params(&pz)),
                            )
                        } else {
                            (
                                ex.eval_dual(&DualEnv::dv_uv(u0, v0).with_params(&px)),
                                ey.eval_dual(&DualEnv::dv_uv(u0, v0).with_params(&py)),
                                ez.eval_dual(&DualEnv::dv_uv(u0, v0).with_params(&pz)),
                            )
                        };

                        if dx.val.is_finite() && dy.val.is_finite() && dz.val.is_finite() {
                            let mag = (dx.der * dx.der + dy.der * dy.der + dz.der * dz.der).sqrt();
                            self.slice.point_3d = [dx.val, dy.val, dz.val];
                            self.slice.z_val = dz.val;
                            self.slice.partial_vec = [dx.der, dy.der, dz.der];
                            self.slice.partial_deriv = mag;

                            let p0 = [dx.val as f32, dy.val as f32, dz.val as f32];
                            let v_raw = glam::Vec3::new(dx.der as f32, dy.der as f32, dz.der as f32);
                            let v_vis = if v_raw.length() > 2.2 {
                                v_raw.normalize_or_zero() * 2.2
                            } else if v_raw.length() < 0.6 && v_raw.length() > 1e-6 {
                                v_raw.normalize_or_zero() * 1.2
                            } else {
                                v_raw
                            };
                            let tip = (glam::Vec3::from(p0) + v_vis).to_array();
                            push_arrow_3d(&mut self.overlay_lines, p0, tip, [1.0, 0.62, 0.20, 1.0]);
                        }
                    }
                    _ => {}
                }
            }
        }

        // 3. Intersección de dos superficies (S1 ∩ S2) + integral de línea + cortina
        if self.intersection.enabled
            && self.intersection.surface_a != self.intersection.surface_b
            && self.intersection.surface_a < surfaces.len()
            && self.intersection.surface_b < surfaces.len()
        {
            let m1 = &surfaces[self.intersection.surface_a].cached_mesh;
            let m2 = &surfaces[self.intersection.surface_b].cached_mesh;
            let segs = sample_intersection_meshes(m1, m2);
            self.intersection.arc_length = curve_3d_arc_length(&segs);

            if let Ok(integrand) = &self.intersection.integrand_compiled {
                let iparams = resolve_params(integrand, sliders);
                self.intersection.line_integral =
                    line_integral_over_segments(&segs, integrand, &iparams);

                if self.intersection.show_curtain && !segs.is_empty() {
                    let (pos_m, neg_m) =
                        build_curtain_from_segments(&segs, Some((integrand, &iparams)));
                    if !pos_m.indices.is_empty() {
                        self.overlay_meshes.push((pos_m, [0.25, 0.82, 0.96], 0.55));
                    }
                    if !neg_m.indices.is_empty() {
                        self.overlay_meshes.push((neg_m, [0.98, 0.42, 0.32], 0.55));
                    }
                }
            } else {
                self.intersection.line_integral = f64::NAN;
            }

            for &(a, b) in &segs {
                self.overlay_lines.push(OverlayLine {
                    a,
                    b,
                    color: [1.0, 0.90, 0.18, 1.0],
                });
            }
            self.intersection.segments = segs;
        } else {
            self.intersection.segments.clear();
            self.intersection.arc_length = 0.0;
            self.intersection.line_integral = 0.0;
        }

        // 4. Volumen bajo/interior de una superficie o entre dos superficies (funciona con TODAS las superficies)
        if self.volume.enabled && self.volume.surface_a < surfaces.len() {
            let s1 = &surfaces[self.volume.surface_a];
            let exp1 = explicit_surface_info(s1);
            let b_res = self.volume.block_resolution;
            let b_col = [
                self.volume.block_color[0] as f32 / 255.0,
                self.volume.block_color[1] as f32 / 255.0,
                self.volume.block_color[2] as f32 / 255.0,
            ];

            if self.volume.between_two && self.volume.surface_b < surfaces.len() {
                let s2 = &surfaces[self.volume.surface_b];
                let exp2 = explicit_surface_info(s2);

                if let (Some((f1, _, _, _, _)), Some((f2, _, _, _, _))) = (exp1, exp2) {
                    let p1 = resolve_params(f1, sliders);
                    let p2 = resolve_params(f2, sliders);
                    let (signed, abs_v) = volume_between_surfaces(
                        f1,
                        f2,
                        self.volume.x_min,
                        self.volume.x_max,
                        self.volume.y_min,
                        self.volume.y_max,
                        &p1,
                        &p2,
                    );
                    self.volume.signed_value = signed;
                    self.volume.abs_value = abs_v;
                    if self.volume.show_block {
                        let block = build_volume_block_explicit(
                            f1,
                            Some((f2, &p2)),
                            self.volume.x_min,
                            self.volume.x_max,
                            self.volume.y_min,
                            self.volume.y_max,
                            b_res,
                            &p1,
                        );
                        self.overlay_meshes
                            .push((block, b_col, self.volume.block_alpha));
                    } else if self.volume.show_walls {
                        let walls = build_volume_walls_mesh(
                            f1,
                            Some((f2, &p2)),
                            self.volume.x_min,
                            self.volume.x_max,
                            self.volume.y_min,
                            self.volume.y_max,
                            b_res,
                            &p1,
                        );
                        self.overlay_meshes.push((walls, b_col, 0.35));
                    }
                } else {
                    let (signed, abs_v, block) = compute_mesh_volume_and_block(
                        &s1.cached_mesh,
                        Some(&s2.cached_mesh),
                        self.volume.x_min,
                        self.volume.x_max,
                        self.volume.y_min,
                        self.volume.y_max,
                        b_res,
                    );
                    self.volume.signed_value = signed;
                    self.volume.abs_value = abs_v;
                    if (self.volume.show_block || self.volume.show_walls) && !block.indices.is_empty()
                    {
                        self.overlay_meshes
                            .push((block, b_col, self.volume.block_alpha));
                    }
                }
            } else if !self.volume.between_two {
                if let Some((f1, _, _, _, _)) = exp1 {
                    let p1 = resolve_params(f1, sliders);
                    let (signed, abs_v) = volume_under_surface(
                        f1,
                        self.volume.x_min,
                        self.volume.x_max,
                        self.volume.y_min,
                        self.volume.y_max,
                        &p1,
                    );
                    self.volume.signed_value = signed;
                    self.volume.abs_value = abs_v;
                    if self.volume.show_block {
                        let block = build_volume_block_explicit(
                            f1,
                            None,
                            self.volume.x_min,
                            self.volume.x_max,
                            self.volume.y_min,
                            self.volume.y_max,
                            b_res,
                            &p1,
                        );
                        self.overlay_meshes
                            .push((block, b_col, self.volume.block_alpha));
                    } else if self.volume.show_walls {
                        let walls = build_volume_walls_mesh(
                            f1,
                            None,
                            self.volume.x_min,
                            self.volume.x_max,
                            self.volume.y_min,
                            self.volume.y_max,
                            b_res,
                            &p1,
                        );
                        self.overlay_meshes.push((walls, b_col, 0.32));
                    }
                } else {
                    let (signed, abs_v, block) = compute_mesh_volume_and_block(
                        &s1.cached_mesh,
                        None,
                        self.volume.x_min,
                        self.volume.x_max,
                        self.volume.y_min,
                        self.volume.y_max,
                        b_res,
                    );
                    self.volume.signed_value = signed;
                    self.volume.abs_value = abs_v;
                    if (self.volume.show_block || self.volume.show_walls) && !block.indices.is_empty()
                    {
                        self.overlay_meshes
                            .push((block, b_col, self.volume.block_alpha));
                    }
                }
            }
        }

        self.dirty = false;
    }
}

fn surface_label(s: &SurfaceEntry) -> String {
    if !s.name.trim().is_empty() {
        return s.name.clone();
    }
    match &s.kind {
        SurfaceKind::Explicit {
            expr_text,
            is_implicit: true,
            ..
        } => format!("F{}: {expr_text}", s.id),
        SurfaceKind::Explicit {
            expr_text,
            is_implicit: false,
            ..
        } => format!("S{}: z = {expr_text}", s.id),
        SurfaceKind::Parametric { .. } => format!("r{}(u, v)", s.id),
    }
}

/// Dibuja las secciones interactivas del Laboratorio de Cálculo Multivariable en el panel lateral.
pub fn show_lab3d_panel(ui: &mut egui::Ui, state: &mut AppState) {
    let mut lab_dirty = false;
    let mut gpu_dirty = false;

    let all_surfaces: Vec<(usize, String)> = state
        .surfaces
        .iter()
        .enumerate()
        .map(|(i, s)| (i, surface_label(s)))
        .collect();

    // --- 1. Intersección S1 y S2 e integral de línea ---
    egui::CollapsingHeader::new(RichText::new("Intersección (S₁ y S₂) e integral").strong())
        .default_open(false)
        .show(ui, |ui| {
            if ui
                .checkbox(&mut state.lab3d.intersection.enabled, "Calcular intersección")
                .changed()
            {
                lab_dirty = true;
                gpu_dirty = true;
            }
            if !state.lab3d.intersection.enabled {
                return;
            }
            if all_surfaces.len() < 2 {
                ui.label(RichText::new("Añade al menos 2 superficies 3D.").weak());
                return;
            }

            if state.lab3d.intersection.surface_a >= all_surfaces.len() {
                state.lab3d.intersection.surface_a = 0;
            }
            if state.lab3d.intersection.surface_b >= all_surfaces.len() {
                state.lab3d.intersection.surface_b = 1;
            }

            ui.horizontal(|ui| {
                ui.label("S₁:");
                let lbl_a = all_surfaces[state.lab3d.intersection.surface_a].1.as_str();
                egui::ComboBox::from_id_salt("inter_s1")
                    .selected_text(lbl_a)
                    .width(ui.available_width())
                    .show_ui(ui, |ui| {
                        for (i, lbl) in &all_surfaces {
                            if ui
                                .selectable_value(&mut state.lab3d.intersection.surface_a, *i, lbl)
                                .changed()
                            {
                                lab_dirty = true;
                                gpu_dirty = true;
                            }
                        }
                    });
            });

            ui.horizontal(|ui| {
                ui.label("S₂:");
                let lbl_b = all_surfaces[state.lab3d.intersection.surface_b].1.as_str();
                egui::ComboBox::from_id_salt("inter_s2")
                    .selected_text(lbl_b)
                    .width(ui.available_width())
                    .show_ui(ui, |ui| {
                        for (i, lbl) in &all_surfaces {
                            if ui
                                .selectable_value(&mut state.lab3d.intersection.surface_b, *i, lbl)
                                .changed()
                            {
                                lab_dirty = true;
                                gpu_dirty = true;
                            }
                        }
                    });
            });

            if ui
                .checkbox(
                    &mut state.lab3d.intersection.isolate_curve,
                    "Ver solo intersección",
                )
                .changed()
            {
                gpu_dirty = true;
            }
            if !state.lab3d.intersection.isolate_curve
                && ui
                    .checkbox(
                        &mut state.lab3d.intersection.ghost_surfaces,
                        "Superficies semitransparentes",
                    )
                    .changed()
            {
                gpu_dirty = true;
            }

            ui.horizontal(|ui| {
                ui.label(RichText::new("g(x,y,z)=").monospace().small());
                if ui
                    .add(
                        egui::TextEdit::singleline(&mut state.lab3d.intersection.integrand_text)
                            .desired_width(f32::INFINITY)
                            .font(egui::TextStyle::Monospace),
                    )
                    .changed()
                {
                    state.lab3d.intersection.integrand_compiled =
                        compile(&state.lab3d.intersection.integrand_text)
                            .map_err(|e| e.to_string());
                    lab_dirty = true;
                    gpu_dirty = true;
                }
            });
            if let Err(err) = &state.lab3d.intersection.integrand_compiled {
                ui.label(
                    RichText::new(err)
                        .small()
                        .color(Color32::from_rgb(255, 110, 110)),
                );
            }

            if ui
                .checkbox(
                    &mut state.lab3d.intersection.show_curtain,
                    "Mostrar cortina de integral",
                )
                .changed()
            {
                lab_dirty = true;
                gpu_dirty = true;
            }

            let mut rows = vec![
                (
                    "Longitud de arco ∫ ds",
                    format!("{:.5}", state.lab3d.intersection.arc_length),
                    Color32::from_rgb(255, 213, 79),
                ),
            ];
            if state.lab3d.intersection.line_integral.is_finite() {
                rows.push((
                    "Integral de línea ∫ g ds",
                    format!("{:.5}", state.lab3d.intersection.line_integral),
                    Color32::from_rgb(79, 195, 247),
                ));
            }
            rows.push((
                "Segmentos extraídos",
                format!("{}", state.lab3d.intersection.segments.len()),
                Color32::from_rgb(148, 163, 184),
            ));
            result_card(ui, "RESULTADO INTERSECCIÓN", &rows);
        });

    ui.add_space(6.0);

    // --- 2. Plano tangente, normal y gradiente (TODAS las superficies) ---
    egui::CollapsingHeader::new(RichText::new("Plano tangente y gradiente").strong())
        .default_open(false)
        .show(ui, |ui| {
            if ui
                .checkbox(&mut state.lab3d.tangent.enabled, "Mostrar plano tangente")
                .changed()
            {
                lab_dirty = true;
                gpu_dirty = true;
            }
            if !state.lab3d.tangent.enabled {
                return;
            }
            if all_surfaces.is_empty() {
                ui.label(RichText::new("Añade una superficie 3D.").weak());
                return;
            }
            if state.lab3d.tangent.surface_idx >= all_surfaces.len() {
                state.lab3d.tangent.surface_idx = 0;
                lab_dirty = true;
            }

            let sel = all_surfaces[state.lab3d.tangent.surface_idx].1.as_str();
            egui::ComboBox::from_id_salt("tan3d_surface")
                .selected_text(sel)
                .width(ui.available_width())
                .show_ui(ui, |ui| {
                    for (i, lbl) in &all_surfaces {
                        if ui
                            .selectable_value(&mut state.lab3d.tangent.surface_idx, *i, lbl)
                            .changed()
                        {
                            lab_dirty = true;
                            gpu_dirty = true;
                        }
                    }
                });

            // Sliders adaptados al tipo de superficie seleccionada
            let kind_info = state.surfaces.get(state.lab3d.tangent.surface_idx).map(|s| {
                match &s.kind {
                    SurfaceKind::Explicit {
                        is_implicit: false,
                        x_min,
                        x_max,
                        y_min,
                        y_max,
                        ..
                    } => (0u8, *x_min, *x_max, *y_min, *y_max, -4.0, 4.0),
                    SurfaceKind::Explicit {
                        is_implicit: true,
                        x_min,
                        x_max,
                        y_min,
                        y_max,
                        z_min,
                        z_max,
                        ..
                    } => (1u8, *x_min, *x_max, *y_min, *y_max, *z_min, *z_max),
                    SurfaceKind::Parametric {
                        u_min,
                        u_max,
                        v_min,
                        v_max,
                        ..
                    } => (2u8, *u_min, *u_max, *v_min, *v_max, 0.0, 0.0),
                }
            });

            if let Some((kind_tag, a0, a1, b0, b1, c0, c1)) = kind_info {
                match kind_tag {
                    0 => {
                        if ui
                            .add(egui::Slider::new(&mut state.lab3d.tangent.x0, a0..=a1).text("x₀"))
                            .changed()
                        {
                            lab_dirty = true;
                            gpu_dirty = true;
                        }
                        if ui
                            .add(egui::Slider::new(&mut state.lab3d.tangent.y0, b0..=b1).text("y₀"))
                            .changed()
                        {
                            lab_dirty = true;
                            gpu_dirty = true;
                        }
                    }
                    1 => {
                        ui.label(
                            RichText::new("Punto guía (se proyecta automáticamente a F=0):")
                                .small()
                                .weak(),
                        );
                        if ui
                            .add(egui::Slider::new(&mut state.lab3d.tangent.x0, a0..=a1).text("x₀"))
                            .changed()
                        {
                            lab_dirty = true;
                            gpu_dirty = true;
                        }
                        if ui
                            .add(egui::Slider::new(&mut state.lab3d.tangent.y0, b0..=b1).text("y₀"))
                            .changed()
                        {
                            lab_dirty = true;
                            gpu_dirty = true;
                        }
                        if ui
                            .add(
                                egui::Slider::new(&mut state.lab3d.tangent.z0_seed, c0..=c1)
                                    .text("z₀"),
                            )
                            .changed()
                        {
                            lab_dirty = true;
                            gpu_dirty = true;
                        }
                    }
                    _ => {
                        if ui
                            .add(egui::Slider::new(&mut state.lab3d.tangent.u0, a0..=a1).text("u₀"))
                            .changed()
                        {
                            lab_dirty = true;
                            gpu_dirty = true;
                        }
                        if ui
                            .add(egui::Slider::new(&mut state.lab3d.tangent.v0, b0..=b1).text("v₀"))
                            .changed()
                        {
                            lab_dirty = true;
                            gpu_dirty = true;
                        }
                    }
                }

                if ui
                    .add(
                        egui::Slider::new(&mut state.lab3d.tangent.plane_size, 0.4..=3.5)
                            .text("Tamaño"),
                    )
                    .changed()
                {
                    lab_dirty = true;
                    gpu_dirty = true;
                }
                if ui
                    .checkbox(&mut state.lab3d.tangent.show_normal, "Flecha normal n")
                    .changed()
                {
                    lab_dirty = true;
                    gpu_dirty = true;
                }
                if kind_tag == 0
                    && ui
                        .checkbox(
                            &mut state.lab3d.tangent.show_ascent_on_surface,
                            "Máxima subida sobre superficie (verde)",
                        )
                        .changed()
                {
                    lab_dirty = true;
                    gpu_dirty = true;
                }
                let grad_lbl = match kind_tag {
                    0 => "Gradiente grad(f) en plano z=0 (rosa)",
                    1 => "Gradiente 3D grad(F) en P₀ (rosa)",
                    _ => "Vectores tangentes r_u y r_v",
                };
                if ui
                    .checkbox(&mut state.lab3d.tangent.show_gradient, grad_lbl)
                    .changed()
                {
                    lab_dirty = true;
                    gpu_dirty = true;
                }

                if state.lab3d.tangent.point[0].is_finite() {
                    let p = state.lab3d.tangent.point;
                    let n = state.lab3d.tangent.normal;
                    let third = if kind_tag == 0 {
                        (
                            "|grad(f)|",
                            format!("{:.5}", state.lab3d.tangent.grad_mag),
                            Color32::from_rgb(240, 98, 146),
                        )
                    } else if kind_tag == 1 {
                        (
                            "grad(F)",
                            format!(
                                "({:.2}, {:.2}, {:.2})",
                                state.lab3d.tangent.fx,
                                state.lab3d.tangent.fy,
                                state.lab3d.tangent.fz
                            ),
                            Color32::from_rgb(240, 98, 146),
                        )
                    } else {
                        (
                            "|r_u × r_v|",
                            format!("{:.5}", state.lab3d.tangent.grad_mag),
                            Color32::from_rgb(240, 98, 146),
                        )
                    };
                    result_card(
                        ui,
                        "TANGENCIA Y GRADIENTE",
                        &[
                            (
                                "Punto P₀",
                                format!("({:.3}, {:.3}, {:.3})", p[0], p[1], p[2]),
                                Color32::from_rgb(79, 195, 247),
                            ),
                            (
                                "Normal n",
                                format!("({:.3}, {:.3}, {:.3})", n[0], n[1], n[2]),
                                Color32::from_rgb(255, 213, 79),
                            ),
                            third,
                        ],
                    );
                }
            }
        });

    ui.add_space(6.0);

    // --- 3. Derivadas parciales (TODAS las superficies: explícita, implícita y paramétrica) ---
    egui::CollapsingHeader::new(RichText::new("Derivadas parciales (corte / curva)").strong())
        .default_open(false)
        .show(ui, |ui| {
            if ui
                .checkbox(&mut state.lab3d.slice.enabled, "Mostrar derivada parcial")
                .changed()
            {
                lab_dirty = true;
                gpu_dirty = true;
            }
            if !state.lab3d.slice.enabled {
                return;
            }
            if all_surfaces.is_empty() {
                ui.label(RichText::new("Añade una superficie 3D.").weak());
                return;
            }
            if state.lab3d.slice.surface_idx >= all_surfaces.len() {
                state.lab3d.slice.surface_idx = 0;
                lab_dirty = true;
            }

            let sel = all_surfaces[state.lab3d.slice.surface_idx].1.as_str();
            egui::ComboBox::from_id_salt("slice_surface")
                .selected_text(sel)
                .width(ui.available_width())
                .show_ui(ui, |ui| {
                    for (i, lbl) in &all_surfaces {
                        if ui
                            .selectable_value(&mut state.lab3d.slice.surface_idx, *i, lbl)
                            .changed()
                        {
                            lab_dirty = true;
                            gpu_dirty = true;
                        }
                    }
                });

            let surface_bounds = state.surfaces.get(state.lab3d.slice.surface_idx).map(|s| {
                match &s.kind {
                    SurfaceKind::Explicit {
                        x_min,
                        x_max,
                        y_min,
                        y_max,
                        ..
                    } => (false, *x_min, *x_max, *y_min, *y_max),
                    SurfaceKind::Parametric {
                        u_min,
                        u_max,
                        v_min,
                        v_max,
                        ..
                    } => (true, *u_min, *u_max, *v_min, *v_max),
                }
            });

            if let Some((is_param, a0, a1, b0, b1)) = surface_bounds {
                let (opt_a, opt_b) = if is_param {
                    ("v = v₀ (∂r/∂u)", "u = u₀ (∂r/∂v)")
                } else {
                    ("y = y₀ (∂z/∂x)", "x = x₀ (∂z/∂y)")
                };
                ui.horizontal(|ui| {
                    if ui
                        .selectable_value(&mut state.lab3d.slice.fix_y, true, opt_a)
                        .changed()
                    {
                        lab_dirty = true;
                        gpu_dirty = true;
                    }
                    if ui
                        .selectable_value(&mut state.lab3d.slice.fix_y, false, opt_b)
                        .changed()
                    {
                        lab_dirty = true;
                        gpu_dirty = true;
                    }
                });

                let (plane_lbl, pt_lbl, slice_range, pt_range) = if is_param {
                    if state.lab3d.slice.fix_y {
                        ("v₀", "u₀", b0..=b1, a0..=a1)
                    } else {
                        ("u₀", "v₀", a0..=a1, b0..=b1)
                    }
                } else if state.lab3d.slice.fix_y {
                    ("y₀", "x₀", b0..=b1, a0..=a1)
                } else {
                    ("x₀", "y₀", a0..=a1, b0..=b1)
                };

                if ui
                    .add(egui::Slider::new(&mut state.lab3d.slice.slice_val, slice_range).text(plane_lbl))
                    .changed()
                {
                    lab_dirty = true;
                    gpu_dirty = true;
                }
                if ui
                    .add(egui::Slider::new(&mut state.lab3d.slice.point_val, pt_range).text(pt_lbl))
                    .changed()
                {
                    lab_dirty = true;
                    gpu_dirty = true;
                }

                if is_param && state.lab3d.slice.partial_vec[0].is_finite() {
                    let sym = if state.lab3d.slice.fix_y { "∂r/∂u" } else { "∂r/∂v" };
                    let v = state.lab3d.slice.partial_vec;
                    let p = state.lab3d.slice.point_3d;
                    result_card(
                        ui,
                        "DERIVADA PARCIAL PARAMÉTRICA",
                        &[
                            (
                                "Punto r(u₀,v₀)",
                                format!("({:.3}, {:.3}, {:.3})", p[0], p[1], p[2]),
                                Color32::from_rgb(79, 195, 247),
                            ),
                            (
                                sym,
                                format!("({:.3}, {:.3}, {:.3})", v[0], v[1], v[2]),
                                Color32::from_rgb(255, 167, 38),
                            ),
                            (
                                &format!("|{sym}|"),
                                format!("{:.5}", state.lab3d.slice.partial_deriv),
                                Color32::from_rgb(129, 230, 165),
                            ),
                        ],
                    );
                } else if state.lab3d.slice.partial_deriv.is_finite() {
                    let sym = if state.lab3d.slice.fix_y { "∂z/∂x" } else { "∂z/∂y" };
                    result_card(
                        ui,
                        "DERIVADA PARCIAL",
                        &[
                            (
                                "Altura z",
                                format!("{:.5}", state.lab3d.slice.z_val),
                                Color32::from_rgb(79, 195, 247),
                            ),
                            (
                                sym,
                                format!("{:.5}", state.lab3d.slice.partial_deriv),
                                Color32::from_rgb(255, 167, 38),
                            ),
                        ],
                    );
                }
            }
        });

    ui.add_space(6.0);

    // --- 4. Volumen e integral doble (bajo/interior o entre CUALQUIER par de superficies) ---
    egui::CollapsingHeader::new(RichText::new("Volumen e integral doble").strong())
        .default_open(false)
        .show(ui, |ui| {
            if ui
                .checkbox(&mut state.lab3d.volume.enabled, "Calcular volumen")
                .changed()
            {
                lab_dirty = true;
                gpu_dirty = true;
            }
            if !state.lab3d.volume.enabled {
                return;
            }
            if all_surfaces.is_empty() {
                ui.label(RichText::new("Añade al menos una superficie 3D.").weak());
                return;
            }

            ui.horizontal(|ui| {
                if ui
                    .selectable_value(&mut state.lab3d.volume.between_two, false, "De S₁")
                    .changed()
                {
                    lab_dirty = true;
                    gpu_dirty = true;
                }
                if ui
                    .selectable_value(&mut state.lab3d.volume.between_two, true, "Entre S₁ y S₂")
                    .changed()
                {
                    lab_dirty = true;
                    gpu_dirty = true;
                }
            });

            if state.lab3d.volume.surface_a >= all_surfaces.len() {
                state.lab3d.volume.surface_a = 0;
                lab_dirty = true;
            }
            let lbl_a = all_surfaces[state.lab3d.volume.surface_a].1.as_str();
            ui.horizontal(|ui| {
                ui.label("S₁:");
                egui::ComboBox::from_id_salt("vol_s1")
                    .selected_text(lbl_a)
                    .width(ui.available_width())
                    .show_ui(ui, |ui| {
                        for (i, lbl) in &all_surfaces {
                            if ui
                                .selectable_value(&mut state.lab3d.volume.surface_a, *i, lbl)
                                .changed()
                            {
                                lab_dirty = true;
                                gpu_dirty = true;
                            }
                        }
                    });
            });

            if state.lab3d.volume.between_two {
                if all_surfaces.len() < 2 {
                    ui.label(RichText::new("Añade una segunda superficie 3D.").weak());
                } else {
                    if state.lab3d.volume.surface_b >= all_surfaces.len() {
                        state.lab3d.volume.surface_b = 1;
                        lab_dirty = true;
                    }
                    let lbl_b = all_surfaces[state.lab3d.volume.surface_b].1.as_str();
                    ui.horizontal(|ui| {
                        ui.label("S₂:");
                        egui::ComboBox::from_id_salt("vol_s2")
                            .selected_text(lbl_b)
                            .width(ui.available_width())
                            .show_ui(ui, |ui| {
                                for (i, lbl) in &all_surfaces {
                                    if ui
                                        .selectable_value(
                                            &mut state.lab3d.volume.surface_b,
                                            *i,
                                            lbl,
                                        )
                                        .changed()
                                    {
                                        lab_dirty = true;
                                        gpu_dirty = true;
                                    }
                                }
                            });
                    });
                }
            }

            if interval_row(
                ui,
                "x",
                &mut state.lab3d.volume.x_min,
                &mut state.lab3d.volume.x_max,
            ) {
                lab_dirty = true;
                gpu_dirty = true;
            }
            if interval_row(
                ui,
                "y",
                &mut state.lab3d.volume.y_min,
                &mut state.lab3d.volume.y_max,
            ) {
                lab_dirty = true;
                gpu_dirty = true;
            }

            ui.horizontal(|ui| {
                if ui
                    .checkbox(&mut state.lab3d.volume.show_block, "Ver volumen como bloque 3D")
                    .changed()
                {
                    lab_dirty = true;
                    gpu_dirty = true;
                }
                if state.lab3d.volume.show_block
                    && ui
                        .color_edit_button_srgb(&mut state.lab3d.volume.block_color)
                        .on_hover_text("Color del bloque de volumen")
                        .changed()
                {
                    lab_dirty = true;
                    gpu_dirty = true;
                }
            });
            if state.lab3d.volume.show_block {
                if ui
                    .add(
                        egui::Slider::new(&mut state.lab3d.volume.block_resolution, 24..=120)
                            .text("Resolución"),
                    )
                    .changed()
                {
                    lab_dirty = true;
                    gpu_dirty = true;
                }
                if ui
                    .add(
                        egui::Slider::new(&mut state.lab3d.volume.block_alpha, 0.2..=1.0)
                            .text("Opacidad"),
                    )
                    .changed()
                {
                    lab_dirty = true;
                    gpu_dirty = true;
                }
                if ui
                    .checkbox(
                        &mut state.lab3d.volume.isolate_block,
                        "Ver solo bloque de volumen",
                    )
                    .changed()
                {
                    gpu_dirty = true;
                }
            } else if ui
                .checkbox(&mut state.lab3d.volume.show_walls, "Mostrar solo bordes")
                .changed()
            {
                lab_dirty = true;
                gpu_dirty = true;
            }

            if state.lab3d.volume.signed_value.is_finite() {
                result_card(
                    ui,
                    "RESULTADO DE VOLUMEN",
                    &[
                        (
                            "Integral doble (con signo)",
                            format!("{:.5}", state.lab3d.volume.signed_value),
                            Color32::from_rgb(79, 195, 247),
                        ),
                        (
                            "Volumen total |·|",
                            format!("{:.5}", state.lab3d.volume.abs_value),
                            Color32::from_rgb(129, 230, 165),
                        ),
                    ],
                );
            }
        });

    if lab_dirty {
        state.lab3d.dirty = true;
    }
    if gpu_dirty {
        state.gpu_surfaces_dirty = true;
    }
}
