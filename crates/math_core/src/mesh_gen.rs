//! Generación de geometría 2D (curvas explícitas, paramétricas y particiones de Riemann).

use crate::integrate::RiemannMethod;
use crate::vm::{CompiledExpr, DualEnv, EvalEnv};

/// Punto 2D en coordenadas del mundo.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Point2D {
    pub x: f64,
    pub y: f64,
}

impl Point2D {
    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
}

/// Trapecio o rectángulo de Riemann sobre `[x0, x1]` entre `y = 0` y el segmento
/// superior `(x0, y0_top) -> (x1, y1_top)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RiemannQuad {
    pub x0: f64,
    pub x1: f64,
    pub y0_top: f64,
    pub y1_top: f64,
}

/// Muestrea `y = f(x)` en `[x_min, x_max]` dividiendo la curva en polilíneas continuas
/// cuando detecta valores no finitos o saltos bruscos (asíntotas verticales).
pub fn sample_function_2d(
    expr: &CompiledExpr,
    x_min: f64,
    x_max: f64,
    samples: usize,
    y_span: f64,
    params: &[f64],
) -> Vec<Vec<Point2D>> {
    if samples < 2 || x_max <= x_min {
        return Vec::new();
    }

    // Límite razonable fuera de pantalla para no dibujar líneas gigantes por asíntotas
    let y_clip = (y_span.max(1.0)) * 20.0;
    let jump_threshold = (y_span.max(1.0)) * 4.0;

    let mut segments: Vec<Vec<Point2D>> = Vec::new();
    let mut current: Vec<Point2D> = Vec::with_capacity(samples.min(256));
    let dx = (x_max - x_min) / ((samples - 1) as f64);

    for i in 0..samples {
        let x = x_min + (i as f64) * dx;
        let y = expr.eval(&EvalEnv::x(x).with_params(params));

        if !y.is_finite() || y.abs() > y_clip {
            if current.len() >= 2 {
                segments.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
            continue;
        }

        if let Some(prev) = current.last() {
            let dy = (y - prev.y).abs();
            // Detectar salto de asíntota (cambio de signo brusco o salto enorme)
            if dy > jump_threshold && (prev.y * y < 0.0 || dy > jump_threshold * 2.5) {
                if current.len() >= 2 {
                    segments.push(std::mem::take(&mut current));
                } else {
                    current.clear();
                }
            }
        }

        current.push(Point2D::new(x, y));
    }

    if current.len() >= 2 {
        segments.push(current);
    }

    segments
}

/// Muestrea una curva paramétrica `(x(t), y(t))` en `[t_min, t_max]`.
pub fn sample_parametric_2d(
    expr_x: &CompiledExpr,
    expr_y: &CompiledExpr,
    t_min: f64,
    t_max: f64,
    samples: usize,
    params_x: &[f64],
    params_y: &[f64],
) -> Vec<Vec<Point2D>> {
    if samples < 2 || t_max <= t_min {
        return Vec::new();
    }

    let mut segments: Vec<Vec<Point2D>> = Vec::new();
    let mut current: Vec<Point2D> = Vec::with_capacity(samples.min(256));
    let dt = (t_max - t_min) / ((samples - 1) as f64);

    for i in 0..samples {
        let t = t_min + (i as f64) * dt;
        let x = expr_x.eval(&EvalEnv::t(t).with_params(params_x));
        let y = expr_y.eval(&EvalEnv::t(t).with_params(params_y));

        if !x.is_finite() || !y.is_finite() {
            if current.len() >= 2 {
                segments.push(std::mem::take(&mut current));
            } else {
                current.clear();
            }
            continue;
        }

        current.push(Point2D::new(x, y));
    }

    if current.len() >= 2 {
        segments.push(current);
    }

    segments
}

/// Genera los rectángulos o trapecios de Riemann para visualizar la integral en `[a, b]`.
pub fn build_riemann_quads(
    expr: &CompiledExpr,
    a: f64,
    b: f64,
    n: usize,
    method: RiemannMethod,
    params: &[f64],
) -> Vec<RiemannQuad> {
    if n == 0 || (b - a).abs() == 0.0 {
        return Vec::new();
    }

    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    let h = (hi - lo) / (n as f64);
    let mut quads = Vec::with_capacity(n);

    for i in 0..n {
        let x0 = lo + (i as f64) * h;
        let x1 = if i + 1 == n { hi } else { x0 + h };
        let (y0_top, y1_top) = match method {
            RiemannMethod::Left => {
                let y = expr.eval(&EvalEnv::x(x0).with_params(params));
                (y, y)
            }
            RiemannMethod::Right => {
                let y = expr.eval(&EvalEnv::x(x1).with_params(params));
                (y, y)
            }
            RiemannMethod::Midpoint => {
                let xm = 0.5 * (x0 + x1);
                let y = expr.eval(&EvalEnv::x(xm).with_params(params));
                (y, y)
            }
            RiemannMethod::Trapezoid => {
                let y0 = expr.eval(&EvalEnv::x(x0).with_params(params));
                let y1 = expr.eval(&EvalEnv::x(x1).with_params(params));
                (y0, y1)
            }
        };

        if y0_top.is_finite() && y1_top.is_finite() {
            quads.push(RiemannQuad {
                x0,
                x1,
                y0_top,
                y1_top,
            });
        }
    }

    quads
}

/// Vértice 3D con posición, normal exacta (calculada con números duales) y escalar auxiliar
/// (pendiente `||∇f||` en superficies explícitas o elemento de área `||r_u × r_v||` en paramétricas).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vertex3D {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub scalar: f32,
}

/// Malla triangular 3D lista para subir a GPU (`glow`).
#[derive(Debug, Clone, Default)]
pub struct SurfaceMesh {
    pub vertices: Vec<Vertex3D>,
    pub indices: Vec<u32>,
    pub z_min: f32,
    pub z_max: f32,
    pub scalar_max: f32,
}

/// Genera una malla 3D para una superficie explícita `z = f(x, y)` con normales exactas
/// mediante diferenciación automática: `n = normalize(-∂f/∂x, -∂f/∂y, 1)`.
pub fn sample_surface_explicit(
    expr: &CompiledExpr,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    nx: usize,
    ny: usize,
    params: &[f64],
) -> SurfaceMesh {
    if nx < 2 || ny < 2 || x_max <= x_min || y_max <= y_min {
        return SurfaceMesh::default();
    }

    let z_clip = ((x_max - x_min).max(y_max - y_min)) * 8.0;
    let total = nx * ny;
    let mut vertices = Vec::with_capacity(total);
    let mut valid = vec![false; total];
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    let mut scalar_max = 0.0_f32;

    let dx = (x_max - x_min) / ((nx - 1) as f64);
    let dy = (y_max - y_min) / ((ny - 1) as f64);

    for iy in 0..ny {
        let y = y_min + (iy as f64) * dy;
        for ix in 0..nx {
            let x = x_min + (ix as f64) * dx;
            let (z, fx, fy) = expr.gradient_2d(x, y, params);
            let idx = iy * nx + ix;

            if z.is_finite() && z.abs() <= z_clip {
                let (nx_v, ny_v, nz_v, slope) = if fx.is_finite() && fy.is_finite() {
                    let s = (fx * fx + fy * fy).sqrt();
                    let len = (fx * fx + fy * fy + 1.0).sqrt();
                    ((-fx / len) as f32, (-fy / len) as f32, (1.0 / len) as f32, s as f32)
                } else {
                    (0.0, 0.0, 1.0, 0.0)
                };

                let zf = z as f32;
                z_min = z_min.min(zf);
                z_max = z_max.max(zf);
                scalar_max = scalar_max.max(slope.min(50.0));
                valid[idx] = true;
                vertices.push(Vertex3D {
                    pos: [x as f32, y as f32, zf],
                    normal: [nx_v, ny_v, nz_v],
                    scalar: slope,
                });
            } else {
                vertices.push(Vertex3D {
                    pos: [x as f32, y as f32, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    scalar: 0.0,
                });
            }
        }
    }

    let mut indices = Vec::with_capacity((nx - 1) * (ny - 1) * 6);
    for iy in 0..(ny - 1) {
        for ix in 0..(nx - 1) {
            let i00 = iy * nx + ix;
            let i10 = i00 + 1;
            let i01 = i00 + nx;
            let i11 = i01 + 1;

            if valid[i00] && valid[i10] && valid[i01] && valid[i11] {
                indices.push(i00 as u32);
                indices.push(i10 as u32);
                indices.push(i11 as u32);

                indices.push(i00 as u32);
                indices.push(i11 as u32);
                indices.push(i01 as u32);
            }
        }
    }

    if !z_min.is_finite() {
        z_min = -1.0;
        z_max = 1.0;
    }

    SurfaceMesh {
        vertices,
        indices,
        z_min,
        z_max,
        scalar_max: scalar_max.max(1e-3),
    }
}

/// Genera una malla 3D para una superficie paramétrica `r(u, v) = (x(u,v), y(u,v), z(u,v))`
/// con normales exactas `n = normalize(r_u × r_v)` calculadas con números duales.
#[allow(clippy::too_many_arguments)]
pub fn sample_surface_parametric(
    expr_x: &CompiledExpr,
    expr_y: &CompiledExpr,
    expr_z: &CompiledExpr,
    u_min: f64,
    u_max: f64,
    v_min: f64,
    v_max: f64,
    nu: usize,
    nv: usize,
    params_x: &[f64],
    params_y: &[f64],
    params_z: &[f64],
) -> SurfaceMesh {
    if nu < 2 || nv < 2 || u_max <= u_min || v_max <= v_min {
        return SurfaceMesh::default();
    }

    let total = nu * nv;
    let mut vertices = Vec::with_capacity(total);
    let mut valid = vec![false; total];
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    let mut scalar_max = 0.0_f32;

    let du = (u_max - u_min) / ((nu - 1) as f64);
    let dv = (v_max - v_min) / ((nv - 1) as f64);

    for iv in 0..nv {
        let v = v_min + (iv as f64) * dv;
        for iu in 0..nu {
            let u = u_min + (iu as f64) * du;
            let idx = iv * nu + iu;

            let du_env_x = DualEnv::du_uv(u, v).with_params(params_x);
            let du_env_y = DualEnv::du_uv(u, v).with_params(params_y);
            let du_env_z = DualEnv::du_uv(u, v).with_params(params_z);

            let dv_env_x = DualEnv::dv_uv(u, v).with_params(params_x);
            let dv_env_y = DualEnv::dv_uv(u, v).with_params(params_y);
            let dv_env_z = DualEnv::dv_uv(u, v).with_params(params_z);

            let xu = expr_x.eval_dual(&du_env_x);
            let yu = expr_y.eval_dual(&du_env_y);
            let zu = expr_z.eval_dual(&du_env_z);

            let xv = expr_x.eval_dual(&dv_env_x);
            let yv = expr_y.eval_dual(&dv_env_y);
            let zv = expr_z.eval_dual(&dv_env_z);

            if xu.val.is_finite() && yu.val.is_finite() && zu.val.is_finite() {
                // r_u × r_v
                let cx = yu.der * zv.der - zu.der * yv.der;
                let cy = zu.der * xv.der - xu.der * zv.der;
                let cz = xu.der * yv.der - yu.der * xv.der;
                let area = (cx * cx + cy * cy + cz * cz).sqrt();

                let normal = if area.is_finite() && area > 1e-10 {
                    [(cx / area) as f32, (cy / area) as f32, (cz / area) as f32]
                } else {
                    [0.0, 0.0, 1.0]
                };

                let zf = zu.val as f32;
                let area_f = if area.is_finite() { area as f32 } else { 0.0 };
                z_min = z_min.min(zf);
                z_max = z_max.max(zf);
                scalar_max = scalar_max.max(area_f);
                valid[idx] = true;

                vertices.push(Vertex3D {
                    pos: [xu.val as f32, yu.val as f32, zf],
                    normal,
                    scalar: area_f,
                });
            } else {
                vertices.push(Vertex3D {
                    pos: [0.0, 0.0, 0.0],
                    normal: [0.0, 0.0, 1.0],
                    scalar: 0.0,
                });
            }
        }
    }

    let mut indices = Vec::with_capacity((nu - 1) * (nv - 1) * 6);
    for iv in 0..(nv - 1) {
        for iu in 0..(nu - 1) {
            let i00 = iv * nu + iu;
            let i10 = i00 + 1;
            let i01 = i00 + nu;
            let i11 = i01 + 1;

            if valid[i00] && valid[i10] && valid[i01] && valid[i11] {
                indices.push(i00 as u32);
                indices.push(i10 as u32);
                indices.push(i11 as u32);

                indices.push(i00 as u32);
                indices.push(i11 as u32);
                indices.push(i01 as u32);
            }
        }
    }

    if !z_min.is_finite() {
        z_min = -1.0;
        z_max = 1.0;
    }

    SurfaceMesh {
        vertices,
        indices,
        z_min,
        z_max,
        scalar_max: scalar_max.max(1e-3),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile;

    #[test]
    fn splits_asymptote_for_reciprocal() {
        let expr = compile("1 / x").unwrap();
        let segs = sample_function_2d(&expr, -2.0, 2.0, 400, 10.0, &[]);
        assert_eq!(segs.len(), 2, "1/x en [-2, 2] debe producir 2 ramas separadas");
    }

    #[test]
    fn samples_parametric_unit_circle() {
        let cx = compile("cos(t)").unwrap();
        let cy = compile("sin(t)").unwrap();
        let segs = sample_parametric_2d(&cx, &cy, 0.0, std::f64::consts::TAU, 128, &[], &[]);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].len(), 128);
        for p in &segs[0] {
            let r = (p.x * p.x + p.y * p.y).sqrt();
            assert!((r - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn builds_riemann_quads_for_midpoint_and_trapezoid() {
        let expr = compile("x^2").unwrap();
        let rects = build_riemann_quads(&expr, 0.0, 2.0, 4, RiemannMethod::Midpoint, &[]);
        assert_eq!(rects.len(), 4);
        assert!((rects[0].y0_top - 0.0625).abs() < 1e-12);
        assert_eq!(rects[0].y0_top, rects[0].y1_top);

        let traps = build_riemann_quads(&expr, 0.0, 2.0, 2, RiemannMethod::Trapezoid, &[]);
        assert_eq!(traps.len(), 2);
        assert!((traps[0].y0_top - 0.0).abs() < 1e-12);
        assert!((traps[0].y1_top - 1.0).abs() < 1e-12);
    }

    #[test]
    fn explicit_surface_has_exact_normals() {
        // z = x^2 + y^2 en (1, 0): fx = 2, fy = 0 -> n = normalize(-2, 0, 1)
        let expr = compile("x^2 + y^2").unwrap();
        let mesh = sample_surface_explicit(&expr, 0.0, 2.0, -1.0, 1.0, 3, 3, &[]);
        assert_eq!(mesh.vertices.len(), 9);
        assert_eq!(mesh.indices.len(), 24);
        // índice central (ix=1, iy=1) => x=1, y=0
        let v = mesh.vertices[4];
        let inv_len = 1.0 / 5.0_f32.sqrt();
        assert!((v.pos[2] - 1.0).abs() < 1e-5);
        assert!((v.normal[0] - (-2.0 * inv_len)).abs() < 1e-5);
        assert!(v.normal[1].abs() < 1e-5);
        assert!((v.normal[2] - inv_len).abs() < 1e-5);
    }

    #[test]
    fn parametric_sphere_normals_align_with_radius() {
        let fx = compile("sin(v) * cos(u)").unwrap();
        let fy = compile("sin(v) * sin(u)").unwrap();
        let fz = compile("cos(v)").unwrap();
        let mesh = sample_surface_parametric(
            &fx,
            &fy,
            &fz,
            0.0,
            std::f64::consts::TAU,
            0.2,
            std::f64::consts::PI - 0.2,
            16,
            12,
            &[],
            &[],
            &[],
        );
        assert!(!mesh.indices.is_empty());
        for v in &mesh.vertices {
            let dot = v.pos[0] * v.normal[0] + v.pos[1] * v.normal[1] + v.pos[2] * v.normal[2];
            assert!(
                dot.abs() > 0.999,
                "normal de esfera debe ser colineal al radio: pos={:?}, n={:?}",
                v.pos,
                v.normal
            );
        }
    }
}
