//! GeneraciÃ³n de geometrÃ­a 2D (curvas explÃ­citas, paramÃ©tricas y particiones de Riemann).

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

/// Trapecio o rectÃ¡ngulo de Riemann sobre `[x0, x1]` entre `y = 0` y el segmento
/// superior `(x0, y0_top) -> (x1, y1_top)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RiemannQuad {
    pub x0: f64,
    pub x1: f64,
    pub y0_top: f64,
    pub y1_top: f64,
}

/// Muestrea `y = f(x)` en `[x_min, x_max]` dividiendo la curva en polilÃ­neas continuas
/// cuando detecta valores no finitos o saltos bruscos (asÃ­ntotas verticales).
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

    // LÃ­mite razonable fuera de pantalla para no dibujar lÃ­neas gigantes por asÃ­ntotas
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
            // Detectar salto de asÃ­ntota (cambio de signo brusco o salto enorme)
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

/// Muestrea una curva paramÃ©trica `(x(t), y(t))` en `[t_min, t_max]`.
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

/// Genera los rectÃ¡ngulos o trapecios de Riemann para visualizar la integral en `[a, b]`.
/// Encuentra todas las intersecciones 2D entre dos conjuntos de polilíneas
/// (funciona para cualquier combinación de curvas explícitas, paramétricas e implícitas).
pub fn find_polyline_intersections(
    segs_a: &[Vec<Point2D>],
    segs_b: &[Vec<Point2D>],
    dedup_tol: f64,
) -> Vec<Point2D> {
    let mut flat_a: Vec<(Point2D, Point2D, f64, f64, f64, f64)> = Vec::new();
    for poly in segs_a {
        for w in poly.windows(2) {
            let (p0, p1) = (w[0], w[1]);
            flat_a.push((
                p0,
                p1,
                p0.x.min(p1.x),
                p0.x.max(p1.x),
                p0.y.min(p1.y),
                p0.y.max(p1.y),
            ));
        }
    }
    let mut flat_b: Vec<(Point2D, Point2D, f64, f64, f64, f64)> = Vec::new();
    for poly in segs_b {
        for w in poly.windows(2) {
            let (p0, p1) = (w[0], w[1]);
            flat_b.push((
                p0,
                p1,
                p0.x.min(p1.x),
                p0.x.max(p1.x),
                p0.y.min(p1.y),
                p0.y.max(p1.y),
            ));
        }
    }

    if flat_a.is_empty() || flat_b.is_empty() {
        return Vec::new();
    }

    flat_a.sort_unstable_by(|a, b| a.2.total_cmp(&b.2));
    flat_b.sort_unstable_by(|a, b| a.2.total_cmp(&b.2));

    let tol2 = dedup_tol * dedup_tol;
    let mut found: Vec<Point2D> = Vec::new();
    let mut j_start = 0usize;

    for &(a0, a1, ax0, ax1, ay0, ay1) in &flat_a {
        while j_start < flat_b.len() && flat_b[j_start].3 < ax0 {
            j_start += 1;
        }
        let rx = a1.x - a0.x;
        let ry = a1.y - a0.y;

        for &(b0, b1, bx0, _bx1, by0, by1) in &flat_b[j_start..] {
            if bx0 > ax1 {
                break;
            }
            if ay1 < by0 || ay0 > by1 {
                continue;
            }
            let sx = b1.x - b0.x;
            let sy = b1.y - b0.y;
            let denom = rx * sy - ry * sx;
            if denom.abs() < 1e-12 {
                continue;
            }
            let qpx = b0.x - a0.x;
            let qpy = b0.y - a0.y;
            let t = (qpx * sy - qpy * sx) / denom;
            let u = (qpx * ry - qpy * rx) / denom;
            if (-1e-7..=1.0 + 1e-7).contains(&t) && (-1e-7..=1.0 + 1e-7).contains(&u) {
                let pt = Point2D::new(
                    a0.x + t.clamp(0.0, 1.0) * rx,
                    a0.y + t.clamp(0.0, 1.0) * ry,
                );
                if !found
                    .iter()
                    .any(|p| (p.x - pt.x).powi(2) + (p.y - pt.y).powi(2) <= tol2)
                {
                    found.push(pt);
                    if found.len() >= 64 {
                        return found;
                    }
                }
            }
        }
    }

    found.sort_by(|a, b| a.x.total_cmp(&b.x).then_with(|| a.y.total_cmp(&b.y)));
    found
}

/// Refina una intersección entre dos funciones explícitas `f(x) = g(x)` mediante Newton–Raphson
/// usando diferenciación automática (`Dual`) para obtener precisión de máquina.
pub fn refine_explicit_intersection(
    f: &CompiledExpr,
    g: &CompiledExpr,
    x_init: f64,
    pf: &[f64],
    pg: &[f64],
) -> Option<Point2D> {
    let mut x = x_init;
    for _ in 0..8 {
        let df = f.eval_dual(&DualEnv::dx(x).with_params(pf));
        let dg = g.eval_dual(&DualEnv::dx(x).with_params(pg));
        let h = df.val - dg.val;
        let dh = df.der - dg.der;
        if !h.is_finite() || !dh.is_finite() || dh.abs() < 1e-12 {
            break;
        }
        let next_x = x - h / dh;
        if (next_x - x).abs() > 1.0 {
            break;
        }
        x = next_x;
        if h.abs() < 1e-13 {
            break;
        }
    }
    let yf = f.eval(&EvalEnv::x(x).with_params(pf));
    let yg = g.eval(&EvalEnv::x(x).with_params(pg));
    if yf.is_finite() && yg.is_finite() && (yf - yg).abs() < 1e-4 {
        Some(Point2D::new(x, 0.5 * (yf + yg)))
    } else {
        None
    }
}

/// Detecta cortes con el eje X (`y = 0`, raíces) a partir de las polilíneas muestreadas,
/// refinando con Newton–Raphson (`Dual`) si se proporciona la expresión explícita.
pub fn find_x_intercepts(
    segs: &[Vec<Point2D>],
    expr_opt: Option<(&CompiledExpr, &[f64])>,
    dedup_tol: f64,
) -> Vec<Point2D> {
    let mut roots: Vec<Point2D> = Vec::new();
    for poly in segs {
        for w in poly.windows(2) {
            let (a, b) = (w[0], w[1]);
            if (a.y <= 0.0 && b.y >= 0.0) || (a.y >= 0.0 && b.y <= 0.0) {
                let denom = b.y - a.y;
                let mut x = if denom.abs() > 1e-12 {
                    a.x + (-a.y / denom).clamp(0.0, 1.0) * (b.x - a.x)
                } else {
                    0.5 * (a.x + b.x)
                };

                if let Some((expr, params)) = expr_opt {
                    let mut xr = x;
                    for _ in 0..8 {
                        let d = expr.eval_dual(&DualEnv::dx(xr).with_params(params));
                        if !d.val.is_finite() || !d.der.is_finite() || d.der.abs() < 1e-12 {
                            break;
                        }
                        let next = xr - d.val / d.der;
                        if (next - xr).abs() > (b.x - a.x).abs() * 2.0 + 0.1 {
                            break;
                        }
                        xr = next;
                        if d.val.abs() < 1e-13 {
                            break;
                        }
                    }
                    let check = expr.eval(&EvalEnv::x(xr).with_params(params));
                    if check.is_finite() && check.abs() < 1e-4 {
                        x = xr;
                    }
                }

                if !roots.iter().any(|r| (r.x - x).abs() <= dedup_tol) {
                    roots.push(Point2D::new(x, 0.0));
                    if roots.len() >= 48 {
                        return roots;
                    }
                }
            }
        }
    }
    roots.sort_by(|a, b| a.x.total_cmp(&b.x));
    roots
}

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

/// VÃ©rtice 3D con posiciÃ³n, normal exacta (calculada con nÃºmeros duales) y escalar auxiliar
/// (pendiente `||âˆ‡f||` en superficies explÃ­citas o elemento de Ã¡rea `||r_u Ã— r_v||` en paramÃ©tricas).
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

/// Genera una malla 3D para una superficie explÃ­cita `z = f(x, y)` con normales exactas
/// mediante diferenciaciÃ³n automÃ¡tica: `n = normalize(-âˆ‚f/âˆ‚x, -âˆ‚f/âˆ‚y, 1)`.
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


/// Genera una malla 3D para una superficie paramÃ©trica `r(u, v) = (x(u,v), y(u,v), z(u,v))`
/// con normales exactas `n = normalize(r_u Ã— r_v)` calculadas con nÃºmeros duales.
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
                // r_u Ã— r_v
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

/// Muestrea una curva implÃ­cita 2D `F(x, y) = 0` mediante *Marching Squares*.
/// Devuelve segmentos de lÃ­nea `[p0, p1]` listos para dibujar.
pub fn sample_implicit_2d(
    expr: &CompiledExpr,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    nx: usize,
    ny: usize,
    params: &[f64],
) -> Vec<Vec<Point2D>> {
    if nx < 2 || ny < 2 || x_max <= x_min || y_max <= y_min {
        return Vec::new();
    }

    let dx = (x_max - x_min) / (nx as f64);
    let dy = (y_max - y_min) / (ny as f64);
    let cols = nx + 1;
    let rows = ny + 1;
    let mut vals = vec![0.0_f64; cols * rows];

    for iy in 0..rows {
        let y = y_min + (iy as f64) * dy;
        for ix in 0..cols {
            let x = x_min + (ix as f64) * dx;
            vals[iy * cols + ix] = expr.eval(&EvalEnv::xy(x, y).with_params(params));
        }
    }

    let interp = |p0: (f64, f64), v0: f64, p1: (f64, f64), v1: f64| -> Point2D {
        let denom = v1 - v0;
        let t = if denom.abs() > 1e-12 {
            (-v0 / denom).clamp(0.0, 1.0)
        } else {
            0.5
        };
        Point2D::new(p0.0 + t * (p1.0 - p0.0), p0.1 + t * (p1.1 - p0.1))
    };

    let mut segments = Vec::new();
    for iy in 0..ny {
        let y0 = y_min + (iy as f64) * dy;
        let y1 = y0 + dy;
        for ix in 0..nx {
            let x0 = x_min + (ix as f64) * dx;
            let x1 = x0 + dx;

            let v00 = vals[iy * cols + ix];
            let v10 = vals[iy * cols + ix + 1];
            let v11 = vals[(iy + 1) * cols + ix + 1];
            let v01 = vals[(iy + 1) * cols + ix];

            if !v00.is_finite() || !v10.is_finite() || !v11.is_finite() || !v01.is_finite() {
                continue;
            }

            let mut pts = [Point2D::new(0.0, 0.0); 4];
            let mut count = 0usize;

            if (v00 >= 0.0) != (v10 >= 0.0) {
                pts[count] = interp((x0, y0), v00, (x1, y0), v10);
                count += 1;
            }
            if (v10 >= 0.0) != (v11 >= 0.0) {
                pts[count] = interp((x1, y0), v10, (x1, y1), v11);
                count += 1;
            }
            if (v11 >= 0.0) != (v01 >= 0.0) {
                pts[count] = interp((x1, y1), v11, (x0, y1), v01);
                count += 1;
            }
            if (v01 >= 0.0) != (v00 >= 0.0) {
                pts[count] = interp((x0, y1), v01, (x0, y0), v00);
                count += 1;
            }

            if count == 2 {
                segments.push(vec![pts[0], pts[1]]);
            } else if count == 4 {
                segments.push(vec![pts[0], pts[1]]);
                segments.push(vec![pts[2], pts[3]]);
            }
        }
    }

    segments
}

/// Extrae la isosuperficie implÃ­cita `F(x, y, z) = 0` mediante *Marching Tetrahedra*
/// (6 tetraedros por celda cÃºbica) con normales exactas `n = normalize(âˆ‡F)` vÃ­a nÃºmeros duales.
#[allow(clippy::too_many_arguments)]
pub fn sample_implicit_3d(
    expr: &CompiledExpr,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    z_min_dom: f64,
    z_max_dom: f64,
    res: usize,
    params: &[f64],
) -> SurfaceMesh {
    let n = res.clamp(8, 52);
    if x_max <= x_min || y_max <= y_min || z_max_dom <= z_min_dom {
        return SurfaceMesh::default();
    }

    let side = n + 1;
    let dx = (x_max - x_min) / (n as f64);
    let dy = (y_max - y_min) / (n as f64);
    let dz = (z_max_dom - z_min_dom) / (n as f64);

    let mut field = vec![0.0_f64; side * side * side];
    let grid_idx = |ix: usize, iy: usize, iz: usize| (iz * side + iy) * side + ix;

    for iz in 0..side {
        let z = z_min_dom + (iz as f64) * dz;
        for iy in 0..side {
            let y = y_min + (iy as f64) * dy;
            for ix in 0..side {
                let x = x_min + (ix as f64) * dx;
                field[grid_idx(ix, iy, iz)] =
                    expr.eval(&EvalEnv::xyz(x, y, z).with_params(params));
            }
        }
    }

    // 6 tetraedros que particionan el cubo unitario sin grietas (diagonal principal 0-6)
    const TETS: [[usize; 4]; 6] = [
        [0, 5, 1, 6],
        [0, 1, 2, 6],
        [0, 2, 3, 6],
        [0, 3, 7, 6],
        [0, 7, 4, 6],
        [0, 4, 5, 6],
    ];

    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    let mut scalar_max = 0.0_f32;

    let mut push_tri = |p0: [f64; 3], p1: [f64; 3], p2: [f64; 3]| {
        let mut verts = [Vertex3D {
            pos: [0.0; 3],
            normal: [0.0, 0.0, 1.0],
            scalar: 0.0,
        }; 3];
        let mut avg_n = [0.0_f64; 3];

        for (k, p) in [p0, p1, p2].iter().enumerate() {
            let (_, fx, fy, fz) = expr.gradient_3d(p[0], p[1], p[2], params);
            let grad_len = (fx * fx + fy * fy + fz * fz).sqrt();
            let normal = if grad_len.is_finite() && grad_len > 1e-10 {
                [fx / grad_len, fy / grad_len, fz / grad_len]
            } else {
                [0.0, 0.0, 1.0]
            };
            avg_n[0] += normal[0];
            avg_n[1] += normal[1];
            avg_n[2] += normal[2];

            let zf = p[2] as f32;
            let sf = if grad_len.is_finite() {
                (grad_len as f32).min(50.0)
            } else {
                0.0
            };
            z_min = z_min.min(zf);
            z_max = z_max.max(zf);
            scalar_max = scalar_max.max(sf);

            verts[k] = Vertex3D {
                pos: [p[0] as f32, p[1] as f32, zf],
                normal: [normal[0] as f32, normal[1] as f32, normal[2] as f32],
                scalar: sf,
            };
        }

        // Orientar el triÃ¡ngulo coherentemente con el gradiente para gl_FrontFacing consistente
        let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
        let cross = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let dot = cross[0] * avg_n[0] + cross[1] * avg_n[1] + cross[2] * avg_n[2];

        let base = vertices.len() as u32;
        vertices.extend_from_slice(&verts);
        if dot >= 0.0 {
            indices.push(base);
            indices.push(base + 1);
            indices.push(base + 2);
        } else {
            indices.push(base);
            indices.push(base + 2);
            indices.push(base + 1);
        }
    };

    let interp_edge = |a: [f64; 3], va: f64, b: [f64; 3], vb: f64| -> [f64; 3] {
        let denom = vb - va;
        let t = if denom.abs() > 1e-12 {
            (-va / denom).clamp(0.0, 1.0)
        } else {
            0.5
        };
        [
            a[0] + t * (b[0] - a[0]),
            a[1] + t * (b[1] - a[1]),
            a[2] + t * (b[2] - a[2]),
        ]
    };

    for iz in 0..n {
        let z0 = z_min_dom + (iz as f64) * dz;
        let z1 = z0 + dz;
        for iy in 0..n {
            let y0 = y_min + (iy as f64) * dy;
            let y1 = y0 + dy;
            for ix in 0..n {
                let x0 = x_min + (ix as f64) * dx;
                let x1 = x0 + dx;

                let cv = [
                    field[grid_idx(ix, iy, iz)],
                    field[grid_idx(ix + 1, iy, iz)],
                    field[grid_idx(ix + 1, iy + 1, iz)],
                    field[grid_idx(ix, iy + 1, iz)],
                    field[grid_idx(ix, iy, iz + 1)],
                    field[grid_idx(ix + 1, iy, iz + 1)],
                    field[grid_idx(ix + 1, iy + 1, iz + 1)],
                    field[grid_idx(ix, iy + 1, iz + 1)],
                ];

                if !cv.iter().all(|v| v.is_finite()) {
                    continue;
                }
                let all_pos = cv.iter().all(|&v| v > 0.0);
                let all_neg = cv.iter().all(|&v| v < 0.0);
                if all_pos || all_neg {
                    continue;
                }

                let cp = [
                    [x0, y0, z0],
                    [x1, y0, z0],
                    [x1, y1, z0],
                    [x0, y1, z0],
                    [x0, y0, z1],
                    [x1, y0, z1],
                    [x1, y1, z1],
                    [x0, y1, z1],
                ];

                for tet in TETS {
                    let mut inside = [0usize; 4];
                    let mut outside = [0usize; 4];
                    let mut n_in = 0usize;
                    let mut n_out = 0usize;

                    for &vi in &tet {
                        if cv[vi] < 0.0 {
                            inside[n_in] = vi;
                            n_in += 1;
                        } else {
                            outside[n_out] = vi;
                            n_out += 1;
                        }
                    }

                    match n_in {
                        1 => {
                            let i0 = inside[0];
                            let p0 = interp_edge(cp[i0], cv[i0], cp[outside[0]], cv[outside[0]]);
                            let p1 = interp_edge(cp[i0], cv[i0], cp[outside[1]], cv[outside[1]]);
                            let p2 = interp_edge(cp[i0], cv[i0], cp[outside[2]], cv[outside[2]]);
                            push_tri(p0, p1, p2);
                        }
                        3 => {
                            let o0 = outside[0];
                            let p0 = interp_edge(cp[o0], cv[o0], cp[inside[0]], cv[inside[0]]);
                            let p1 = interp_edge(cp[o0], cv[o0], cp[inside[1]], cv[inside[1]]);
                            let p2 = interp_edge(cp[o0], cv[o0], cp[inside[2]], cv[inside[2]]);
                            push_tri(p0, p1, p2);
                        }
                        2 => {
                            let i0 = inside[0];
                            let i1 = inside[1];
                            let o0 = outside[0];
                            let o1 = outside[1];
                            let p00 = interp_edge(cp[i0], cv[i0], cp[o0], cv[o0]);
                            let p01 = interp_edge(cp[i0], cv[i0], cp[o1], cv[o1]);
                            let p10 = interp_edge(cp[i1], cv[i1], cp[o0], cv[o0]);
                            let p11 = interp_edge(cp[i1], cv[i1], cp[o1], cv[o1]);
                            push_tri(p00, p01, p11);
                            push_tri(p00, p11, p10);
                        }
                        _ => {}
                    }
                }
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
        // Ã­ndice central (ix=1, iy=1) => x=1, y=0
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

    #[test]
    fn implicit_3d_cone_and_sphere_extract_mesh() {
        let cone = crate::compile_equation("x^2 + y^2 = z^2").unwrap();
        let mesh = sample_implicit_3d(&cone, -2.0, 2.0, -2.0, 2.0, -2.0, 2.0, 16, &[]);
        assert!(!mesh.indices.is_empty(), "el cono implícito debe generar triángulos");

        let sphere = crate::compile_equation("x^2 + y^2 + z^2 = 1").unwrap();
        let smesh = sample_implicit_3d(&sphere, -1.5, 1.5, -1.5, 1.5, -1.5, 1.5, 16, &[]);
        assert!(!smesh.indices.is_empty());
        for v in &smesh.vertices {
            let r = (v.pos[0] * v.pos[0] + v.pos[1] * v.pos[1] + v.pos[2] * v.pos[2]).sqrt();
            assert!((r - 1.0).abs() < 0.08, "vértice fuera de la esfera unidad: r={r}");
        }
    }

    #[test]
    fn implicit_2d_circle_extracts_segments() {
        let circle = crate::compile_equation("x^2 + y^2 = 4").unwrap();
        let segs = sample_implicit_2d(&circle, -3.0, 3.0, -3.0, 3.0, 40, 40, &[]);
        assert!(segs.len() > 40);
        for seg in &segs {
            for p in seg {
                let r = (p.x * p.x + p.y * p.y).sqrt();
                assert!((r - 2.0).abs() < 0.08, "punto fuera del círculo r=2: r={r}");
            }
        }
    }

    #[test]
    fn finds_and_refines_2d_curve_intersections() {
        // y = x^2  y  y = x + 2  se cortan en (-1, 1) y (2, 4)
        let f = compile("x^2").unwrap();
        let g = compile("x + 2").unwrap();
        let sa = sample_function_2d(&f, -3.0, 3.0, 300, 10.0, &[]);
        let sb = sample_function_2d(&g, -3.0, 3.0, 300, 10.0, &[]);
        let raw = find_polyline_intersections(&sa, &sb, 1e-2);
        assert_eq!(raw.len(), 2);

        let p0 = refine_explicit_intersection(&f, &g, raw[0].x, &[], &[]).unwrap();
        let p1 = refine_explicit_intersection(&f, &g, raw[1].x, &[], &[]).unwrap();
        assert!((p0.x - (-1.0)).abs() < 1e-12 && (p0.y - 1.0).abs() < 1e-12);
        assert!((p1.x - 2.0).abs() < 1e-12 && (p1.y - 4.0).abs() < 1e-12);

        // Raíces de sin(x) en [-1, 4] -> 0 y pi
        let s = compile("sin(x)").unwrap();
        let ss = sample_function_2d(&s, -1.0, 4.0, 300, 4.0, &[]);
        let roots = find_x_intercepts(&ss, Some((&s, &[])), 1e-2);
        assert_eq!(roots.len(), 2);
        assert!(roots[0].x.abs() < 1e-12);
        assert!((roots[1].x - std::f64::consts::PI).abs() < 1e-12);
    }
}
