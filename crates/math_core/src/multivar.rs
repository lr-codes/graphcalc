//! Geometría didáctica de cálculo multivariable:
//! intersección de dos superficies (triángulo-triángulo general), cortinas de integrales de línea,
//! plano tangente, planos/curvas de corte para derivadas parciales y paredes de volumen.

use crate::mesh_gen::{SurfaceMesh, Vertex3D};
use crate::vm::{CompiledExpr, EvalEnv};
use std::collections::HashSet;

#[inline]
fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f32; 3], s: f32) -> [f32; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn normalize3(a: [f32; 3]) -> [f32; 3] {
    let len = dot3(a, a).sqrt();
    if len > 1e-10 {
        [a[0] / len, a[1] / len, a[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}

struct TriBox {
    p: [[f32; 3]; 3],
    min: [f32; 3],
    max: [f32; 3],
}

fn extract_tri_boxes(mesh: &SurfaceMesh) -> Vec<TriBox> {
    let mut out = Vec::with_capacity(mesh.indices.len() / 3);
    for tri in mesh.indices.chunks_exact(3) {
        let p0 = mesh.vertices[tri[0] as usize].pos;
        let p1 = mesh.vertices[tri[1] as usize].pos;
        let p2 = mesh.vertices[tri[2] as usize].pos;
        let min = [
            p0[0].min(p1[0]).min(p2[0]),
            p0[1].min(p1[1]).min(p2[1]),
            p0[2].min(p1[2]).min(p2[2]),
        ];
        let max = [
            p0[0].max(p1[0]).max(p2[0]),
            p0[1].max(p1[1]).max(p2[1]),
            p0[2].max(p1[2]).max(p2[2]),
        ];
        out.push(TriBox {
            p: [p0, p1, p2],
            min,
            max,
        });
    }
    out
}

/// Calcula los dos puntos de corte de un triángulo con un plano dado por distancias con signo `d`.
fn tri_plane_interval(
    p: [[f32; 3]; 3],
    d: [f32; 3],
    dir: [f32; 3],
) -> Option<(f32, [f32; 3], f32, [f32; 3])> {
    let mut pts = [[0.0_f32; 3]; 3];
    let mut count = 0usize;

    for (i, j) in [(0, 1), (1, 2), (2, 0)] {
        let di = d[i];
        let dj = d[j];
        if di.abs() <= 1e-7 {
            if count < 3 {
                pts[count] = p[i];
                count += 1;
            }
        } else if (di > 0.0) != (dj > 0.0) && dj.abs() > 1e-7 {
            let t = di / (di - dj);
            let q = add3(p[i], scale3(sub3(p[j], p[i]), t));
            if count < 3 {
                pts[count] = q;
                count += 1;
            }
        }
    }

    if count < 2 {
        return None;
    }

    let mut t_min = f32::INFINITY;
    let mut t_max = f32::NEG_INFINITY;
    let mut p_min = pts[0];
    let mut p_max = pts[0];
    for q in &pts[..count] {
        let proj = dot3(*q, dir);
        if proj < t_min {
            t_min = proj;
            p_min = *q;
        }
        if proj > t_max {
            t_max = proj;
            p_max = *q;
        }
    }
    Some((t_min, p_min, t_max, p_max))
}

fn intersect_tri_tri(a: [[f32; 3]; 3], b: [[f32; 3]; 3]) -> Option<([f32; 3], [f32; 3])> {
    let n2 = cross3(sub3(b[1], b[0]), sub3(b[2], b[0]));
    if dot3(n2, n2) < 1e-12 {
        return None;
    }
    let d2_off = -dot3(n2, b[0]);
    let da = [
        dot3(n2, a[0]) + d2_off,
        dot3(n2, a[1]) + d2_off,
        dot3(n2, a[2]) + d2_off,
    ];
    if (da[0] > 1e-7 && da[1] > 1e-7 && da[2] > 1e-7)
        || (da[0] < -1e-7 && da[1] < -1e-7 && da[2] < -1e-7)
    {
        return None;
    }

    let n1 = cross3(sub3(a[1], a[0]), sub3(a[2], a[0]));
    if dot3(n1, n1) < 1e-12 {
        return None;
    }
    let d1_off = -dot3(n1, a[0]);
    let db = [
        dot3(n1, b[0]) + d1_off,
        dot3(n1, b[1]) + d1_off,
        dot3(n1, b[2]) + d1_off,
    ];
    if (db[0] > 1e-7 && db[1] > 1e-7 && db[2] > 1e-7)
        || (db[0] < -1e-7 && db[1] < -1e-7 && db[2] < -1e-7)
    {
        return None;
    }

    let dir = cross3(n1, n2);
    if dot3(dir, dir) < 1e-12 {
        return None;
    }

    let (ta0, pa0, ta1, pa1) = tri_plane_interval(a, da, dir)?;
    let (tb0, pb0, tb1, pb1) = tri_plane_interval(b, db, dir)?;

    let (lo, p_lo) = if ta0 >= tb0 { (ta0, pa0) } else { (tb0, pb0) };
    let (hi, p_hi) = if ta1 <= tb1 { (ta1, pa1) } else { (tb1, pb1) };

    if hi - lo > 1e-6 {
        let d = sub3(p_hi, p_lo);
        if dot3(d, d) > 1e-10 {
            return Some((p_lo, p_hi));
        }
    }
    None
}

/// Extrae la curva 3D de intersección `S1 ∩ S2` entre dos mallas cualesquiera
/// (explícitas, implícitas o paramétricas) usando *sweep-and-prune* en X + intersección triángulo-triángulo.
pub fn sample_intersection_meshes(m1: &SurfaceMesh, m2: &SurfaceMesh) -> Vec<([f32; 3], [f32; 3])> {
    if m1.indices.is_empty() || m2.indices.is_empty() {
        return Vec::new();
    }

    let mut boxes1 = extract_tri_boxes(m1);
    let mut boxes2 = extract_tri_boxes(m2);
    boxes1.sort_unstable_by(|a, b| a.min[0].total_cmp(&b.min[0]));
    boxes2.sort_unstable_by(|a, b| a.min[0].total_cmp(&b.min[0]));

    let quantize = |p: [f32; 3]| -> [i64; 3] {
        [
            (p[0] * 10_000.0).round() as i64,
            (p[1] * 10_000.0).round() as i64,
            (p[2] * 10_000.0).round() as i64,
        ]
    };

    let mut seen: HashSet<([i64; 3], [i64; 3])> = HashSet::new();
    let mut segments = Vec::new();
    let mut j_start = 0usize;

    for t1 in &boxes1 {
        while j_start < boxes2.len() && boxes2[j_start].max[0] < t1.min[0] {
            j_start += 1;
        }
        for t2 in &boxes2[j_start..] {
            if t2.min[0] > t1.max[0] {
                break;
            }
            if t1.max[1] < t2.min[1]
                || t1.min[1] > t2.max[1]
                || t1.max[2] < t2.min[2]
                || t1.min[2] > t2.max[2]
            {
                continue;
            }
            if let Some((a, b)) = intersect_tri_tri(t1.p, t2.p) {
                let qa = quantize(a);
                let qb = quantize(b);
                if qa == qb {
                    continue;
                }
                let key = if qa < qb { (qa, qb) } else { (qb, qa) };
                if seen.insert(key) {
                    segments.push((a, b));
                }
            }
        }
    }

    segments
}

/// Construye dos mallas de cortina vertical `(positiva, negativa)` extruidas desde `z = 0`
/// hasta la altura `z` de la curva o el valor de un integrando `g(x, y, z)`.
pub fn build_curtain_from_segments(
    segments: &[([f32; 3], [f32; 3])],
    integrand: Option<(&CompiledExpr, &[f64])>,
) -> (SurfaceMesh, SurfaceMesh) {
    let mut pos_mesh = SurfaceMesh::default();
    let mut neg_mesh = SurfaceMesh::default();

    for &(a, b) in segments {
        let za = if let Some((expr, params)) = integrand {
            let v = expr.eval(&EvalEnv::xyz(a[0] as f64, a[1] as f64, a[2] as f64).with_params(params));
            if v.is_finite() { v as f32 } else { continue }
        } else {
            a[2]
        };
        let zb = if let Some((expr, params)) = integrand {
            let v = expr.eval(&EvalEnv::xyz(b[0] as f64, b[1] as f64, b[2] as f64).with_params(params));
            if v.is_finite() { v as f32 } else { continue }
        } else {
            b[2]
        };

        let target = if (za + zb) >= 0.0 {
            &mut pos_mesh
        } else {
            &mut neg_mesh
        };

        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let n = normalize3([-dy, dx, 0.0]);

        let base = target.vertices.len() as u32;
        target.vertices.push(Vertex3D { pos: [a[0], a[1], 0.0], normal: n, scalar: 0.0 });
        target.vertices.push(Vertex3D { pos: [b[0], b[1], 0.0], normal: n, scalar: 0.0 });
        target.vertices.push(Vertex3D { pos: [b[0], b[1], zb], normal: n, scalar: 0.0 });
        target.vertices.push(Vertex3D { pos: [a[0], a[1], za], normal: n, scalar: 0.0 });

        target.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    (pos_mesh, neg_mesh)
}

/// Genera un cuadrilátero de plano tangente `z = z0 + fx*(x - x0) + fy*(y - y0)` centrado en `(x0, y0, z0)`.
pub fn build_tangent_plane_mesh(
    x0: f32,
    y0: f32,
    z0: f32,
    fx: f32,
    fy: f32,
    half_size: f32,
) -> SurfaceMesh {
    let n = normalize3([-fx, -fy, 1.0]);
    let corners = [
        (x0 - half_size, y0 - half_size),
        (x0 + half_size, y0 - half_size),
        (x0 + half_size, y0 + half_size),
        (x0 - half_size, y0 + half_size),
    ];

    let mut vertices = Vec::with_capacity(4);
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    for (x, y) in corners {
        let z = z0 + fx * (x - x0) + fy * (y - y0);
        z_min = z_min.min(z);
        z_max = z_max.max(z);
        vertices.push(Vertex3D {
            pos: [x, y, z],
            normal: n,
            scalar: 0.0,
        });
    }

    SurfaceMesh {
        vertices,
        indices: vec![0, 1, 2, 0, 2, 3],
        z_min,
        z_max,
        scalar_max: 1.0,
    }
}

/// Genera un plano de corte vertical `y = val` (`fix_y = true`) o `x = val` (`fix_y = false`).
pub fn build_slice_plane_mesh(
    fix_y: bool,
    val: f32,
    lo: f32,
    hi: f32,
    z_lo: f32,
    z_hi: f32,
) -> SurfaceMesh {
    let (pts, n) = if fix_y {
        (
            [
                [lo, val, z_lo],
                [hi, val, z_lo],
                [hi, val, z_hi],
                [lo, val, z_hi],
            ],
            [0.0, 1.0, 0.0],
        )
    } else {
        (
            [
                [val, lo, z_lo],
                [val, hi, z_lo],
                [val, hi, z_hi],
                [val, lo, z_hi],
            ],
            [1.0, 0.0, 0.0],
        )
    };

    let vertices = pts
        .into_iter()
        .map(|pos| Vertex3D {
            pos,
            normal: n,
            scalar: 0.0,
        })
        .collect();

    SurfaceMesh {
        vertices,
        indices: vec![0, 1, 2, 0, 2, 3],
        z_min: z_lo,
        z_max: z_hi,
        scalar_max: 1.0,
    }
}

/// Muestrea la curva de intersección de `z = f(x, y)` con el plano `y = fixed_val` o `x = fixed_val`.
pub fn sample_slice_curve_3d(
    expr: &CompiledExpr,
    fix_y: bool,
    fixed_val: f64,
    lo: f64,
    hi: f64,
    samples: usize,
    params: &[f64],
) -> Vec<([f32; 3], [f32; 3])> {
    if samples < 2 || hi <= lo {
        return Vec::new();
    }
    let step = (hi - lo) / ((samples - 1) as f64);
    let mut prev: Option<[f32; 3]> = None;
    let mut segs = Vec::with_capacity(samples);

    for i in 0..samples {
        let t = lo + (i as f64) * step;
        let (x, y) = if fix_y { (t, fixed_val) } else { (fixed_val, t) };
        let z = expr.eval(&EvalEnv::xy(x, y).with_params(params));
        if z.is_finite() && z.abs() < 100.0 {
            let p = [x as f32, y as f32, z as f32];
            if let Some(a) = prev {
                segs.push((a, p));
            }
            prev = Some(p);
        } else {
            prev = None;
        }
    }

    segs
}

/// Genera las 4 paredes laterales translúcidas que delimitan el volumen bajo `f1` (hasta `z = 0`)
/// o entre `f1` y `f2` sobre `[x_min, x_max] × [y_min, y_max]`.
#[allow(clippy::too_many_arguments)]
pub fn build_volume_walls_mesh(
    f1: &CompiledExpr,
    f2_opt: Option<(&CompiledExpr, &[f64])>,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    steps: usize,
    p1: &[f64],
) -> SurfaceMesh {
    let n = steps.max(2);
    let mut mesh = SurfaceMesh::default();

    let eval_pair = |x: f64, y: f64| -> Option<(f32, f32)> {
        let z1 = f1.eval(&EvalEnv::xy(x, y).with_params(p1));
        let z2 = if let Some((f2, p2)) = f2_opt {
            f2.eval(&EvalEnv::xy(x, y).with_params(p2))
        } else {
            0.0
        };
        if z1.is_finite() && z2.is_finite() {
            Some((z1 as f32, z2 as f32))
        } else {
            None
        }
    };

    let mut add_wall = |x0: f64, y0: f64, x1: f64, y1: f64, normal: [f32; 3]| {
        for i in 0..n {
            let t0 = (i as f64) / (n as f64);
            let t1 = ((i + 1) as f64) / (n as f64);
            let ax = x0 + t0 * (x1 - x0);
            let ay = y0 + t0 * (y1 - y0);
            let bx = x0 + t1 * (x1 - x0);
            let by = y0 + t1 * (y1 - y0);

            let (Some((za1, za2)), Some((zb1, zb2))) = (eval_pair(ax, ay), eval_pair(bx, by))
            else {
                continue;
            };

            let base = mesh.vertices.len() as u32;
            mesh.vertices.push(Vertex3D { pos: [ax as f32, ay as f32, za2], normal, scalar: 0.0 });
            mesh.vertices.push(Vertex3D { pos: [bx as f32, by as f32, zb2], normal, scalar: 0.0 });
            mesh.vertices.push(Vertex3D { pos: [bx as f32, by as f32, zb1], normal, scalar: 0.0 });
            mesh.vertices.push(Vertex3D { pos: [ax as f32, ay as f32, za1], normal, scalar: 0.0 });
            mesh.indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
        }
    };

    add_wall(x_min, y_min, x_max, y_min, [0.0, -1.0, 0.0]);
    add_wall(x_max, y_min, x_max, y_max, [1.0, 0.0, 0.0]);
    add_wall(x_max, y_max, x_min, y_max, [0.0, 1.0, 0.0]);
    add_wall(x_min, y_max, x_min, y_min, [-1.0, 0.0, 0.0]);

    mesh
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{compile_equation, curve_3d_arc_length, sample_implicit_3d, sample_surface_explicit};

    #[test]
    fn intersects_sphere_and_plane_with_expected_circumference() {
        // Esfera x^2 + y^2 + z^2 = 2 cortada por z = 1 => círculo de radio 1 (perímetro = 2*pi)
        let sphere = compile_equation("x^2 + y^2 + z^2 = 2").unwrap();
        let plane = compile_equation("1").unwrap();
        let m1 = sample_implicit_3d(&sphere, -2.0, 2.0, -2.0, 2.0, -2.0, 2.0, 24, &[]);
        let m2 = sample_surface_explicit(&plane, -2.0, 2.0, -2.0, 2.0, 16, 16, &[]);

        let segs = sample_intersection_meshes(&m1, &m2);
        assert!(!segs.is_empty());
        let len = curve_3d_arc_length(&segs);
        let expected = std::f64::consts::TAU;
        assert!(
            (len - expected).abs() < 0.35,
            "longitud esperada ~{expected}, obtenida {len}"
        );
    }
}
