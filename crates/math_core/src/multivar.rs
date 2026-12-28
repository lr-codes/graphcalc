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

/// Genera un cuadrilátero de plano tangente general centrado en `p0` con normal `normal`
/// (funciona para superficies explícitas, implícitas y paramétricas, incluidos planos verticales).
pub fn build_tangent_plane_general(
    p0: [f32; 3],
    normal: [f32; 3],
    half_size: f32,
) -> SurfaceMesh {
    let n = normalize3(normal);
    let ref_v = if n[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let u = normalize3(cross3(n, ref_v));
    let v = normalize3(cross3(n, u));

    let du = scale3(u, half_size);
    let dv = scale3(v, half_size);

    let corners = [
        sub3(sub3(p0, du), dv),
        sub3(add3(p0, du), dv),
        add3(add3(p0, du), dv),
        add3(sub3(p0, du), dv),
    ];

    let mut vertices = Vec::with_capacity(4);
    let mut z_min = f32::INFINITY;
    let mut z_max = f32::NEG_INFINITY;
    for pos in corners {
        z_min = z_min.min(pos[2]);
        z_max = z_max.max(pos[2]);
        vertices.push(Vertex3D {
            pos,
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

/// Genera un bloque 3D cerrado (tapa superior, tapa inferior y paredes laterales)
/// para el volumen entre `z_low(x, y)` y `z_high(x, y)` sobre una rejilla `(nx × ny)`,
/// con normales suaves en tapas y ligero margen interior para evitar z-fighting con S1/S2.
fn build_block_from_height_grid(
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    nx: usize,
    ny: usize,
    z_lo: &[Option<f32>],
    z_hi: &[Option<f32>],
) -> SurfaceMesh {
    let mut mesh = SurfaceMesh::default();
    if nx < 2 || ny < 2 {
        return mesh;
    }

    let dx = ((x_max - x_min) / ((nx - 1) as f64)) as f32;
    let dy = ((y_max - y_min) / ((ny - 1) as f64)) as f32;
    let idx = |ix: usize, iy: usize| iy * nx + ix;

    // Ligero encogimiento vertical interior para que el bloque nunca compita en z-buffer con S1/S2
    let mut lo_in = vec![None; nx * ny];
    let mut hi_in = vec![None; nx * ny];
    for i in 0..(nx * ny) {
        if let (Some(l), Some(h)) = (z_lo[i], z_hi[i]) {
            let gap = h - l;
            let inset = (gap * 0.02).min(0.008);
            lo_in[i] = Some(l + inset);
            hi_in[i] = Some(h - inset);
        }
    }

    let smooth_normal = |grid: &[Option<f32>], ix: usize, iy: usize, flip: bool| -> [f32; 3] {
        let c = grid[idx(ix, iy)].unwrap_or(0.0);
        let xl = if ix > 0 { grid[idx(ix - 1, iy)].unwrap_or(c) } else { c };
        let xr = if ix + 1 < nx { grid[idx(ix + 1, iy)].unwrap_or(c) } else { c };
        let yd = if iy > 0 { grid[idx(ix, iy - 1)].unwrap_or(c) } else { c };
        let yu = if iy + 1 < ny { grid[idx(ix, iy + 1)].unwrap_or(c) } else { c };
        let sx = if ix > 0 && ix + 1 < nx { 2.0 * dx } else { dx };
        let sy = if iy > 0 && iy + 1 < ny { 2.0 * dy } else { dy };
        let gx = (xr - xl) / sx.max(1e-6);
        let gy = (yu - yd) / sy.max(1e-6);
        let n = normalize3([-gx, -gy, 1.0]);
        if flip {
            [-n[0], -n[1], -n[2]]
        } else {
            n
        }
    };

    fn push_quad(mesh: &mut SurfaceMesh, pts: [[f32; 3]; 4], norms: [[f32; 3]; 4]) {
        let base = mesh.vertices.len() as u32;
        for k in 0..4 {
            mesh.vertices.push(Vertex3D {
                pos: pts[k],
                normal: norms[k],
                scalar: 0.0,
            });
        }
        mesh.indices
            .extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    fn push_quad_flat(
        mesh: &mut SurfaceMesh,
        p0: [f32; 3],
        p1: [f32; 3],
        p2: [f32; 3],
        p3: [f32; 3],
    ) {
        let n = normalize3(cross3(sub3(p1, p0), sub3(p2, p0)));
        push_quad(mesh, [p0, p1, p2, p3], [n; 4]);
    }

    let cell_valid = |cx: isize, cy: isize| -> bool {
        if cx < 0 || cy < 0 || cx >= (nx - 1) as isize || cy >= (ny - 1) as isize {
            return false;
        }
        let ux = cx as usize;
        let uy = cy as usize;
        hi_in[idx(ux, uy)].is_some()
            && hi_in[idx(ux + 1, uy)].is_some()
            && hi_in[idx(ux + 1, uy + 1)].is_some()
            && hi_in[idx(ux, uy + 1)].is_some()
            && lo_in[idx(ux, uy)].is_some()
            && lo_in[idx(ux + 1, uy)].is_some()
            && lo_in[idx(ux + 1, uy + 1)].is_some()
            && lo_in[idx(ux, uy + 1)].is_some()
    };

    // 1. Tapas superior e inferior con normales suaves + paredes en el contorno
    //    (incluye triángulos diagonales en celdas con 3/4 esquinas válidas para suavizar bordes curvos)
    for iy in 0..(ny - 1) {
        let y0 = (y_min as f32) + (iy as f32) * dy;
        let y1 = (y_min as f32) + ((iy + 1) as f32) * dy;
        for ix in 0..(nx - 1) {
            let x0 = (x_min as f32) + (ix as f32) * dx;
            let x1 = (x_min as f32) + ((ix + 1) as f32) * dx;

            let c00 = idx(ix, iy);
            let c10 = idx(ix + 1, iy);
            let c11 = idx(ix + 1, iy + 1);
            let c01 = idx(ix, iy + 1);

            let v00 = hi_in[c00].is_some() && lo_in[c00].is_some();
            let v10 = hi_in[c10].is_some() && lo_in[c10].is_some();
            let v11 = hi_in[c11].is_some() && lo_in[c11].is_some();
            let v01 = hi_in[c01].is_some() && lo_in[c01].is_some();

            let valid_count = (v00 as u8) + (v10 as u8) + (v11 as u8) + (v01 as u8);
            if valid_count < 3 {
                continue;
            }

            if valid_count == 4 {
                let (h00, h10, h11, h01) = (
                    hi_in[c00].unwrap(),
                    hi_in[c10].unwrap(),
                    hi_in[c11].unwrap(),
                    hi_in[c01].unwrap(),
                );
                let (l00, l10, l11, l01) = (
                    lo_in[c00].unwrap(),
                    lo_in[c10].unwrap(),
                    lo_in[c11].unwrap(),
                    lo_in[c01].unwrap(),
                );

                // Tapa superior suave
                push_quad(
                    &mut mesh,
                    [[x0, y0, h00], [x1, y0, h10], [x1, y1, h11], [x0, y1, h01]],
                    [
                        smooth_normal(&hi_in, ix, iy, false),
                        smooth_normal(&hi_in, ix + 1, iy, false),
                        smooth_normal(&hi_in, ix + 1, iy + 1, false),
                        smooth_normal(&hi_in, ix, iy + 1, false),
                    ],
                );

                // Tapa inferior suave (normal hacia abajo)
                push_quad(
                    &mut mesh,
                    [[x0, y0, l00], [x0, y1, l01], [x1, y1, l11], [x1, y0, l10]],
                    [
                        smooth_normal(&lo_in, ix, iy, true),
                        smooth_normal(&lo_in, ix, iy + 1, true),
                        smooth_normal(&lo_in, ix + 1, iy + 1, true),
                        smooth_normal(&lo_in, ix + 1, iy, true),
                    ],
                );

                // Paredes laterales en bordes de la región
                if !cell_valid(ix as isize, iy as isize - 1) {
                    push_quad_flat(&mut mesh, [x0, y0, l00], [x1, y0, l10], [x1, y0, h10], [x0, y0, h00]);
                }
                if !cell_valid(ix as isize + 1, iy as isize) {
                    push_quad_flat(&mut mesh, [x1, y0, l10], [x1, y1, l11], [x1, y1, h11], [x1, y0, h10]);
                }
                if !cell_valid(ix as isize, iy as isize + 1) {
                    push_quad_flat(&mut mesh, [x1, y1, l11], [x0, y1, l01], [x0, y1, h01], [x1, y1, h11]);
                }
                if !cell_valid(ix as isize - 1, iy as isize) {
                    push_quad_flat(&mut mesh, [x0, y1, l01], [x0, y0, l00], [x0, y0, h00], [x0, y1, h01]);
                }
            } else {
                // Celda parcial con 3 esquinas válidas: emitir triángulo diagonal + pared diagonal
                let corners = [
                    (v00, x0, y0, c00, ix, iy),
                    (v10, x1, y0, c10, ix + 1, iy),
                    (v11, x1, y1, c11, ix + 1, iy + 1),
                    (v01, x0, y1, c01, ix, iy + 1),
                ];
                let missing = corners.iter().position(|c| !c.0).unwrap();
                let a = corners[(missing + 1) % 4];
                let b = corners[(missing + 2) % 4];
                let c = corners[(missing + 3) % 4];

                let (ha, hb, hc) = (hi_in[a.3].unwrap(), hi_in[b.3].unwrap(), hi_in[c.3].unwrap());
                let (la, lb, lc) = (lo_in[a.3].unwrap(), lo_in[b.3].unwrap(), lo_in[c.3].unwrap());

                // Triángulo superior
                let base_t = mesh.vertices.len() as u32;
                for (pt, gx, gy) in [
                    ([a.1, a.2, ha], a.4, a.5),
                    ([b.1, b.2, hb], b.4, b.5),
                    ([c.1, c.2, hc], c.4, c.5),
                ] {
                    mesh.vertices.push(Vertex3D {
                        pos: pt,
                        normal: smooth_normal(&hi_in, gx, gy, false),
                        scalar: 0.0,
                    });
                }
                mesh.indices.extend_from_slice(&[base_t, base_t + 1, base_t + 2]);

                // Triángulo inferior
                let base_b = mesh.vertices.len() as u32;
                for (pt, gx, gy) in [
                    ([a.1, a.2, la], a.4, a.5),
                    ([c.1, c.2, lc], c.4, c.5),
                    ([b.1, b.2, lb], b.4, b.5),
                ] {
                    mesh.vertices.push(Vertex3D {
                        pos: pt,
                        normal: smooth_normal(&lo_in, gx, gy, true),
                        scalar: 0.0,
                    });
                }
                mesh.indices.extend_from_slice(&[base_b, base_b + 1, base_b + 2]);

                // Pared diagonal cerrando el borde curvo entre c y a
                push_quad_flat(&mut mesh, [c.1, c.2, lc], [a.1, a.2, la], [a.1, a.2, ha], [c.1, c.2, hc]);
            }
        }
    }

    mesh
}

/// Genera un bloque 3D sólido cerrado bajo `f1` (hasta `z = 0`) o entre `f1` y `f2`
/// sobre `[x_min, x_max] × [y_min, y_max]`.
#[allow(clippy::too_many_arguments)]
pub fn build_volume_block_explicit(
    f1: &CompiledExpr,
    f2_opt: Option<(&CompiledExpr, &[f64])>,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    res: usize,
    p1: &[f64],
) -> SurfaceMesh {
    let n = res.clamp(8, 128);
    let dx = (x_max - x_min) / ((n - 1) as f64);
    let dy = (y_max - y_min) / ((n - 1) as f64);
    let mut z_lo = vec![None; n * n];
    let mut z_hi = vec![None; n * n];

    for iy in 0..n {
        let y = y_min + (iy as f64) * dy;
        for ix in 0..n {
            let x = x_min + (ix as f64) * dx;
            let z1 = f1.eval(&EvalEnv::xy(x, y).with_params(p1));
            let z2 = if let Some((f2, p2)) = f2_opt {
                f2.eval(&EvalEnv::xy(x, y).with_params(p2))
            } else {
                0.0
            };
            if z1.is_finite() && z2.is_finite() {
                let lo = z1.min(z2) as f32;
                let hi = z1.max(z2) as f32;
                z_lo[iy * n + ix] = Some(lo);
                z_hi[iy * n + ix] = Some(hi);
            }
        }
    }

    build_block_from_height_grid(x_min, x_max, y_min, y_max, n, n, &z_lo, &z_hi)
}

/// Proyecta cualquier malla 3D (explícita, implícita o paramétrica) sobre una rejilla XY
/// obteniendo `(z_min_grid, z_max_grid)` en cada punto cubierto.
fn rasterize_mesh_z_bounds(
    mesh: &SurfaceMesh,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    n: usize,
) -> (Vec<Option<f32>>, Vec<Option<f32>>) {
    let mut z_lo: Vec<Option<f32>> = vec![None; n * n];
    let mut z_hi: Vec<Option<f32>> = vec![None; n * n];
    if mesh.indices.is_empty() || x_max <= x_min || y_max <= y_min || n < 2 {
        return (z_lo, z_hi);
    }

    let dx = (x_max - x_min) / ((n - 1) as f64);
    let dy = (y_max - y_min) / ((n - 1) as f64);

    for tri in mesh.indices.chunks_exact(3) {
        let a = mesh.vertices[tri[0] as usize].pos;
        let b = mesh.vertices[tri[1] as usize].pos;
        let c = mesh.vertices[tri[2] as usize].pos;

        let tmin_x = a[0].min(b[0]).min(c[0]) as f64;
        let tmax_x = a[0].max(b[0]).max(c[0]) as f64;
        let tmin_y = a[1].min(b[1]).min(c[1]) as f64;
        let tmax_y = a[1].max(b[1]).max(c[1]) as f64;

        if tmax_x < x_min || tmin_x > x_max || tmax_y < y_min || tmin_y > y_max {
            continue;
        }

        let ix0 = (((tmin_x - x_min) / dx).floor() as isize).clamp(0, (n - 1) as isize) as usize;
        let ix1 = (((tmax_x - x_min) / dx).ceil() as isize).clamp(0, (n - 1) as isize) as usize;
        let iy0 = (((tmin_y - y_min) / dy).floor() as isize).clamp(0, (n - 1) as isize) as usize;
        let iy1 = (((tmax_y - y_min) / dy).ceil() as isize).clamp(0, (n - 1) as isize) as usize;

        let denom = ((b[1] - c[1]) * (a[0] - c[0]) + (c[0] - b[0]) * (a[1] - c[1])) as f64;
        if denom.abs() < 1e-10 {
            continue;
        }

        for iy in iy0..=iy1 {
            let py = y_min + (iy as f64) * dy;
            for ix in ix0..=ix1 {
                let px = x_min + (ix as f64) * dx;
                let w0 = (((b[1] - c[1]) as f64) * (px - c[0] as f64)
                    + ((c[0] - b[0]) as f64) * (py - c[1] as f64))
                    / denom;
                let w1 = (((c[1] - a[1]) as f64) * (px - c[0] as f64)
                    + ((a[0] - c[0]) as f64) * (py - c[1] as f64))
                    / denom;
                let w2 = 1.0 - w0 - w1;

                if w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 {
                    let z = (w0 * a[2] as f64 + w1 * b[2] as f64 + w2 * c[2] as f64) as f32;
                    let slot = iy * n + ix;
                    z_lo[slot] = Some(z_lo[slot].map_or(z, |cur| cur.min(z)));
                    z_hi[slot] = Some(z_hi[slot].map_or(z, |cur| cur.max(z)));
                }
            }
        }
    }

    (z_lo, z_hi)
}

/// Calcula `(volumen_con_signo, volumen_absoluto, malla_bloque)` para CUALQUIER superficie 3D
/// (explícita, implícita o paramétrica) o entre CUALQUIER par de superficies `m1` y `m2`.
#[allow(clippy::too_many_arguments)]
pub fn compute_mesh_volume_and_block(
    m1: &SurfaceMesh,
    m2_opt: Option<&SurfaceMesh>,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    res: usize,
) -> (f64, f64, SurfaceMesh) {
    let n = res.clamp(12, 128);
    let (lo1, hi1) = rasterize_mesh_z_bounds(m1, x_min, x_max, y_min, y_max, n);
    let mut z_lo = vec![None; n * n];
    let mut z_hi = vec![None; n * n];

    let dx = (x_max - x_min) / ((n - 1) as f64);
    let dy = (y_max - y_min) / ((n - 1) as f64);
    let cell_area = dx * dy;

    let mut signed_sum = 0.0_f64;
    let mut abs_sum = 0.0_f64;

    if let Some(m2) = m2_opt {
        let (lo2, hi2) = rasterize_mesh_z_bounds(m2, x_min, x_max, y_min, y_max, n);
        for i in 0..(n * n) {
            if let (Some(h1), Some(h2)) = (hi1[i], hi2[i]) {
                let z1 = if let Some(l1) = lo1[i] {
                    if (h1 - l1).abs() > 1e-3 { 0.5 * (h1 + l1) } else { h1 }
                } else {
                    h1
                };
                let z2 = if let Some(l2) = lo2[i] {
                    if (h2 - l2).abs() > 1e-3 { 0.5 * (h2 + l2) } else { h2 }
                } else {
                    h2
                };
                // Si ambas tienen rango vertical (e.g. dos hojas), usar las cotas exteriores/interiores
                let (a, b) = if (h1 - lo1[i].unwrap_or(h1)).abs() > 1e-2
                    || (h2 - lo2[i].unwrap_or(h2)).abs() > 1e-2
                {
                    (h1, h2)
                } else {
                    (z1, z2)
                };
                z_lo[i] = Some(a.min(b));
                z_hi[i] = Some(a.max(b));
            }
        }
        // Integrar por regla del trapecio 2D sobre celdas válidas
        for iy in 0..(n - 1) {
            for ix in 0..(n - 1) {
                let ids = [iy * n + ix, iy * n + ix + 1, (iy + 1) * n + ix, (iy + 1) * n + ix + 1];
                if ids.iter().all(|&k| hi1[k].is_some() && hi2[k].is_some()) {
                    let avg_signed: f64 = ids
                        .iter()
                        .map(|&k| (hi1[k].unwrap() - hi2[k].unwrap()) as f64)
                        .sum::<f64>()
                        * 0.25;
                    let avg_abs: f64 = ids
                        .iter()
                        .map(|&k| (hi1[k].unwrap() - hi2[k].unwrap()).abs() as f64)
                        .sum::<f64>()
                        * 0.25;
                    signed_sum += avg_signed * cell_area;
                    abs_sum += avg_abs * cell_area;
                }
            }
        }
    } else {
        // Una sola superficie: si es cerrada/multicapa (como esfera, toro, cono), usar [lo1, hi1];
        // si es una sola hoja, usar [0, hi1].
        let is_multisheet = (0..(n * n))
            .filter_map(|i| Some((hi1[i]? - lo1[i]?).abs()))
            .any(|d| d > 0.05);

        for i in 0..(n * n) {
            if let (Some(l), Some(h)) = (lo1[i], hi1[i]) {
                if is_multisheet {
                    z_lo[i] = Some(l);
                    z_hi[i] = Some(h);
                } else {
                    z_lo[i] = Some(h.min(0.0));
                    z_hi[i] = Some(h.max(0.0));
                }
            }
        }

        for iy in 0..(n - 1) {
            for ix in 0..(n - 1) {
                let ids = [iy * n + ix, iy * n + ix + 1, (iy + 1) * n + ix, (iy + 1) * n + ix + 1];
                if ids.iter().all(|&k| z_lo[k].is_some() && z_hi[k].is_some()) {
                    if is_multisheet {
                        let avg_h: f64 = ids
                            .iter()
                            .map(|&k| (z_hi[k].unwrap() - z_lo[k].unwrap()) as f64)
                            .sum::<f64>()
                            * 0.25;
                        signed_sum += avg_h * cell_area;
                        abs_sum += avg_h * cell_area;
                    } else {
                        let avg_signed: f64 = ids
                            .iter()
                            .map(|&k| hi1[k].unwrap() as f64)
                            .sum::<f64>()
                            * 0.25;
                        let avg_abs: f64 = ids
                            .iter()
                            .map(|&k| hi1[k].unwrap().abs() as f64)
                            .sum::<f64>()
                            * 0.25;
                        signed_sum += avg_signed * cell_area;
                        abs_sum += avg_abs * cell_area;
                    }
                }
            }
        }
    }

    let block = build_block_from_height_grid(x_min, x_max, y_min, y_max, n, n, &z_lo, &z_hi);
    (signed_sum, abs_sum, block)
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

    #[test]
    fn computes_volume_and_solid_block_for_implicit_sphere() {
        // Esfera unidad x^2 + y^2 + z^2 = 1 => volumen = 4/3 * pi ≈ 4.1888
        let sphere = compile_equation("x^2 + y^2 + z^2 = 1").unwrap();
        let m = sample_implicit_3d(&sphere, -1.2, 1.2, -1.2, 1.2, -1.2, 1.2, 24, &[]);
        let (signed, abs_v, block) =
            compute_mesh_volume_and_block(&m, None, -1.2, 1.2, -1.2, 1.2, 32);
        let expected = 4.0 * std::f64::consts::PI / 3.0;
        assert!(!block.indices.is_empty());
        assert!(
            (abs_v - expected).abs() < 0.35,
            "volumen de esfera esperado ~{expected}, obtenido {abs_v} (signed={signed})"
        );
    }
}
