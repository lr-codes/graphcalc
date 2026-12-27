//! Generación de geometría 2D (curvas explícitas, paramétricas y particiones de Riemann).

use crate::integrate::RiemannMethod;
use crate::vm::{CompiledExpr, EvalEnv};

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
}
