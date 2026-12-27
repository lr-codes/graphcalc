//! Integración numérica 1D: sumas de Riemann, regla de Simpson compuesta
//! y cuadratura de Gauss-Legendre (compuesta y adaptativa).

use crate::vm::{CompiledExpr, EvalEnv};

/// Método de aproximación para sumas de Riemann y trapecios (uso didáctico y visual).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RiemannMethod {
    Left,
    Right,
    Midpoint,
    Trapezoid,
}

/// Calcula la suma de Riemann (o regla del trapecio) de `f` en `[a, b]` con `n` subintervalos.
pub fn riemann_sum<F>(f: F, a: f64, b: f64, n: usize, method: RiemannMethod) -> f64
where
    F: Fn(f64) -> f64,
{
    if n == 0 || (b - a).abs() == 0.0 {
        return 0.0;
    }

    let h = (b - a) / (n as f64);
    match method {
        RiemannMethod::Left => {
            let mut sum = 0.0;
            for i in 0..n {
                sum += f(a + (i as f64) * h);
            }
            sum * h
        }
        RiemannMethod::Right => {
            let mut sum = 0.0;
            for i in 1..=n {
                sum += f(a + (i as f64) * h);
            }
            sum * h
        }
        RiemannMethod::Midpoint => {
            let mut sum = 0.0;
            for i in 0..n {
                sum += f(a + ((i as f64) + 0.5) * h);
            }
            sum * h
        }
        RiemannMethod::Trapezoid => {
            let mut sum = 0.5 * (f(a) + f(b));
            for i in 1..n {
                sum += f(a + (i as f64) * h);
            }
            sum * h
        }
    }
}

/// Regla de Simpson compuesta sobre `[a, b]`.
///
/// Si `n` es impar se redondea hacia arriba al siguiente entero par.
pub fn simpson<F>(f: F, a: f64, b: f64, n: usize) -> f64
where
    F: Fn(f64) -> f64,
{
    if n == 0 || (b - a).abs() == 0.0 {
        return 0.0;
    }

    let n_even = if n % 2 == 0 { n } else { n + 1 };
    let h = (b - a) / (n_even as f64);
    let mut sum = f(a) + f(b);

    for i in 1..n_even {
        let x = a + (i as f64) * h;
        let coeff = if i % 2 == 0 { 2.0 } else { 4.0 };
        sum += coeff * f(x);
    }

    sum * h / 3.0
}

// Nodos y pesos de cuadratura de Gauss-Legendre de 8 puntos en [-1, 1]
// (exacta para polinomios hasta grado 15 en cada panel).
const GL8_NODES: [f64; 8] = [
    -0.9602898564975363,
    -0.7966664774136267,
    -0.5255324099163290,
    -0.1834346424956498,
    0.1834346424956498,
    0.5255324099163290,
    0.7966664774136267,
    0.9602898564975363,
];

const GL8_WEIGHTS: [f64; 8] = [
    0.10122853629037626,
    0.22238103445337447,
    0.31370664587788729,
    0.36268378337836198,
    0.36268378337836198,
    0.31370664587788729,
    0.22238103445337447,
    0.10122853629037626,
];

#[inline]
fn gl8_panel<F: Fn(f64) -> f64>(f: &F, a: f64, b: f64) -> f64 {
    let half = 0.5 * (b - a);
    let mid = 0.5 * (a + b);
    let mut acc = 0.0;
    for i in 0..8 {
        acc += GL8_WEIGHTS[i] * f(mid + half * GL8_NODES[i]);
    }
    acc * half
}

/// Cuadratura compuesta de Gauss-Legendre de 8 puntos sobre `[a, b]` con `panels` subintervalos.
pub fn gauss_legendre<F>(f: F, a: f64, b: f64, panels: usize) -> f64
where
    F: Fn(f64) -> f64,
{
    if panels == 0 || (b - a).abs() == 0.0 {
        return 0.0;
    }

    let h = (b - a) / (panels as f64);
    let mut total = 0.0;
    for i in 0..panels {
        let x0 = a + (i as f64) * h;
        let x1 = if i + 1 == panels { b } else { x0 + h };
        total += gl8_panel(&f, x0, x1);
    }
    total
}

/// Cuadratura adaptativa de Gauss-Legendre de 8 puntos sobre `[a, b]`.
///
/// Subdivide dinámicamente los subintervalos hasta alcanzar `tol` o `max_depth`.
pub fn adaptive_gauss_legendre<F>(f: F, a: f64, b: f64, tol: f64, max_depth: usize) -> f64
where
    F: Fn(f64) -> f64,
{
    if (b - a).abs() == 0.0 {
        return 0.0;
    }
    let whole = gl8_panel(&f, a, b);
    adaptive_gl8_rec(&f, a, b, whole, tol, max_depth)
}

fn adaptive_gl8_rec<F: Fn(f64) -> f64>(
    f: &F,
    a: f64,
    b: f64,
    whole: f64,
    tol: f64,
    depth: usize,
) -> f64 {
    let mid = 0.5 * (a + b);
    let left = gl8_panel(f, a, mid);
    let right = gl8_panel(f, mid, b);
    let refined = left + right;

    if depth == 0 || (refined - whole).abs() <= tol || !refined.is_finite() {
        refined
    } else {
        adaptive_gl8_rec(f, a, mid, left, tol * 0.5, depth - 1)
            + adaptive_gl8_rec(f, mid, b, right, tol * 0.5, depth - 1)
    }
}

/// Integrador 1D por defecto de alta precisión (Gauss-Legendre adaptativo, tolerancia `1e-12`).
pub fn integrate_1d<F>(f: F, a: f64, b: f64) -> f64
where
    F: Fn(f64) -> f64,
{
    adaptive_gauss_legendre(f, a, b, 1e-12, 12)
}

/// Integra una `CompiledExpr` respecto a `x` en `[a, b]` con los parámetros dados.
pub fn integrate_expr_1d(expr: &CompiledExpr, a: f64, b: f64, params: &[f64]) -> f64 {
    integrate_1d(|x| expr.eval(&EvalEnv::x(x).with_params(params)), a, b)
}

/// Calcula la suma de Riemann de una `CompiledExpr` respecto a `x` en `[a, b]`.
pub fn riemann_expr_1d(
    expr: &CompiledExpr,
    a: f64,
    b: f64,
    n: usize,
    method: RiemannMethod,
    params: &[f64],
) -> f64 {
    riemann_sum(
        |x| expr.eval(&EvalEnv::x(x).with_params(params)),
        a,
        b,
        n,
        method,
    )
}

/// Cuadratura 2D compuesta de Gauss-Legendre (8×8 puntos por panel) sobre `[x_min, x_max] × [y_min, y_max]`.
pub fn integrate_2d_rect<F>(
    f: F,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    panels_x: usize,
    panels_y: usize,
) -> f64
where
    F: Fn(f64, f64) -> f64,
{
    if panels_x == 0 || panels_y == 0 || (x_max - x_min).abs() == 0.0 || (y_max - y_min).abs() == 0.0
    {
        return 0.0;
    }

    let hx = (x_max - x_min) / (panels_x as f64);
    let hy = (y_max - y_min) / (panels_y as f64);
    let mut total = 0.0;

    for iy in 0..panels_y {
        let y0 = y_min + (iy as f64) * hy;
        let y1 = if iy + 1 == panels_y { y_max } else { y0 + hy };
        let half_y = 0.5 * (y1 - y0);
        let mid_y = 0.5 * (y0 + y1);

        for ix in 0..panels_x {
            let x0 = x_min + (ix as f64) * hx;
            let x1 = if ix + 1 == panels_x { x_max } else { x0 + hx };
            let half_x = 0.5 * (x1 - x0);
            let mid_x = 0.5 * (x0 + x1);

            let mut panel_acc = 0.0;
            for ky in 0..8 {
                let y = mid_y + half_y * GL8_NODES[ky];
                let wy = GL8_WEIGHTS[ky];
                let mut row_acc = 0.0;
                for kx in 0..8 {
                    let x = mid_x + half_x * GL8_NODES[kx];
                    let val = f(x, y);
                    if val.is_finite() {
                        row_acc += GL8_WEIGHTS[kx] * val;
                    }
                }
                panel_acc += wy * row_acc;
            }
            total += panel_acc * half_x * half_y;
        }
    }

    total
}

/// Calcula `(volumen_con_signo, volumen_absoluto)` bajo `z = f(x, y)` sobre `[x_min, x_max] × [y_min, y_max]`.
pub fn volume_under_surface(
    expr: &CompiledExpr,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    params: &[f64],
) -> (f64, f64) {
    let signed = integrate_2d_rect(
        |x, y| expr.eval(&EvalEnv::xy(x, y).with_params(params)),
        x_min,
        x_max,
        y_min,
        y_max,
        5,
        5,
    );
    let abs_vol = integrate_2d_rect(
        |x, y| expr.eval(&EvalEnv::xy(x, y).with_params(params)).abs(),
        x_min,
        x_max,
        y_min,
        y_max,
        5,
        5,
    );
    (signed, abs_vol)
}

/// Calcula `(integral_diferencia, volumen_entre_superficies)` para `f1 - f2` y `|f1 - f2|`.
#[allow(clippy::too_many_arguments)]
pub fn volume_between_surfaces(
    expr1: &CompiledExpr,
    expr2: &CompiledExpr,
    x_min: f64,
    x_max: f64,
    y_min: f64,
    y_max: f64,
    p1: &[f64],
    p2: &[f64],
) -> (f64, f64) {
    let signed = integrate_2d_rect(
        |x, y| {
            expr1.eval(&EvalEnv::xy(x, y).with_params(p1))
                - expr2.eval(&EvalEnv::xy(x, y).with_params(p2))
        },
        x_min,
        x_max,
        y_min,
        y_max,
        5,
        5,
    );
    let abs_vol = integrate_2d_rect(
        |x, y| {
            (expr1.eval(&EvalEnv::xy(x, y).with_params(p1))
                - expr2.eval(&EvalEnv::xy(x, y).with_params(p2)))
            .abs()
        },
        x_min,
        x_max,
        y_min,
        y_max,
        5,
        5,
    );
    (signed, abs_vol)
}

/// Longitud de arco total `∫_C ds` de una lista de segmentos 3D.
pub fn curve_3d_arc_length(segments: &[([f32; 3], [f32; 3])]) -> f64 {
    segments
        .iter()
        .map(|(a, b)| {
            let dx = (b[0] - a[0]) as f64;
            let dy = (b[1] - a[1]) as f64;
            let dz = (b[2] - a[2]) as f64;
            (dx * dx + dy * dy + dz * dz).sqrt()
        })
        .sum()
}

/// Calcula la integral de línea escalar `∫_C g(x, y, z) ds` sobre segmentos 3D
/// usando cuadratura de punto medio en cada segmento.
pub fn line_integral_over_segments(
    segments: &[([f32; 3], [f32; 3])],
    integrand: &CompiledExpr,
    params: &[f64],
) -> f64 {
    let mut total = 0.0;
    for (a, b) in segments {
        let dx = (b[0] - a[0]) as f64;
        let dy = (b[1] - a[1]) as f64;
        let dz = (b[2] - a[2]) as f64;
        let ds = (dx * dx + dy * dy + dz * dz).sqrt();
        if ds <= 1e-12 {
            continue;
        }
        let mx = 0.5 * ((a[0] + b[0]) as f64);
        let my = 0.5 * ((a[1] + b[1]) as f64);
        let mz = 0.5 * ((a[2] + b[2]) as f64);
        let val = integrand.eval(&EvalEnv::xyz(mx, my, mz).with_params(params));
        if val.is_finite() {
            total += val * ds;
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn assert_close(a: f64, b: f64, tol: f64) {
        assert!(
            (a - b).abs() <= tol,
            "expected {a} to be within {tol} of {b} (diff = {})",
            (a - b).abs()
        );
    }

    #[test]
    fn gauss_legendre_exact_for_high_degree_polynomials() {
        // ∫_0^1 x^14 dx = 1/15
        let val = gauss_legendre(|x| x.powi(14), 0.0, 1.0, 1);
        assert_close(val, 1.0 / 15.0, 1e-15);
    }

    #[test]
    fn integrates_trigonometric_and_exponential() {
        // ∫_0^pi sin(x) dx = 2
        assert_close(integrate_1d(f64::sin, 0.0, PI), 2.0, 1e-13);

        // ∫_0^1 e^x dx = e - 1
        assert_close(
            integrate_1d(f64::exp, 0.0, 1.0),
            std::f64::consts::E - 1.0,
            1e-13,
        );

        // ∫_-1^1 1 / (1 + 25x^2) dx = (2/5) * atan(5) (función de Runge)
        let runge_exact = 0.4 * 5.0_f64.atan();
        let runge_num = integrate_1d(|x| 1.0 / (1.0 + 25.0 * x * x), -1.0, 1.0);
        assert_close(runge_num, runge_exact, 1e-11);
    }

    #[test]
    fn simpson_and_riemann_converge() {
        // ∫_0^2 x^3 dx = 4
        let s = simpson(|x| x * x * x, 0.0, 2.0, 10);
        assert_close(s, 4.0, 1e-12);

        let left = riemann_sum(|x| x * x, 0.0, 1.0, 1000, RiemannMethod::Left);
        let right = riemann_sum(|x| x * x, 0.0, 1.0, 1000, RiemannMethod::Right);
        let mid = riemann_sum(|x| x * x, 0.0, 1.0, 1000, RiemannMethod::Midpoint);
        let trap = riemann_sum(|x| x * x, 0.0, 1.0, 1000, RiemannMethod::Trapezoid);
        let exact = 1.0 / 3.0;

        assert!(left < exact && exact < right);
        assert_close(mid, exact, 1e-6);
        assert_close(trap, exact, 1e-6);
    }

    #[test]
    fn integrates_compiled_expression() {
        let expr = CompiledExpr::compile("a * sin(x)^2").unwrap();
        // ∫_0^pi a * sin^2(x) dx = a * pi / 2
        let val = integrate_expr_1d(&expr, 0.0, PI, &[3.0]);
        assert_close(val, 1.5 * PI, 1e-12);
    }

    #[test]
    fn integrates_2d_volume_under_and_between_surfaces() {
        // ∫_0^1 ∫_0^2 (x^2 + y) dx dy = [x^3/3]_0^1 * 2 + 1 * [y^2/2]_0^2 = 2/3 + 2 = 8/3
        let f1 = CompiledExpr::compile("x^2 + y").unwrap();
        let (signed, abs_v) = volume_under_surface(&f1, 0.0, 1.0, 0.0, 2.0, &[]);
        assert_close(signed, 8.0 / 3.0, 1e-12);
        assert_close(abs_v, 8.0 / 3.0, 1e-12);

        // Entre z = 2 y z = 0 sobre [-1, 1] x [-1, 1] -> volumen = 8
        let top = CompiledExpr::compile("2").unwrap();
        let bot = CompiledExpr::compile("0").unwrap();
        let (diff, abs_diff) = volume_between_surfaces(&top, &bot, -1.0, 1.0, -1.0, 1.0, &[], &[]);
        assert_close(diff, 8.0, 1e-12);
        assert_close(abs_diff, 8.0, 1e-12);
    }
}
