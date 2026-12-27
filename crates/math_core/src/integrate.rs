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
}
