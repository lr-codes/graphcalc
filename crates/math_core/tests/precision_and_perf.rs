use math_core::{
    compile, integrate_expr_1d, riemann_expr_1d, DualEnv, EvalEnv, RiemannMethod,
};
use std::f64::consts::{E, PI};
use std::time::Instant;

const EPS: f64 = 1e-12;

fn assert_close(a: f64, b: f64, tol: f64) {
    assert!(
        (a - b).abs() <= tol,
        "expected {a} to be within {tol} of {b} (diff = {})",
        (a - b).abs()
    );
}

#[test]
fn end_to_end_implicit_mul_and_constants() {
    let expr = compile("2x(x + 1) - (x - 1)(x + 1) + 2π - e").unwrap();
    let x = 3.25;
    let expected = 2.0 * x * (x + 1.0) - (x - 1.0) * (x + 1.0) + 2.0 * PI - E;
    assert_close(expr.eval_1d(x), expected, EPS);
}

#[test]
fn all_builtin_functions_value_and_derivative() {
    let expr = compile(
        "sin(x) + cos(x) + tan(x) + asin(x) + acos(x) + atan(x) \
         + sinh(x) + cosh(x) + tanh(x) + exp(x) + ln(x) + log10(x) \
         + sqrt(x) + abs(-x)",
    )
    .unwrap();

    let x = 0.4;
    let d = expr.eval_deriv_1d(x);

    let expected_val = x.sin()
        + x.cos()
        + x.tan()
        + x.asin()
        + x.acos()
        + x.atan()
        + x.sinh()
        + x.cosh()
        + x.tanh()
        + x.exp()
        + x.ln()
        + x.log10()
        + x.sqrt()
        + (-x).abs();

    // Nota: d/dx [asin(x) + acos(x)] = 0, d/dx [abs(-x)] = 1 para x > 0
    let expected_der = x.cos()
        - x.sin()
        + 1.0 / (x.cos() * x.cos())
        + 1.0 / (1.0 + x * x)
        + x.cosh()
        + x.sinh()
        + (1.0 - x.tanh().powi(2))
        + x.exp()
        + 1.0 / x
        + 1.0 / (x * 10.0_f64.ln())
        + 0.5 / x.sqrt()
        + 1.0;

    assert_close(d.val, expected_val, EPS);
    assert_close(d.der, expected_der, EPS);
}

#[test]
fn surface_normal_and_tangent_plane_with_duals() {
    // z = exp(-(x^2 + y^2))
    let expr = compile("exp(-(x^2 + y^2))").unwrap();
    let x = 0.5;
    let y = -0.3;
    let (z, fx, fy) = expr.gradient_2d(x, y, &[]);
    let exp_val = (-(x * x + y * y)).exp();

    assert_close(z, exp_val, EPS);
    assert_close(fx, -2.0 * x * exp_val, EPS);
    assert_close(fy, -2.0 * y * exp_val, EPS);
}

#[test]
fn parametric_derivative_wrt_t() {
    // C(t) = (cos(2t), sin(3t))
    let cx = compile("cos(2t)").unwrap();
    let cy = compile("sin(3t)").unwrap();
    let t = 0.7;

    let dx = cx.eval_dual(&DualEnv::dt(t));
    let dy = cy.eval_dual(&DualEnv::dt(t));

    assert_close(dx.val, (2.0 * t).cos(), EPS);
    assert_close(dx.der, -2.0 * (2.0 * t).sin(), EPS);
    assert_close(dy.val, (3.0 * t).sin(), EPS);
    assert_close(dy.der, 3.0 * (3.0 * t).cos(), EPS);
}

#[test]
fn integration_and_riemann_error_comparison() {
    let expr = compile("sin(x^2) * exp(-0.1x)").unwrap();
    let exact = integrate_expr_1d(&expr, 0.0, 2.0, &[]);
    let trap_20 = riemann_expr_1d(&expr, 0.0, 2.0, 20, RiemannMethod::Trapezoid, &[]);
    let trap_200 = riemann_expr_1d(&expr, 0.0, 2.0, 200, RiemannMethod::Trapezoid, &[]);

    let err_20 = (trap_20 - exact).abs();
    let err_200 = (trap_200 - exact).abs();
    // Trapecio converge O(1/n^2): 10x más paneles => ~100x menos error
    assert!(
        err_200 < err_20 / 50.0,
        "expected quadratic convergence: err_20={err_20}, err_200={err_200}"
    );
}

#[test]
fn performance_mesh_evaluation_100k_points() {
    let expr = compile("sin(x^2 + y^2) / (1 + a*x^2 + b*y^2)").unwrap();
    let params = [0.5, 0.25];
    let n = 316; // 316 x 316 = 99,856 puntos (malla 3D típica de alta densidad)

    let start = Instant::now();
    let mut acc = 0.0;
    for iy in 0..n {
        let y = -5.0 + 10.0 * (iy as f64) / (n as f64);
        for ix in 0..n {
            let x = -5.0 + 10.0 * (ix as f64) / (n as f64);
            acc += expr.eval(&EvalEnv::xy(x, y).with_params(&params));
        }
    }
    let elapsed = start.elapsed();

    assert!(acc.is_finite());
    // Incluso en modo debug debería completarse en mucho menos de 2 segundos
    assert!(
        elapsed.as_secs_f64() < 2.0,
        "100k evaluaciones tardaron demasiado: {elapsed:?}"
    );
}
