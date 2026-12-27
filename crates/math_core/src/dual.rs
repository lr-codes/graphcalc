//! Números duales para diferenciación automática en modo directo.
//!
//! Un número dual tiene la forma `a + b·ε` donde `ε² = 0`.
//! Evaluar una función `f` en `Dual::variable(x0)` produce simultáneamente
//! `f(x0)` (en `val`) y `f'(x0)` (en `der`) con precisión de máquina.

use std::ops::{Add, Div, Mul, Neg, Sub};

/// Número dual `(val, der)` que representa `val + der·ε` con `ε² = 0`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Dual {
    pub val: f64,
    pub der: f64,
}

impl Dual {
    /// Crea un número dual arbitrario `val + der·ε`.
    #[inline]
    pub const fn new(val: f64, der: f64) -> Self {
        Self { val, der }
    }

    /// Crea una constante (`der = 0.0`).
    #[inline]
    pub const fn constant(val: f64) -> Self {
        Self { val, der: 0.0 }
    }

    /// Crea la variable respecto a la cual se deriva (`der = 1.0`).
    #[inline]
    pub const fn variable(val: f64) -> Self {
        Self { val, der: 1.0 }
    }

    /// Potencia `self ^ exp` con manejo exacto de exponentes constantes y variables.
    #[inline]
    pub fn pow(self, exp: Dual) -> Dual {
        // Caso más frecuente: exponente constante (e.g., x^2, x^3, (x+1)^0.5)
        if exp.der == 0.0 {
            let n = exp.val;
            let val = self.val.powf(n);
            let der = if n == 0.0 {
                0.0
            } else if n == 1.0 {
                self.der
            } else if n == 2.0 {
                2.0 * self.val * self.der
            } else {
                n * self.val.powf(n - 1.0) * self.der
            };
            return Dual::new(val, der);
        }

        // Caso base constante y exponente variable (e.g., 2^x, a^x)
        let val = self.val.powf(exp.val);
        if self.der == 0.0 {
            let der = val * self.val.ln() * exp.der;
            return Dual::new(val, der);
        }

        // Caso general: f(x)^g(x)
        // d/dx [f^g] = f^g * (g' * ln(f) + g * f' / f)
        let der = val * (exp.der * self.val.ln() + exp.val * self.der / self.val);
        Dual::new(val, der)
    }

    #[inline]
    pub fn sin(self) -> Dual {
        let (s, c) = self.val.sin_cos();
        Dual::new(s, c * self.der)
    }

    #[inline]
    pub fn cos(self) -> Dual {
        let (s, c) = self.val.sin_cos();
        Dual::new(c, -s * self.der)
    }

    #[inline]
    pub fn tan(self) -> Dual {
        let c = self.val.cos();
        Dual::new(self.val.tan(), self.der / (c * c))
    }

    #[inline]
    pub fn asin(self) -> Dual {
        Dual::new(self.val.asin(), self.der / (1.0 - self.val * self.val).sqrt())
    }

    #[inline]
    pub fn acos(self) -> Dual {
        Dual::new(
            self.val.acos(),
            -self.der / (1.0 - self.val * self.val).sqrt(),
        )
    }

    #[inline]
    pub fn atan(self) -> Dual {
        Dual::new(self.val.atan(), self.der / (1.0 + self.val * self.val))
    }

    #[inline]
    pub fn sinh(self) -> Dual {
        Dual::new(self.val.sinh(), self.val.cosh() * self.der)
    }

    #[inline]
    pub fn cosh(self) -> Dual {
        Dual::new(self.val.cosh(), self.val.sinh() * self.der)
    }

    #[inline]
    pub fn tanh(self) -> Dual {
        let t = self.val.tanh();
        Dual::new(t, (1.0 - t * t) * self.der)
    }

    #[inline]
    pub fn exp(self) -> Dual {
        let e = self.val.exp();
        Dual::new(e, e * self.der)
    }

    #[inline]
    pub fn ln(self) -> Dual {
        Dual::new(self.val.ln(), self.der / self.val)
    }

    #[inline]
    pub fn log10(self) -> Dual {
        Dual::new(
            self.val.log10(),
            self.der / (self.val * std::f64::consts::LN_10),
        )
    }

    #[inline]
    pub fn sqrt(self) -> Dual {
        let s = self.val.sqrt();
        Dual::new(s, self.der / (2.0 * s))
    }

    #[inline]
    pub fn abs(self) -> Dual {
        let der = if self.val > 0.0 {
            self.der
        } else if self.val < 0.0 {
            -self.der
        } else {
            0.0
        };
        Dual::new(self.val.abs(), der)
    }
}

impl From<f64> for Dual {
    #[inline]
    fn from(val: f64) -> Self {
        Dual::constant(val)
    }
}

impl Add for Dual {
    type Output = Dual;

    #[inline]
    fn add(self, rhs: Dual) -> Dual {
        Dual::new(self.val + rhs.val, self.der + rhs.der)
    }
}

impl Sub for Dual {
    type Output = Dual;

    #[inline]
    fn sub(self, rhs: Dual) -> Dual {
        Dual::new(self.val - rhs.val, self.der - rhs.der)
    }
}

impl Mul for Dual {
    type Output = Dual;

    #[inline]
    fn mul(self, rhs: Dual) -> Dual {
        Dual::new(
            self.val * rhs.val,
            self.der * rhs.val + self.val * rhs.der,
        )
    }
}

impl Div for Dual {
    type Output = Dual;

    #[inline]
    fn div(self, rhs: Dual) -> Dual {
        Dual::new(
            self.val / rhs.val,
            (self.der * rhs.val - self.val * rhs.der) / (rhs.val * rhs.val),
        )
    }
}

impl Neg for Dual {
    type Output = Dual;

    #[inline]
    fn neg(self) -> Dual {
        Dual::new(-self.val, -self.der)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPS: f64 = 1e-12;

    fn assert_close(a: f64, b: f64, tol: f64) {
        assert!(
            (a - b).abs() <= tol,
            "expected {a} to be within {tol} of {b} (diff = {})",
            (a - b).abs()
        );
    }

    #[test]
    fn polynomial_and_chain_rule() {
        // f(x) = (3x^2 + 2x - 1) / (x + 1) at x = 2
        // f(2) = 15 / 3 = 5
        // f'(x) = ((6x + 2)(x + 1) - (3x^2 + 2x - 1)) / (x + 1)^2
        // f'(2) = (14 * 3 - 15) / 9 = 27 / 9 = 3
        let x = Dual::variable(2.0);
        let num = Dual::constant(3.0) * x.pow(Dual::constant(2.0))
            + Dual::constant(2.0) * x
            - Dual::constant(1.0);
        let den = x + Dual::constant(1.0);
        let res = num / den;
        assert_close(res.val, 5.0, EPS);
        assert_close(res.der, 3.0, EPS);
    }

    #[test]
    fn transcendental_functions() {
        let x0 = 0.6;
        let x = Dual::variable(x0);

        assert_close(x.sin().der, x0.cos(), EPS);
        assert_close(x.cos().der, -x0.sin(), EPS);
        assert_close(x.tan().der, 1.0 / (x0.cos() * x0.cos()), EPS);
        assert_close(x.asin().der, 1.0 / (1.0 - x0 * x0).sqrt(), EPS);
        assert_close(x.acos().der, -1.0 / (1.0 - x0 * x0).sqrt(), EPS);
        assert_close(x.atan().der, 1.0 / (1.0 + x0 * x0), EPS);
        assert_close(x.sinh().der, x0.cosh(), EPS);
        assert_close(x.cosh().der, x0.sinh(), EPS);
        assert_close(x.tanh().der, 1.0 - x0.tanh().powi(2), EPS);
        assert_close(x.exp().der, x0.exp(), EPS);
        assert_close(x.ln().der, 1.0 / x0, EPS);
        assert_close(x.log10().der, 1.0 / (x0 * std::f64::consts::LN_10), EPS);
        assert_close(x.sqrt().der, 0.5 / x0.sqrt(), EPS);
    }

    #[test]
    fn power_general_and_negative_base() {
        // x^x -> d/dx = x^x * (ln(x) + 1)
        let x0 = 2.5;
        let x = Dual::variable(x0);
        let res = x.pow(x);
        assert_close(res.val, x0.powf(x0), EPS);
        assert_close(res.der, x0.powf(x0) * (x0.ln() + 1.0), EPS);

        // 2^x -> d/dx = 2^x * ln(2)
        let res2 = Dual::constant(2.0).pow(x);
        assert_close(res2.val, 2.0_f64.powf(x0), EPS);
        assert_close(res2.der, 2.0_f64.powf(x0) * 2.0_f64.ln(), EPS);

        // (-2)^3 -> val = -8, der = 3 * (-2)^2 = 12
        let neg = Dual::variable(-2.0);
        let cube = neg.pow(Dual::constant(3.0));
        assert_close(cube.val, -8.0, EPS);
        assert_close(cube.der, 12.0, EPS);
    }
}
