//! Compilador de AST a bytecode y Máquina Virtual de pila sin asignaciones.
//!
//! Compila un `Expr` en un vector plano `Vec<Op>` con plegado de constantes
//! y evalúa tanto en `f64` como en `Dual` utilizando una pila fija en stack
//! (0 heap allocations por evaluación en el caso estándar).

use crate::dual::Dual;
use crate::parser::{parse, BinOp, Expr, Func, ParseError, UnaryOp, Var};

const INLINE_STACK_CAP: usize = 64;

/// Instrucción de la máquina virtual de pila.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Op {
    PushConst(f64),
    LoadVar(Var),
    LoadParam(u16),
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Neg,
    Call(Func),
}

/// Entorno de evaluación escalar (`f64`).
#[derive(Debug, Clone, Copy, Default)]
pub struct EvalEnv<'a> {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub t: f64,
    pub u: f64,
    pub v: f64,
    pub params: &'a [f64],
}

impl<'a> EvalEnv<'a> {
    #[inline]
    pub const fn x(x: f64) -> Self {
        Self {
            x,
            y: 0.0,
            z: 0.0,
            t: 0.0,
            u: 0.0,
            v: 0.0,
            params: &[],
        }
    }

    #[inline]
    pub const fn xy(x: f64, y: f64) -> Self {
        Self {
            x,
            y,
            z: 0.0,
            t: 0.0,
            u: 0.0,
            v: 0.0,
            params: &[],
        }
    }

    #[inline]
    pub const fn xyz(x: f64, y: f64, z: f64) -> Self {
        Self {
            x,
            y,
            z,
            t: 0.0,
            u: 0.0,
            v: 0.0,
            params: &[],
        }
    }

    #[inline]
    pub const fn t(t: f64) -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            t,
            u: 0.0,
            v: 0.0,
            params: &[],
        }
    }

    #[inline]
    pub const fn uv(u: f64, v: f64) -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            z: 0.0,
            t: 0.0,
            u,
            v,
            params: &[],
        }
    }

    #[inline]
    pub const fn with_params(mut self, params: &'a [f64]) -> Self {
        self.params = params;
        self
    }

    #[inline]
    fn get_var(&self, var: Var) -> f64 {
        match var {
            Var::X => self.x,
            Var::Y => self.y,
            Var::Z => self.z,
            Var::T => self.t,
            Var::U => self.u,
            Var::V => self.v,
        }
    }
}

/// Entorno de evaluación con números duales para derivación automática.
#[derive(Debug, Clone, Copy, Default)]
pub struct DualEnv<'a> {
    pub x: Dual,
    pub y: Dual,
    pub z: Dual,
    pub t: Dual,
    pub u: Dual,
    pub v: Dual,
    pub params: &'a [f64],
}

impl<'a> DualEnv<'a> {
    /// Deriva respecto a `x` en 1D.
    #[inline]
    pub const fn dx(x: f64) -> Self {
        Self {
            x: Dual::variable(x),
            y: Dual::constant(0.0),
            z: Dual::constant(0.0),
            t: Dual::constant(0.0),
            u: Dual::constant(0.0),
            v: Dual::constant(0.0),
            params: &[],
        }
    }

    /// Deriva parcialmente respecto a `x` en `(x, y)`.
    #[inline]
    pub const fn dx_xy(x: f64, y: f64) -> Self {
        Self {
            x: Dual::variable(x),
            y: Dual::constant(y),
            z: Dual::constant(0.0),
            t: Dual::constant(0.0),
            u: Dual::constant(0.0),
            v: Dual::constant(0.0),
            params: &[],
        }
    }

    /// Deriva parcialmente respecto a `y` en `(x, y)`.
    #[inline]
    pub const fn dy_xy(x: f64, y: f64) -> Self {
        Self {
            x: Dual::constant(x),
            y: Dual::variable(y),
            z: Dual::constant(0.0),
            t: Dual::constant(0.0),
            u: Dual::constant(0.0),
            v: Dual::constant(0.0),
            params: &[],
        }
    }

    /// Deriva parcialmente respecto a `x` en `(x, y, z)`.
    #[inline]
    pub const fn dx_xyz(x: f64, y: f64, z: f64) -> Self {
        Self {
            x: Dual::variable(x),
            y: Dual::constant(y),
            z: Dual::constant(z),
            t: Dual::constant(0.0),
            u: Dual::constant(0.0),
            v: Dual::constant(0.0),
            params: &[],
        }
    }

    /// Deriva parcialmente respecto a `y` en `(x, y, z)`.
    #[inline]
    pub const fn dy_xyz(x: f64, y: f64, z: f64) -> Self {
        Self {
            x: Dual::constant(x),
            y: Dual::variable(y),
            z: Dual::constant(z),
            t: Dual::constant(0.0),
            u: Dual::constant(0.0),
            v: Dual::constant(0.0),
            params: &[],
        }
    }

    /// Deriva parcialmente respecto a `z` en `(x, y, z)`.
    #[inline]
    pub const fn dz_xyz(x: f64, y: f64, z: f64) -> Self {
        Self {
            x: Dual::constant(x),
            y: Dual::constant(y),
            z: Dual::variable(z),
            t: Dual::constant(0.0),
            u: Dual::constant(0.0),
            v: Dual::constant(0.0),
            params: &[],
        }
    }

    /// Deriva respecto al parámetro `t`.
    #[inline]
    pub const fn dt(t: f64) -> Self {
        Self {
            x: Dual::constant(0.0),
            y: Dual::constant(0.0),
            z: Dual::constant(0.0),
            t: Dual::variable(t),
            u: Dual::constant(0.0),
            v: Dual::constant(0.0),
            params: &[],
        }
    }

    /// Deriva parcialmente respecto a `u` en `(u, v)`.
    #[inline]
    pub const fn du_uv(u: f64, v: f64) -> Self {
        Self {
            x: Dual::constant(0.0),
            y: Dual::constant(0.0),
            z: Dual::constant(0.0),
            t: Dual::constant(0.0),
            u: Dual::variable(u),
            v: Dual::constant(v),
            params: &[],
        }
    }

    /// Deriva parcialmente respecto a `v` en `(u, v)`.
    #[inline]
    pub const fn dv_uv(u: f64, v: f64) -> Self {
        Self {
            x: Dual::constant(0.0),
            y: Dual::constant(0.0),
            z: Dual::constant(0.0),
            t: Dual::constant(0.0),
            u: Dual::constant(u),
            v: Dual::variable(v),
            params: &[],
        }
    }

    #[inline]
    pub const fn with_params(mut self, params: &'a [f64]) -> Self {
        self.params = params;
        self
    }

    #[inline]
    fn get_var(&self, var: Var) -> Dual {
        match var {
            Var::X => self.x,
            Var::Y => self.y,
            Var::Z => self.z,
            Var::T => self.t,
            Var::U => self.u,
            Var::V => self.v,
        }
    }
}

/// Expresión compilada a bytecode lista para evaluación rápida.
#[derive(Debug, Clone)]
pub struct CompiledExpr {
    ops: Vec<Op>,
    params: Vec<String>,
    max_stack: usize,
}

impl CompiledExpr {
    /// Parsea y compila directamente desde texto.
    pub fn compile(input: &str) -> Result<Self, ParseError> {
        let ast = parse(input)?;
        Ok(Self::from_expr(&ast))
    }

    /// Compila un AST existente aplicando plegado de constantes.
    pub fn from_expr(expr: &Expr) -> Self {
        let mut ops = Vec::new();
        let mut params = Vec::new();
        let folded = fold_constants(expr);
        emit(&folded, &mut ops, &mut params);
        let max_stack = compute_max_stack(&ops);
        Self {
            ops,
            params,
            max_stack,
        }
    }

    /// Devuelve la lista ordenada de nombres de parámetros dinámicos (sliders) detectados.
    #[inline]
    pub fn params(&self) -> &[String] {
        &self.params
    }

    /// Devuelve el bytecode compilado.
    #[inline]
    pub fn ops(&self) -> &[Op] {
        &self.ops
    }

    /// Evalúa la expresión en punto flotante (`f64`) sin asignaciones en heap
    /// siempre que la profundidad de pila sea `<= 64`.
    #[inline]
    pub fn eval(&self, env: &EvalEnv<'_>) -> f64 {
        if self.max_stack <= INLINE_STACK_CAP {
            let mut stack = [0.0_f64; INLINE_STACK_CAP];
            eval_f64_with_buf(&self.ops, env, &mut stack)
        } else {
            let mut stack = vec![0.0_f64; self.max_stack];
            eval_f64_with_buf(&self.ops, env, &mut stack)
        }
    }

    /// Evalúa la expresión con números duales (`Dual`) para obtener valor y derivada exacta.
    #[inline]
    pub fn eval_dual(&self, env: &DualEnv<'_>) -> Dual {
        if self.max_stack <= INLINE_STACK_CAP {
            let mut stack = [Dual::constant(0.0); INLINE_STACK_CAP];
            eval_dual_with_buf(&self.ops, env, &mut stack)
        } else {
            let mut stack = vec![Dual::constant(0.0); self.max_stack];
            eval_dual_with_buf(&self.ops, env, &mut stack)
        }
    }

    /// Atajo para evaluar `f(x)`.
    #[inline]
    pub fn eval_1d(&self, x: f64) -> f64 {
        self.eval(&EvalEnv::x(x))
    }

    /// Atajo para evaluar `f(x, y)`.
    #[inline]
    pub fn eval_2d(&self, x: f64, y: f64) -> f64 {
        self.eval(&EvalEnv::xy(x, y))
    }

    /// Atajo para obtener `(f(x), f'(x))`.
    #[inline]
    pub fn eval_deriv_1d(&self, x: f64) -> Dual {
        self.eval_dual(&DualEnv::dx(x))
    }

    /// Atajo para obtener `(f(x, y), ∂f/∂x, ∂f/∂y)`.
    #[inline]
    pub fn gradient_2d(&self, x: f64, y: f64, params: &[f64]) -> (f64, f64, f64) {
        let dx = self.eval_dual(&DualEnv::dx_xy(x, y).with_params(params));
        let dy = self.eval_dual(&DualEnv::dy_xy(x, y).with_params(params));
        (dx.val, dx.der, dy.der)
    }

    /// Atajo para obtener `(F(x, y, z), ∂F/∂x, ∂F/∂y, ∂F/∂z)`.
    #[inline]
    pub fn gradient_3d(&self, x: f64, y: f64, z: f64, params: &[f64]) -> (f64, f64, f64, f64) {
        let dx = self.eval_dual(&DualEnv::dx_xyz(x, y, z).with_params(params));
        let dy = self.eval_dual(&DualEnv::dy_xyz(x, y, z).with_params(params));
        let dz = self.eval_dual(&DualEnv::dz_xyz(x, y, z).with_params(params));
        (dx.val, dx.der, dy.der, dz.der)
    }

    /// Comprueba si el bytecode referencia la variable `var`.
    pub fn uses_var(&self, var: Var) -> bool {
        self.ops.iter().any(|op| matches!(op, Op::LoadVar(v) if *v == var))
    }
}

#[inline]
fn eval_func_f64(func: Func, x: f64) -> f64 {
    match func {
        Func::Sin => x.sin(),
        Func::Cos => x.cos(),
        Func::Tan => x.tan(),
        Func::Asin => x.asin(),
        Func::Acos => x.acos(),
        Func::Atan => x.atan(),
        Func::Sinh => x.sinh(),
        Func::Cosh => x.cosh(),
        Func::Tanh => x.tanh(),
        Func::Exp => x.exp(),
        Func::Ln => x.ln(),
        Func::Log10 => x.log10(),
        Func::Sqrt => x.sqrt(),
        Func::Abs => x.abs(),
    }
}

#[inline]
fn eval_func_dual(func: Func, x: Dual) -> Dual {
    match func {
        Func::Sin => x.sin(),
        Func::Cos => x.cos(),
        Func::Tan => x.tan(),
        Func::Asin => x.asin(),
        Func::Acos => x.acos(),
        Func::Atan => x.atan(),
        Func::Sinh => x.sinh(),
        Func::Cosh => x.cosh(),
        Func::Tanh => x.tanh(),
        Func::Exp => x.exp(),
        Func::Ln => x.ln(),
        Func::Log10 => x.log10(),
        Func::Sqrt => x.sqrt(),
        Func::Abs => x.abs(),
    }
}

#[inline]
fn eval_f64_with_buf(ops: &[Op], env: &EvalEnv<'_>, stack: &mut [f64]) -> f64 {
    let mut sp = 0usize;
    for &op in ops {
        match op {
            Op::PushConst(c) => {
                stack[sp] = c;
                sp += 1;
            }
            Op::LoadVar(v) => {
                stack[sp] = env.get_var(v);
                sp += 1;
            }
            Op::LoadParam(idx) => {
                stack[sp] = env.params.get(idx as usize).copied().unwrap_or(0.0);
                sp += 1;
            }
            Op::Add => {
                sp -= 1;
                stack[sp - 1] += stack[sp];
            }
            Op::Sub => {
                sp -= 1;
                stack[sp - 1] -= stack[sp];
            }
            Op::Mul => {
                sp -= 1;
                stack[sp - 1] *= stack[sp];
            }
            Op::Div => {
                sp -= 1;
                stack[sp - 1] /= stack[sp];
            }
            Op::Pow => {
                sp -= 1;
                stack[sp - 1] = stack[sp - 1].powf(stack[sp]);
            }
            Op::Neg => {
                stack[sp - 1] = -stack[sp - 1];
            }
            Op::Call(func) => {
                stack[sp - 1] = eval_func_f64(func, stack[sp - 1]);
            }
        }
    }
    if sp == 0 {
        f64::NAN
    } else {
        stack[sp - 1]
    }
}

#[inline]
fn eval_dual_with_buf(ops: &[Op], env: &DualEnv<'_>, stack: &mut [Dual]) -> Dual {
    let mut sp = 0usize;
    for &op in ops {
        match op {
            Op::PushConst(c) => {
                stack[sp] = Dual::constant(c);
                sp += 1;
            }
            Op::LoadVar(v) => {
                stack[sp] = env.get_var(v);
                sp += 1;
            }
            Op::LoadParam(idx) => {
                let val = env.params.get(idx as usize).copied().unwrap_or(0.0);
                stack[sp] = Dual::constant(val);
                sp += 1;
            }
            Op::Add => {
                sp -= 1;
                stack[sp - 1] = stack[sp - 1] + stack[sp];
            }
            Op::Sub => {
                sp -= 1;
                stack[sp - 1] = stack[sp - 1] - stack[sp];
            }
            Op::Mul => {
                sp -= 1;
                stack[sp - 1] = stack[sp - 1] * stack[sp];
            }
            Op::Div => {
                sp -= 1;
                stack[sp - 1] = stack[sp - 1] / stack[sp];
            }
            Op::Pow => {
                sp -= 1;
                stack[sp - 1] = stack[sp - 1].pow(stack[sp]);
            }
            Op::Neg => {
                stack[sp - 1] = -stack[sp - 1];
            }
            Op::Call(func) => {
                stack[sp - 1] = eval_func_dual(func, stack[sp - 1]);
            }
        }
    }
    if sp == 0 {
        Dual::constant(f64::NAN)
    } else {
        stack[sp - 1]
    }
}

fn fold_constants(expr: &Expr) -> Expr {
    match expr {
        Expr::Number(_) | Expr::Var(_) | Expr::Param(_) => expr.clone(),
        Expr::Unary(UnaryOp::Neg, inner) => match fold_constants(inner) {
            Expr::Number(n) => Expr::Number(-n),
            other => Expr::Unary(UnaryOp::Neg, Box::new(other)),
        },
        Expr::Call(func, arg) => match fold_constants(arg) {
            Expr::Number(n) => Expr::Number(eval_func_f64(*func, n)),
            other => Expr::Call(*func, Box::new(other)),
        },
        Expr::Binary(op, lhs, rhs) => {
            let l = fold_constants(lhs);
            let r = fold_constants(rhs);
            if let (Expr::Number(a), Expr::Number(b)) = (&l, &r) {
                let res = match op {
                    BinOp::Add => a + b,
                    BinOp::Sub => a - b,
                    BinOp::Mul => a * b,
                    BinOp::Div => a / b,
                    BinOp::Pow => a.powf(*b),
                };
                return Expr::Number(res);
            }
            Expr::Binary(*op, Box::new(l), Box::new(r))
        }
    }
}

fn emit(expr: &Expr, ops: &mut Vec<Op>, params: &mut Vec<String>) {
    match expr {
        Expr::Number(n) => ops.push(Op::PushConst(*n)),
        Expr::Var(v) => ops.push(Op::LoadVar(*v)),
        Expr::Param(name) => {
            let idx = if let Some(pos) = params.iter().position(|p| p == name) {
                pos
            } else {
                params.push(name.clone());
                params.len() - 1
            };
            ops.push(Op::LoadParam(idx as u16));
        }
        Expr::Unary(UnaryOp::Neg, inner) => {
            emit(inner, ops, params);
            ops.push(Op::Neg);
        }
        Expr::Call(func, arg) => {
            emit(arg, ops, params);
            ops.push(Op::Call(*func));
        }
        Expr::Binary(op, lhs, rhs) => {
            emit(lhs, ops, params);
            emit(rhs, ops, params);
            let instr = match op {
                BinOp::Add => Op::Add,
                BinOp::Sub => Op::Sub,
                BinOp::Mul => Op::Mul,
                BinOp::Div => Op::Div,
                BinOp::Pow => Op::Pow,
            };
            ops.push(instr);
        }
    }
}

fn compute_max_stack(ops: &[Op]) -> usize {
    let mut cur: usize = 0;
    let mut max: usize = 0;
    for op in ops {
        match op {
            Op::PushConst(_) | Op::LoadVar(_) | Op::LoadParam(_) => {
                cur += 1;
                if cur > max {
                    max = cur;
                }
            }
            Op::Add | Op::Sub | Op::Mul | Op::Div | Op::Pow => {
                cur = cur.saturating_sub(1);
            }
            Op::Neg | Op::Call(_) => {}
        }
    }
    max.max(1)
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
    fn evaluates_multivariable_expression_with_params() {
        let compiled = CompiledExpr::compile("sin(x^2 + y^2) / (1 + a*x)").unwrap();
        assert_eq!(compiled.params(), &["a"]);

        let x = 0.7;
        let y = -1.2;
        let a = 0.5;
        let got = compiled.eval(&EvalEnv::xy(x, y).with_params(&[a]));
        let expected = (x * x + y * y).sin() / (1.0 + a * x);
        assert_close(got, expected, EPS);
    }

    #[test]
    fn computes_exact_partial_derivatives_and_gradient() {
        // f(x, y) = sin(x * y) + a * x^2 * y
        // ∂f/∂x = y * cos(x * y) + 2 * a * x * y
        // ∂f/∂y = x * cos(x * y) + a * x^2
        let compiled = CompiledExpr::compile("sin(x*y) + a*x^2*y").unwrap();
        let x = 1.3;
        let y = -0.8;
        let a = 2.5;
        let (val, fx, fy) = compiled.gradient_2d(x, y, &[a]);

        assert_close(val, (x * y).sin() + a * x * x * y, EPS);
        assert_close(fx, y * (x * y).cos() + 2.0 * a * x * y, EPS);
        assert_close(fy, x * (x * y).cos() + a * x * x, EPS);
    }

    #[test]
    fn folds_constant_subexpressions() {
        let compiled = CompiledExpr::compile("2 * pi + sin(0)").unwrap();
        assert_eq!(compiled.ops().len(), 1);
        assert_close(compiled.eval_1d(0.0), 2.0 * std::f64::consts::PI, EPS);
    }
}
