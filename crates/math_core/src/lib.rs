//! Núcleo matemático de la calculadora gráfica:
//! parser, compilador a bytecode, números duales, integración numérica y generación de geometría.

pub mod dual;
pub mod integrate;
pub mod mesh_gen;
pub mod parser;
pub mod vm;

pub use dual::Dual;
pub use integrate::{
    adaptive_gauss_legendre, gauss_legendre, integrate_1d, integrate_expr_1d, riemann_expr_1d,
    riemann_sum, simpson, RiemannMethod,
};
pub use mesh_gen::{
    build_riemann_quads, sample_function_2d, sample_parametric_2d, sample_surface_explicit,
    sample_surface_parametric, Point2D, RiemannQuad, SurfaceMesh, Vertex3D,
};
pub use parser::{parse, BinOp, Expr, Func, ParseError, UnaryOp, Var};
pub use vm::{CompiledExpr, DualEnv, EvalEnv, Op};

/// Atajo para parsear y compilar una expresión matemática a bytecode.
pub fn compile(input: &str) -> Result<CompiledExpr, ParseError> {
    CompiledExpr::compile(input)
}
