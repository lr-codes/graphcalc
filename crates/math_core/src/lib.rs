//! Núcleo matemático de la calculadora gráfica:
//! parser, compilador a bytecode, números duales, integración numérica y generación de geometría.

pub mod dual;
pub mod integrate;
pub mod mesh_gen;
pub mod multivar;
pub mod parser;
pub mod vm;

pub use dual::Dual;
pub use integrate::{
    adaptive_gauss_legendre, curve_3d_arc_length, gauss_legendre, integrate_1d, integrate_2d_rect,
    integrate_expr_1d, line_integral_over_segments, riemann_expr_1d, riemann_sum, simpson,
    volume_between_surfaces, volume_under_surface, RiemannMethod,
};
pub use mesh_gen::{
    build_riemann_quads, find_polyline_intersections, find_x_intercepts,
    refine_explicit_intersection, sample_function_2d, sample_implicit_2d, sample_implicit_3d,
    sample_parametric_2d, sample_surface_explicit, sample_surface_parametric, Point2D, RiemannQuad,
    SurfaceMesh, Vertex3D,
};
pub use multivar::{
    build_curtain_from_segments, build_slice_plane_mesh, build_tangent_plane_general,
    build_tangent_plane_mesh, build_volume_block_explicit, build_volume_walls_mesh,
    compute_mesh_volume_and_block, sample_intersection_meshes, sample_slice_curve_3d,
};
pub use parser::{parse, BinOp, Expr, Func, ParseError, UnaryOp, Var};
pub use vm::{CompiledExpr, DualEnv, EvalEnv, Op};

/// Atajo para parsear y compilar una expresión matemática a bytecode.
pub fn compile(input: &str) -> Result<CompiledExpr, ParseError> {
    CompiledExpr::compile(input)
}

/// Compila una ecuación `LHS = RHS` como `LHS - (RHS)` (para curvas/superficies implícitas `F = 0`),
/// o una expresión normal si no contiene `=`.
pub fn compile_equation(input: &str) -> Result<CompiledExpr, ParseError> {
    if let Some((lhs, rhs)) = input.split_once('=') {
        if rhs.contains('=') {
            return Err(ParseError {
                message: "solo se permite un símbolo '=' por ecuación".to_string(),
                position: lhs.len() + 1,
            });
        }
        let combined = format!("({lhs}) - ({rhs})");
        CompiledExpr::compile(&combined)
    } else {
        CompiledExpr::compile(input)
    }
}
