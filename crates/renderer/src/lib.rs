//! Motor de renderizado 2D/3D basado en `glow` (OpenGL 3.3 / WebGL2).

pub mod camera;
pub mod scene;
pub mod shaders;

pub use camera::{
    compute_adaptive_grid, format_axis_label, Camera2D, Camera3D, GridSpacing, ProjectionMode,
};
pub use math_core::{Point2D, SurfaceMesh, Vertex3D};
pub use scene::{push_arrow_3d, ColorMode3D, OverlayLine, Scene3D, SurfaceUpload};
