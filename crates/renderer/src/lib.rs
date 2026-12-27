//! Motor de renderizado 2D/3D (cámara, rejilla adaptativa y, en Fase 3, escena `glow`).

pub mod camera;

pub use camera::{compute_adaptive_grid, format_axis_label, Camera2D, GridSpacing};
pub use math_core::Point2D;
