//! Cámaras 2D (pan/zoom + rejilla adaptativa) y 3D orbital (perspectiva/ortográfica, eje Z arriba).

use glam::{DVec2, Mat4, Vec2, Vec3, Vec4};

/// Cámara ortográfica 2D en doble precisión para soportar zoom profundo sin jitter.
#[derive(Debug, Clone, Copy)]
pub struct Camera2D {
    /// Punto del mundo centrado en el viewport.
    pub center: DVec2,
    /// Escala en píxeles por unidad del mundo.
    pub pixels_per_unit: f64,
}

impl Default for Camera2D {
    fn default() -> Self {
        Self {
            center: DVec2::ZERO,
            pixels_per_unit: 70.0,
        }
    }
}

impl Camera2D {
    pub const MIN_PPU: f64 = 1e-3;
    pub const MAX_PPU: f64 = 1e7;

    pub fn new(center: DVec2, pixels_per_unit: f64) -> Self {
        Self {
            center,
            pixels_per_unit: pixels_per_unit.clamp(Self::MIN_PPU, Self::MAX_PPU),
        }
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Convierte coordenadas del mundo `(x, y)` a coordenadas locales del viewport
    /// `(px, py)` con origen en la esquina superior izquierda (eje Y hacia abajo).
    #[inline]
    pub fn world_to_screen(&self, world: DVec2, viewport_size: DVec2) -> DVec2 {
        let half = viewport_size * 0.5;
        let rel = world - self.center;
        DVec2::new(
            half.x + rel.x * self.pixels_per_unit,
            half.y - rel.y * self.pixels_per_unit,
        )
    }

    /// Convierte coordenadas locales del viewport `(px, py)` a coordenadas del mundo `(x, y)`.
    #[inline]
    pub fn screen_to_world(&self, screen: DVec2, viewport_size: DVec2) -> DVec2 {
        let half = viewport_size * 0.5;
        DVec2::new(
            self.center.x + (screen.x - half.x) / self.pixels_per_unit,
            self.center.y - (screen.y - half.y) / self.pixels_per_unit,
        )
    }

    /// Desplaza la cámara según un arrastre en píxeles de pantalla.
    #[inline]
    pub fn pan_screen_delta(&mut self, delta_px: DVec2) {
        self.center.x -= delta_px.x / self.pixels_per_unit;
        self.center.y += delta_px.y / self.pixels_per_unit;
    }

    /// Aplica zoom multiplicativo manteniendo fijo el punto del mundo bajo `cursor_px`.
    pub fn zoom_at_screen_pos(&mut self, factor: f64, cursor_px: DVec2, viewport_size: DVec2) {
        if !factor.is_finite() || factor <= 0.0 {
            return;
        }
        let world_before = self.screen_to_world(cursor_px, viewport_size);
        self.pixels_per_unit = (self.pixels_per_unit * factor).clamp(Self::MIN_PPU, Self::MAX_PPU);
        let world_after = self.screen_to_world(cursor_px, viewport_size);
        self.center += world_before - world_after;
    }

    /// Devuelve `(min_world, max_world)` visibles en el viewport.
    #[inline]
    pub fn visible_world_bounds(&self, viewport_size: DVec2) -> (DVec2, DVec2) {
        let half_world = (viewport_size * 0.5) / self.pixels_per_unit;
        (self.center - half_world, self.center + half_world)
    }
}

/// Espaciado calculado para las líneas mayores y menores de la rejilla adaptativa.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GridSpacing {
    pub major: f64,
    pub minor: f64,
}

/// Elige un paso de rejilla legible en secuencia `1, 2, 5 × 10^k` tal que la separación
/// en pantalla entre líneas mayores sea al menos `min_px_spacing`.
pub fn compute_adaptive_grid(pixels_per_unit: f64, min_px_spacing: f64) -> GridSpacing {
    let raw_step = (min_px_spacing / pixels_per_unit.max(1e-12)).max(1e-12);
    let exp = raw_step.log10().floor();
    let pow10 = 10.0_f64.powf(exp);
    let norm = raw_step / pow10;

    let (mantissa, subdivisions) = if norm <= 1.0 {
        (1.0, 5.0)
    } else if norm <= 2.0 {
        (2.0, 4.0)
    } else if norm <= 5.0 {
        (5.0, 5.0)
    } else {
        (10.0, 5.0)
    };

    let major = mantissa * pow10;
    let minor = major / subdivisions;
    GridSpacing { major, minor }
}

/// Formatea una coordenada de eje sin ruido de punto flotante ni `-0`.
pub fn format_axis_label(value: f64, step: f64) -> String {
    if value.abs() < step * 1e-6 {
        return "0".to_string();
    }
    let abs = value.abs();
    if abs >= 1e6 || abs < 1e-4 {
        return format!("{value:.2e}");
    }
    let decimals = if step >= 1.0 {
        0
    } else {
        ((-step.log10()).ceil() as usize).min(6)
    };
    let s = format!("{value:.decimals$}");
    if decimals > 0 {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

/// Modo de proyección de la cámara 3D.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectionMode {
    Perspective,
    Orthographic,
}

/// Cámara orbital 3D en convención matemática (plano XY horizontal, eje Z vertical).
#[derive(Debug, Clone, Copy)]
pub struct Camera3D {
    pub target: Vec3,
    /// Ángulo azimutal en radianes alrededor del eje Z.
    pub yaw: f32,
    /// Ángulo de elevación en radianes respecto al plano XY (`-1.52..=1.52`).
    pub pitch: f32,
    /// Distancia desde el objetivo.
    pub distance: f32,
    pub fov_y_rad: f32,
    pub projection: ProjectionMode,
}

impl Default for Camera3D {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            yaw: 0.78,   // ~45°
            pitch: 0.52, // ~30°
            distance: 13.0,
            fov_y_rad: 45.0_f32.to_radians(),
            projection: ProjectionMode::Perspective,
        }
    }
}

impl Camera3D {
    pub const MIN_DIST: f32 = 1.0;
    pub const MAX_DIST: f32 = 120.0;

    pub fn reset(&mut self) {
        let proj = self.projection;
        *self = Self::default();
        self.projection = proj;
    }

    /// Posición del ojo en coordenadas del mundo (Z arriba).
    #[inline]
    pub fn eye_position(&self) -> Vec3 {
        let cp = self.pitch.cos();
        let offset = Vec3::new(
            self.distance * cp * self.yaw.cos(),
            self.distance * cp * self.yaw.sin(),
            self.distance * self.pitch.sin(),
        );
        self.target + offset
    }

    #[inline]
    pub fn view_matrix(&self) -> Mat4 {
        Mat4::look_at_rh(self.eye_position(), self.target, Vec3::Z)
    }

    #[inline]
    pub fn proj_matrix(&self, aspect: f32) -> Mat4 {
        let aspect = aspect.max(0.1);
        match self.projection {
            ProjectionMode::Perspective => {
                Mat4::perspective_rh_gl(self.fov_y_rad, aspect, 0.1, 400.0)
            }
            ProjectionMode::Orthographic => {
                let half_h = self.distance * (self.fov_y_rad * 0.5).tan();
                let half_w = half_h * aspect;
                Mat4::orthographic_rh_gl(-half_w, half_w, -half_h, half_h, -200.0, 200.0)
            }
        }
    }

    #[inline]
    pub fn view_proj_matrix(&self, aspect: f32) -> Mat4 {
        self.proj_matrix(aspect) * self.view_matrix()
    }

    /// Orbita la cámara a partir de un desplazamiento del puntero en píxeles.
    pub fn orbit(&mut self, delta_px: Vec2) {
        let sensitivity = 0.0075;
        self.yaw -= delta_px.x * sensitivity;
        self.pitch = (self.pitch + delta_px.y * sensitivity).clamp(-1.52, 1.52);
    }

    /// Desplaza el objetivo paralelamente al plano de la pantalla.
    pub fn pan(&mut self, delta_px: Vec2, viewport_height: f32) {
        let view_dir = (self.target - self.eye_position()).normalize_or_zero();
        let right = view_dir.cross(Vec3::Z).normalize_or_zero();
        let up = right.cross(view_dir).normalize_or_zero();

        let world_per_px =
            (2.0 * self.distance * (self.fov_y_rad * 0.5).tan()) / viewport_height.max(1.0);
        self.target -= right * (delta_px.x * world_per_px);
        self.target += up * (delta_px.y * world_per_px);
    }

    /// Zoom multiplicativo (`factor > 1` acerca la cámara).
    pub fn zoom(&mut self, factor: f32) {
        if factor.is_finite() && factor > 0.0 {
            self.distance = (self.distance / factor).clamp(Self::MIN_DIST, Self::MAX_DIST);
        }
    }

    /// Proyecta un punto 3D del mundo a coordenadas locales de pantalla `[0..width, 0..height]`.
    /// Devuelve `None` si queda detrás de la cámara.
    pub fn project_to_screen(&self, world: Vec3, viewport_size: Vec2) -> Option<Vec2> {
        let aspect = viewport_size.x / viewport_size.y.max(1.0);
        let clip = self.view_proj_matrix(aspect) * Vec4::new(world.x, world.y, world.z, 1.0);
        if clip.w <= 1e-5 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if ndc.z < -1.0 || ndc.z > 1.0 {
            return None;
        }
        let sx = (ndc.x * 0.5 + 0.5) * viewport_size.x;
        let sy = (0.5 - ndc.y * 0.5) * viewport_size.y;
        Some(Vec2::new(sx, sy))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn screen_world_roundtrip_and_zoom_invariance() {
        let mut cam = Camera2D::default();
        let vp = DVec2::new(1000.0, 600.0);
        let cursor = DVec2::new(720.0, 210.0);

        let w = cam.screen_to_world(cursor, vp);
        let s = cam.world_to_screen(w, vp);
        assert!((s - cursor).length() < 1e-9);

        cam.zoom_at_screen_pos(1.75, cursor, vp);
        let w_after = cam.screen_to_world(cursor, vp);
        assert!((w_after - w).length() < 1e-9);
    }

    #[test]
    fn adaptive_grid_picks_nice_steps() {
        let g = compute_adaptive_grid(70.0, 75.0);
        assert_eq!(g.major, 2.0);
        assert_eq!(g.minor, 0.5);

        let g2 = compute_adaptive_grid(100.0, 75.0);
        assert_eq!(g2.major, 1.0);
        assert_eq!(g2.minor, 0.2);

        assert_eq!(format_axis_label(-1e-12, 0.5), "0");
        assert_eq!(format_axis_label(1.5, 0.5), "1.5");
        assert_eq!(format_axis_label(2.0, 1.0), "2");
    }

    #[test]
    fn camera3d_projects_origin_to_viewport_center() {
        let cam = Camera3D::default();
        let vp = Vec2::new(800.0, 600.0);
        let center = cam.project_to_screen(Vec3::ZERO, vp).unwrap();
        assert!((center.x - 400.0).abs() < 1e-3);
        assert!((center.y - 300.0).abs() < 1e-3);
    }
}
