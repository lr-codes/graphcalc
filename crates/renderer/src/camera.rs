//! Cámara 2D con pan, zoom centrado en el cursor y cálculo de rejilla adaptativa.

use glam::DVec2;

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
}
