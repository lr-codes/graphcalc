//! Escena 3D basada en `glow` (OpenGL 3.3 / WebGL2):
//! gestión de VAOs/VBOs/EBOs, ejes X/Y/Z con marcas, rejilla XY y superficies opacas/translúcidas.

use crate::camera::Camera3D;
use crate::shaders::{
    compile_program, LINE_FRAG_BODY, LINE_VERT_BODY, SURFACE_FRAG_BODY, SURFACE_VERT_BODY,
};
use bytemuck::{Pod, Zeroable};
use glow::HasContext;
use math_core::{SurfaceMesh, Vertex3D};

/// Modo de coloreado de superficies 3D.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorMode3D {
    HeightZ,
    Slope,
    Solid,
}

impl ColorMode3D {
    pub fn as_uniform(self) -> i32 {
        match self {
            Self::HeightZ => 0,
            Self::Slope => 1,
            Self::Solid => 2,
        }
    }
}

/// Datos de una superficie listos para subir a la GPU.
pub struct SurfaceUpload<'a> {
    pub mesh: &'a SurfaceMesh,
    pub color: [f32; 3],
    pub alpha: f32,
    /// Si es `true`, ignora el `ColorMode3D` global y usa siempre `color` sólido (útil para planos tangentes y cortinas).
    pub force_solid: bool,
}

/// Segmento 3D coloreado para curvas de intersección, tangentes y flechas de vectores.
#[derive(Debug, Clone, Copy)]
pub struct OverlayLine {
    pub a: [f32; 3],
    pub b: [f32; 3],
    pub color: [f32; 4],
}

/// Añade una flecha 3D (eje + punta de 4 aristas) a la lista de segmentos overlay.
pub fn push_arrow_3d(out: &mut Vec<OverlayLine>, from: [f32; 3], to: [f32; 3], color: [f32; 4]) {
    let dir = glam::Vec3::from(to) - glam::Vec3::from(from);
    let len = dir.length();
    if len < 1e-5 {
        return;
    }
    out.push(OverlayLine { a: from, b: to, color });

    let fwd = dir / len;
    let ref_up = if fwd.z.abs() < 0.9 {
        glam::Vec3::Z
    } else {
        glam::Vec3::X
    };
    let right = fwd.cross(ref_up).normalize_or_zero();
    let up = right.cross(fwd).normalize_or_zero();

    let head_len = (len * 0.22).clamp(0.12, 0.35);
    let head_rad = head_len * 0.42;
    let base = glam::Vec3::from(to) - fwd * head_len;

    for offset in [
        right * head_rad,
        -right * head_rad,
        up * head_rad,
        -up * head_rad,
    ] {
        let barb = base + offset;
        out.push(OverlayLine {
            a: to,
            b: barb.to_array(),
            color,
        });
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LineVertex {
    pos: [f32; 3],
    color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GpuSurfaceVertex {
    pos: [f32; 3],
    normal: [f32; 3],
    scalar: f32,
}

impl From<Vertex3D> for GpuSurfaceVertex {
    #[inline]
    fn from(v: Vertex3D) -> Self {
        Self {
            pos: v.pos,
            normal: v.normal,
            scalar: v.scalar,
        }
    }
}

struct GpuMesh {
    vao: glow::VertexArray,
    vbo: glow::Buffer,
    ebo: glow::Buffer,
    index_count: i32,
    z_min: f32,
    z_max: f32,
    scalar_max: f32,
    color: [f32; 3],
    alpha: f32,
    force_solid: bool,
}

/// Motor de escena 3D en `glow`.
pub struct Scene3D {
    surface_program: glow::Program,
    line_program: glow::Program,
    axes_vao: glow::VertexArray,
    axes_vbo: glow::Buffer,
    axes_vertex_count: i32,
    grid_vao: glow::VertexArray,
    grid_vbo: glow::Buffer,
    grid_vertex_count: i32,
    overlay_vao: glow::VertexArray,
    overlay_vbo: glow::Buffer,
    overlay_vertex_count: i32,
    surfaces: Vec<GpuMesh>,
}

impl Scene3D {
    pub fn new(gl: &glow::Context) -> Result<Self, String> {
        unsafe {
            let surface_program = compile_program(gl, SURFACE_VERT_BODY, SURFACE_FRAG_BODY)?;
            let line_program = compile_program(gl, LINE_VERT_BODY, LINE_FRAG_BODY)?;

            let axes_verts = build_axes_vertices(5.5);
            let (axes_vao, axes_vbo) = upload_line_buffer(gl, &axes_verts)?;

            let grid_verts = build_xy_grid_vertices(5, 1.0);
            let (grid_vao, grid_vbo) = upload_line_buffer(gl, &grid_verts)?;

            let (overlay_vao, overlay_vbo) = upload_line_buffer(gl, &[])?;

            Ok(Self {
                surface_program,
                line_program,
                axes_vao,
                axes_vbo,
                axes_vertex_count: axes_verts.len() as i32,
                grid_vao,
                grid_vbo,
                grid_vertex_count: grid_verts.len() as i32,
                overlay_vao,
                overlay_vbo,
                overlay_vertex_count: 0,
                surfaces: Vec::new(),
            })
        }
    }

    /// Reemplaza las mallas de superficies en GPU (invocar únicamente cuando cambien los datos).
    pub fn upload_surfaces(&mut self, gl: &glow::Context, uploads: &[SurfaceUpload<'_>]) {
        unsafe {
            self.clear_surfaces(gl);

            for item in uploads {
                if item.mesh.indices.is_empty() || item.mesh.vertices.is_empty() {
                    continue;
                }
                let Ok(vao) = gl.create_vertex_array() else {
                    continue;
                };
                let Ok(vbo) = gl.create_buffer() else {
                    gl.delete_vertex_array(vao);
                    continue;
                };
                let Ok(ebo) = gl.create_buffer() else {
                    gl.delete_buffer(vbo);
                    gl.delete_vertex_array(vao);
                    continue;
                };

                let gpu_verts: Vec<GpuSurfaceVertex> =
                    item.mesh.vertices.iter().copied().map(Into::into).collect();

                gl.bind_vertex_array(Some(vao));

                gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
                gl.buffer_data_u8_slice(
                    glow::ARRAY_BUFFER,
                    bytemuck::cast_slice(&gpu_verts),
                    glow::STATIC_DRAW,
                );

                gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
                gl.buffer_data_u8_slice(
                    glow::ELEMENT_ARRAY_BUFFER,
                    bytemuck::cast_slice(&item.mesh.indices),
                    glow::STATIC_DRAW,
                );

                let stride = std::mem::size_of::<GpuSurfaceVertex>() as i32;
                // location 0: pos (vec3)
                gl.enable_vertex_attrib_array(0);
                gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, stride, 0);
                // location 1: normal (vec3)
                gl.enable_vertex_attrib_array(1);
                gl.vertex_attrib_pointer_f32(1, 3, glow::FLOAT, false, stride, 12);
                // location 2: scalar (float)
                gl.enable_vertex_attrib_array(2);
                gl.vertex_attrib_pointer_f32(2, 1, glow::FLOAT, false, stride, 24);

                gl.bind_vertex_array(None);

                self.surfaces.push(GpuMesh {
                    vao,
                    vbo,
                    ebo,
                    index_count: item.mesh.indices.len() as i32,
                    z_min: item.mesh.z_min,
                    z_max: item.mesh.z_max,
                    scalar_max: item.mesh.scalar_max,
                    color: item.color,
                    alpha: item.alpha,
                    force_solid: item.force_solid,
                });
            }
        }
    }

    /// Actualiza las líneas 3D de overlays didácticos (intersecciones, tangentes, normal, gradiente).
    pub fn upload_overlay_lines(&mut self, gl: &glow::Context, lines: &[OverlayLine]) {
        let mut verts = Vec::with_capacity(lines.len() * 2);
        for l in lines {
            verts.push(LineVertex { pos: l.a, color: l.color });
            verts.push(LineVertex { pos: l.b, color: l.color });
        }
        unsafe {
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(self.overlay_vbo));
            gl.buffer_data_u8_slice(
                glow::ARRAY_BUFFER,
                bytemuck::cast_slice(&verts),
                glow::DYNAMIC_DRAW,
            );
            gl.bind_buffer(glow::ARRAY_BUFFER, None);
        }
        self.overlay_vertex_count = verts.len() as i32;
    }

    /// Renderiza la escena 3D dentro del viewport activo de `egui_glow`.
    pub fn paint(
        &self,
        gl: &glow::Context,
        camera: &Camera3D,
        aspect: f32,
        color_mode: ColorMode3D,
        show_axes: bool,
        show_grid: bool,
    ) {
        let view_proj = camera.view_proj_matrix(aspect);
        let vp_cols = view_proj.to_cols_array();
        let eye = camera.eye_position();

        unsafe {
            gl.enable(glow::DEPTH_TEST);
            gl.depth_func(glow::LESS);
            gl.depth_mask(true);
            gl.disable(glow::CULL_FACE);

            // Limpiar únicamente el depth buffer dentro del scissor rect del viewport 3D
            gl.clear(glow::DEPTH_BUFFER_BIT);

            // 1. Superficies opacas primero (con depth write y polygon offset para evitar z-fighting en z=0)
            gl.use_program(Some(self.surface_program));
            if let Some(loc) = gl.get_uniform_location(self.surface_program, "u_view_proj") {
                gl.uniform_matrix_4_f32_slice(Some(&loc), false, &vp_cols);
            }
            if let Some(loc) = gl.get_uniform_location(self.surface_program, "u_eye_pos") {
                gl.uniform_3_f32(Some(&loc), eye.x, eye.y, eye.z);
            }
            if let Some(loc) = gl.get_uniform_location(self.surface_program, "u_color_mode") {
                gl.uniform_1_i32(Some(&loc), color_mode.as_uniform());
            }

            gl.disable(glow::BLEND);
            gl.depth_mask(true);
            gl.enable(glow::POLYGON_OFFSET_FILL);
            gl.polygon_offset(1.0, 1.0);
            for mesh in &self.surfaces {
                if mesh.alpha >= 0.995 {
                    self.draw_surface_mesh(gl, mesh, color_mode);
                }
            }
            gl.disable(glow::POLYGON_OFFSET_FILL);

            // 2. Rejilla XY y ejes 3D (respetan profundidad de superficies opacas, sin escribir depth)
            if show_grid || show_axes {
                gl.use_program(Some(self.line_program));
                gl.enable(glow::BLEND);
                gl.blend_func(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA);
                gl.depth_mask(false);
                if let Some(loc) = gl.get_uniform_location(self.line_program, "u_view_proj") {
                    gl.uniform_matrix_4_f32_slice(Some(&loc), false, &vp_cols);
                }

                if show_grid {
                    gl.bind_vertex_array(Some(self.grid_vao));
                    gl.draw_arrays(glow::LINES, 0, self.grid_vertex_count);
                }
                if show_axes {
                    gl.bind_vertex_array(Some(self.axes_vao));
                    gl.draw_arrays(glow::LINES, 0, self.axes_vertex_count);
                }
                gl.bind_vertex_array(None);
            }

            // 3. Superficies semitransparentes ordenadas de mayor a menor opacidad
            //    (e.g. bloque de volumen 0.72 antes que superficies fantasma 0.28)
            //    con depth pre-pass por malla para evitar auto-solapamiento
            let mut translucent: Vec<&GpuMesh> =
                self.surfaces.iter().filter(|m| m.alpha < 0.995).collect();
            if !translucent.is_empty() {
                translucent.sort_by(|a, b| b.alpha.total_cmp(&a.alpha));
                gl.use_program(Some(self.surface_program));
                if let Some(loc) = gl.get_uniform_location(self.surface_program, "u_view_proj") {
                    gl.uniform_matrix_4_f32_slice(Some(&loc), false, &vp_cols);
                }
                if let Some(loc) = gl.get_uniform_location(self.surface_program, "u_eye_pos") {
                    gl.uniform_3_f32(Some(&loc), eye.x, eye.y, eye.z);
                }

                for mesh in translucent {
                    // Paso A: escribir solo profundidad de la cara más cercana
                    gl.color_mask(false, false, false, false);
                    gl.depth_mask(true);
                    gl.depth_func(glow::LESS);
                    gl.disable(glow::BLEND);
                    self.draw_surface_mesh(gl, mesh, color_mode);

                    // Paso B: sombrear únicamente los fragmentos más cercanos con alpha blending
                    gl.color_mask(true, true, true, true);
                    gl.depth_mask(false);
                    gl.depth_func(glow::LEQUAL);
                    gl.enable(glow::BLEND);
                    gl.blend_func(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA);
                    self.draw_surface_mesh(gl, mesh, color_mode);
                }
            }

            // 4. Líneas 3D de overlays didácticos (intersecciones, tangentes, normal, gradiente)
            if self.overlay_vertex_count > 0 {
                gl.use_program(Some(self.line_program));
                gl.enable(glow::BLEND);
                gl.blend_func(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA);
                gl.depth_mask(false);
                gl.depth_func(glow::LEQUAL);
                if let Some(loc) = gl.get_uniform_location(self.line_program, "u_view_proj") {
                    gl.uniform_matrix_4_f32_slice(Some(&loc), false, &vp_cols);
                }
                gl.bind_vertex_array(Some(self.overlay_vao));
                gl.draw_arrays(glow::LINES, 0, self.overlay_vertex_count);
                gl.bind_vertex_array(None);
            }

            // Restaurar estado esperado por `egui_glow`
            gl.color_mask(true, true, true, true);
            gl.depth_func(glow::LESS);
            gl.depth_mask(true);
            gl.disable(glow::DEPTH_TEST);
            gl.bind_vertex_array(None);
            gl.use_program(None);
        }
    }

    unsafe fn draw_surface_mesh(&self, gl: &glow::Context, mesh: &GpuMesh, color_mode: ColorMode3D) {
        let mode_val = if mesh.force_solid {
            ColorMode3D::Solid.as_uniform()
        } else {
            color_mode.as_uniform()
        };
        if let Some(loc) = gl.get_uniform_location(self.surface_program, "u_color_mode") {
            gl.uniform_1_i32(Some(&loc), mode_val);
        }
        if let Some(loc) = gl.get_uniform_location(self.surface_program, "u_base_color") {
            gl.uniform_3_f32(Some(&loc), mesh.color[0], mesh.color[1], mesh.color[2]);
        }
        if let Some(loc) = gl.get_uniform_location(self.surface_program, "u_alpha") {
            gl.uniform_1_f32(Some(&loc), mesh.alpha);
        }
        if let Some(loc) = gl.get_uniform_location(self.surface_program, "u_z_min") {
            gl.uniform_1_f32(Some(&loc), mesh.z_min);
        }
        if let Some(loc) = gl.get_uniform_location(self.surface_program, "u_z_max") {
            gl.uniform_1_f32(Some(&loc), mesh.z_max);
        }
        if let Some(loc) = gl.get_uniform_location(self.surface_program, "u_scalar_max") {
            gl.uniform_1_f32(Some(&loc), mesh.scalar_max);
        }
        gl.bind_vertex_array(Some(mesh.vao));
        gl.draw_elements(glow::TRIANGLES, mesh.index_count, glow::UNSIGNED_INT, 0);
    }

    unsafe fn clear_surfaces(&mut self, gl: &glow::Context) {
        for mesh in self.surfaces.drain(..) {
            gl.delete_vertex_array(mesh.vao);
            gl.delete_buffer(mesh.vbo);
            gl.delete_buffer(mesh.ebo);
        }
    }

    pub fn destroy(&mut self, gl: &glow::Context) {
        unsafe {
            self.clear_surfaces(gl);
            gl.delete_vertex_array(self.axes_vao);
            gl.delete_buffer(self.axes_vbo);
            gl.delete_vertex_array(self.grid_vao);
            gl.delete_buffer(self.grid_vbo);
            gl.delete_vertex_array(self.overlay_vao);
            gl.delete_buffer(self.overlay_vbo);
            gl.delete_program(self.surface_program);
            gl.delete_program(self.line_program);
        }
    }
}

unsafe fn upload_line_buffer(
    gl: &glow::Context,
    verts: &[LineVertex],
) -> Result<(glow::VertexArray, glow::Buffer), String> {
    let vao = gl.create_vertex_array()?;
    let vbo = gl.create_buffer()?;

    gl.bind_vertex_array(Some(vao));
    gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
    gl.buffer_data_u8_slice(
        glow::ARRAY_BUFFER,
        bytemuck::cast_slice(verts),
        glow::STATIC_DRAW,
    );

    let stride = std::mem::size_of::<LineVertex>() as i32;
    gl.enable_vertex_attrib_array(0);
    gl.vertex_attrib_pointer_f32(0, 3, glow::FLOAT, false, stride, 0);
    gl.enable_vertex_attrib_array(1);
    gl.vertex_attrib_pointer_f32(1, 4, glow::FLOAT, false, stride, 12);

    gl.bind_vertex_array(None);
    Ok((vao, vbo))
}

fn build_axes_vertices(extent: f32) -> Vec<LineVertex> {
    let mut v = Vec::new();
    let red = [0.95, 0.35, 0.35, 0.95];
    let green = [0.35, 0.88, 0.45, 0.95];
    let blue = [0.35, 0.65, 0.98, 0.95];

    // Eje X
    v.push(LineVertex { pos: [-extent, 0.0, 0.0], color: red });
    v.push(LineVertex { pos: [extent, 0.0, 0.0], color: red });
    // Eje Y
    v.push(LineVertex { pos: [0.0, -extent, 0.0], color: green });
    v.push(LineVertex { pos: [0.0, extent, 0.0], color: green });
    // Eje Z
    v.push(LineVertex { pos: [0.0, 0.0, -extent * 0.7], color: blue });
    v.push(LineVertex { pos: [0.0, 0.0, extent * 0.85], color: blue });

    // Marcas unitarias en X, Y y Z
    let tick = 0.12;
    let max_i = extent.floor() as i32;
    for i in -max_i..=max_i {
        if i == 0 {
            continue;
        }
        let fi = i as f32;
        v.push(LineVertex { pos: [fi, -tick, 0.0], color: red });
        v.push(LineVertex { pos: [fi, tick, 0.0], color: red });

        v.push(LineVertex { pos: [-tick, fi, 0.0], color: green });
        v.push(LineVertex { pos: [tick, fi, 0.0], color: green });

        if fi.abs() <= extent * 0.7 {
            v.push(LineVertex { pos: [-tick, 0.0, fi], color: blue });
            v.push(LineVertex { pos: [tick, 0.0, fi], color: blue });
        }
    }

    v
}

fn build_xy_grid_vertices(half_count: i32, step: f32) -> Vec<LineVertex> {
    let mut v = Vec::new();
    let color = [0.32, 0.38, 0.48, 0.35];
    let max_coord = (half_count as f32) * step;

    for i in -half_count..=half_count {
        if i == 0 {
            continue;
        }
        let c = (i as f32) * step;
        v.push(LineVertex { pos: [c, -max_coord, 0.0], color });
        v.push(LineVertex { pos: [c, max_coord, 0.0], color });
        v.push(LineVertex { pos: [-max_coord, c, 0.0], color });
        v.push(LineVertex { pos: [max_coord, c, 0.0], color });
    }
    v
}
