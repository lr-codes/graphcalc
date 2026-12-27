//! Shaders GLSL portables para OpenGL 3.3 Core (nativo) y WebGL2 (WASM).

use glow::HasContext;

#[cfg(target_arch = "wasm32")]
const SHADER_HEADER: &str = "#version 300 es\nprecision highp float;\n";

#[cfg(not(target_arch = "wasm32"))]
const SHADER_HEADER: &str = "#version 330 core\n";

pub const SURFACE_VERT_BODY: &str = r#"
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in float a_scalar;

uniform mat4 u_view_proj;

out vec3 v_world_pos;
out vec3 v_normal;
out float v_scalar;

void main() {
    v_world_pos = a_pos;
    v_normal = a_normal;
    v_scalar = a_scalar;
    gl_Position = u_view_proj * vec4(a_pos, 1.0);
}
"#;

pub const SURFACE_FRAG_BODY: &str = r#"
in vec3 v_world_pos;
in vec3 v_normal;
in float v_scalar;

uniform vec3 u_eye_pos;
uniform vec3 u_base_color;
uniform float u_alpha;
uniform float u_z_min;
uniform float u_z_max;
uniform float u_scalar_max;
uniform int u_color_mode; // 0 = Altura Z, 1 = Pendiente/Escalar, 2 = Color sólido

out vec4 frag_color;

vec3 colormap_viridis_like(float t) {
    t = clamp(t, 0.0, 1.0);
    vec3 c0 = vec3(0.16, 0.19, 0.45);
    vec3 c1 = vec3(0.13, 0.55, 0.68);
    vec3 c2 = vec3(0.28, 0.80, 0.52);
    vec3 c3 = vec3(0.98, 0.86, 0.25);
    if (t < 0.333) {
        return mix(c0, c1, t * 3.0);
    } else if (t < 0.666) {
        return mix(c1, c2, (t - 0.333) * 3.0);
    } else {
        return mix(c2, c3, (t - 0.666) * 3.0);
    }
}

vec3 colormap_slope(float t) {
    t = clamp(t, 0.0, 1.0);
    vec3 c0 = vec3(0.18, 0.35, 0.65);
    vec3 c1 = vec3(0.95, 0.65, 0.22);
    vec3 c2 = vec3(0.92, 0.25, 0.35);
    if (t < 0.5) {
        return mix(c0, c1, t * 2.0);
    } else {
        return mix(c1, c2, (t - 0.5) * 2.0);
    }
}

void main() {
    vec3 n = normalize(v_normal);
    if (!gl_FrontFacing) {
        n = -n;
    }

    vec3 view_dir = normalize(u_eye_pos - v_world_pos);
    vec3 light_dir1 = normalize(vec3(0.55, 0.45, 0.85));
    vec3 light_dir2 = normalize(vec3(-0.6, -0.4, 0.5));

    float diff1 = max(dot(n, light_dir1), 0.0);
    float diff2 = max(dot(n, light_dir2), 0.0) * 0.35;

    vec3 half_vec = normalize(light_dir1 + view_dir);
    float spec = pow(max(dot(n, half_vec), 0.0), 36.0) * 0.28;

    vec3 albedo;
    if (u_color_mode == 0) {
        float denom = max(u_z_max - u_z_min, 1e-4);
        float t = (v_world_pos.z - u_z_min) / denom;
        albedo = colormap_viridis_like(t);
    } else if (u_color_mode == 1) {
        float t = v_scalar / max(u_scalar_max, 1e-4);
        albedo = colormap_slope(pow(clamp(t, 0.0, 1.0), 0.65));
    } else {
        albedo = u_base_color;
    }

    // Sutiles curvas de nivel en Z para facilitar la lectura de altura
    float contour = abs(fract(v_world_pos.z + 0.5) - 0.5);
    float line_mask = smoothstep(0.015, 0.04, contour);
    albedo *= mix(0.84, 1.0, line_mask);

    vec3 lit = albedo * (0.26 + 0.74 * (diff1 + diff2)) + vec3(spec);
    frag_color = vec4(lit, u_alpha);
}
"#;

pub const LINE_VERT_BODY: &str = r#"
layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec4 a_color;

uniform mat4 u_view_proj;

out vec4 v_color;

void main() {
    v_color = a_color;
    gl_Position = u_view_proj * vec4(a_pos, 1.0);
}
"#;

pub const LINE_FRAG_BODY: &str = r#"
in vec4 v_color;
out vec4 frag_color;

void main() {
    frag_color = v_color;
}
"#;

/// Compila y enlaza un programa GLSL a partir de sus cuerpos vertex/fragment.
pub unsafe fn compile_program(
    gl: &glow::Context,
    vert_body: &str,
    frag_body: &str,
) -> Result<glow::Program, String> {
    let vert_src = format!("{SHADER_HEADER}{vert_body}");
    let frag_src = format!("{SHADER_HEADER}{frag_body}");

    let program = gl.create_program()?;
    let shaders = [
        (glow::VERTEX_SHADER, vert_src.as_str()),
        (glow::FRAGMENT_SHADER, frag_src.as_str()),
    ];

    let mut compiled = Vec::with_capacity(2);
    for (kind, src) in shaders {
        let shader = gl.create_shader(kind)?;
        gl.shader_source(shader, src);
        gl.compile_shader(shader);
        if !gl.get_shader_compile_status(shader) {
            let log = gl.get_shader_info_log(shader);
            gl.delete_shader(shader);
            for s in compiled {
                gl.delete_shader(s);
            }
            gl.delete_program(program);
            return Err(format!("Error compilando shader: {log}"));
        }
        gl.attach_shader(program, shader);
        compiled.push(shader);
    }

    gl.link_program(program);
    for s in compiled {
        gl.detach_shader(program, s);
        gl.delete_shader(s);
    }

    if !gl.get_program_link_status(program) {
        let log = gl.get_program_info_log(program);
        gl.delete_program(program);
        return Err(format!("Error enlazando programa GLSL: {log}"));
    }

    Ok(program)
}
