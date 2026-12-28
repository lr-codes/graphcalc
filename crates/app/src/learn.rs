//! Pestaña «Aprender»: biblioteca interactiva por disciplinas (Cálculo, Topología, EDOs,
//! Geometría Diferencial) con definiciones formales, intuición visual y escenas interactivas
//! cargables con un clic.

use crate::state::{
    AppState, CurveEntry, LearnCategory, SurfaceEntry, SurfaceKind, ViewMode, PALETTE,
};
use eframe::egui::{self, Color32, RichText, Stroke};
use math_core::RiemannMethod;
use renderer::ColorMode3D;

/// Muestra la pestaña «Aprender» con subpestañas por disciplina matemática.
pub fn show_learn_panel(ui: &mut egui::Ui, state: &mut AppState) {
    ui.label(
        RichText::new("Selecciona una rama y pulsa «Ver en escena» para explorar cada concepto en vivo.")
            .small()
            .weak(),
    );
    ui.add_space(6.0);

    ui.horizontal_wrapped(|ui| {
        ui.selectable_value(&mut state.learn_category, LearnCategory::Calculus, "Cálculo");
        ui.selectable_value(&mut state.learn_category, LearnCategory::Topology, "Topología");
        ui.selectable_value(&mut state.learn_category, LearnCategory::Odes, "EDOs");
        ui.selectable_value(&mut state.learn_category, LearnCategory::DiffGeo, "Geom. Dif.");
    });
    ui.separator();

    if !state.sliders.is_empty() {
        crate::ui_panel::show_sliders_section(ui, state);
        ui.add_space(6.0);
    }
    ui.add_space(2.0);

    match state.learn_category {
        LearnCategory::Calculus => show_calculus_lessons(ui, state),
        LearnCategory::Topology => show_topology_lessons(ui, state),
        LearnCategory::Odes => show_odes_lessons(ui, state),
        LearnCategory::DiffGeo => show_diffgeo_lessons(ui, state),
    }
}

struct LessonSpec<'a> {
    title: &'a str,
    badge: &'a str,
    accent: Color32,
    definition: &'a str,
    intuition: &'a str,
    experiment: &'a str,
}

fn lesson_card(ui: &mut egui::Ui, spec: LessonSpec<'_>, on_load: impl FnOnce()) {
    egui::Frame::NONE
        .fill(Color32::from_rgb(22, 27, 36))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(52, 64, 84)))
        .corner_radius(6.0)
        .inner_margin(egui::Margin::same(10))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(spec.title).strong().size(14.0).color(Color32::WHITE));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(RichText::new(spec.badge).small().strong().color(spec.accent));
                });
            });
            ui.add_space(4.0);

            // Bloque de definición formal
            egui::Frame::NONE
                .fill(Color32::from_rgb(16, 20, 28))
                .corner_radius(4.0)
                .inner_margin(egui::Margin::symmetric(8, 6))
                .show(ui, |ui| {
                    ui.label(
                        RichText::new("Definición formal")
                            .small()
                            .strong()
                            .color(spec.accent),
                    );
                    ui.label(
                        RichText::new(spec.definition)
                            .monospace()
                            .size(11.5)
                            .color(Color32::from_rgb(226, 232, 240)),
                    );
                });

            ui.add_space(4.0);
            ui.label(
                RichText::new(spec.intuition)
                    .size(12.0)
                    .color(Color32::from_rgb(190, 204, 222)),
            );
            ui.add_space(4.0);
            ui.label(
                RichText::new(format!("Experimento: {}", spec.experiment))
                    .small()
                    .italics()
                    .color(Color32::from_rgb(255, 213, 79)),
            );
            ui.add_space(6.0);

            if ui
                .add(
                    egui::Button::new(RichText::new("Ver en escena").strong())
                        .fill(Color32::from_rgb(35, 65, 95)),
                )
                .clicked()
            {
                on_load();
            }
        });
    ui.add_space(8.0);
}

fn reset_lab3d_tools(state: &mut AppState) {
    state.lab3d.tangent.enabled = false;
    state.lab3d.slice.enabled = false;
    state.lab3d.intersection.enabled = false;
    state.lab3d.intersection.isolate_curve = false;
    state.lab3d.volume.enabled = false;
    state.lab3d.volume.isolate_block = false;
    state.lab3d.dirty = true;
}

fn set_slider(state: &mut AppState, name: &str, value: f64, min: f64, max: f64) {
    if let Some(s) = state.sliders.iter_mut().find(|s| s.name == name) {
        s.value = value;
        s.min = min;
        s.max = max;
        s.playing = false;
    }
}

fn show_calculus_lessons(ui: &mut egui::Ui, state: &mut AppState) {
    lesson_card(
        ui,
        LessonSpec {
            title: "Derivada: secante a tangente",
            badge: "2D",
            accent: Color32::from_rgb(255, 213, 79),
            definition: "f'(x₀) = lim_{Δx → 0} [f(x₀ + Δx) - f(x₀)] / Δx",
            intuition: "La derivada es la pendiente instantánea de la curva en x₀: el límite de las rectas secantes cuando el paso Δx tiende a cero.",
            experiment: "Ve a la pestaña Cálculo y reduce Δx hacia 0 para ver cómo la secante rosa coincide con la tangente amarilla.",
        },
        || {
            state.mode = ViewMode::Mode2D;
            state.curves.clear();
            let mut c = CurveEntry::new_explicit(1, "0.25*x^3 - x", PALETTE[0]);
            c.name = "Cúbica".to_string();
            state.curves.push(c);
            state.integral.enabled = false;
            state.tangent.enabled = true;
            state.tangent.curve_index = 0;
            state.tangent.x0 = 1.0;
            state.tangent.show_secant = true;
            state.tangent.dx = 1.2;
            state.camera_2d.reset();
            state.sync_sliders();
            state.mark_all_dirty();
        },
    );

    lesson_card(
        ui,
        LessonSpec {
            title: "Integral de Riemann",
            badge: "2D",
            accent: Color32::from_rgb(79, 195, 247),
            definition: "∫_a^b f(x) dx = lim_{n → ∞} Σ_{i=1}^n f(x_i*) Δx",
            intuition: "El área neta bajo la curva se aproxima sumando rectángulos o trapecios de ancho Δx = (b-a)/n; al refinar la partición el error tiende a 0.",
            experiment: "En la pestaña Cálculo, aumenta n y compara Izquierda, Derecha, Punto medio y Trapecios frente al valor exacto.",
        },
        || {
            state.mode = ViewMode::Mode2D;
            state.curves.clear();
            let mut c = CurveEntry::new_explicit(1, "sin(x) + 0.3*x", PALETTE[0]);
            c.name = "f(x)".to_string();
            state.curves.push(c);
            state.tangent.enabled = false;
            state.integral.enabled = true;
            state.integral.curve_index = 0;
            state.integral.a = 0.0;
            state.integral.b = std::f64::consts::PI;
            state.integral.n = 8;
            state.integral.method = RiemannMethod::Midpoint;
            state.camera_2d.reset();
            state.sync_sliders();
            state.mark_all_dirty();
        },
    );

    lesson_card(
        ui,
        LessonSpec {
            title: "Gradiente y dirección de máxima subida",
            badge: "3D",
            accent: Color32::from_rgb(129, 230, 165),
            definition: "grad(f)(x₀,y₀) = (∂f/∂x, ∂f/∂y)  |  D_u f = grad(f) · u",
            intuition: "El gradiente vive en el plano XY (flecha rosa) y señala la dirección donde f crece más rápido. Su levantamiento sobre el plano tangente (flecha verde) apunta cuesta arriba por la superficie.",
            experiment: "Mueve x₀ e y₀ en Cálculo → Plano tangente y observa cómo ambas flechas siempre apuntan hacia la cima.",
        },
        || {
            state.mode = ViewMode::Mode3D;
            state.surfaces.clear();
            let mut s = SurfaceEntry::new_explicit(1, "2.5 * exp(-0.25 * (x^2 + y^2))", PALETTE[0]);
            s.name = "Campana gaussiana".to_string();
            state.surfaces.push(s);
            state.color_mode_3d = ColorMode3D::HeightZ;
            reset_lab3d_tools(state);
            state.lab3d.tangent.enabled = true;
            state.lab3d.tangent.surface_idx = 0;
            state.lab3d.tangent.x0 = 1.4;
            state.lab3d.tangent.y0 = 0.7;
            state.lab3d.tangent.show_normal = true;
            state.lab3d.tangent.show_ascent_on_surface = true;
            state.lab3d.tangent.show_gradient = true;
            state.camera_3d.reset();
            state.sync_sliders();
            state.mark_all_dirty();
        },
    );

    lesson_card(
        ui,
        LessonSpec {
            title: "Volumen e integral doble entre superficies",
            badge: "3D",
            accent: Color32::from_rgb(77, 208, 225),
            definition: "V = Int_D |f₁(x,y) - f₂(x,y)| dA",
            intuition: "La integral doble suma columnas infinitesimales de base dA = dx dy y altura |f₁ - f₂| formando un sólido 3D encerrado entre ambas superficies.",
            experiment: "En Cálculo → Volumen, activa «Ver solo bloque de volumen» o ajusta la resolución del sólido.",
        },
        || {
            state.mode = ViewMode::Mode3D;
            state.surfaces.clear();
            let mut s1 = SurfaceEntry::new_explicit(1, "3 - 0.25*(x^2 + y^2)", PALETTE[0]);
            s1.name = "Paraboloide".to_string();
            let mut s2 = SurfaceEntry::new_explicit(2, "1", PALETTE[1]);
            s2.name = "Plano z=1".to_string();
            state.surfaces.push(s1);
            state.surfaces.push(s2);
            reset_lab3d_tools(state);
            state.lab3d.volume.enabled = true;
            state.lab3d.volume.between_two = true;
            state.lab3d.volume.surface_a = 0;
            state.lab3d.volume.surface_b = 1;
            state.lab3d.volume.x_min = -2.0;
            state.lab3d.volume.x_max = 2.0;
            state.lab3d.volume.y_min = -2.0;
            state.lab3d.volume.y_max = 2.0;
            state.lab3d.volume.show_block = true;
            state.camera_3d.reset();
            state.sync_sliders();
            state.mark_all_dirty();
        },
    );
}

fn show_topology_lessons(ui: &mut egui::Ui, state: &mut AppState) {
    lesson_card(
        ui,
        LessonSpec {
            title: "Bolas en espacios métricos (normas L_p)",
            badge: "2D",
            accent: Color32::from_rgb(79, 195, 247),
            definition: "B_r(0) = { (x,y) : (|x|^p + |y|^p)^(1/p) < r }",
            intuition: "Cambiar la métrica cambia la «forma» de un círculo, pero todas las normas en R² inducen la misma topología (son equivalentes).",
            experiment: "En Fórmulas, mueve el slider p (o pulsa ▶): p=1 es Manhattan (rombo), p=2 Euclídea (círculo), p→∞ Chebyshev (cuadrado).",
        },
        || {
            state.mode = ViewMode::Mode2D;
            state.curves.clear();
            let mut c = CurveEntry::new_explicit(1, "abs(x)^p + abs(y)^p = 2^p", PALETTE[0]);
            c.name = "Bola L_p (r=2)".to_string();
            state.curves.push(c);
            state.integral.enabled = false;
            state.tangent.enabled = false;
            state.camera_2d.reset();
            state.sync_sliders();
            set_slider(state, "p", 1.0, 0.4, 8.0);
            state.mark_all_dirty();
        },
    );

    lesson_card(
        ui,
        LessonSpec {
            title: "Banda de Möbius y no orientabilidad",
            badge: "3D",
            accent: Color32::from_rgb(206, 147, 216),
            definition: "M = [0, 2π] × [-w, w] / ((0, v) ~ (2π, -v))",
            intuition: "Superficie con una sola cara y un solo borde. No admite un campo global continuo de vectores normales unitarios.",
            experiment: "Ve a Cálculo → Plano tangente y desliza u₀ de 0 a 6.28: la flecha normal amarilla da una vuelta y regresa INVERTIDA (-n).",
        },
        || {
            state.mode = ViewMode::Mode3D;
            state.surfaces.clear();
            let mut s = SurfaceEntry::new_parametric(
                1,
                "(2.2 + v * cos(u / 2)) * cos(u)",
                "(2.2 + v * cos(u / 2)) * sin(u)",
                "v * sin(u / 2)",
                0.0,
                std::f64::consts::TAU,
                -0.75,
                0.75,
                PALETTE[3],
            );
            s.name = "Banda de Möbius".to_string();
            state.surfaces.push(s);
            state.color_mode_3d = ColorMode3D::HeightZ;
            reset_lab3d_tools(state);
            state.lab3d.tangent.enabled = true;
            state.lab3d.tangent.surface_idx = 0;
            state.lab3d.tangent.u0 = 0.0;
            state.lab3d.tangent.v0 = 0.0;
            state.lab3d.tangent.plane_size = 0.7;
            state.lab3d.tangent.show_normal = true;
            state.lab3d.tangent.show_gradient = false;
            state.camera_3d.reset();
            state.sync_sliders();
            state.mark_all_dirty();
        },
    );

    lesson_card(
        ui,
        LessonSpec {
            title: "Topología cociente: pegado del Toro T²",
            badge: "3D",
            accent: Color32::from_rgb(129, 199, 132),
            definition: "T² = [0,1]² / ~  con  (0,v) ~ (1,v)  y  (u,0) ~ (u,1)",
            intuition: "Identificar los lados opuestos de un cuadrado primero forma un cilindro y, al pegar sus dos bocas, genera el toro T² = S¹ × S¹.",
            experiment: "En Fórmulas, anima el slider s de 0.25 a 1.0 (pulsa ▶) para ver cómo el parche cuadrado se cierra en un toro.",
        },
        || {
            state.mode = ViewMode::Mode3D;
            state.surfaces.clear();
            let mut s = SurfaceEntry::new_parametric(
                1,
                "(2.2 + 0.8 * cos(s * v)) * cos(s * u)",
                "(2.2 + 0.8 * cos(s * v)) * sin(s * u)",
                "0.8 * sin(s * v)",
                -std::f64::consts::PI,
                std::f64::consts::PI,
                -std::f64::consts::PI,
                std::f64::consts::PI,
                PALETTE[2],
            );
            s.name = "Pegado a Toro T²".to_string();
            state.surfaces.push(s);
            state.color_mode_3d = ColorMode3D::HeightZ;
            reset_lab3d_tools(state);
            state.camera_3d.reset();
            state.sync_sliders();
            set_slider(state, "s", 0.35, 0.2, 1.0);
            state.mark_all_dirty();
        },
    );

    lesson_card(
        ui,
        LessonSpec {
            title: "Teoría de Morse y subniveles f(x,y) = c",
            badge: "3D",
            accent: Color32::from_rgb(255, 213, 79),
            definition: "M^c = { p : f(p) <= c }  cambia de topología solo en grad(f) = 0",
            intuition: "Al subir el nivel c, las curvas de nivel nacen como dos óvalos separados en los mínimos y se fusionan en un '8' al cruzar el punto silla (c = 0).",
            experiment: "En Fórmulas, mueve el slider c desde -1.1 hasta 1.5 y observa cómo cambia la curva amarilla de intersección.",
        },
        || {
            state.mode = ViewMode::Mode3D;
            state.surfaces.clear();
            let mut s1 =
                SurfaceEntry::new_explicit(1, "0.12 * (x^4 - 6 * x^2) + 0.25 * y^2", PALETTE[0]);
            s1.name = "Función de Morse".to_string();
            let mut s2 = SurfaceEntry::new_explicit(2, "c", PALETTE[4]);
            s2.name = "Nivel z = c".to_string();
            state.surfaces.push(s1);
            state.surfaces.push(s2);
            state.color_mode_3d = ColorMode3D::HeightZ;
            reset_lab3d_tools(state);
            state.lab3d.intersection.enabled = true;
            state.lab3d.intersection.surface_a = 0;
            state.lab3d.intersection.surface_b = 1;
            state.lab3d.intersection.ghost_surfaces = true;
            state.camera_3d.reset();
            state.sync_sliders();
            set_slider(state, "c", -0.35, -1.2, 2.0);
            state.mark_all_dirty();
        },
    );

    lesson_card(
        ui,
        LessonSpec {
            title: "Botella de Klein (inmersión en R³)",
            badge: "3D",
            accent: Color32::from_rgb(240, 98, 146),
            definition: "K = [0,1]² / ~  con  (u,0)~(u,1)  y  (0,v)~(1, 1-v)",
            intuition: "Variedad cerrada y no orientable sin borde. No puede embeberse en R³ sin autointersección (requiere R⁴), pero sí sumergirse en figura de 8.",
            experiment: "Baja la Opacidad a ~0.65 en Fórmulas para inspeccionar su interior y la curva de autointersección.",
        },
        || {
            state.mode = ViewMode::Mode3D;
            state.surfaces.clear();
            let mut s = SurfaceEntry::new_parametric(
                1,
                "(2.2 + cos(u/2)*sin(v) - sin(u/2)*sin(2*v)) * cos(u)",
                "(2.2 + cos(u/2)*sin(v) - sin(u/2)*sin(2*v)) * sin(u)",
                "sin(u/2)*sin(v) + cos(u/2)*sin(2*v)",
                0.0,
                std::f64::consts::TAU,
                0.0,
                std::f64::consts::TAU,
                PALETTE[6],
            );
            s.name = "Botella de Klein".to_string();
            s.alpha = 0.85;
            state.surfaces.push(s);
            state.color_mode_3d = ColorMode3D::HeightZ;
            reset_lab3d_tools(state);
            state.camera_3d.reset();
            state.sync_sliders();
            state.mark_all_dirty();
        },
    );
}

fn show_odes_lessons(ui: &mut egui::Ui, state: &mut AppState) {
    lesson_card(
        ui,
        LessonSpec {
            title: "EDO lineal y condición inicial (y' = k·y)",
            badge: "2D",
            accent: Color32::from_rgb(79, 195, 247),
            definition: "dy/dx = k·y,  y(0) = c   ==>   y(x) = c · e^(k·x)",
            intuition: "Una ecuación diferencial define una familia completa de curvas; fijar la condición inicial y(0) = c selecciona una única solución (Teorema de Picard-Lindelöf).",
            experiment: "Mueve c para cambiar la condición inicial y k para alternar entre crecimiento exponencial (k>0) y decaimiento (k<0).",
        },
        || {
            state.mode = ViewMode::Mode2D;
            state.curves.clear();
            let mut c1 = CurveEntry::new_explicit(1, "c * exp(k * x)", PALETTE[0]);
            c1.name = "Solución y(x)".to_string();
            let mut c2 = CurveEntry::new_explicit(2, "0", PALETTE[4]);
            c2.name = "Equilibrio y=0".to_string();
            state.curves.push(c1);
            state.curves.push(c2);
            state.integral.enabled = false;
            state.tangent.enabled = true;
            state.tangent.curve_index = 0;
            state.tangent.x0 = 0.0;
            state.tangent.show_secant = false;
            state.camera_2d.reset();
            state.sync_sliders();
            set_slider(state, "c", 1.0, -3.0, 3.0);
            set_slider(state, "k", 0.5, -2.0, 2.0);
            state.mark_all_dirty();
        },
    );

    lesson_card(
        ui,
        LessonSpec {
            title: "Oscilador armónico amortiguado (2.º orden)",
            badge: "2D",
            accent: Color32::from_rgb(255, 138, 101),
            definition: "y'' + 2d·y' + (w² + d²)y = 0  =>  y(x) = e^(-dx) cos(wx)",
            intuition: "Modela muelles y circuitos RLC: la energía se disipa exponencialmente según el amortiguamiento d mientras oscila con frecuencia w.",
            experiment: "Ajusta los sliders d (amortiguamiento) y w (frecuencia) en Fórmulas y observa la envolvente exponencial.",
        },
        || {
            state.mode = ViewMode::Mode2D;
            state.curves.clear();
            let mut c1 = CurveEntry::new_explicit(1, "2 * exp(-d * x) * cos(w * x)", PALETTE[0]);
            c1.name = "Oscilador y(x)".to_string();
            let mut c2 = CurveEntry::new_explicit(2, "2 * exp(-d * x)", PALETTE[1]);
            c2.name = "Envolvente +".to_string();
            let mut c3 = CurveEntry::new_explicit(3, "-2 * exp(-d * x)", PALETTE[1]);
            c3.name = "Envolvente -".to_string();
            state.curves.push(c1);
            state.curves.push(c2);
            state.curves.push(c3);
            state.integral.enabled = false;
            state.tangent.enabled = false;
            state.camera_2d.center = glam::DVec2::new(3.0, 0.0);
            state.camera_2d.pixels_per_unit = 65.0;
            state.sync_sliders();
            set_slider(state, "d", 0.25, 0.0, 1.5);
            set_slider(state, "w", 3.0, 0.5, 8.0);
            state.mark_all_dirty();
        },
    );

    lesson_card(
        ui,
        LessonSpec {
            title: "Retrato de fase: centro vs. foco atractor",
            badge: "2D",
            accent: Color32::from_rgb(129, 230, 165),
            definition: "x' = v,  v' = -x - 2d·v   (trayectoria en el plano (x, v))",
            intuition: "En el espacio de fases cada punto representa el estado completo (posición, velocidad). Sin fricción la órbita es cerrada (centro); con fricción d>0 cae en espiral hacia el origen.",
            experiment: "Cambia d = 0 (órbita cerrada conservativa) a d = 0.15 (foco estable en espiral).",
        },
        || {
            state.mode = ViewMode::Mode2D;
            state.curves.clear();
            let mut c = CurveEntry::new_parametric(
                1,
                "2.5 * exp(-d * t) * cos(t)",
                "-2.5 * exp(-d * t) * (sin(t) + d * cos(t))",
                0.0,
                25.0,
                PALETTE[2],
            );
            c.name = "Órbita de fase (x, v)".to_string();
            state.curves.push(c);
            state.integral.enabled = false;
            state.tangent.enabled = false;
            state.camera_2d.reset();
            state.sync_sliders();
            set_slider(state, "d", 0.12, 0.0, 0.5);
            state.mark_all_dirty();
        },
    );
}

fn show_diffgeo_lessons(ui: &mut egui::Ui, state: &mut AppState) {
    lesson_card(
        ui,
        LessonSpec {
            title: "Curvas coordenadas y Primera Forma Fundamental",
            badge: "3D",
            accent: Color32::from_rgb(79, 195, 247),
            definition: "I = E du² + 2F du dv + G dv²  con  E=|r_u|², F=r_u·r_v, G=|r_v|²",
            intuition: "Las derivadas parciales ∂r/∂u (paralelo) y ∂r/∂v (meridiano) generan el plano tangente y permiten medir longitudes y ángulos intrínsecamente sobre la superficie.",
            experiment: "En Cálculo → Derivadas parciales, alterna entre ∂r/∂u y ∂r/∂v y mueve u₀, v₀ sobre el toro.",
        },
        || {
            state.mode = ViewMode::Mode3D;
            state.surfaces.clear();
            let mut torus = SurfaceEntry::new_parametric(
                1,
                "(2.2 + 0.75 * cos(v)) * cos(u)",
                "(2.2 + 0.75 * cos(v)) * sin(u)",
                "0.75 * sin(v)",
                0.0,
                std::f64::consts::TAU,
                0.0,
                std::f64::consts::TAU,
                PALETTE[0],
            );
            torus.name = "Toro".to_string();
            state.surfaces.push(torus);
            state.color_mode_3d = ColorMode3D::HeightZ;
            reset_lab3d_tools(state);
            state.lab3d.slice.enabled = true;
            state.lab3d.slice.surface_idx = 0;
            state.lab3d.slice.fix_y = true;
            state.lab3d.slice.slice_val = 0.8;
            state.lab3d.slice.point_val = 1.0;
            state.camera_3d.reset();
            state.sync_sliders();
            state.mark_all_dirty();
        },
    );

    lesson_card(
        ui,
        LessonSpec {
            title: "Curvatura Gaussiana negativa (punto silla)",
            badge: "3D",
            accent: Color32::from_rgb(255, 213, 79),
            definition: "K = κ₁ · κ₂ < 0   (en z = a(x² - y²), κ₁ > 0 y κ₂ < 0)",
            intuition: "Cuando K < 0 las curvaturas principales tienen signos opuestos: la superficie se curva hacia arriba en una dirección y hacia abajo en la perpendicular, atravesando su plano tangente.",
            experiment: "Observa cómo el paraboloide hiperbólico cruza por encima y por debajo de su propio plano tangente en (0, 0).",
        },
        || {
            state.mode = ViewMode::Mode3D;
            state.surfaces.clear();
            let mut s = SurfaceEntry::new_explicit(1, "0.2 * (x^2 - y^2)", PALETTE[1]);
            s.name = "Silla de montar (K < 0)".to_string();
            state.surfaces.push(s);
            state.color_mode_3d = ColorMode3D::HeightZ;
            reset_lab3d_tools(state);
            state.lab3d.tangent.enabled = true;
            state.lab3d.tangent.surface_idx = 0;
            state.lab3d.tangent.x0 = 0.0;
            state.lab3d.tangent.y0 = 0.0;
            state.lab3d.tangent.plane_size = 2.0;
            state.lab3d.tangent.show_normal = true;
            state.lab3d.tangent.show_ascent_on_surface = false;
            state.lab3d.tangent.show_gradient = false;
            state.camera_3d.reset();
            state.sync_sliders();
            state.mark_all_dirty();
        },
    );

    lesson_card(
        ui,
        LessonSpec {
            title: "Secciones y geodésicas en la esfera",
            badge: "3D",
            accent: Color32::from_rgb(129, 230, 165),
            definition: "κ_g = 0  <=>  γ''(s) es perpendicular a la superficie",
            intuition: "Las geodésicas son las curvas «más rectas posibles» sobre una superficie. En la esfera S² son exactamente los círculos máximos (intersección con planos que pasan por el origen).",
            experiment: "Mueve el slider a en Fórmulas para inclinar el plano y ver el círculo máximo amarillo (geodésica de longitud 2πR).",
        },
        || {
            state.mode = ViewMode::Mode3D;
            state.surfaces.clear();
            let mut sphere = SurfaceEntry::new_parametric(
                1,
                "2 * sin(v) * cos(u)",
                "2 * sin(v) * sin(u)",
                "2 * cos(v)",
                0.0,
                std::f64::consts::TAU,
                0.0,
                std::f64::consts::PI,
                PALETTE[0],
            );
            sphere.name = "Esfera (R=2)".to_string();
            let mut plane = SurfaceEntry::new_explicit(2, "a * x", PALETTE[4]);
            plane.name = "Plano por origen".to_string();
            if let SurfaceKind::Explicit {
                x_min,
                x_max,
                y_min,
                y_max,
                ..
            } = &mut plane.kind
            {
                *x_min = -2.5;
                *x_max = 2.5;
                *y_min = -2.5;
                *y_max = 2.5;
            }
            state.surfaces.push(sphere);
            state.surfaces.push(plane);
            state.color_mode_3d = ColorMode3D::HeightZ;
            reset_lab3d_tools(state);
            state.lab3d.intersection.enabled = true;
            state.lab3d.intersection.surface_a = 0;
            state.lab3d.intersection.surface_b = 1;
            state.lab3d.intersection.ghost_surfaces = true;
            state.camera_3d.reset();
            state.sync_sliders();
            set_slider(state, "a", 0.6, -2.5, 2.5);
            state.mark_all_dirty();
        },
    );
}
