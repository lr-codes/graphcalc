# GraphCalc

Calculadora gráfica 2D/3D ultraligera en **Rust** (nativo + WebAssembly), enfocada en visualización matemática y aprendizaje de cálculo.

## Arquitectura (Cargo Workspace)

- [`crates/math_core`](crates/math_core): Núcleo matemático puro en Rust (agnóstico de UI y GPU):
  - Parser de descenso recursivo con multiplicación implícita (`2x`, `x sin(y)`), funciones estándar, constantes (`pi`, `e`) y parámetros dinámicos.
  - Compilador a bytecode con plegado de constantes y máquina virtual de pila sin asignaciones en heap.
  - Diferenciación automática mediante números duales (`Dual`).
  - Integración numérica 1D (Riemann, Simpson compuesta y Gauss-Legendre compuesta/adaptativa).
- [`crates/renderer`](crates/renderer): Cámara 2D (pan/zoom centrado en cursor y rejilla adaptativa) y, en Fase 3, motor 3D basado en `glow` (OpenGL 3.3 / WebGL2).
- [`crates/app`](crates/app): Aplicación nativa con `eframe`/`egui` — visor 2D interactivo con curvas $y = f(x)$ y paramétricas, sliders dinámicos animados, sumas de Riemann vs. integral exacta y recta tangente/secante.

## Plan Técnico

Consulta [PLAN.md](PLAN.md) para ver la arquitectura detallada y la hoja de ruta por fases.

## Ejecución y Tests

```bash
# Ejecutar la aplicación nativa
cargo run -p app

# Ejecutar todos los tests del workspace
cargo test --workspace
```
