# GraphCalc

Calculadora gráfica 2D/3D ultraligera en **Rust** (nativo + WebAssembly), enfocada en visualización matemática y aprendizaje de cálculo.

## Arquitectura (Cargo Workspace)

- [`crates/math_core`](crates/math_core): Núcleo matemático puro en Rust (agnóstico de UI y GPU):
  - Parser de descenso recursivo con multiplicación implícita (`2x`, `x sin(y)`), funciones estándar, constantes (`pi`, `e`) y parámetros dinámicos.
  - Compilador a bytecode con plegado de constantes y máquina virtual de pila sin asignaciones en heap.
  - Diferenciación automática mediante números duales (`Dual`).
  - Integración numérica 1D (Riemann, Simpson compuesta y Gauss-Legendre compuesta/adaptativa).
- [`crates/renderer`](crates/renderer): Motor de renderizado 2D/3D basado en `glow` (OpenGL 3.3 / WebGL2). *(Próximas fases)*
- [`crates/app`](crates/app): Aplicación nativa y WebAssembly con `eframe`/`egui`. *(Próximas fases)*

## Plan Técnico

Consulta [PLAN.md](PLAN.md) para ver la arquitectura detallada y la hoja de ruta por fases.

## Tests

```bash
cargo test --workspace
```
