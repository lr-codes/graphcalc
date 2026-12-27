# GraphCalc

Calculadora gráfica 2D/3D ultraligera en **Rust** (nativo + WebAssembly / PWA), enfocada en visualización matemática y aprendizaje de cálculo.

- **Demo Web (WASM + WebGL2 + PWA offline):** https://lr-codes.github.io/graphcalc/

## Arquitectura (Cargo Workspace)

- [`crates/math_core`](crates/math_core): Núcleo matemático puro en Rust (agnóstico de UI y GPU):
  - Parser de descenso recursivo con multiplicación implícita (`2x`, `x sin(y)`), ecuaciones `LHS = RHS`, funciones estándar, constantes (`pi`, `e`) y parámetros dinámicos.
  - Compilador a bytecode con plegado de constantes y máquina virtual de pila sin asignaciones en heap.
  - Diferenciación automática mediante números duales (`Dual`).
  - Integración numérica 1D (Riemann, Simpson, Gauss-Legendre adaptativa) y 2D (volumen bajo/entre superficies), además de longitudes de arco e integrales de línea.
  - Generación de geometría 2D/3D: curvas explícitas/paramétricas/implícitas (*Marching Squares*), superficies explícitas/paramétricas/implícitas (*Marching Tetrahedra*), intersección de superficies $S_1 \cap S_2$, cortinas, plano tangente y planos de corte.
- [`crates/renderer`](crates/renderer): Cámara 2D (pan/zoom centrado en cursor y rejilla adaptativa) y motor 3D basado en `glow` (OpenGL 3.3 Core / WebGL2) con iluminación Blinn-Phong, profundidad con *pre-pass* para transparencias y overlays vectoriales.
- [`crates/app`](crates/app): Aplicación nativa y WebAssembly con `eframe`/`egui`, visor 2D/3D y Laboratorio de Cálculo Multivariable.
- [`web`](web): Plantilla de `trunk`, `manifest.json`, iconos y Service Worker (`sw.js`) para instalación como **PWA 100% offline**.

## Plan Técnico

Consulta [PLAN.md](PLAN.md) para ver la arquitectura detallada y la hoja de ruta por fases.

## Ejecución y Empaquetado

```bash
# Ejecutar en modo desarrollo nativo
cargo run -p app

# Compilar binario nativo optimizado (opt-level="z", LTO, strip)
cargo build --release -p app

# Ejecutar todos los tests del workspace
cargo test --workspace

# Servir versión WebAssembly / PWA en local (requiere trunk y target wasm32-unknown-unknown)
trunk serve --open
```
