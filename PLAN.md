# Plan Técnico: Calculadora Gráfica 2D/3D Ultraligera en Rust (Nativo + WebAssembly)

## 1. Visión General y Objetivos

Construir una calculadora gráfica enfocada en **visualización matemática y aprendizaje de cálculo** que compile desde una única base de código en **Rust** a:
- **Ejecutable nativo** (Windows, Linux, macOS): arranque instantáneo, ~20–50 MB de RAM y 60–120 FPS.
- **Aplicación Web (WebAssembly + WebGL2)**: compartible mediante URL y accesible desde móviles (e instalable como PWA).

### Principios de eficiencia
1. **Sin CAS simbólico pesado:** sustituir el álgebra simbólica por **compilación a bytecode** + **diferenciación automática (números duales)** + **integración numérica**.
2. **Recálculo bajo demanda (*dirty flags*):** las mallas solo se recalculan si cambia una expresión, un parámetro (*slider*) o el dominio. Mover la cámara 2D/3D solo actualiza matrices en GPU (~0% CPU).
3. **Núcleo desacoplado:** separar la lógica matemática (`math_core`) de la UI y el renderizado para mantener el código limpio y facilitar futuras mejoras en móvil.

---

## 2. Stack Tecnológico Recomendado

| Capa | Herramienta / Crate | Motivo |
| :--- | :--- | :--- |
| **Lenguaje** | Rust (edición 2021/2024) | Rendimiento nativo, seguridad de memoria y compilación directa a WASM. |
| **Ventana + UI** | `eframe` + `egui` | Soporta nativo y WASM de serie, ligero y con soporte para renderizado GPU personalizado (`egui::PaintCallback`). |
| **Gráficos 2D/3D** | `glow` (OpenGL 3.3 / WebGL2) *(recomendado)* o `wgpu` | `glow` genera un binario WASM más pequeño y tiene compatibilidad casi universal en móviles; `wgpu` es más moderno si en el futuro quieres *compute shaders*. |
| **Álgebra lineal** | `glam` | Muy rápido, minimalista y con tipos `Vec2`, `Vec3`, `Mat4` ideales para gráficos. |
| **Build Web / WASM** | `trunk` + `wasm-bindgen` | Compila, empaqueta y sirve la versión web/WASM con un solo comando. |
| **Optimización WASM** | `wasm-opt` (de Binaryen) | Reduce el tamaño final del `.wasm` significativamente para cargas rápidas en móvil. |

---

## 3. Arquitectura del Proyecto

Conviene estructurar el repositorio como un **Cargo Workspace** con 3 crates para evitar acoplamientos:

```text
graphcalc/
├── Cargo.toml                  # Workspace
├── crates/
│   ├── math_core/              # 100% agnóstico de UI y GPU (puro Rust)
│   │   ├── parser.rs           # Lexer + Shunting-yard / Recursive Descent -> AST
│   │   ├── vm.rs               # Compilador a bytecode + Máquina Virtual rápida
│   │   ├── dual.rs             # Números duales (diferenciación automática)
│   │   ├── integrate.rs        # Simpson / Gauss-Legendre 1D y 2D
│   │   └── mesh_gen.rs         # Generación de geometría (curvas, superficies, cortinas, flechas)
│   ├── renderer/               # Motor gráfico (glow / wgpu)
│   │   ├── camera.rs           # Cámara 2D (pan/zoom) y 3D (orbital/pan/zoom)
│   │   ├── shaders/            # Shaders GLSL (superficies, líneas, ejes, instancing)
│   │   └── scene.rs            # Gestión de VAOs/VBOs, ejes, rejilla y orden de transparencias
│   └── app/                    # Binario nativo + punto de entrada WASM (eframe)
│       ├── main.rs             # Entrypoint nativo y web
│       ├── ui_panel.rs         # Editor de expresiones, sliders y controles didácticos
│       ├── mobile_keypad.rs    # (Fase móvil) Teclado matemático táctil propio
│       └── state.rs            # Estado de objetos, dirty flags y configuración
└── web/
    ├── index.html              # Plantilla para Trunk
    ├── manifest.json           # Soporte PWA (instalable en móvil)
    └── sw.js                   # Service Worker para caché offline
```

---

## 4. Requisitos del Motor Matemático (`math_core`)

### 4.1. Parser y Máquina Virtual (Bytecode)
- **Entrada:** expresiones como `sin(x^2 + y^2) / (1 + a*x)`.
- **Soporte:**
  - Operadores: `+`, `-`, `*`, `/`, `^`, negación unaria y multiplicación implícita (`2x`, `x sin(y)`).
  - Funciones: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sinh`, `cosh`, `tanh`, `exp`, `ln`, `log10`, `sqrt`, `abs`.
  - Variables: `x`, `y`, `z`, `t`, `u`, `v`.
  - Constantes (`pi`, `e`) y parámetros dinámicos con *sliders* (`a`, `b`, `c`, ...).
- **Ejecución:** compilar el AST a un vector plano de instrucciones (`Vec<Op>`). Evaluar sobre una pila pequeña evita asignaciones de memoria (`0 allocations`) por cada punto de la malla.

### 4.2. Diferenciación Automática (Números Duales)
Implementar un tipo `Dual { val: f64, der: f64 }` donde $(a + b\varepsilon)$ cumple $\varepsilon^2 = 0$:
- Al evaluar `f(Dual(x0, 1.0), Dual(y0, 0.0))` obtienes a la vez $f(x_0, y_0)$ y $\frac{\partial f}{\partial x}(x_0, y_0)$ con precisión de máquina.
- Al evaluar `f(Dual(x0, 0.0), Dual(y0, 1.0))` obtienes $\frac{\partial f}{\partial y}(x_0, y_0)$.
- **Ventaja:** no necesitas derivación simbólica ni lidiar con errores numéricos de elegir un $h$ en diferencias finitas.

### 4.3. Integración Numérica
- **Integrales 1D (área y línea):** Cuadratura de Gauss-Legendre o regla de Simpson compuesta sobre el intervalo $[a, b]$.
- **Integrales 2D (superficie / volumen):** Suma ponderada sobre los parches $\Delta u \times \Delta v$ de la malla, usando el elemento de área $\|\vec{r}_u \times \vec{r}_v\|\,du\,dv$.

---

## 5. Elementos Didácticos a Implementar

| Concepto | Representación Visual | Cálculo Necesario |
| :--- | :--- | :--- |
| **Integral de área (2D)** | Rectángulos de Riemann (izq., der., punto medio) o trapecios con $n$ regulable por *slider*, más región sombreada. | Suma de Riemann + valor exacto numérico (Gauss/Simpson) para comparar el error en tiempo real. |
| **Derivada y recta tangente (2D)** | Punto móvil $(x_0, f(x_0))$, recta tangente y opcionalmente recta secante con $\Delta x \to 0$. | Evaluación con `Dual` en $x_0$. |
| **Derivadas parciales (3D)** | Plano semitransparente $y = y_0$ (o $x = x_0$), curva de intersección resaltada y vector/recta tangente en $(x_0, y_0)$. | Evaluar $f(x, y_0)$ para la curva + `Dual` para la pendiente. |
| **Plano tangente y gradiente (3D)** | Cuadrilátero semitransparente centrado en $(x_0, y_0, z_0)$, flecha normal $\vec{n}$ y flecha gradiente $\nabla f$ proyectada en $z = 0$. | $z = z_0 + f_x(x - x_0) + f_y(y - y_0)$ y $\nabla f = (f_x, f_y)$. |
| **Integral de línea escalar ($\int_C f\,ds$)** | Curva $C(t) = (x(t), y(t))$ en el plano $xy$ + **cortina vertical** extruida hasta $z = f(x(t), y(t))$ (coloreando valores positivos y negativos). | Malla de triángulos entre $(x, y, 0)$ y $(x, y, f)$ + integral numérica de $f(C(t))\|C'(t)\|\,dt$. |
| **Integral de línea vectorial ($\int_C \vec{F}\cdot d\vec{r}$)** | Flechas del campo $\vec{F}$ a lo largo de la curva $C$, vector tangente unitario $\vec{T}$ y color según el signo de $\vec{F}\cdot\vec{T}$. | Producto escalar $\vec{F}(C(t)) \cdot C'(t)$ integrado en $[t_0, t_1]$. |
| **Integral de superficie / flujo** | Malla dividida en parches $\Delta S$, coloreados según $f(x,y,z)$ o $\vec{F}\cdot\vec{n}$, con flechas normales opcionales. | $\vec{r}_u \times \vec{r}_v$ en cada parche + suma del flujo. |

---

## 6. Requisitos de Renderizado y Rendimiento (`renderer`)

- **Cámara 2D:** pan, zoom centrado en el cursor, rejilla adaptativa con etiquetas de escala legibles.
- **Cámara 3D:** cámara orbital (rotación esférica), pan, zoom, ejes $X/Y/Z$ con marcas y opción de proyección perspectiva/ortográfica.
- **Iluminación y profundidad:**
  - *Depth buffer* activado para superficies opacas.
  - Iluminación difusa + especular sencilla (Blinn-Phong) usando normales calculadas con números duales (normales suaves sin artefactos).
  - Mapa de colores configurable por altura $z$, pendiente o valor escalar.
- **Transparencias:** dibujar primero objetos opacos y al final los semitransparentes (planos tangentes, planos de corte, cortinas) con *alpha blending*.
- **Instancing:** usar renderizado instanciado para flechas de campos vectoriales (permite dibujar miles de flechas en una sola llamada de dibujo).

---

## 7. Optimización para WebAssembly y Mejora Futura en Móvil

### 7.1. Reducir tamaño del binario WASM
Añadir en el `Cargo.toml` raíz:
```toml
[profile.release]
opt-level = "z"       # Optimizar por tamaño
lto = true            # Link-Time Optimization
codegen-units = 1
strip = true
panic = "abort"
```
Y pasar `wasm-opt -Oz` en el proceso de compilación con `trunk`, además de servir con compresión **Brotli/Gzip**.

### 7.2. Plan para mejorar la experiencia móvil (Fase dedicada)
Dado que `egui` renderiza en un `<canvas>`, para que en móvil sea realmente cómodo conviene planificar estas mejoras:
1. **Layout adaptativo (*responsive*):** detectar `screen_rect().width()` para cambiar automáticamente de panel lateral (escritorio) a un cajón inferior desplegable (*bottom sheet*) en vertical.
2. **Gestos multitáctiles:** gestionar `egui::MultiTouchInfo` para:
   - 1 dedo: orbitar en 3D / desplazar en 2D.
   - 2 dedos (*pinch*): zoom suave.
   - 2 dedos (arrastre): pan en 3D.
3. **Teclado matemático integrado en `egui`:** en vez de depender del incómodo teclado virtual del sistema para escribir `^`, `sqrt()`, `sin()`, `pi`, mostrar un teclado táctil propio en pantalla (similar al de GeoGebra/Desmos) con botones grandes.
4. **PWA (Progressive Web App):** añadir `manifest.json` y un *Service Worker* para que pueda instalarse en la pantalla de inicio del móvil y funcionar **100% sin conexión**.
5. **Plan B sin reescribir el motor:** si algún día quisieras una UI móvil HTML/CSS nativa, como `math_core` no depende de `egui`, podrías reutilizar todo el motor matemático tal cual.

---

## 8. Entorno de Desarrollo Necesario

Herramientas a instalar antes de empezar:
1. **Rust y Cargo** (`rustup`):
   ```bash
   rustup target add wasm32-unknown-unknown
   ```
2. **Trunk** (servidor de desarrollo y build para WASM):
   ```bash
   cargo install trunk
   ```
3. *(Opcional para release web)* **Binaryen** (`wasm-opt`) para minimizar el tamaño final del `.wasm`.

---

## 9. Hoja de Ruta Sugerida (Por Fases)

- [x] **Fase 1 — Núcleo matemático:** Parser, Bytecode VM, `Dual`, integrador 1D y tests unitarios de precisión y rendimiento.
- [x] **Fase 2 — Visor 2D + `eframe`:** Rejilla adaptativa, curvas $y = f(x)$ y paramétricas, *sliders* dinámicos e integrales de área (Riemann).
- [x] **Fase 3 — Motor 3D (`glow`):** Cámara orbital, ejes 3D, superficies $z = f(x, y)$ y paramétricas $\vec{r}(u, v)$ con normales exactas.
- [x] **Fase 4 — Laboratorio de cálculo multivariable:** Planos de corte para derivadas parciales, plano tangente + normal + gradiente, intersección de dos superficies ($S_1 \cap S_2$) con modo aislado e integral de línea + cortina, y volumen bajo/entre superficies ($\iint_D$).
- [x] **Fase 5 — Empaquetado Nativo + Web/WASM:** Configurar `trunk`, optimizar tamaño WASM, añadir soporte PWA y publicar en alojamiento estático.
- [ ] **Fase 6 — Pulido móvil:** Gestos multitáctiles, layout vertical adaptativo y teclado matemático táctil propio.
- [ ] **Fase 7 — Laboratorio de topología visual (Expansión):** Espacios métricos, identificación de bordes, homotopías, teoría de Morse, nudos y proyección estereográfica.
- [ ] **Fase 8 — Ecuaciones Diferenciales y Geometría Diferencial (Geodésicas):** Campos de pendientes, retratos de fase 2D/3D (RK4), atractores caóticos, geodésicas sobre superficies, curvatura Gaussiana/media y transporte paralelo.

---

## 10. Posibles Integraciones de Topología (Expansión Didáctica)

La arquitectura actual (`math_core` con compilación a bytecode y números duales + motor 3D `glow` + *sliders* animados) permite incorporar módulos visuales de **topología general, algebraica y diferencial** sin añadir dependencias pesadas:

| Área / Concepto | Representación Visual Interactiva | Encaje en el Motor (`math_core` + `renderer`) |
| :--- | :--- | :--- |
| **Espacios métricos y bolas $B_\varepsilon(x_0)$** | Bolas abiertas/cerradas en 2D y 3D bajo métricas $L_1$ (Manhattan), $L_2$ (euclídea), $L_\infty$ (Chebyshev) y $L_p$ con *slider* $p$, mostrando interior, frontera y clausura de regiones $g(x,y) \le 0$. | Evaluación directa en `CompiledExpr` + contorno/sombreado en `viewport_2d` y malla de nivel en `glow`. |
| **Topología cociente e identificación de bordes** | Animación con *slider* $s \in [0, 1]$ que deforma el cuadrado $[0, 1]^2$ (con flechas de orientación en los lados) hasta formar un **cilindro**, **toro $T^2$**, **banda de Möbius** o **botella de Klein**. | Interpolación paramétrica $\vec{r}(u, v; s)$ reutilizando `sample_surface_parametric` y *sliders* animados. |
| **Orientabilidad (banda de Möbius / $\mathbb{R}P^2$)** | Deslizar un vector normal $\vec{n}(t)$ a lo largo de un lazo cerrado sobre la banda de Möbius o la superficie de Boy y comprobar visualmente que regresa invertido ($-\vec{n}$). | Normal exacta con números duales ($\vec{r}_u \times \vec{r}_v$) + flecha 3D animada por parámetro $t$. |
| **Homotopía y grupo fundamental $\pi_1$** | *Slider* $t \in [0, 1]$ para deformar caminos $H(s, t) = (1-t)\gamma_0(s) + t\gamma_1(s)$ en $\mathbb{R}^2$ o en el plano perforado $\mathbb{R}^2 \setminus \{0\}$, calculando en tiempo real el **número de enrollamiento** (*winding number*). | Integral de línea de $\frac{x\,dy - y\,dx}{x^2+y^2}$ con el integrador 1D de `math_core`. |
| **Espacios recubridores (*Covering Spaces*)** | Hélice $(\cos(2\pi t), \sin(2\pi t), t)$ en $\mathbb{R}^3$ proyectándose verticalmente sobre el círculo base $S^1$ en $z = 0$, con levantamiento animado de caminos (*path lifting*). | Curvas 3D + líneas verticales de proyección en `Scene3D`. |
| **Teoría de Morse y subniveles $M^c = \{f \le c\}$** | Plano horizontal móvil $z = c$ que recorta/colorea la superficie $z = f(x, y)$ para observar cambios de topología al cruzar puntos críticos (mínimos, sillas, máximos), mostrando su **índice de Morse** y la característica de Euler $\chi$. | Detección de $\nabla f = 0$ con `Dual`, clasificación por Hessiana numérica y recorte por uniforme `u_clip_z` en el shader de `glow`. |
| **Proyección estereográfica y fibración de Hopf** | Mapeo interactivo $S^2 \setminus \{N\} \leftrightarrow \mathbb{R}^2$ (rectas y círculos del plano proyectados sobre la esfera, compactificación por un punto $\infty$) y visualización 3D de círculos enlazados de la **fibración de Hopf** ($S^3 \to S^2$). | Curvas paramétricas 3D + esfera semitransparente con *alpha blending* ya soportado en `Scene3D`. |
| **Nudos y enlaces en $\mathbb{R}^3$** | Generador de nudos tóricos $(p, q)$ (trébol, figura de ocho, etc.) con *sliders* enteros $p, q$, renderizados como superficies tubulares alrededor de la curva $\gamma(t)$ usando el marco de Frenet–Serret. | Derivadas $\gamma'(t)$ y $\gamma''(t)$ + malla tubular en `mesh_gen.rs`. |

### Prioridad sugerida de implementación
1. **Nivel 1 (rápido, alto impacto visual):** Proyección estereográfica, deformación del cuadrado $[0,1]^2 \to$ toro/Möbius/Klein y bolas en métricas $L_p$.
2. **Nivel 2 (cálculo + topología):** Subniveles de Morse $z \le c$ con puntos críticos, número de enrollamiento y homotopías en $\mathbb{R}^2 \setminus \{0\}$.
3. **Nivel 3 (geometría avanzada):** Nudos tóricos tubulares, espacios recubridores y fibración de Hopf.

---

## 11. Ecuaciones Diferenciales y Geometría Diferencial / Geodésicas (Fase 8)

El motor actual (`CompiledExpr` sin asignaciones en heap + diferenciación automática `Dual` + `glow` 3D) hace que la integración numérica de **EDO (Runge–Kutta 4)** y el cálculo de **geodésicas sobre superficies** sean muy rápidos incluso en WebAssembly a 60 FPS:

| Área / Concepto | Representación Visual Interactiva | Encaje en el Motor (`math_core` + `renderer`) |
| :--- | :--- | :--- |
| **EDO de 1.er orden ($y' = f(x, y)$)** | Campo de pendientes (*slope field*), isoclinas y curvas solución trazadas al hacer clic en cualquier condición inicial $(x_0, y_0)$. | Integrador **RK4** (hacia delante y hacia atrás) sobre `CompiledExpr` + segmentos en `viewport_2d`. |
| **Sistemas autónomos 2D ($\dot{x}=P, \dot{y}=Q$)** | Retrato de fase, campo vectorial, nulclinas ($P=0, Q=0$), clasificación de equilibrios (silla, nodo, foco, centro) y partículas animadas. | Jacobiana exacta con `Dual` + RK4 + curvas implícitas (*Marching Squares*) para las nulclinas. |
| **Sistemas 3D y caos ($\dot{x}, \dot{y}, \dot{z}$)** | Atractores de Lorenz, Rössler, péndulo doble/esférico y comparación en vivo de dos trayectorias con separación inicial $10^{-3}$ (efecto mariposa). | RK4 en 3D + `OverlayLine` con degradado temporal y partículas animadas en `Scene3D`. |
| **EDO de 2.º orden ($y'' = f(t, y, y')$)** | Reducción automática a sistema de 1.er orden para osciladores armónicos, amortiguados, forzados y resonancia con *sliders* de parámetros. | Mismo integrador RK4 reutilizado sobre $(y, v=y')$. |
| **Geodésicas sobre superficies** | Lanzar geodésicas desde un punto $(u_0, v_0)$ con ángulo de disparo $\theta$ (slider) sobre esfera, toro, paraboloide o silla de montar; ver convergencia ($K>0$) o divergencia ($K<0$). | Primera Forma Fundamental $(E, F, G)$ con `Dual`, símbolos de Christoffel $\Gamma^k_{ij}$ numéricos e integración RK4 del sistema $\ddot{u}^k + \Gamma^k_{ij}\dot{u}^i\dot{u}^j = 0$. |
| **Curvatura Gaussiana ($K$) y Media ($H$)** | Nuevo modo de color 3D que pinta cualquier superficie según $K > 0$ (elíptica), $K = 0$ (parabólica) o $K < 0$ (hiperbólica). | Primera y Segunda Forma Fundamental en `mesh_gen.rs` guardadas en `Vertex3D.scalar`. |
| **Transporte paralelo y holonomía** | Deslizar un vector tangente a lo largo de un lazo cerrado sobre una superficie (e.g. triángulo esférico) y medir el ángulo de rotación final ($\Delta\alpha = \iint K\,dA$). | Integración RK4 de la ecuación de transporte paralelo $\dot{V}^k + \Gamma^k_{ij}\dot{u}^i V^j = 0$ + `push_arrow_3d`. |
| **Marco de Frenet–Serret $(\vec{T}, \vec{N}, \vec{B})$** | Triedro móvil ortonormal, curvatura $\kappa$, torsión $\tau$ y círculo osculador animado a lo largo de cualquier curva 3D. | Derivadas sucesivas + `push_arrow_3d` y círculo en `OverlayLine`. |

---

## 12. Modo «Aprender» — Arquitectura Pedagógica por Pestañas

El objetivo final de GraphCalc es convertirse en un **entorno interactivo de aprendizaje visual de matemáticas**, donde cada concepto pueda **leerse formalmente y manipularse en directo** en el visor 2D/3D.

### Estructura de navegación principal
El panel lateral se organiza en 4 pestañas de primer nivel:
1. **`Fórmulas`**: editor libre de curvas 2D, superficies 3D (explícitas, implícitas, paramétricas) y *sliders* de parámetros.
2. **`Cálculo`**: herramientas analíticas activas sobre las figuras del usuario (intersecciones, integrales, volúmenes en bloque 3D, tangentes, derivadas parciales, gradientes).
3. **`Aprender`**: biblioteca guiada por disciplinas matemáticas con subpestañas temáticas:
   - **Cálculo** (límites, secante $\to$ tangente, sumas de Riemann $\to$ integral, derivadas parciales, plano tangente, gradiente y máxima pendiente, integrales de línea y dobles).
   - **Topología** (espacios métricos y bolas $B_\varepsilon$ en $L_p$, interior/clausura/frontera, topología cociente $[0,1]^2 \to$ toro/Möbius/Klein, orientabilidad, homotopías y $\pi_1$, teoría de Morse, proyección estereográfica y nudos).
   - **EDOs** (campos de pendientes, teoremas de existencia/unicidad, retratos de fase 2D, estabilidad de equilibrios, osciladores de 2.º orden y caos en 3D).
   - **Geometría Diferencial** (curvas 3D y marco de Frenet–Serret, Primera/Segunda Forma Fundamental, curvatura Gaussiana $K$ y media $H$, geodésicas y transporte paralelo/holonomía).
4. **`Vista`**: configuración de cámara, rejilla, ejes, mapa de colores y proyección.

### Formato estándar de cada ficha dentro de «Aprender»
Cada concepto incluido en las subpestañas de **Aprender** seguirá una estructura didáctica uniforme:
1. **Definición formal:** enunciado matemático preciso (hipótesis, fórmula y significado geométrico).
2. **Intuición visual:** explicación breve en lenguaje claro de qué representa la gráfica.
3. **Botón «Ver en escena»:** carga automáticamente en el visor 2D/3D la figura, el dominio, la cámara óptima y los *sliders* preparados para explorar ese concepto.
4. **Experimento guiado:** indicaciones cortas de qué mover (p. ej. *«Acerca $\Delta x \to 0$ para ver la secante convertirse en tangente»* o *«Cambia el ángulo $\theta$ para lanzar distintas geodésicas sobre el toro»*).
