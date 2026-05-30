# WebGPU Marbles

Simulador físico en tiempo real de 400 canicas de cristal dentro de un cuenco de cristal caramelo, construido íntegramente con **WebGPU** nativo y shaders **WGSL** — sin Three.js, sin WebGL.

![WebGPU Marbles](public/shot-panoramic-composition-kitchen.jpg)

---

## ✨ Características

- **400 canicas de cristal** renderizadas con un shader físicamente plausible (Fresnel, refracción, reflexiones del entorno)
- **Skybox equirectangular** — panorámica HDRI de una cocina proyectada sobre una esfera de radio 80; al orbitar la cámara, el fondo rota con ella
- **Cuenco de cristal caramelo** con grosor geométrico real (hemisferio exterior + interior + disco de borde)
- **Física GPGPU** — toda la simulación de partículas se ejecuta en la GPU mediante Compute Shaders
- **Spatial Hash Grid** — detección de colisiones O(1) en lugar del enfoque naïve O(N²)
- **Modelo de contacto inelástico** con umbral de reposo: las canicas llegan a detenerse de verdad
- **Controles de órbita** (arrastrar ratón) + **zoom** (rueda del ratón)

---

## 🛠 Stack tecnológico

| Capa | Tecnología |
|---|---|
| API de renderizado | WebGPU (nativo) |
| Lenguaje de shaders | WGSL |
| Física | GPGPU Compute Shaders |
| Framework | Vite + TypeScript |
| Matemáticas | gl-matrix |

---

## 🏗 Arquitectura

```
src/
├── core/
│   └── Engine.ts             # Orquestación WebGPU, pipelines, cámara orbital
├── shaders/
│   ├── physics_compute.wgsl  # Spatial Hash Grid + física de partículas
│   ├── glass_render.wgsl     # Shader de canica de cristal (Fresnel, env map)
│   ├── bowl.wgsl             # Cuenco de cristal caramelo grueso (3 superficies)
│   └── skybox.wgsl           # Skybox panorámico equirectangular
└── main.ts                   # Punto de entrada
```

### Pipeline de Física (por frame)

```
1. Clear Grid Pass  →  Resetear el Spatial Hash Grid (atomicStore)
2. Build Grid Pass  →  Cada partícula escribe su celda (atomicAdd)
3. Physics Pass     →  Gravedad + drag + colisión con cuenco + partícula-partícula
                        (solo comprueba 3×3×3 = 27 celdas vecinas)
```

### Pipeline de Renderizado (por frame)

```
1. Skybox    (depthWrite=false, depthCompare=always)  ← siempre detrás de todo
2. Canicas   (depthWrite=true,  opacas)
3. Cuenco    (depthWrite=false, alpha blending)       ← overlay transparente
```

---

## 🚀 Cómo ejecutar

```bash
npm install
npm run dev
```

Requiere un navegador con soporte **WebGPU** (Chrome 113+, Edge 113+).

---

## 🎮 Controles

| Entrada | Acción |
|---|---|
| 🖱️ Arrastrar | Orbitar la cámara alrededor del cuenco |
| 🖱️ Rueda | Zoom in / out |

---

## 🔬 Detalles técnicos

### Spatial Hash Grid
La detección de colisiones usa un hash map de tamaño fijo (`GRID_SIZE = 65536`) en la GPU. Cada partícula registra atómicamente su celda durante el pass de construcción. En el Physics Pass, solo se comprueban las 27 celdas vecinas, reduciendo el trabajo por partícula de O(N) a O(1).

### Shader de cristal
Cada canica muestrea el HDRI de la cocina tanto para la **reflexión** (`reflect(-V, N)`) como para la **refracción** (`refract(-V, N, 0.67)`). El término de Fresnel mezcla entre el interior refractado (que muestra venas de color) y el entorno reflejado. Dos luces analíticas de estudio añaden highlights especulares precisos.

### Skybox equirectangular
Una esfera procedural de radio 80 se renderiza primero cada frame. El fragment shader calcula `dir = normalize(world_pos - cameraPos)` y lo convierte a coordenadas UV mediante `atan2/asin`. La misma textura se usa como mapa de entorno para las reflexiones de las canicas, garantizando coherencia visual total.

### Contacto inelástico con el cuenco
En lugar de reflexión especular completa (que causa rebote infinito), el cuenco usa un modelo de contacto inelástico:
```
v += -(1 + restitution) * dot(v, normal) * normal
v *= BOWL_DAMPING
```
Combinado con un umbral de reposo (`|v| < 0.04 m/s → v = 0`), las canicas llegan a detenerse por completo.

---

## 📄 Licencia

MIT — libre para usar, forkear y extender.

---

*Also available in [English](README.md)*
