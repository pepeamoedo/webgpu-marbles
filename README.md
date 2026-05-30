# WebGPU Marbles

A real-time physics simulator of 400 glass marbles inside a crystal caramel bowl, built entirely with native **WebGPU** and **WGSL** shaders — no Three.js, no WebGL.

![WebGPU Marbles](public/shot-panoramic-composition-kitchen.jpg)

---

## ✨ Features

- **400 glass marbles** rendered with a physically-based crystal shader (Fresnel, refraction, environment reflections)
- **Equirectangular skybox** — kitchen panoramic HDRI projected onto a 80-unit sphere; orbit the camera and the background rotates with it
- **Caramel crystal bowl** with real geometric thickness (outer + inner hemisphere + rim disc)
- **GPGPU physics** — all particle simulation runs on the GPU via Compute Shaders
- **Spatial Hash Grid** — O(1) collision detection replacing the naïve O(N²) approach
- **Inelastic contact model** with sleep threshold: marbles truly come to rest
- **Orbit controls** (mouse drag) + **zoom** (scroll wheel)

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| Rendering API | WebGPU (native) |
| Shader language | WGSL |
| Physics | GPGPU Compute Shaders |
| Framework | Vite + TypeScript |
| Math | gl-matrix |

---

## 🏗 Architecture

```
src/
├── core/
│   └── Engine.ts          # WebGPU orchestration, pipelines, orbit camera
├── shaders/
│   ├── physics_compute.wgsl  # Spatial Hash Grid + particle physics
│   ├── glass_render.wgsl     # Crystal marble shader (Fresnel, env map)
│   ├── bowl.wgsl             # Thick caramel glass bowl (3 surfaces)
│   └── skybox.wgsl           # Equirectangular panoramic skybox
└── main.ts                # Entry point
```

### Physics Pipeline (per frame)

```
1. Clear Grid Pass  →  Reset Spatial Hash Grid (atomicStore)
2. Build Grid Pass  →  Each particle writes its cell (atomicAdd)
3. Physics Pass     →  Gravity + drag + bowl collision + particle-particle
                        (only checks 3×3×3 = 27 neighboring cells)
```

### Render Pipeline (per frame)

```
1. Skybox    (depthWrite=false, depthCompare=always)  ← always behind everything
2. Marbles   (depthWrite=true,  opaque)
3. Bowl      (depthWrite=false, alpha-blended)         ← transparent overlay
```

---

## 🚀 Getting Started

```bash
npm install
npm run dev
```

Requires a browser with **WebGPU support** (Chrome 113+, Edge 113+).

---

## 🎮 Controls

| Input | Action |
|---|---|
| 🖱️ Drag | Orbit camera around the bowl |
| 🖱️ Scroll | Zoom in / out |

---

## 🔬 Technical highlights

### Spatial Hash Grid
Collision detection uses a fixed-size hash map (`GRID_SIZE = 65536`) on the GPU. Each particle atomically registers its cell during the Build Grid pass. During the Physics pass, only the 27 neighboring cells are checked — reducing per-particle work from O(N) to O(1).

### Crystal Glass Shader
Each marble samples the kitchen HDRI for both **reflection** (`reflect(-V, N)`) and **refraction** (`refract(-V, N, 0.67)`). The Fresnel term blends between the refracted interior (which shows colored ribbon veins) and the reflected environment. Two analytical studio lights add crisp specular highlights.

### Equirectangular Skybox
A procedural sphere of radius 80 is rendered first each frame. The fragment shader computes `dir = normalize(world_pos - cameraPos)` and maps it to UV coordinates via `atan2/asin`. The same texture is used as the environment map for marble reflections, ensuring full visual coherence.

### Inelastic Bowl Contact
Instead of full specular reflection (which causes infinite micro-bouncing), the bowl uses an inelastic contact model:
```
v += -(1 + restitution) * dot(v, normal) * normal
v *= BOWL_DAMPING
```
Combined with a sleep threshold (`|v| < 0.04 m/s → v = 0`), marbles genuinely come to rest.

---

## 📄 License

MIT — feel free to use, fork and extend.

---

*Also available in [Español](README.es.md)*
