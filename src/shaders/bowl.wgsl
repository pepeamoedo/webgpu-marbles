struct CameraUniform {
    viewProj: mat4x4<f32>,
    cameraPos: vec3<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;

struct BowlVertOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
};

const RINGS:    u32 = 28u;
const SEGS:     u32 = 56u;
const RIM_SEGS: u32 = 56u;

const BOWL_R_OUTER:   f32 = 10.0;
const BOWL_THICKNESS: f32 = 0.45;    // Grosor de la pared de cristal
const BOWL_R_INNER:   f32 = 9.55;   // = BOWL_R_OUTER - BOWL_THICKNESS

const PI: f32 = 3.14159265359;

// Vértices por sección
const HEMI_VERTS: u32 = RINGS * SEGS * 6u;   // 9408 × 2 superficies
const RIM_VERTS:  u32 = RIM_SEGS * 6u;       // 336 para el borde superior

// ─── GENERADORES DE VÉRTICES ───────────────────────────────────────────────

fn hemi_vert(v_idx: u32, radius: f32, flip_winding: bool) -> BowlVertOut {
    let quad_idx = v_idx / 6u;
    var li       = v_idx % 6u; // local index (mutable para flip)

    // Invertir winding para la superficie interior:
    // Intercambiamos vértices 1↔2 y 4↔5 dentro de cada triángulo
    if (flip_winding) {
        if      (li == 1u) { li = 2u; }
        else if (li == 2u) { li = 1u; }
        else if (li == 4u) { li = 5u; }
        else if (li == 5u) { li = 4u; }
    }

    let ring = quad_idx / SEGS;
    let seg  = quad_idx % SEGS;

    // CCW desde fuera → cara exterior es front-face
    var offsets = array<vec2<u32>, 6>(
        vec2<u32>(0u, 0u), vec2<u32>(0u, 1u), vec2<u32>(1u, 0u),
        vec2<u32>(1u, 0u), vec2<u32>(0u, 1u), vec2<u32>(1u, 1u)
    );
    let off = offsets[li];
    let r   = ring + off.y;
    let s   = (seg + off.x) % SEGS;

    let phi   = (f32(r) / f32(RINGS)) * (PI / 2.0); // 0 = borde, PI/2 = fondo
    let theta = (f32(s) / f32(SEGS)) * (2.0 * PI);

    let pos = vec3<f32>(
        radius * cos(phi) * cos(theta),
       -radius * sin(phi),               // Y negativo: el cuenco cuelga hacia abajo
        radius * cos(phi) * sin(theta)
    );

    var out: BowlVertOut;
    out.clip_pos    = camera.viewProj * vec4<f32>(pos, 1.0);
    out.world_pos   = pos;
    out.world_normal = normalize(pos); // Normal radial hacia afuera
    return out;
}

fn rim_vert(v_idx: u32) -> BowlVertOut {
    // Disco anular plano en y=0 entre BOWL_R_INNER y BOWL_R_OUTER
    // Normal apuntando hacia arriba (cara superior del borde)
    let quad_idx  = v_idx / 6u;
    let local_idx = v_idx % 6u;
    let seg = quad_idx;

    // CCW visto desde arriba (+Y) → normal hacia arriba = front-face
    var offsets = array<vec2<u32>, 6>(
        vec2<u32>(0u, 0u), vec2<u32>(1u, 0u), vec2<u32>(0u, 1u),
        vec2<u32>(1u, 0u), vec2<u32>(1u, 1u), vec2<u32>(0u, 1u)
    );
    let off   = offsets[local_idx];
    let s     = (seg + off.x) % RIM_SEGS;
    let theta = (f32(s) / f32(RIM_SEGS)) * (2.0 * PI);

    // off.y==0 → radio interior, off.y==1 → radio exterior
    let r = select(BOWL_R_INNER, BOWL_R_OUTER, off.y == 1u);

    let pos = vec3<f32>(r * cos(theta), 0.0, r * sin(theta));

    var out: BowlVertOut;
    out.clip_pos    = camera.viewProj * vec4<f32>(pos, 1.0);
    out.world_pos   = pos;
    out.world_normal = vec3<f32>(0.0, 1.0, 0.0); // Siempre arriba
    return out;
}

// ─── VERTEX SHADER ─────────────────────────────────────────────────────────

@vertex
fn vs_bowl(@builtin(vertex_index) v_idx: u32) -> BowlVertOut {
    if (v_idx < HEMI_VERTS) {
        // Hemisferio exterior (radio grande, winding estándar)
        return hemi_vert(v_idx, BOWL_R_OUTER, false);
    } else if (v_idx < 2u * HEMI_VERTS) {
        // Hemisferio interior (radio menor, winding invertido)
        return hemi_vert(v_idx - HEMI_VERTS, BOWL_R_INNER, true);
    } else {
        // Borde superior (disco anular plano)
        return rim_vert(v_idx - 2u * HEMI_VERTS);
    }
}

// ─── FRAGMENT SHADER — Cristal caramelo/ámbar ──────────────────────────────

@fragment
fn fs_bowl(
    in: BowlVertOut,
    @builtin(front_facing) front_facing: bool
) -> @location(0) vec4<f32> {
    // La normal siempre es radial outward; para la cara interior la invertimos
    let N_raw = normalize(in.world_normal);
    let N = select(-N_raw, N_raw, front_facing);
    let V = normalize(camera.cameraPos - in.world_pos);

    let cos_nv = abs(dot(N, V));

    // ── FRESNEL F0 = 0.07 (cristal de borosilicato) ──
    let fresnel = 0.07 + 0.93 * pow(1.0 - cos_nv, 4.0);

    // ── COLOR CARAMELO ──────────────────────────────
    // Centro (cos_nv ≈ 1): cristal casi transparente, miel pálida
    // Bordes (cos_nv ≈ 0): ámbar caramelo denso y saturado
    let honey    = vec3<f32>(0.98, 0.82, 0.45);  // Miel diluida (bordes finos)
    let caramel  = vec3<f32>(0.78, 0.28, 0.02);  // Caramelo tostado (bordes gruesos)
    let tint = mix(honey, caramel, pow(fresnel, 0.6));

    // ── ESPECULAR — dos focos de estudio ───────────
    let L1 = normalize(vec3<f32>(0.8,  1.0,  0.5));
    let H1 = normalize(L1 + V);
    let spec1 = pow(max(dot(N, H1), 0.0), 96.0) * 1.1; // Foco principal cálido

    let L2 = normalize(vec3<f32>(-0.5,  0.5, -0.6));
    let H2 = normalize(L2 + V);
    let spec2 = pow(max(dot(N, H2), 0.0), 48.0) * 0.35; // Foco secundario frío

    // ── DIFUSO muy sutil (da forma al cuenco) ──────
    let diffuse = max(dot(N, L1), 0.0) * 0.06;

    // ── COMPOSICIÓN ────────────────────────────────
    var rgb = tint * (diffuse + fresnel * 0.35)
            + vec3<f32>(1.0, 0.92, 0.78) * spec1  // Highlight cálido
            + vec3<f32>(0.7, 0.75, 1.0)  * spec2; // Highlight frío

    // ── ALPHA: Beer-Lambert aproximado ─────────────
    // Centro (cos_nv ≈ 1, vista perpendicular): muy transparente para ver las canicas
    // Bordes (cos_nv ≈ 0, ángulo grazing): caramelo denso y opaco
    let alpha = clamp(fresnel * 0.75 + 0.04, 0.0, 0.82);

    return vec4<f32>(rgb * alpha, alpha); // Premultiplied alpha para correct blending
}
