struct CameraUniform {
    viewProj: mat4x4<f32>,
    cameraPos: vec3<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(0) @binding(1) var envMap:     texture_2d<f32>;
@group(0) @binding(2) var envSampler: sampler;

struct SkyVert {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};

// Esfera de 32 anillos x 64 segmentos = 12.288 vértices procedurales
const SKY_RINGS: u32 = 32u;
const SKY_SEGS:  u32 = 64u;
const SKY_R:     f32 = 80.0; // Radio enorme: contiene toda la escena
const PI:        f32 = 3.14159265359;

@vertex
fn vs_sky(@builtin(vertex_index) v_idx: u32) -> SkyVert {
    let quad_idx  = v_idx / 6u;
    let local_idx = v_idx % 6u;
    let ring = quad_idx / SKY_SEGS;
    let seg  = quad_idx % SKY_SEGS;

    // Winding CCW visto desde FUERA → cara interior visible desde la cámara
    var offsets = array<vec2<u32>, 6>(
        vec2<u32>(0u, 0u), vec2<u32>(1u, 0u), vec2<u32>(0u, 1u),
        vec2<u32>(1u, 0u), vec2<u32>(1u, 1u), vec2<u32>(0u, 1u)
    );
    let off = offsets[local_idx];
    let r = ring + off.y;
    let s = (seg + off.x) % SKY_SEGS;

    // Esfera completa: phi [0, PI] desde polo norte (y=+R) al polo sur (y=-R)
    let phi   = (f32(r) / f32(SKY_RINGS)) * PI;
    let theta = (f32(s) / f32(SKY_SEGS)) * (2.0 * PI);

    let world_pos = vec3<f32>(
        SKY_R * sin(phi) * cos(theta),
        SKY_R * cos(phi),
        SKY_R * sin(phi) * sin(theta)
    );

    var out: SkyVert;
    out.clip_pos  = camera.viewProj * vec4<f32>(world_pos, 1.0);
    out.world_pos = world_pos;
    return out;
}

@fragment
fn fs_sky(in: SkyVert) -> @location(0) vec4<f32> {
    // Dirección desde la cámara hacia este píxel de la esfera
    // (no desde el origen, así el paralaje es correcto al orbitar)
    let dir = normalize(in.world_pos - camera.cameraPos);

    // Proyección equirectangular: dirección 3D → UV panorámico
    let u = atan2(dir.z, dir.x) / (2.0 * PI) + 0.5;  // Longitud
    // V invertida: en GPU v=0 es el borde superior de la imagen (techo).
    // dir.y=+1 (arriba) → v=0.0 | dir.y=-1 (abajo) → v=1.0
    let v = 0.5 - asin(clamp(dir.y, -1.0, 1.0)) / PI;

    let color = textureSampleLevel(envMap, envSampler, vec2<f32>(u, v), 0.0).rgb;
    return vec4<f32>(color, 1.0);
}
