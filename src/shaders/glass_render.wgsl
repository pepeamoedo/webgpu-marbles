struct Particle {
    position: vec3<f32>,
    radius: f32,
    velocity: vec3<f32>,
    id: u32,
};

struct CameraUniform {
    viewProj: mat4x4<f32>,
    cameraPos: vec3<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(0) @binding(1) var<storage, read> particles: array<Particle>;
@group(0) @binding(2) var envMap: texture_2d<f32>;
@group(0) @binding(3) var envSampler: sampler;

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) view_dir: vec3<f32>,
    @location(1) right: vec3<f32>,
    @location(2) up: vec3<f32>,
    @location(3) local_pos: vec2<f32>,
    @location(4) world_pos: vec3<f32>, // Lo necesitamos para las sombras falsas
    @location(5) @interpolate(flat) particle_id: u32,
};

@vertex
fn vs_main(@builtin(vertex_index) v_idx: u32, @builtin(instance_index) instance_idx: u32) -> VertexOutput {
    var out: VertexOutput;
    let p = particles[instance_idx];
    
    var pos = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>( 1.0, -1.0), vec2<f32>(-1.0,  1.0),
        vec2<f32>(-1.0,  1.0), vec2<f32>( 1.0, -1.0), vec2<f32>( 1.0,  1.0)
    );
    let quad_pos = pos[v_idx];
    
    let v_dir = normalize(camera.cameraPos - p.position);
    let right = normalize(cross(vec3<f32>(0.0, 1.0, 0.0), v_dir));
    let up = cross(v_dir, right);
    
    let world_pos = p.position + (right * quad_pos.x * p.radius) + (up * quad_pos.y * p.radius);
    
    out.clip_pos = camera.viewProj * vec4<f32>(world_pos, 1.0);
    out.view_dir = normalize(camera.cameraPos - p.position);
    out.right = right;
    out.up = up;
    out.local_pos = quad_pos;
    out.world_pos = world_pos;
    out.particle_id = p.id;
    
    return out;
}

// --- MUESTREO EQUIRECTANGULAR DEL HDRI ---
// Convierte una dirección 3D normalizada a coordenadas UV sobre la imagen panoramica (2:1)
fn sample_env(dir: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir);
    let u = atan2(d.z, d.x) / (2.0 * 3.14159265) + 0.5; // Longitud
    let v = asin(clamp(d.y, -1.0, 1.0)) / 3.14159265 + 0.5; // Latitud
    return textureSampleLevel(envMap, envSampler, vec2<f32>(u, v), 0.0).rgb;
}

fn hash_color(id: u32) -> vec3<f32> {
    let hash = fract(sin(f32(id) * 12.9898) * 43758.5453);
    return mix(vec3<f32>(0.9, 0.2, 0.1), vec3<f32>(0.1, 0.6, 0.9), hash);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let dist = length(in.local_pos);
    if (dist > 1.0) { discard; }
    
    let z = sqrt(1.0 - dist * dist);
    let N = normalize(in.right * in.local_pos.x + in.up * in.local_pos.y + in.view_dir * z);
    let V = in.view_dir;
    
    // 1. AO SUAVE (fondo del cuenco ligeramente más oscuro, nunca negro)
    let depth_factor = smoothstep(-14.0, 3.0, in.world_pos.y);
    let depth_ao     = mix(0.45, 1.0, depth_factor);
    let sphere_ao    = smoothstep(0.0, 0.7, z);
    let total_ao     = depth_ao * mix(0.5, 1.0, sphere_ao);

    // 2. REFLEXIONES Y REFRACCIÓN (HDRI amplificado para compensar imagen oscura)
    let R = reflect(-V, N);
    let reflection_color = sample_env(R) * 1.4; // Calibrado para HDRI de cocina (más luminoso)
    
    let refrac_dir      = refract(-V, N, 0.67);
    let refraction_color = sample_env(refrac_dir) * 1.1;
    
    // Interior del cristal: mayoritariamente transparente (refracci\u00f3n HDRI)
    // con venas de color muy finas y menos frecuentes
    let core_noise  = sin(refrac_dir.x * 12.0 + refrac_dir.y * 18.0 + refrac_dir.z * 8.0 + f32(in.particle_id) * 2.3);
    let base_color  = hash_color(in.particle_id);
    let ribbon_mask = smoothstep(0.85, 0.97, abs(core_noise)); // Rayas visibles
    
    // Interior: luz refractada + vena de color
    let interior_color = mix(refraction_color, base_color * 1.6, ribbon_mask * 0.65);
    
    // 3. FRESNEL (m\u00e1s reflectivo en los bordes que en el centro)
    let cosTheta = max(dot(N, V), 0.0);
    let fresnel  = 0.08 + 0.92 * pow(1.0 - cosTheta, 4.0); // Base 0.08 → cristal siempre brilla algo
    
    // Mezcla principal: centro = refracci\u00f3n, bordes = reflexi\u00f3n
    var final_color = mix(interior_color, reflection_color, fresnel);
    final_color *= total_ao;
    
    // 4. ESPECULAR DIRECTO — dos focos de estudio, uno c\u00e1lido y uno fr\u00edo
    // Foco principal (blanco c\u00e1lido, arriba a la derecha)
    let light1  = normalize(vec3<f32>(0.8, 1.0, 0.6));
    let H1      = normalize(light1 + V);
    let spec1   = pow(max(dot(N, H1), 0.0), 128.0) * 1.8; // 128 = cristal muy pulido
    
    // Luz de relleno (azul fr\u00edo, desde la izquierda)
    let light2  = normalize(vec3<f32>(-1.0, 0.3, -0.4));
    let H2      = normalize(light2 + V);
    let spec2   = pow(max(dot(N, H2), 0.0), 96.0) * 0.6;
    
    final_color += (vec3<f32>(1.0, 0.97, 0.92) * spec1 + vec3<f32>(0.4, 0.6, 1.0) * spec2) * total_ao;

    return vec4<f32>(final_color, 1.0);
}