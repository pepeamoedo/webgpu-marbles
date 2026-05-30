struct Particle {
    position: vec3<f32>,
    radius: f32,
    velocity: vec3<f32>,
    id: u32,
};

// --- SPATIAL HASH GRID ---
const MAX_PARTICLES_PER_CELL: u32 = 8u;
const GRID_SIZE: u32 = 65536u; // Tabla hash de tamaño fijo (2^16)
const CELL_SIZE: f32 = 2.0;    // Debe ser >= 2 × radio_max (0.80) → mínimo 1.60; usamos 2.0 con margen

struct Cell {
    count: atomic<u32>,
    particles: array<u32, MAX_PARTICLES_PER_CELL>,
}

// Bindings
@group(0) @binding(0) var<storage, read> particlesSrc: array<Particle>;
@group(0) @binding(1) var<storage, read_write> particlesDst: array<Particle>;
@group(0) @binding(2) var<storage, read_write> grid: array<Cell>;

// Constantes físicas del mundo
const GRAVITY: vec3<f32> = vec3<f32>(0.0, -3.0, 0.0); // Gravedad reducida → canicas ligeras
const DELTA_TIME: f32 = 0.016; // 16ms
const BOWL_RADIUS: f32 = 10.0;
const BOWL_DAMPING: f32     = 0.35;
const BOWL_RESTITUTION: f32 = 0.25; // Más rebote → sensación de ligereza
const DRAG: f32             = 0.992; // Menos rozamiento → flotan más en el aire

// --- FUNCIONES HASH ESPACIALES ---
fn get_cell_coords(pos: vec3<f32>) -> vec3<i32> {
    return vec3<i32>(floor(pos / CELL_SIZE));
}

fn hash_coords(grid_pos: vec3<i32>) -> u32 {
    let p1 = 73856093u;
    let p2 = 19349663u;
    let p3 = 83492791u;
    let x = bitcast<u32>(grid_pos.x);
    let y = bitcast<u32>(grid_pos.y);
    let z = bitcast<u32>(grid_pos.z);
    return (x * p1 ^ y * p2 ^ z * p3) % GRID_SIZE;
}

// --- PASS 1: CLEAR GRID ---
@compute @workgroup_size(64)
fn clear_grid(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= GRID_SIZE) {
        return;
    }
    atomicStore(&grid[index].count, 0u);
}

// --- PASS 2: BUILD GRID ---
@compute @workgroup_size(64)
fn build_grid(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= arrayLength(&particlesSrc)) {
        return;
    }
    
    let p = particlesSrc[index];
    let grid_pos = get_cell_coords(p.position);
    let cell_idx = hash_coords(grid_pos);
    
    // Operación atómica de hardware para añadir la partícula de forma segura entre hilos paralelos
    let particle_count = atomicAdd(&grid[cell_idx].count, 1u);
    
    // Solo guardamos si hay espacio en la celda
    if (particle_count < MAX_PARTICLES_PER_CELL) {
        grid[cell_idx].particles[particle_count] = index;
    }
}

// --- PASS 3: PHYSICS & COLLISION RESOLUTION ---
@compute @workgroup_size(64)
fn physics_main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let index = global_id.x;
    if (index >= arrayLength(&particlesSrc)) {
        return;
    }

    var p = particlesSrc[index];

    // 1. Gravedad + amortiguación viscosa global (drag)
    // El DRAG simula la fricción/aire: cada frame la velocidad se reduce un 1.2%.
    // Tras ~4 segundos las canicas habrán perdido la mayor parte de su energía cinética.
    p.velocity = (p.velocity + GRAVITY * DELTA_TIME) * DRAG;

    // 2. Actualizar posición en el espacio
    p.position += p.velocity * DELTA_TIME;

    // 3. Colisión de frontera (El Cuenco) — modelo INELÁSTICO
    let distToCenter = length(p.position);
    if (distToCenter > (BOWL_RADIUS - p.radius) && p.position.y < 0.0) {
        let normal = -normalize(p.position);
        // Proyectamos la velocidad sobre la normal de la pared
        p.position = -normal * (BOWL_RADIUS - p.radius);
        let dotVN = dot(p.velocity, normal);
        if (dotVN < 0.0) { // Solo si nos movemos HACIA la pared
            // Modelo inelástico: solo aplicamos el impulso normal más el amortiguado.
            // Con restitution=0.12, una canica en reposo que cae por gravedad un frame
            // rebota a menos de 0.01 m/s → cae por debajo del sleep threshold inmediatamente.
            p.velocity -= (1.0 + BOWL_RESTITUTION) * dotVN * normal;
            p.velocity  *= BOWL_DAMPING;
        }
    }

    // 4. Colisión Partícula vs Partícula (Spatial Hash Grid O(1))
    var p_pos = p.position;
    var p_vel = p.velocity;
    
    let grid_pos = get_cell_coords(p_pos);
    
    // Recorremos solo nuestra celda actual y los 26 vecinos inmediatos (un cubo de 3x3x3)
    for (var z = -1; z <= 1; z++) {
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let neighbor_pos = grid_pos + vec3<i32>(x, y, z);
                let cell_idx = hash_coords(neighbor_pos);
                
                // Leemos el contador de partículas de la celda de forma atómica y lo limitamos al máximo
                let count = min(atomicLoad(&grid[cell_idx].count), MAX_PARTICLES_PER_CELL);
                
                for (var i = 0u; i < count; i++) {
                    let other_idx = grid[cell_idx].particles[i];
                    
                    if (other_idx == index) { continue; } // Evitamos colisionar con nosotros mismos
                    
                    let other = particlesSrc[other_idx];
                    let dir = p_pos - other.position;
                    let dist = length(dir);
                    let min_dist = p.radius + other.radius;
                    
                    if (dist < min_dist && dist > 0.001) {
                        let normal = dir / dist;
                        let overlap = min_dist - dist;
                        
                        // 4.1 Separación espacial
                        p_pos += normal * (overlap * 0.5);
                        
                        // 4.2 Conservación del momento
                        let relative_vel = p_vel - other.velocity;
                        let vel_along_normal = dot(relative_vel, normal);
                        
                        if (vel_along_normal < 0.0) {
                            let restitution = 0.05; // Casi inelástico: canicas de cristal sólido
                            let impulse = -(1.0 + restitution) * vel_along_normal;
                            p_vel += normal * (impulse * 0.5);
                        }
                    }
                }
            }
        }
    }
    
    p.position = p_pos;
    p.velocity = p_vel;

    // SLEEP THRESHOLD: si la velocidad es menor que 0.04 m/s, detenemos la canica.
    // Evita el micro-jiggling infinito causado por acumulación de errores de punto flotante.
    if (length(p.velocity) < 0.04) {
        p.velocity = vec3<f32>(0.0);
    }

    // Escribimos el estado al buffer de destino
    particlesDst[index] = p;
}