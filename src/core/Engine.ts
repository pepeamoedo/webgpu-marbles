import { mat4 } from 'gl-matrix';
import computeShaderCode from '../shaders/physics_compute.wgsl?raw';
import renderShaderCode from '../shaders/glass_render.wgsl?raw';
import bowlShaderCode from '../shaders/bowl.wgsl?raw';
import skyboxShaderCode from '../shaders/skybox.wgsl?raw';

export class Engine {
  private canvas: HTMLCanvasElement;
  private adapter!: GPUAdapter;
  private device!: GPUDevice;
  private context!: GPUCanvasContext;
  private format!: GPUTextureFormat;

  private readonly NUM_PARTICLES = 400; // Duplicamos — el O(1) del Spatial Hash lo maneja sin problema
  private readonly PARTICLE_SIZE = 32;

  private particleBufferA!: GPUBuffer;
  private particleBufferB!: GPUBuffer;
  private cameraBuffer!: GPUBuffer;
  private gridBuffer!: GPUBuffer;

  private clearGridPipeline!: GPUComputePipeline;
  private buildGridPipeline!: GPUComputePipeline;
  private physicsPipeline!: GPUComputePipeline;
  private renderPipeline!: GPURenderPipeline;
  private bowlPipeline!: GPURenderPipeline;

  private computeBindGroupA!: GPUBindGroup;
  private computeBindGroupB!: GPUBindGroup;
  private renderBindGroupA!: GPUBindGroup;
  private renderBindGroupB!: GPUBindGroup;
  private bowlBindGroup!: GPUBindGroup;
  private skyboxBindGroup!: GPUBindGroup;
  private skyboxPipeline!: GPURenderPipeline;

  private frameCount = 0;

  // --- CÁMARA ESFERICA CON ÓRBITA ---
  private readonly CAM_CENTER: [number, number, number] = [0, -3, 0];
  private readonly CAM_DIST_BASE = 17.9;  // sqrt(8² + 16²) — distancia base al centro
  private cameraTheta    = 0.0;           // Ángulo horizontal (azimut) — drag X
  private cameraPhi      = 0.464;         // Ángulo vertical (elevación ~26°)  — drag Y
  private cameraZoomTarget  = 1.0;
  private cameraZoomCurrent = 1.0;

  // Estado de órbita (drag)
  private orbitDragging = false;
  private orbitLastX    = 0;
  private orbitLastY    = 0;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
  }

  public async init(): Promise<void> {
    if (!navigator.gpu) throw new Error("WebGPU no soportado.");

    this.adapter = (await navigator.gpu.requestAdapter())!;
    this.device = await this.adapter.requestDevice();

    // Monitor GPU runtime errors (errores de validación de shaders, desbordamientos, etc.)
    this.device.addEventListener('uncapturederror', (event: GPUUncapturedErrorEvent) => {
      console.error('[WebGPU Uncaptured Error]', event.error.message);
      event.preventDefault();
    });

    this.context = this.canvas.getContext("webgpu") as GPUCanvasContext;
    this.format = navigator.gpu.getPreferredCanvasFormat();

    this.context.configure({
      device: this.device,
      format: this.format,
      alphaMode: "premultiplied",
    });

    this.initPhysicsBuffers();
    this.initCamera();
    this.initGridBuffer();
    await this.initPipelines(); // async: carga el HDRI de la GPU

    // --- ZOOM CON SCROLL ---
    this.canvas.addEventListener('wheel', (e: WheelEvent) => {
      e.preventDefault();
      const sensitivity = 0.0008;
      this.cameraZoomTarget = Math.max(0.25, Math.min(4.0, this.cameraZoomTarget + e.deltaY * sensitivity));
    }, { passive: false });

    // --- ÓRBITA CON DRAG ---
    this.canvas.style.cursor = 'grab';

    this.canvas.addEventListener('mousedown', (e: MouseEvent) => {
      this.orbitDragging = true;
      this.orbitLastX = e.clientX;
      this.orbitLastY = e.clientY;
      this.canvas.style.cursor = 'grabbing';
    });

    window.addEventListener('mousemove', (e: MouseEvent) => {
      if (!this.orbitDragging) return;
      const dx = e.clientX - this.orbitLastX;
      const dy = e.clientY - this.orbitLastY;
      this.orbitLastX = e.clientX;
      this.orbitLastY = e.clientY;
      // Horizontal: rota alrededor del eje Y (azimut)
      this.cameraTheta -= dx * 0.005;
      // Vertical: eleva/baja la cámara, limitada para no pasar el cenit ni el suelo
      this.cameraPhi = Math.max(0.05, Math.min(Math.PI * 0.45, this.cameraPhi - dy * 0.005));
    });

    window.addEventListener('mouseup', () => {
      this.orbitDragging = false;
      this.canvas.style.cursor = 'grab';
    });

    console.log(`Motor inicializado: ${this.NUM_PARTICLES} partículas listas en memoria GPU.`);
  }

  private initPhysicsBuffers(): void {
    const initialDataBuffer = new ArrayBuffer(this.NUM_PARTICLES * this.PARTICLE_SIZE);
    const floatView = new Float32Array(initialDataBuffer);
    const uintView = new Uint32Array(initialDataBuffer);

    for (let i = 0; i < this.NUM_PARTICLES; i++) {
      const offset = i * 8;

      // Posición: disco distribuido uniformemente sobre el cuenco, a distintas alturas
      // Usamos sqrt para distribución uniforme en el disco (sin aglomeración en el centro)
      const angle = Math.random() * Math.PI * 2;
      const radialDist = Math.sqrt(Math.random()) * 7.5; // Radio 0-7.5 (bowl_radius=10)
      floatView[offset + 0] = Math.cos(angle) * radialDist; // x
      floatView[offset + 1] = 2 + Math.random() * 14;       // y: altura 2-16 sobre el cuenco
      floatView[offset + 2] = Math.sin(angle) * radialDist; // z

      // Radio de la canica ×5 (era 0.12-0.16, ahora 0.60-0.80)
      floatView[offset + 3] = 0.60 + (Math.random() * 0.20);

      // Velocidad inicial: caída libre centrada, sin deriva horizontal
      floatView[offset + 4] = (Math.random() - 0.5) * 0.2; // Deriva mínima en X
      floatView[offset + 5] = -Math.random() * 1.0;        // Caída suave
      floatView[offset + 6] = (Math.random() - 0.5) * 0.2; // Deriva mínima en Z

      // ID único para el shader de cristal
      uintView[offset + 7] = i;
    }

    this.particleBufferA = this.createBuffer(initialDataBuffer, "Particle Buffer A", GPUBufferUsage.STORAGE);
    this.particleBufferB = this.createBuffer(new ArrayBuffer(initialDataBuffer.byteLength), "Particle Buffer B", GPUBufferUsage.STORAGE);
  }

  private initCamera(): void {
    // Solo inicializamos el buffer GPU; la matriz se calcula en updateCamera() cada frame.
    this.cameraBuffer = this.device.createBuffer({
      size: 80, // mat4x4 (64 bytes) + vec3 pos + 1 float padding (16 bytes)
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
  }

  /** Recomputa y sube la matriz ViewProj + posición de la cámara a la GPU.
   *  La posición se calcula en coordenadas esféricas para soportar órbita y zoom.
   */
  private updateCamera(): void {
    const [cx, cy, cz] = this.CAM_CENTER;
    const dist = this.CAM_DIST_BASE * this.cameraZoomCurrent;

    // Convertir ángulos esféricos a posición cartesiana
    const eye: [number, number, number] = [
      cx + dist * Math.cos(this.cameraPhi) * Math.sin(this.cameraTheta),
      cy + dist * Math.sin(this.cameraPhi),
      cz + dist * Math.cos(this.cameraPhi) * Math.cos(this.cameraTheta),
    ];

    const aspect = this.canvas.width / this.canvas.height;
    const projection = mat4.perspective(mat4.create(), Math.PI / 3, aspect, 0.1, 200.0);
    const view = mat4.lookAt(mat4.create(), eye, this.CAM_CENTER, [0, 1, 0]);
    const viewProj = mat4.multiply(mat4.create(), projection, view);

    const cameraData = new Float32Array(20);
    cameraData.set(viewProj as Float32Array, 0);
    cameraData.set(eye, 16);

    this.device.queue.writeBuffer(this.cameraBuffer, 0, cameraData);
  }

  private initGridBuffer(): void {
    const GRID_SIZE = 65536;
    const BYTES_PER_CELL = 36; // 4 bytes (atomic) + 8 * 4 bytes (array<u32, 8>)
    this.gridBuffer = this.device.createBuffer({
      label: "Spatial Hash Grid Buffer",
      size: Math.ceil((GRID_SIZE * BYTES_PER_CELL) / 4) * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
  }

  private createBuffer(data: ArrayBuffer, label: string, extraUsage: GPUBufferUsageFlags): GPUBuffer {
    const buffer = this.device.createBuffer({
      label: label,
      size: data.byteLength,
      usage: extraUsage | GPUBufferUsage.COPY_DST,
      mappedAtCreation: true,
    });
    new Uint8Array(buffer.getMappedRange()).set(new Uint8Array(data));
    buffer.unmap();
    return buffer;
  }

  private async initPipelines(): Promise<void> {
    const computeModule = this.device.createShaderModule({ code: computeShaderCode });

    // --- 1. LAYOUT EXPLICITO PARA COMPUTE ---
    const computeBindGroupLayout = this.device.createBindGroupLayout({
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } }
      ]
    });

    const computePipelineLayout = this.device.createPipelineLayout({
      bindGroupLayouts: [computeBindGroupLayout]
    });

    // --- 2. PIPELINES DE CÓMPUTO (3 PASES) ---
    this.clearGridPipeline = this.device.createComputePipeline({
      layout: computePipelineLayout,
      compute: { module: computeModule, entryPoint: 'clear_grid' }
    });

    this.buildGridPipeline = this.device.createComputePipeline({
      layout: computePipelineLayout,
      compute: { module: computeModule, entryPoint: 'build_grid' }
    });

    this.physicsPipeline = this.device.createComputePipeline({
      layout: computePipelineLayout,
      compute: { module: computeModule, entryPoint: 'physics_main' }
    });

    // --- 3. PIPELINE DE RENDER ---
    const renderModule = this.device.createShaderModule({ code: renderShaderCode });
    this.renderPipeline = this.device.createRenderPipeline({
      layout: 'auto',
      vertex: {
        module: renderModule,
        entryPoint: 'vs_main',
      },
      fragment: {
        module: renderModule,
        entryPoint: 'fs_main',
        targets: [{ format: this.format }]
      },
      primitive: { topology: 'triangle-list' },
      depthStencil: {
        depthWriteEnabled: true,
        depthCompare: 'less',
        format: 'depth24plus',
      }
    });

    // --- 4. TEXTURA HDRI + SAMPLER ---
    // Cargamos el panorama equirectangular desde /public/ y lo subimos a la GPU.
    const envTexture = await this.loadEnvTexture('/shot-panoramic-composition-kitchen.jpg');
    const envSampler = this.device.createSampler({
      minFilter: 'linear',
      magFilter: 'linear',
      mipmapFilter: 'linear',
      addressModeU: 'repeat',    // El panorama es cíclico en U (longitud)
      addressModeV: 'clamp-to-edge', // No cíclico en V (latitud: polo a polo)
    });

    // --- 5. BIND GROUPS (Ping-Pong) ---
    this.computeBindGroupA = this.device.createBindGroup({
      layout: computeBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.particleBufferA } },
        { binding: 1, resource: { buffer: this.particleBufferB } },
        { binding: 2, resource: { buffer: this.gridBuffer } }
      ]
    });

    this.computeBindGroupB = this.device.createBindGroup({
      layout: computeBindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.particleBufferB } },
        { binding: 1, resource: { buffer: this.particleBufferA } },
        { binding: 2, resource: { buffer: this.gridBuffer } }
      ]
    });

    // Render Bind Groups: camera + particles + HDRI (bindings 0, 1, 2, 3)
    this.renderBindGroupA = this.device.createBindGroup({
      layout: this.renderPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.cameraBuffer } },
        { binding: 1, resource: { buffer: this.particleBufferB } },
        { binding: 2, resource: envTexture.createView() },
        { binding: 3, resource: envSampler }
      ]
    });

    this.renderBindGroupB = this.device.createBindGroup({
      layout: this.renderPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.cameraBuffer } },
        { binding: 1, resource: { buffer: this.particleBufferA } },
        { binding: 2, resource: envTexture.createView() },
        { binding: 3, resource: envSampler }
      ]
    });

    // --- 6. PIPELINE DEL BOL (cristal translúcido con alpha blending) ---
    const bowlModule = this.device.createShaderModule({ code: bowlShaderCode });
    this.bowlPipeline = this.device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: bowlModule, entryPoint: 'vs_bowl' },
      fragment: {
        module: bowlModule,
        entryPoint: 'fs_bowl',
        targets: [{
          format: this.format,
          blend: {
            // Premultiplied alpha blending
            color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }
          }
        }]
      },
      primitive: {
        topology: 'triangle-list',
        cullMode: 'none'  // Renderizamos ambas caras: interior y exterior del cuenco
      },
      depthStencil: {
        depthWriteEnabled: false, // El bol NO escribe profundidad → las cañicas se ven a través
        depthCompare: 'less',
        format: 'depth24plus',
      }
    });

    // El bol solo necesita la cámara (geometría 100% procedural en el vertex shader)
    this.bowlBindGroup = this.device.createBindGroup({
      layout: this.bowlPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.cameraBuffer } }
      ]
    });

    // --- 7. PIPELINE DEL SKYBOX (esfera invertida con la cocina equirectangular) ---
    const skyboxModule = this.device.createShaderModule({ code: skyboxShaderCode });
    this.skyboxPipeline = this.device.createRenderPipeline({
      layout: 'auto',
      vertex:   { module: skyboxModule, entryPoint: 'vs_sky' },
      fragment: {
        module: skyboxModule,
        entryPoint: 'fs_sky',
        targets: [{ format: this.format }]
      },
      primitive: {
        topology: 'triangle-list',
        cullMode: 'none', // Sin culling: la esfera se ve desde dentro, el winding se invierte
      },
      depthStencil: {
        depthWriteEnabled: false, // El skybox NO escribe al z-buffer: siempre queda detrás
        depthCompare: 'always',   // Se renderiza independientemente de la profundidad
        format: 'depth24plus',
      }
    });

    // El skybox comparte la textura HDRI con los bind groups de render
    this.skyboxBindGroup = this.device.createBindGroup({
      layout: this.skyboxPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: this.cameraBuffer } },
        { binding: 1, resource: envTexture.createView() },
        { binding: 2, resource: envSampler }
      ]
    });
  }

  // Buffer de profundidad para que las canicas no se superpongan visualmente mal
  private depthTextureView: GPUTextureView | null = null;
  private currentDepthWidth: number = 0;
  private currentDepthHeight: number = 0;

  public render(): void {
    // 1. ZOOM SUAVIZADO (lerp exponencial → sensación elástica)
    this.cameraZoomCurrent += (this.cameraZoomTarget - this.cameraZoomCurrent) * 0.1;
    this.updateCamera(); // Sube la nueva ViewProj + posición de cámara a la GPU

    // 2. RECONSTRUCCIÓN REACTIVA DEL Z-BUFFER
    if (!this.depthTextureView || this.currentDepthWidth !== this.canvas.width || this.currentDepthHeight !== this.canvas.height) {
      const depthTexture = this.device.createTexture({
        size: [this.canvas.width, this.canvas.height],
        format: 'depth24plus',
        usage: GPUTextureUsage.RENDER_ATTACHMENT,
      });
      this.depthTextureView = depthTexture.createView();

      this.currentDepthWidth = this.canvas.width;
      this.currentDepthHeight = this.canvas.height;
    }

    const commandEncoder = this.device.createCommandEncoder();

    // 2. FASE DE CÓMPUTO (FÍSICA O(1) con Spatial Hash Grid)
    const computePass = commandEncoder.beginComputePass();
    const currentComputeBindGroup = this.frameCount % 2 === 0 ? this.computeBindGroupA : this.computeBindGroupB;

    // 2.1 Limpiar Grid
    computePass.setPipeline(this.clearGridPipeline);
    computePass.setBindGroup(0, currentComputeBindGroup);
    computePass.dispatchWorkgroups(Math.ceil(65536 / 64)); // 65536 celdas

    // 2.2 Construir Grid
    computePass.setPipeline(this.buildGridPipeline);
    computePass.setBindGroup(0, currentComputeBindGroup);
    computePass.dispatchWorkgroups(Math.ceil(this.NUM_PARTICLES / 64));

    // 2.3 Resolver Colisiones
    computePass.setPipeline(this.physicsPipeline);
    computePass.setBindGroup(0, currentComputeBindGroup);
    computePass.dispatchWorkgroups(Math.ceil(this.NUM_PARTICLES / 64));

    computePass.end();

    // 3. FASE DE RENDERIZADO (ÓPTICA)
    const renderPass = commandEncoder.beginRenderPass({
      colorAttachments: [{
        view: this.context.getCurrentTexture().createView(),
        clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }, // El skybox cubre todo el canvas
        loadOp: 'clear',
        storeOp: 'store',
      }],
      depthStencilAttachment: {
        view: this.depthTextureView,
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      }
    });

    // 3.0 DIBUJAR EL SKYBOX (fondo equirectangular — siempre detrás de todo)
    renderPass.setPipeline(this.skyboxPipeline);
    renderPass.setBindGroup(0, this.skyboxBindGroup);
    renderPass.draw(32 * 64 * 6); // 32 anillos × 64 segmentos × 6 vértices

    // 3.1 DIBUJAR LAS CANICAS (opácas, escriben depth)
    renderPass.setPipeline(this.renderPipeline);
    renderPass.setBindGroup(0, this.frameCount % 2 === 0 ? this.renderBindGroupA : this.renderBindGroupB);
    renderPass.draw(6, this.NUM_PARTICLES, 0, 0);

    // 3.2 DIBUJAR EL BOL — DESPUÉS de las canicas (objeto transparente → orden back-to-front)
    // depthWriteEnabled=false: el bol no bloquea las canicas en el z-buffer
    renderPass.setPipeline(this.bowlPipeline);
    renderPass.setBindGroup(0, this.bowlBindGroup);
    renderPass.draw(2 * 28 * 56 * 6 + 56 * 6); // exterior + interior + borde = 19152
    renderPass.end();

    this.device.queue.submit([commandEncoder.finish()]);
    this.frameCount++;
  }

  /**
   * Carga una imagen PNG y la sube como GPUTexture 2D para usar como env map.
   * Usa copyExternalImageToTexture — el método moderno de WebGPU para upload desde ImageBitmap.
   */
  private async loadEnvTexture(url: string): Promise<GPUTexture> {
    const response = await fetch(url);
    const blob = await response.blob();
    const bitmap = await createImageBitmap(blob, { colorSpaceConversion: 'none' });

    const texture = this.device.createTexture({
      label: 'HDRI Environment Map',
      size: [bitmap.width, bitmap.height, 1],
      format: 'rgba8unorm',
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.RENDER_ATTACHMENT,
    });

    this.device.queue.copyExternalImageToTexture(
      { source: bitmap, flipY: false },
      { texture },
      [bitmap.width, bitmap.height]
    );

    bitmap.close();
    return texture;
  }
}