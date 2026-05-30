import { Engine } from './core/Engine';

// Asegurarnos de que el DOM está cargado antes de buscar el canvas
document.addEventListener('DOMContentLoaded', async () => {
  const canvas = document.getElementById('webgpu-canvas') as HTMLCanvasElement;

  if (!canvas) {
    console.error("No se encontró el elemento <canvas id='webgpu-canvas'> en el HTML.");
    return;
  }

  // Adaptar el canvas al tamaño exacto de la ventana para que sea full-screen
  canvas.width = window.innerWidth;
  canvas.height = window.innerHeight;

  window.addEventListener('resize', () => {
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
  });

  // Instanciar y arrancar el motor
  const engine = new Engine(canvas);

  try {
    await engine.init();

    // Actualizar badge a "listo" en verde
    const statusText = document.getElementById('gpu-status-text');
    const statusDot  = document.getElementById('gpu-dot');
    if (statusText) statusText.textContent = 'GPU Ready ✓';
    if (statusDot) {
      statusDot.style.backgroundColor = '#22c55e';
      statusDot.style.boxShadow = '0 0 8px #22c55e';
    }

    // El latido del motor: bucle de renderizado infinito a 60 FPS
    const frame = () => {
      engine.render();
      requestAnimationFrame(frame);
    };

    requestAnimationFrame(frame);

  } catch (error) {
    console.error("Fallo crítico al iniciar WebGPU:", error);
    document.body.innerHTML = `<h2 style="color: red; text-align: center; font-family: sans-serif; margin-top: 20vh;">Tu navegador no soporta WebGPU o hubo un error de inicialización.</h2>`;
  }
});