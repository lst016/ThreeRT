// Twelve counters over twelve columns. Every frame one of them gets a new canvas with a new number, as pages do with name
// plates and score boards. The old texture is disposed of, as three.js asks. The old canvas is just dropped.
import * as T from "three/webgpu";
import { createHybridPass } from "@threert/three/hybrid";
declare const __threertGpuCanvas: HTMLCanvasElement;
declare const __native: { sys: { exit(code: number): void; shot(path: string): void } };
const { SHOT } = globalThis as unknown as { SHOT?: string };
const next = () => new Promise<void>(resolve => requestAnimationFrame(() => resolve()));
const renderer = new T.WebGPURenderer({ canvas: __threertGpuCanvas, antialias: false });
renderer.setSize(innerWidth, innerHeight, false);
renderer.toneMapping = T.ACESFilmicToneMapping;
await renderer.init();
const scene = new T.Scene(); scene.background = new T.Color(0x8fa6bd);
const camera = new T.PerspectiveCamera(36, innerWidth / innerHeight, 0.1, 100);
camera.position.set(0, 4.2, 10.5); camera.lookAt(0, 0.9, 0);
const sun = new T.DirectionalLight(0xfff0d8, 3.2); sun.position.set(-5, 8, 5); sun.castShadow = true;
scene.add(sun, new T.HemisphereLight(0xcfe4ff, 0x5a5448, 0.7));
const add = (g: T.BufferGeometry, m: T.Material, x: number, y: number, z: number) => {
  const mesh = new T.Mesh(g, m); mesh.position.set(x, y, z); mesh.castShadow = mesh.receiveShadow = true; scene.add(mesh); return mesh;
};
add(new T.PlaneGeometry(30, 30).rotateX(-Math.PI / 2), new T.MeshStandardMaterial({ color: 0xa8a297, roughness: 0.75 }), 0, 0, 0);
const column = new T.CylinderGeometry(0.42, 0.5, 1.2, 48), board = new T.BoxGeometry(1.7, 0.85, 0.08);
const boards = Array.from({ length: 12 }, (_, i) => {
  const x = (i % 4 - 1.5) * 2.2, z = 1.6 - Math.floor(i / 4) * 2.3, hue = i / 12;
  add(column, new T.MeshStandardMaterial({ color: new T.Color().setHSL(hue, 0.55, 0.45), roughness: 0.35 }), x, 0.6, z);
  return add(board, new T.MeshStandardMaterial({ roughness: 0.6 }), x, 1.7, z).material as T.MeshStandardMaterial;
});
let dropped = 0;
function write(i: number, value: number) {
  const canvas = document.createElement("canvas"); canvas.width = 1024; canvas.height = 512;
  const c = canvas.getContext("2d")!;
  c.fillStyle = "#f3ead6"; c.fillRect(0, 0, 1024, 512);
  c.fillStyle = `hsl(${i * 30} 55% 38%)`; c.fillRect(0, 0, 1024, 110);
  c.fillStyle = "#ffffff"; c.font = "bold 72px sans-serif"; c.textAlign = "center"; c.textBaseline = "middle"; c.fillText("COUNTER " + (i + 1), 512, 58);
  c.fillStyle = "#23262b"; c.font = "bold 280px sans-serif"; c.fillText(String(value), 512, 325);
  const map = new T.CanvasTexture(canvas); map.colorSpace = T.SRGBColorSpace; map.anisotropy = 8;
  const old = boards[i].map; boards[i].map = map;
  if (old) { old.dispose(); dropped++; }
}
for (let i = 0; i < 12; i++) write(i, 0);
const pass = createHybridPass(renderer, {});
const FRAMES = 1800, cpu: number[] = [];
for (let frame = 1; frame <= FRAMES; frame++) {
  await next();
  const start = performance.now();
  write(frame % 12, frame);
  pass.render(scene, camera);
  cpu.push(performance.now() - start);
  if (frame % 300 === 0) console.log("[labels]", JSON.stringify({ frame, dropped }));
}
cpu.sort((a, b) => a - b);
console.log("[labels] end", JSON.stringify({ dropped, median: cpu[FRAMES >> 1], p99: cpu[Math.floor(FRAMES * 0.99)] }));
if (SHOT) __native.sys.shot(SHOT);
for (let i = 0; i < 4; i++) { await next(); pass.render(scene, camera); }
__native.sys.exit(0);
