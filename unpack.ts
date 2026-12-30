// A page loads a surface that was packed with gzip: colour, normal and roughness maps of 2048 x 2048 and a height field, 51 MB
// unpacked. It draws while it loads. All of it is computed by a script, nothing is taken from anywhere.
import * as T from "three/webgpu";
import { createHybridPass } from "@threert/three/hybrid";
import { gunzipSync } from "fflate";
declare const __threertGpuCanvas: HTMLCanvasElement;
declare const __native: { sys: { exit(code: number): void; shot(path: string): void } };
const { MODE, SHOT } = globalThis as unknown as { MODE: "stream" | "fflate"; SHOT?: string };
const next = () => new Promise<void>(resolve => requestAnimationFrame(() => resolve()));

const renderer = new T.WebGPURenderer({ canvas: __threertGpuCanvas, antialias: false });
renderer.setSize(innerWidth, innerHeight, false);
renderer.toneMapping = T.ACESFilmicToneMapping;
await renderer.init();
const scene = new T.Scene();
scene.background = new T.Color(0x9fb8d0);
const camera = new T.PerspectiveCamera(38, innerWidth / innerHeight, 0.1, 100);
camera.position.set(0, 2.6, 7.2); camera.lookAt(0, 0.7, 0);
const sun = new T.DirectionalLight(0xfff0d8, 3.4);
sun.position.set(-5, 6, 4); sun.castShadow = true;
scene.add(sun, new T.HemisphereLight(0xcfe4ff, 0x5a5448, 0.6));
const material = new T.MeshStandardMaterial({ color: 0x8c8c8c, roughness: 0.8 });
const ground = new T.Mesh(new T.PlaneGeometry(14, 14, 255, 255).rotateX(-Math.PI / 2), material);
const ball = new T.Mesh(new T.SphereGeometry(0.95, 96, 64), material); ball.position.set(-1.7, 1.25, 0.4);
const knot = new T.Mesh(new T.TorusKnotGeometry(0.62, 0.24, 256, 40), material); knot.position.set(1.5, 1.45, 0.2);
for (const mesh of [ground, ball, knot]) { mesh.castShadow = mesh.receiveShadow = true; scene.add(mesh); }
const pass = createHybridPass(renderer, {});

const held: number[] = [];
async function unpacked(name: string): Promise<ArrayBuffer> {
  const response = await fetch(`assets/${name}.bin.gz`);
  if (!response.ok) throw new Error(name + " " + response.status);
  if (MODE === "stream") return new Response(response.body!.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  const packed = new Uint8Array(await response.arrayBuffer()), start = performance.now(), out = gunzipSync(packed);
  held.push(performance.now() - start);
  return out.buffer as ArrayBuffer;
}
async function load() {
  const [color, normal, rough, height] = await Promise.all(["color", "normal", "rough", "height"].map(unpacked));
  const map = (data: ArrayBuffer, space: string) => {
    const t = new T.DataTexture(new Uint8Array(data), 2048, 2048);
    t.wrapS = t.wrapT = T.RepeatWrapping; t.magFilter = T.LinearFilter; t.minFilter = T.LinearMipmapLinearFilter;
    t.generateMipmaps = true; t.anisotropy = 8; t.colorSpace = space as T.ColorSpace; t.needsUpdate = true;
    return t;
  };
  const h = new Float32Array(height), at = ground.geometry.attributes.position;
  for (let i = 0; i < at.count; i++) at.setY(i, (h[(i >> 8) * 2 * 512 + (i & 255) * 2] - 0.55) * 0.9);
  at.needsUpdate = true; ground.geometry.computeVertexNormals();
  ready = { map: map(color, T.SRGBColorSpace), normalMap: map(normal, ""), roughnessMap: map(rough, ""), color: new T.Color(0xffffff), roughness: 1 };
}
let ready: object | undefined, failed = "", asked = 0, done = 0;
const gaps: number[] = [];
let last = 0;
for (let frame = 0; frame < 420; frame++) {
  await next();
  const now = performance.now();
  if (asked && !done && !failed) gaps.push(now - last);
  last = now;
  if (frame === 120) { asked = performance.now(); load().catch(e => { failed = String(e); }); }
  if (ready && !done) { done = performance.now(); material.setValues(ready); material.needsUpdate = true; }
  pass.render(scene, camera);
}
const round = (v: number) => Math.round(v * 10) / 10;
console.log("[unpack]", JSON.stringify({ mode: MODE, failed, loadMs: done && round(done - asked), heldMs: held.map(round), frames: gaps.length, longestGapMs: round(Math.max(0, ...gaps)), gaps: gaps.map(round) }));
if (SHOT) __native.sys.shot(SHOT);
for (let i = 0; i < 4; i++) { await next(); pass.render(scene, camera); }
__native.sys.exit(0);
