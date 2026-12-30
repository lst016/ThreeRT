// A garden of 2304 blocks with a material each, under a sun and four lamps, with mirrors that show them again. The blocks
// join the nine beds of the scene in four waves, as an application loads them, so their rows in the tables of the rays are
// not in the order of the scene. In every frame some blocks change their color, and a few rise and sink.
import * as T from "three/webgpu";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { createHybridPass } from "@threert/three/hybrid";
declare const __threertGpuCanvas: HTMLCanvasElement;
declare const __native: { sys: { exit(code: number): void; shot(path: string): void } };
declare const __RUN__: { frames: number; warm: number; nest: number; change: number; move: number; shot?: string; count?: boolean; hash?: boolean; time?: boolean };
const run = __RUN__;
const next = () => new Promise<void>(resolve => requestAnimationFrame(() => resolve()));
let seed = 7;
const random = () => (seed = seed * 48271 % 2147483647) / 2147483647;

/** Knows how long the walks for the matrices take, and how many there are. */
class Garden extends T.Scene {
  walks = 0;
  ms = 0;
  override updateMatrixWorld(force?: boolean) {
    const start = performance.now();
    super.updateMatrixWorld(force);
    this.ms += performance.now() - start;
    this.walks++;
  }
}

async function main() {
  const renderer = new T.WebGPURenderer({ canvas: __threertGpuCanvas, antialias: false });
  renderer.setSize(innerWidth, innerHeight, false);
  renderer.toneMapping = T.ACESFilmicToneMapping;
  await renderer.init();
  const { device } = renderer.backend as unknown as { device: GPUDevice };
  let sizes: number[][] | undefined;
  const written = { calls: 0, bytes: 0 }, buffers = new Set<GPUBuffer>();
  if (run.count) {
    const { queue } = device, stored = new WeakSet<GPUBuffer>(), write = queue.writeBuffer.bind(queue) as (...a: unknown[]) => void, create = device.createBuffer.bind(device);
    device.createBuffer = d => {
      const storage = d.usage & GPUBufferUsage.STORAGE, buffer = create({ ...d, usage: storage ? d.usage | GPUBufferUsage.COPY_SRC : d.usage });
      if (storage) stored.add(buffer);
      const destroy = buffer.destroy.bind(buffer);
      buffer.destroy = () => { buffers.delete(buffer); destroy(); };
      return buffer;
    };
    queue.writeBuffer = ((buffer: GPUBuffer, offset: number, data: ArrayBufferView, first = 0, count?: number) => {
      const unit = (data as Float32Array).BYTES_PER_ELEMENT ?? 1;
      written.calls++;
      written.bytes += count === undefined ? data.byteLength - first * unit : count * unit;
      if (stored.has(buffer)) buffers.add(buffer);
      if (sizes) sizes.push([buffer.size, offset, count === undefined ? data.byteLength : count * unit]);
      write(buffer, offset, data, first, count);
    }) as GPUQueue["writeBuffer"];
  }

  const scene = new Garden(), camera = new T.PerspectiveCamera(38, innerWidth / innerHeight, 0.1, 200);
  camera.position.set(-11.5, 8.6, 17.5);
  camera.lookAt(-0.4, 0, 2.2);
  scene.background = new T.Color(0x8fb4dc);
  const sun = new T.DirectionalLight(0xffe2bd, 3.4);
  sun.position.set(-9, 11, 3);
  sun.castShadow = true;
  scene.add(sun, new T.HemisphereLight(0xbcd6ff, 0x4d4438, 0.55));
  const ground = new T.Mesh(new T.BoxGeometry(400, 0.2, 400), new T.MeshStandardMaterial({ color: 0x6d7078, roughness: 0.32, metalness: 0 }));
  ground.position.y = -0.1;
  ground.receiveShadow = true;
  scene.add(ground);

  const block = new RoundedBoxGeometry(0.4, 1, 0.4, 2, 0.05).translate(0, 0.5, 0), beds: T.Group[] = [], blocks: T.Mesh<T.BufferGeometry, T.MeshStandardMaterial>[] = [];
  for (let i = 0; i < 9; i++) {
    const bed = new T.Group();
    bed.position.set((i % 3 - 1) * 8, 0, (Math.floor(i / 3) - 1) * 8);
    scene.add(bed);
    beds.push(bed);
  }
  const waves: [T.Group, T.Object3D][][] = [[], [], [], []];
  for (let z = 0; z < 48; z++) for (let x = 0; x < 48; x++) {
    const bed = Math.floor(z / 16) * 3 + Math.floor(x / 16), u = x % 16 - 7.5, v = z % 16 - 7.5, r = Math.hypot(u, v);
    const kind = random(), metal = kind < 0.22;
    const material = new T.MeshStandardMaterial({ metalness: metal ? 1 : 0, roughness: metal ? 0.12 + 0.2 * random() : 0.25 + 0.6 * random() });
    material.color.setHSL((bed * 0.113 + 0.05 * r / 8 + 0.04 * random()) % 1, metal ? 0.35 : 0.62, metal ? 0.68 : 0.36 + 0.16 * random());
    const mesh = new T.Mesh(block, material);
    mesh.scale.y = 0.35 + 1.5 * Math.max(0, Math.cos(r * (0.38 + 0.03 * bed))) + 0.25 * random();
    mesh.castShadow = mesh.receiveShadow = true;
    let top: T.Object3D = mesh;
    // An application often has some more levels between, from its files or for its own use.
    for (let i = 0; i < run.nest; i++) top = new T.Group().add(top);
    top.position.set(u * 0.44, 0, v * 0.44);
    blocks.push(mesh);
    waves[Math.floor(random() * 4)]!.push([beds[bed]!, top]);
  }
  for (const [x, z, color] of [[-4, -4, 0xffb066], [4, -4, 0x66b8ff], [-4, 4, 0xff6f91], [4, 4, 0x8dffb0]] as const) {
    const lamp = new T.PointLight(color, 38, 9), ball = new T.Mesh(new T.SphereGeometry(0.2, 32, 16), new T.MeshBasicMaterial({ color }));
    lamp.position.set(x, 2.7, z);
    lamp.castShadow = true;
    ball.position.set(x, 2.7, z);
    ball.castShadow = false;
    const mirror = new T.Mesh(new T.SphereGeometry(0.95, 64, 32), new T.MeshStandardMaterial({ color: 0xf2f2f2, metalness: 1, roughness: 0.03 }));
    mirror.position.set(x, 0.95, z);
    mirror.castShadow = mirror.receiveShadow = true;
    scene.add(lamp, ball, mirror);
  }

  const pass = createHybridPass(renderer, { diffuseSamples: 1, reflectionSamples: 1, reflectionRoughness: 0.6, radianceCache: false, denoiser: "temporal", upscaler: "off" });
  for (const wave of waves) {
    for (const [bed, top] of wave) bed.add(top);
    for (let i = 0; i < 3; i++) { await next(); pass.render(scene, camera); }
  }
  let objects = 0, updates = 0;
  scene.traverse(() => { objects++; });
  const base = blocks.map(b => b.scale.y), color = new T.Color(), frames: number[] = [], walks: number[] = [], calls: number[] = [], bytes: number[] = [];
  const update = T.Object3D.prototype.updateMatrixWorld;
  for (let frame = 0; frame < run.warm + run.frames; frame++) {
    await next();
    for (let i = 0; i < run.change; i++) {
      const { material } = blocks[Math.floor(random() * blocks.length)]!;
      material.color.offsetHSL(0.04 * (random() - 0.5), 0, 0.05 * (random() - 0.5));
    }
    for (let i = 0; i < run.move; i++) {
      const at = i * 97 % blocks.length;
      blocks[at]!.scale.y = base[at]! + 0.2 * Math.sin(frame / 9 + i);
    }
    scene.ms = scene.walks = written.calls = written.bytes = 0;
    // The last frame counts the objects. That takes time of its own.
    if (frame === run.warm + run.frames - 1) T.Object3D.prototype.updateMatrixWorld = function (force) { updates++; update.call(this, force); };
    if (run.count && frame === run.warm + run.frames - 1) sizes = [];
    const start = performance.now();
    pass.render(scene, camera);
    const took = performance.now() - start;
    if (!pass.stats.active) throw Error("not traced " + JSON.stringify(pass.stats));
    if (frame >= run.warm && !updates) { frames.push(took); walks.push(scene.ms); calls.push(written.calls); bytes.push(written.bytes); }
  }
  T.Object3D.prototype.updateMatrixWorld = update;
  const at = (list: number[], part: number) => [...list].sort((a, b) => a - b)[Math.min(list.length - 1, Math.floor(part * list.length))]!;
  const hash = (data: ArrayBuffer) => { let h = 2166136261; for (const v of new Uint8Array(data)) h = Math.imul(h ^ v, 16777619); return (h >>> 0).toString(16); };
  const placed = new Float64Array(objects * 16);
  let k = 0;
  scene.traverse(o => { placed.set(o.matrixWorld.elements, 16 * k++); });
  const result: Record<string, unknown> = {
    objects, walks: scene.walks, updates, render: [at(frames, 0.5), at(frames, 0.95)], matrices: [at(walks, 0.5), at(walks, 0.95)],
    calls: at(calls, 0.5), bytes: at(bytes, 0.5), meanBytes: bytes.reduce((a, b) => a + b, 0) / bytes.length, placed: hash(placed.buffer),
    rays: pass.stats.active, lights: pass.stats.lights,
  };
  if (sizes) console.log("[writes] " + JSON.stringify(sizes));
  sizes = undefined;
  if (run.hash) {
    const hashes: string[] = [];
    for (const buffer of buffers) {
      const copy = device.createBuffer({ size: buffer.size, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
      const encoder = device.createCommandEncoder();
      encoder.copyBufferToBuffer(buffer, 0, copy, 0, buffer.size);
      device.queue.submit([encoder.finish()]);
      await copy.mapAsync(GPUMapMode.READ);
      hashes.push(buffer.size + ":" + hash(copy.getMappedRange()));
      copy.unmap();
    }
    result.hashes = hashes;
  }
  if (run.shot) { __native.sys.shot(run.shot); for (let i = 0; i < 6; i++) await next(); }
  console.log("[garden] " + JSON.stringify(result));
  __native.sys.exit(0);
}
main().catch(e => { console.error(String(e), e.stack); __native.sys.exit(1); });
