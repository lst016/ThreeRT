import * as T from "three/webgpu";
import * as TSL from "three/tsl";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
// @ts-ignore: one bundle for each side.
import { EarlyDraws, SpareTime } from "EARLY";
const { texture, renderOutput } = TSL as any;
import { addAll, look, stage } from "./look.ts";

const W = 960, H = 540;
async function main() {
  const query = new URLSearchParams(location.search), turn = +(query.get("turn") ?? 120);
  const renderer = new T.WebGPURenderer({ antialias: false });
  await renderer.init();
  if (!(renderer.backend as any).isWebGPUBackend) throw new Error("no WebGPU");
  renderer.setSize(W, H, false);
  const target = new T.RenderTarget(W, H, { type: T.HalfFloatType, samples: 4 }), shown = new T.RenderTarget(W, H, { depthBuffer: false });
  const quad = new T.QuadMesh(new T.NodeMaterial());
  (quad.material as any).fragmentNode = renderOutput(texture(target.texture), T.ACESFilmicToneMapping, T.SRGBColorSpace);
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(32, W / H, 0.1, 100);
  scene.environment = new T.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.02).texture;
  scene.environmentIntensity = 0.75; scene.background = new T.Color(0x14171c);
  stage(scene);
  look(camera, true);
  // What Three does with this device alone, so that nothing waits for a frame of the screen.
  const time = new SpareTime(), early = new EarlyDraws(time), device = (renderer.backend as any).device as GPUDevice;
  const create = device.createShaderModule.bind(device), sources: string[] = [];
  device.createShaderModule = d => { sources.push(d.code); return create(d); };
  const frames: { ms: number; early: number; ticks?: number[] }[] = [];
  // The code asks for the time after every step.
  let ticks: number[] | undefined;
  const now = performance.now.bind(performance);
  if (query.has("steps")) performance.now = () => { const at = now(); if (ticks) { ticks.push(at); labels.push(last ? `${last.buildStage}/${last.shaderStage}` : ""); } return at; };
  let last: any; const labels: string[] = [];
  if (query.has("steps")) { const nodes = (renderer as any)._nodes, make = nodes._createNodeBuilder; nodes._createNodeBuilder = (...a: any[]) => last = make.apply(nodes, a); }
  const frame = async () => {
    const from = performance.now();
    time.begin();
    ticks = []; if (!time.spent) labels.length = labels.length;
    renderer.setRenderTarget(target);
    early.render(renderer, scene, camera, (...args: any[]) => (renderer as any).renderObject(...args), (draw: any) => {
      renderer.setRenderObjectFunction(draw);
      renderer.render(scene, camera);
      renderer.setRenderObjectFunction(null);
    });
    const seen = ticks; ticks = undefined;
    renderer.setRenderTarget(shown);
    quad.render(renderer);
    frames.push({ ms: performance.now() - from, early: time.spent, ...(query.has("steps") && time.spent ? { ticks: seen } : {}) });
    await device.queue.onSubmittedWorkDone();
  };
  for (let i = 0; i < 40; i++) await frame();
  frames.length = sources.length = 0;
  addAll(scene);
  for (let i = 0; i < turn; i++) await frame();
  const before = sources.length;
  look(camera, false);
  await frame();
  const atTurn = frames.at(-1)!.ms, late = sources.length - before;
  for (let i = 0; i < 3; i++) await frame();
  const pixels = await renderer.readRenderTargetPixelsAsync(shown, 0, 0, W, H) as Uint8Array;
  const canvas = Object.assign(document.createElement("canvas"), { width: W, height: H });
  canvas.getContext("2d")!.putImageData(new ImageData(new Uint8ClampedArray(pixels), W, H), 0, 0);
  document.body.append(canvas);
  const png = canvas.toDataURL("image/png");
  const info = (device as any).adapterInfo;
  return { labels, frames, atTurn, late, sources, png, isolated: crossOriginIsolated, agent: navigator.userAgent, adapter: info && `${info.vendor} ${info.architecture}` };
}
main().then(r => fetch("/done" + location.search, { method: "POST", body: JSON.stringify(r) })).catch(e => fetch("/done" + location.search, { method: "POST", body: JSON.stringify({ error: String(e?.stack ?? e) }) }))
  .then(() => { (window as any).finished = true; });
