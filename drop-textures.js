// What a page drops is given back: 2,000 objects and, each frame, a texture with its views.
(async () => {
const S = globalThis.__native.sys;
let told = 0, made = 0;
const registry = new FinalizationRegistry(() => { told++; });
(() => { for (let i = 0; i < 2000; i++) registry.register({ i }, i); })();
const adapter = await navigator.gpu.requestAdapter(), device = await adapter.requestDevice();
const context = __threertGpuCanvas.getContext("webgpu"); context.configure({ device, format: navigator.gpu.getPreferredCanvasFormat() });
let garbage = [];
let frame = 0; const T0 = performance.now();
const log = [];
function step() {
  for (let i = 0; i < 2; i++) {
    const t = device.createTexture({ size: [512, 512], format: "rgba8unorm", usage: 2 | 4 | 16, mipLevelCount: 1 });
    made++; t.createView(); registry.register(t, 0);
    device.queue.writeTexture({ texture: t }, new Uint8Array(512*512*4), { bytesPerRow: 2048 }, [512, 512]);
  }
  { const e = device.createCommandEncoder(); e.beginRenderPass({ colorAttachments: [{ view: context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0,0,0,1] }] }).end(); device.queue.submit([e.finish()]); }
  garbage = []; for (let i = 0; i < 100; i++) garbage.push(new Float32Array(1024), { i });
  if (++frame % 60 === 0) console.log("[gone]", JSON.stringify({ frame, ms: Math.round(performance.now() - T0), told, made, registered: 2000 + made }));
  if (frame === 900) { console.log("[gone] done"); S.exit(0); } else requestAnimationFrame(step);
}
requestAnimationFrame(step);
})().catch(e => { console.error(e.stack || e); __native.sys.exit(1); });
