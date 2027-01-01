// Lamps with a shadow that only rays find: `castShadow` is off and `userData.threeRTCastShadow` says whether they have one.
// The picture is that of lamps with `castShadow`, switching makes no shader, and without rays they have neither shadow nor map.
import * as T from "three/webgpu";
import { createHybridPass } from "@threert/three/hybrid";

declare const __threertGpuCanvas: HTMLCanvasElement;
declare const __native: { sys: { exit(code: number): void } };
const next = () => new Promise<void>(resolve => requestAnimationFrame(() => resolve()));

async function main() {
  const renderer = new T.WebGPURenderer({ canvas: __threertGpuCanvas, antialias: false });
  renderer.setSize(innerWidth, innerHeight, false);
  await renderer.init();
  const width = 320, height = 200, target = new T.RenderTarget(width, height, { type: T.HalfFloatType, depthTexture: new T.DepthTexture(width, height) });
  const scene = new T.Scene(), matte = new T.MeshStandardMaterial({ color: 0xc0c0c0, roughness: 0.9 });
  // A material of a game's own, with a lighting model that no loop or disk can take.
  class Own extends T.MeshStandardNodeMaterial { override setupLightingModel() { return super.setupLightingModel(); } }
  const add = (geometry: T.BufferGeometry, material: T.Material, x: number, y: number, z: number) => {
    const m = new T.Mesh(geometry, material);
    m.position.set(x, y, z);
    m.castShadow = m.receiveShadow = true;
    scene.add(m);
    return m;
  };
  add(new T.PlaneGeometry(20, 40), matte, -10, 0, 0).rotation.x = -Math.PI / 2;
  add(new T.PlaneGeometry(20, 40), new Own({ color: 0xc0c0c0, roughness: 0.9 }), 10, 0, 0).rotation.x = -Math.PI / 2;
  for (const x of [-4, -1.5, 1.5, 4]) add(new T.BoxGeometry(0.6, 2, 0.6), matte, x, 1, 0);
  const sun = new T.DirectionalLight(0xffffff, 0.5);
  sun.position.set(0, 5, -5);
  sun.castShadow = true;
  scene.add(sun);
  const lamps = [-3, -1, 1, 3].map(x => {
    const lamp = new T.PointLight(0xffaa66, 12, 12);
    lamp.position.set(x, 1.2, -2);
    scene.add(lamp);
    return lamp;
  });
  const camera = new T.PerspectiveCamera(50, width / height, 0.1, 100);
  camera.position.set(0, 7, 8);
  camera.lookAt(0, 0, 0);

  let shaders = 0;
  const device = (renderer.backend as unknown as { device: GPUDevice }).device, make = device.createShaderModule;
  device.createShaderModule = function (d) { shaders++; return make.call(this, d); };
  for (const maps of [true, false]) {
    renderer.shadowMap.enabled = maps;
    const pass = createHybridPass(renderer, { shadows: true, maxShadowLights: 5, denoiser: "off", upscaler: "off", rayScale: 1, aoSamples: 0, shadowSamples: 1, lightRadius: 0 });
    const picture = async (draw = () => pass.render(scene, camera)) => {
      renderer.setRenderTarget(target);
      const before = shaders;
      for (let i = 0; i < 3; i++) { await next(); draw(); }
      const pixels = await renderer.readRenderTargetPixelsAsync(target, 0, 0, width, height) as Uint16Array;
      renderer.setRenderTarget(null);
      return { pixels, made: shaders - before };
    };
    const other = (a: Uint16Array, b: Uint16Array) => a.reduce((n, v, i) => n + Number(i % 4 !== 3 && Math.abs(v - b[i]!) > 40), 0) / a.length;
    const mark = (cast: boolean, rays?: boolean) => { for (const lamp of lamps) { lamp.castShadow = cast; lamp.userData.threeRTCastShadow = rays; } };
    mark(false);
    const bare = await picture();
    mark(true);
    const cast = await picture();
    mark(false, true);
    const on = await picture();
    mark(false, false);
    const off = await picture();
    mark(false, true);
    for (const lamp of lamps) lamp.intensity = 6;
    const dim = await picture();
    lamps.forEach((lamp, i) => { lamp.intensity = 12; lamp.userData.threeRTCastShadow = i < 2; });
    const some = await picture();
    mark(false, true);
    const again = await picture();
    const result = { maps, castOn: other(cast.pixels, on.pixels), bareOff: other(bare.pixels, off.pixels), onOff: other(on.pixels, off.pixels),
      onSome: other(on.pixels, some.pixels), onAgain: other(on.pixels, again.pixels), made: [off.made, dim.made, some.made, again.made] };
    console.log("ray shadows", JSON.stringify(result));
    if (result.castOn > 0.002 || result.bareOff > 0.002 || result.onAgain > 0.002) throw Error("another picture");
    if (result.onOff < 0.02 || result.onSome < 0.01) throw Error("no shadow");
    if (result.made.some(Boolean)) throw Error("a switch made shaders");
    // Without rays. The maps are those of the pictures with `castShadow`.
    for (const lamp of lamps) { lamp.shadow.map?.dispose(); lamp.shadow.map = null; }
    const plain = await picture(() => renderer.render(scene, camera));
    if (lamps.some(l => l.shadow.map)) throw Error("a shadow map");
    mark(false);
    const raster = await picture(() => renderer.render(scene, camera));
    if (other(plain.pixels, raster.pixels) > 0 || raster.made) throw Error("the marker changed the picture without rays");
    pass.dispose();
  }
  console.log("ray shadow checks passed");
  __native.sys.exit(0);
}
main().catch(e => { console.error(e.message, e.stack); __native.sys.exit(1); });
