// A flag whose vertex program works out corners that are no numbers, over water and beside some blocks. Building an
// acceleration structure from it reports nothing, but rays through it can hang the GPU of a Mac.
//
//   node tools/build.ts --renderer hybrid --entry webgpu/sample/broken-shape.ts
//
// The query of the page says what the program does wrong, and in which frames, counted from the first that is traced:
//   ?shape=none|x|xz|all|inf|one-point|unfilled  &frames=2 or 2-5 or all  &only (the flag is there in these frames alone)
// `unfilled` has no program: the positions that the page writes are all zero in those frames, as those of a cape are
// before it is first worked out. After them the flag has to be back in the rays.
import * as T from "three/webgpu";
import { attribute, positionLocal, sin, time, vec3 } from "three/tsl";

const query = new URLSearchParams(location.search);
const shape = query.get("shape") ?? "none", frames = query.get("frames") ?? "all", only = query.has("only");
if (!["none", "x", "xz", "all", "inf", "one-point", "unfilled"].includes(shape)) throw new Error(`Unknown shape: ${shape}`);
const [first, last = first] = frames === "all" ? [1, Infinity] : frames.split("-").map(Number);
if (!(first >= 1 && last >= first)) throw new Error(`Unknown frames: ${frames}`);

const renderer = new T.WebGPURenderer({ antialias: false });
document.body.appendChild(renderer.domElement);
await renderer.init();
renderer.setSize(innerWidth, innerHeight);
renderer.toneMapping = T.ACESFilmicToneMapping;
const scene = new T.Scene();
scene.background = new T.Color(0x8fb4d6);
const camera = new T.PerspectiveCamera(45, innerWidth / innerHeight, 0.1, 200);
camera.position.set(4.5, 2.4, 7.5);
camera.lookAt(0, 0.9, 0);
const sun = new T.DirectionalLight(0xfff0d8, 3);
sun.position.set(-6, 9, 4);
sun.castShadow = true;
scene.add(sun, new T.HemisphereLight(0xcfe4ff, 0x4a4438, 0.8));

function put(name: string, geometry: T.BufferGeometry, material: T.Material, x: number, y: number, z: number) {
  const mesh = new T.Mesh(geometry, material);
  mesh.name = name;
  mesh.castShadow = mesh.receiveShadow = true;
  mesh.position.set(x, y, z);
  scene.add(mesh);
  return mesh;
}
const water = new T.MeshStandardMaterial({ color: 0x1d4650, roughness: 0.06, metalness: 0.1 });
put("Water", new T.PlaneGeometry(40, 40), water, 0, 0, 0).rotation.x = -Math.PI / 2;
for (const [x, z, h, color] of [[-2.2, -1, 2.2, 0xb0744a], [0.2, -2.4, 1.4, 0x8a8f98], [2.3, -0.8, 0.8, 0x6d8a4c]])
  put("Block", new T.BoxGeometry(1.1, h, 1.1), new T.MeshStandardMaterial({ color, roughness: 0.7 }), x, h / 2, z);

// As small as the flag of a lance. A shape in one point is only a load for the rays with many triangles.
const cloth = shape === "one-point" || shape === "unfilled" ? new T.PlaneGeometry(1.2, 0.7, 60, 60) : new T.PlaneGeometry(1.2, 0.7, 3, 1);
// The fault is in the data that the program reads, so that no compiler works it out or leaves it out.
const count = cloth.getAttribute("position").count;
const fault = new T.BufferAttribute(new Float32Array(count * 3), 3);
const written = cloth.getAttribute("position").array.slice();
if (shape !== "unfilled") cloth.setAttribute("fault", fault);
const dyed = new T.MeshStandardNodeMaterial({ color: 0xc0392b, roughness: 0.9, side: T.DoubleSide });
if (shape !== "unfilled") dyed.positionNode = positionLocal.add(attribute("fault", "vec3")).add(vec3(0, 0, sin(positionLocal.x.mul(4).add(time.mul(3))).mul(0.06)));
const flag = new T.InstancedMesh(cloth, dyed, 1);
flag.name = "Flag";
flag.setMatrixAt(0, new T.Matrix4());
flag.position.set(0.6, 1.6, 0.8);
flag.frustumCulled = false;
scene.add(flag);

function breakShape(broken: boolean) {
  const at = cloth.getAttribute("position");
  if (shape === "unfilled") {
    (at.array as Float32Array).set(broken ? new Float32Array(written.length) : written);
    at.needsUpdate = true;
    return;
  }
  for (let i = 0; i < count; i++) {
    const [x, y, z] = !broken || shape === "none" ? [0, 0, 0] : shape === "x" ? [NaN, 0, 0] : shape === "xz" ? [NaN, 0, NaN] :
      shape === "all" ? [NaN, NaN, NaN] : shape === "inf" ? [Infinity, 0, -Infinity] : [-at.getX(i), -at.getY(i), 0];
    fault.setXYZ(i, x, y, z);
  }
  fault.needsUpdate = true;
}
// The wave would spread what is to be in one point.
if (shape === "one-point") dyed.positionNode = positionLocal.add(attribute("fault", "vec3"));

type Stats = { rasterReason: string | null; instances: number; skippedMeshes: number } | null;
const stats = () => (renderer as unknown as { getHybridStats?(): Stats }).getHybridStats?.() ?? null;
let traced = 0, was: boolean | undefined;
await renderer.setAnimationLoop(() => {
  const number = traced + 1, broken = number >= first && number <= last;
  if (broken !== was) breakShape(was = broken);
  flag.visible = broken || !only;
  // The last line before a hang says which frame it was.
  if (number <= last + 3 && number <= 8) console.log(`[broken-shape] frame ${number}: ${broken ? shape : "whole"}${flag.visible ? "" : ", no flag"}`);
  renderer.render(scene, camera);
  const s = stats();
  if (number <= last + 3 && number <= 8) console.log(`[broken-shape] frame ${number}: ${s ? s.rasterReason ?? `traced, ${s.instances} meshes in the rays` : "no rays"}`);
  if (s && !s.rasterReason) traced++;
});
