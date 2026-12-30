import * as T from "three/webgpu";
import * as TSL from "three/tsl";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
const { Fn, Loop, If, abs, color, dot, float, floor, fract, mix, mx_fractal_noise_float, mx_noise_float, mx_worley_noise_float, normalLocal,
  oneMinus, positionLocal, sin, smoothstep, texture, uv, vec2, vec3, bumpMap, length, step, max, renderOutput } = TSL as any;

/** A normal from a height, with differences in the pixel. */
const bump = (height: any, k: number) => bumpMap(height, float(k));

function marble() {
  const p = positionLocal.mul(2.2), warp = mx_fractal_noise_float(p, 5, 2.1, 0.5).mul(1.6);
  const vein = oneMinus(abs(sin(p.x.add(p.y.mul(0.6)).add(warp).mul(3.1)))).pow(6);
  const gold = smoothstep(0.55, 0.8, vein.mul(mx_fractal_noise_float(p.mul(3), 3).add(0.9)));
  const m = new T.MeshPhysicalNodeMaterial({ clearcoat: 1, clearcoatRoughness: 0.04 });
  m.colorNode = mix(mix(color(0x0c1a20), color(0x2f5a5c), mx_fractal_noise_float(p.mul(1.4).add(warp), 4).add(0.5)), color(0xffc56a), gold);
  m.metalnessNode = gold; m.roughnessNode = mix(0.38, 0.18, gold); m.normalNode = bump(gold, 0.6);
  return m;
}
function weave() {
  const g = uv().mul(vec2(64, 16)), cell = floor(g), f = fract(g).sub(0.5);
  const over = step(0.5, fract(cell.x.add(cell.y).mul(0.5))), round = oneMinus(mix(f.x, f.y, over).abs().mul(2).pow(2));
  const m = new T.MeshPhysicalNodeMaterial({ sheen: 1, sheenRoughness: 0.35, sheenColor: 0xff9a80 });
  const dirt = mx_fractal_noise_float(positionLocal.mul(5), 4).mul(0.5).add(0.6);
  m.colorNode = mix(color(0x7a1428), color(0xd8a25c), over).mul(round.mul(0.7).add(0.3)).mul(dirt);
  m.roughnessNode = float(0.85).sub(round.mul(0.2)); m.normalNode = bump(round.mul(dirt), 1.2);
  return m;
}
function rust() {
  const p = positionLocal.mul(2.5), n = mx_fractal_noise_float(p, 6, 2, 0.55), cells = mx_worley_noise_float(p.mul(2.5));
  const worn = smoothstep(-0.05, 0.2, n.add(cells.mul(0.3)).sub(0.12)), scratches = mx_noise_float(positionLocal.mul(vec3(4, 160, 4)));
  const m = new T.MeshPhysicalNodeMaterial({ anisotropy: 0.8 });
  m.colorNode = mix(color(0xaab4be), mix(color(0x3a1408), color(0xb0521c), mx_fractal_noise_float(p.mul(6), 3).add(0.5)), worn);
  m.metalnessNode = oneMinus(worn); m.roughnessNode = mix(scratches.mul(0.1).add(0.28), 0.92, worn); m.normalNode = bump(worn.mul(n.add(1)), 1.5);
  return m;
}
function scales() {
  const grid = Fn(([at]: any[]) => {
    const near = float(9).toVar(), id = float(0).toVar();
    Loop({ start: -1, end: 1, condition: "<=", name: "x" }, ({ x }: any) => Loop({ start: -1, end: 1, condition: "<=", name: "y" }, ({ y }: any) => {
      const c = floor(at).add(vec2(float(x), float(y))), shift = fract(c.y.mul(0.5));
      const d = length(at.sub(c).sub(vec2(shift, 0.5)));
      If(d.lessThan(near), () => { near.assign(d); id.assign(fract(sin(dot(c, vec2(12.9, 78.2))).mul(4375.5))); });
    }));
    return vec2(near, id);
  });
  const s = grid(uv().mul(vec2(36, 18))), dome = oneMinus(s.x.mul(1.5)).max(0);
  const m = new T.MeshPhysicalNodeMaterial({ iridescence: 1, iridescenceIOR: 1.7, clearcoat: 0.6, metalness: 0.85 });
  m.iridescenceThicknessNode = mix(180, 620, s.y); m.colorNode = mix(color(0x0a4038), color(0x3ec79a), s.y).mul(dome.mul(0.8).add(0.2));
  m.roughnessNode = mix(0.45, 0.16, dome); m.normalNode = bump(dome, 2);
  return m;
}
function ember() {
  const p = positionLocal.mul(1.9), w = mx_worley_noise_float(p.add(mx_fractal_noise_float(p, 3).mul(0.4)));
  const crack = oneMinus(smoothstep(0.3, 0.75, w)), glow = smoothstep(0.62, 0.95, w);
  const m = new T.MeshStandardNodeMaterial();
  m.positionNode = positionLocal.add(normalLocal.mul(crack.mul(0.12)));
  m.colorNode = mix(color(0x15110f), color(0x4a403a), crack.mul(mx_fractal_noise_float(p.mul(5), 4).add(0.6)));
  m.emissiveNode = mix(color(0xff2a00), color(0xffd060), glow.pow(3)).mul(glow.mul(3)); m.roughnessNode = mix(0.45, 0.95, crack); m.normalNode = bump(crack, 1.2);
  return m;
}
function wood() {
  const p = positionLocal.mul(vec3(1, 0.22, 1)).add(vec3(0.5, 0, 0.35)), n = mx_fractal_noise_float(p.mul(2.4), 4).mul(0.22);
  const ring = fract(length(p.xz).add(n).mul(8)), late = smoothstep(0.4, 0.95, ring).mul(oneMinus(smoothstep(0.95, 1, ring)));
  const pores = max(mx_noise_float(positionLocal.mul(vec3(60, 4, 60))), 0);
  const m = new T.MeshPhysicalNodeMaterial({ clearcoat: 0.8, clearcoatRoughness: 0.12 });
  m.colorNode = mix(color(0xb87840), color(0x4a220e), late).mul(oneMinus(pores.mul(0.5))); m.roughnessNode = mix(0.6, 0.4, late); m.normalNode = bump(late.sub(pores), 0.4);
  return m;
}


export function addAll(scene: T.Scene) {
  const shapes: [T.BufferGeometry, () => T.Material][] = [
    [new T.SphereGeometry(1, 96, 64), marble], [new T.TorusGeometry(0.72, 0.3, 48, 128), weave], [new RoundedBoxGeometry(1.5, 1.5, 1.5, 6, 0.16), rust],
    [new T.SphereGeometry(1, 96, 64), scales], [new T.IcosahedronGeometry(0.95, 40), ember], [new T.CylinderGeometry(0.75, 0.75, 1.9, 96, 8), wood],
  ];
  shapes.forEach(([geometry, make], i) => {
    const mesh = new T.Mesh(geometry, make());
    mesh.position.set((i % 3 - 1) * 2.6, i < 3 ? 1.35 : 0, i < 3 ? -1.8 : 1);
    mesh.rotation.set(i === 1 ? 0.5 : 0.1, i * 0.7 + 0.4, 0);
    scene.add(mesh);
  });
}
export function stage(scene: T.Scene) {
  const sun = new T.DirectionalLight(0xfff0dd, 3), rim = new T.PointLight(0x5080ff, 60);
  sun.position.set(-4, 7, 5); rim.position.set(5, 3, -4);
  const floorMat = new T.MeshStandardNodeMaterial({ roughness: 0.55 });
  floorMat.colorNode = mix(color(0x1c2026), color(0x282e36), step(0.5, fract(floor(TSL.positionWorld.x).add(floor(TSL.positionWorld.z)).mul(0.5))));
  const ground = new T.Mesh(new T.PlaneGeometry(60, 60).rotateX(-Math.PI / 2), floorMat);
  ground.position.y = -1.05;
  scene.add(sun, rim, ground);
  return sun;
}
export function look(camera: T.Camera, away: boolean) { camera.position.set(0, 2.2, away ? -11 : 11); camera.lookAt(0, 0.25, away ? -30 : 0); camera.updateMatrixWorld(); }
