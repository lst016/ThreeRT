// Meshes that no ray meets, in the light of the rays: grass that its own vertex program moves, and the walls of a batch,
// which rays meet by copies. Everything left of the wall lies in its shadow.
import * as T from "three/webgpu";
import { Fn, normalLocal, positionLocal, sin, vec3 } from "three/tsl";
import { createHybridPass, type HybridOptions } from "@threert/three/hybrid";

declare const __threertGpuCanvas: HTMLCanvasElement;
declare const __THREERT_SHOT_DIR__: string;
declare const __native: { sys: { exit(code: number): void; shot(path: string): void } };
const next = () => new Promise<void>(resolve => requestAnimationFrame(() => resolve()));
const shot = (name: string) => __native.sys.shot(__THREERT_SHOT_DIR__ + "/receive-" + name + ".png");
function check(ok: unknown, reason: string): asserts ok {
  if (!ok) throw Error(reason);
}

// A class whose vertex program stands in place of positionNode, as games write for baked animation.
class Reeds extends T.MeshStandardNodeMaterial {
  override setupPosition(builder: T.NodeBuilder) {
    positionLocal.addAssign(vec3(0, 0.5, 0));
    return super.setupPosition(builder);
  }
}

async function main() {
  const renderer = new T.WebGPURenderer({ canvas: __threertGpuCanvas, antialias: false });
  renderer.setSize(innerWidth, innerHeight, false);
  await renderer.init();
  const scene = new T.Scene();
  const camera = new T.PerspectiveCamera(40, innerWidth / innerHeight, 0.1, 60);
  camera.position.set(0, 7, 12);
  camera.lookAt(0, 0.5, 0);
  const sun = new T.DirectionalLight(0xffffff, 3);
  sun.position.set(6, 6, 0);
  sun.castShadow = true;
  scene.add(sun, new T.HemisphereLight(0xffffff, 0x888888, 0.4));
  const ground = new T.Mesh(new T.PlaneGeometry(40, 40), new T.MeshStandardMaterial({ color: 0x888888 }));
  ground.rotation.x = -Math.PI / 2;
  ground.receiveShadow = true;
  scene.add(ground);

  const place = (mesh: T.InstancedMesh, z: number) => {
    const at = new T.Matrix4();
    for (let i = 0; i < mesh.count; i++) mesh.setMatrixAt(i, at.makeTranslation(i - (mesh.count - 1) / 2, 0, z));
    mesh.receiveShadow = true;
    scene.add(mesh);
    return mesh;
  };
  const swaying = new T.MeshStandardNodeMaterial({ color: 0x55aa33 });
  swaying.positionNode = Fn(() => {
    normalLocal.assign(vec3(0, 1, 0));
    return positionLocal.add(vec3(sin(positionLocal.y), 0.5, 0));
  })();
  const grass = place(new T.InstancedMesh(new T.BoxGeometry(0.4, 1, 0.4), swaying, 9), 2);
  grass.userData.threeRTTraced = false;
  const reeds = place(new T.InstancedMesh(new T.BoxGeometry(0.4, 1, 0.4), new Reeds({ color: 0xaa5533 }), 9), 4);

  const walls = new T.BatchedMesh(4, 100, 200, new T.MeshStandardMaterial({ color: 0xbbaa88 }));
  const slab = walls.addGeometry(new T.BoxGeometry(0.4, 3, 3)), post = walls.addGeometry(new T.BoxGeometry(0.8, 4, 0.8));
  const rail = walls.addGeometry(new T.BoxGeometry(0.3, 1, 3));
  const at = new T.Matrix4(), parts = [[slab, 1.5, 0], [slab, 1.5, 3], [post, 2, 5]] as const;
  const ids = parts.map(([g, y, z]) => {
    const id = walls.addInstance(g);
    walls.setMatrixAt(id, at.makeTranslation(0.6, y, z));
    return id;
  });
  walls.castShadow = walls.receiveShadow = true;
  scene.add(walls);

  const settings: HybridOptions = { shadows: true, aoSamples: 0, diffuseSamples: 1, reflectionSamples: 0, diagnostics: true, denoiser: "off" };
  const pass = createHybridPass(renderer, settings);
  const draw = async (name: string) => {
    for (let i = 0; i < 4; i++) {
      await next();
      pass.render(scene, camera);
    }
    check(pass.stats.active, name + " " + JSON.stringify(pass.stats));
    shot(name);
    return pass.stats;
  };
  let stats = await draw("traced");
  check(stats.receiverMeshes === 3 && !stats.skippedMeshes && !stats.deformedVertices, "receivers " + JSON.stringify(stats));
  check(stats.instances === 4 && stats.reusedInstances === 4 && !stats.blasRebuilds, "a wall that stands " + JSON.stringify(stats));
  const rows = pass.diagnostics!.draws;
  check(rows.find(d => d.objectId === grass.id)?.role === "receiver" && rows.find(d => d.objectId === reeds.id)?.role === "receiver", "roles");
  check(rows.find(d => d.objectId === walls.id)?.coverage === "full", "walls " + JSON.stringify(rows.filter(d => d.objectId === walls.id)));
  // A page can drop what it has uploaded. A post that stood nowhere until then still has its triangles.
  const drop = (g: T.BufferGeometry) => { for (const a of [...Object.values(g.attributes), g.index!]) (a as { array: unknown }).array = new ((a as T.BufferAttribute).array.constructor as Float32ArrayConstructor)(0); };
  drop(walls.geometry);
  const triangles = stats.triangles, late = walls.addInstance(rail);
  walls.setMatrixAt(late, at.makeTranslation(3, 0.5, 0));
  stats = await draw("late");
  check(stats.instances === 5 && stats.triangles === triangles + 12, "late " + JSON.stringify(stats));
  walls.setVisibleAt(late, false);
  // One that was dropped before the first ray only gets the light.
  const early = new T.BatchedMesh(2, 100, 200, new T.MeshStandardMaterial({ color: 0xbbaa88 }));
  early.setMatrixAt(early.addInstance(early.addGeometry(new T.BoxGeometry(1, 3, 1))), at.makeTranslation(-3, 1.5, 0));
  early.castShadow = early.receiveShadow = true;
  const early2 = new T.Mesh(new T.BoxGeometry(1, 3, 1), new T.MeshStandardMaterial({ color: 0xbbaa88 }));
  early2.position.set(-5, 1.5, 0);
  early2.castShadow = early2.receiveShadow = true;
  scene.add(early, early2);
  renderer.render(scene, camera);
  drop(early.geometry);
  drop(early2.geometry);
  stats = await draw("dropped");
  check(stats.instances === 4 && stats.receiverMeshes === 5 && !stats.skippedMeshes, "dropped " + JSON.stringify(stats));
  scene.remove(early, early2);
  walls.setVisibleAt(ids[1], false);
  stats = await draw("fallen");
  check(stats.instances === 3, "fallen " + JSON.stringify(stats));
  console.log("receive-only-test ok");
  __native.sys.exit(0);
}
main().catch(e => { console.error(e, e.stack); __native.sys.exit(1); });
