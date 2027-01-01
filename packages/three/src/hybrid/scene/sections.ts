import * as THREE from "three/webgpu";
import { isStreamed } from "../../streaming/geometry.ts";
import { instanceMorphIssue } from "./instance-vertices.ts";
import { drawInstances, stored } from "./attributes.ts";
import { customBlendCode } from "./blend.ts";
import { effectSettings } from "./effects.ts";
import type { Decal } from "./decals.ts";

// Match WebGPURenderer draw calls. A scalar material ignores geometry.groups.
// Every group in an array has its own primitive 0, including non-indexed draws.
export type DrawSection = { material: THREE.Material; traced?: THREE.Material; group: number; start: number; count: number; decal?: Decal; layer?: BlendLayer; discards?: boolean };
export type Surface = THREE.MeshPhysicalNodeMaterial;

/** In place of a surface's own instance in the ray scene: it is in none (`threeRTTraced` is false), other meshes stand
 *  for it there. The largest number a guide attachment holds exactly. */
export const ANY_SURFACE = 0xffffff;
/** The numbers just below it say from which distance on the surface's rays meet something, in steps of 5 cm. */
export const RAY_START = { steps: 63, metres: 0.05 };
/** What a mesh that is in no ray scene writes for its surface. `userData.threeRTRayStart`: metres that rays from it pass
 *  before they meet anything. For foliage, of which rays meet a few large leaves in place of thousands of small ones: those
 *  would stand before every one that is drawn, and take its light. */
export const untracedSurface = (o: THREE.Object3D) =>
  ANY_SURFACE - Math.min(RAY_START.steps, Math.max(0, Math.round((Number(o.userData.threeRTRayStart) || 0) / RAY_START.metres)));

export function drawSections(mesh: THREE.Mesh, visit: (material: THREE.Material, group: number,
    start: number, count: number) => void) {
  const { geometry: g, material: materials } = mesh;
  const total = g.index?.count ?? g.getAttribute("position")?.count ?? 0;
  const start = Math.max(0, g.drawRange.start);
  const end = Math.min(total, g.drawRange.start + g.drawRange.count);
  if (!Array.isArray(materials)) {
    if (materials?.visible && end >= start + 3) visit(materials, -1, start, Math.floor((end - start) / 3) * 3);
    return;
  }
  for (let i = 0; i < g.groups.length; i++) {
    const group = g.groups[i];
    const mat = materials[group.materialIndex!];
    if (!mat?.visible) continue;
    const first = Math.max(start, group.start);
    const count = Math.min(end, group.start + group.count) - first;
    if (count >= 3) visit(mat, i, first, Math.floor(count / 3) * 3);
  }
}

function separatePositions(m: THREE.Material) {
  const s = m as Surface;
  return !!(s.positionNode || s.displacementMap || s.castShadowPositionNode);
}

// Ordinary groups share one BLAS. Different displacement graphs may move
// a shared vertex to different places. Partition those draws by material,
// retaining the original Mesh for skinning, callbacks and motion identity.
export type PositionGroup = { owner: {id:number}; draws: DrawSection[] };
export class PositionGroups {
  private keys = new WeakMap<THREE.Mesh,WeakMap<THREE.Material,{id:number}>>();
  // RayUpdates only uses the number as a JS Map key. Reserve negative
  // ranges for groups, disjoint from the ordinary Object3D.id ranges.
  private next = -1;

  split(mesh: THREE.Mesh) {
    if (Array.isArray(mesh.material) && mesh.geometry.groups.length >= 2 &&
        mesh.material.some(m=>m?.visible && separatePositions(m))) return this.partition(mesh);
  }

  private partition(mesh: THREE.Mesh) {
    const groups = new Map<THREE.Material | undefined,PositionGroup>();
    drawSections(mesh,(material,group,start,count)=>{
      const separate = separatePositions(material) ? material : undefined;
      let batch = groups.get(separate);
      if (!batch) {
        const owner = separate ? this.key(mesh,material) : mesh;
        groups.set(separate,batch={owner,draws:[]});
      }
      batch.draws.push({material,group,start,count});
    });
    if (groups.size>1) return groups;
  }

  private key(mesh:THREE.Mesh, material:THREE.Material) {
    let entries = this.keys.get(mesh);
    if (!entries) this.keys.set(mesh,entries=new WeakMap());
    let key = entries.get(material);
    if (!key) entries.set(material,key={id:this.next--});
    return key;
  }
}

const read = new WeakMap<object, number>();
/** Whether the script still has the values of an attribute, or had them when they were first asked for. A page can drop them
 * after their upload. What rays need of a mesh is made from them, and an empty list reads as zeros: a wall whose triangles
 * all lie in one point keeps the GPU busy for minutes. */
export function hasValues(a: THREE.BufferAttribute | THREE.InterleavedBufferAttribute) {
  const data = a instanceof THREE.InterleavedBufferAttribute ? a.data : a;
  if (read.get(data) === data.version) return true;
  const { array, count } = data as { array: ArrayLike<number> | null; count: number };
  if (!array || array.length < count * (data instanceof THREE.BufferAttribute ? data.itemSize : data.stride)) return false;
  read.set(data, data.version);
  return true;
}

const shapes = new WeakMap<object, { version: number; broken: boolean; flat: boolean }>();
/** Corners that are no numbers, or a mesh that has shrunk to one point. The boxes of an acceleration structure say nothing
 * then: a ray tests every triangle, or never comes to an end. One scan for each upload. */
function shapeIssue(mesh: THREE.Mesh, p: THREE.BufferAttribute | THREE.InterleavedBufferAttribute) {
  const data = p instanceof THREE.InterleavedBufferAttribute ? p.data : p;
  let shape = shapes.get(data);
  if (!shape || shape.version !== data.version) {
    let sum = 0, flat = p.count > FEW_CORNERS;
    const x = p.getX(0), y = p.getY(0), z = p.getZ(0);
    for (let i = 0; i < p.count; i++) {
      const a = p.getX(i), b = p.getY(i), c = p.getZ(i);
      sum += 0 * a + 0 * b + 0 * c;
      flat &&= a === x && b === y && c === z;
    }
    shapes.set(data, shape = { version: data.version, broken: sum !== 0, flat });
  }
  if (shape.broken) return "position-not-finite";
  // A vertex program can spread corners that all start in one point.
  const own = (m?: THREE.Material) => !!m && (separatePositions(m) || !!(m as Surface).vertexNode || ownVertices(m));
  if (shape.flat && !(Array.isArray(mesh.material) ? mesh.material.some(own) : own(mesh.material))) return "position-one-point";
}
const FEW_CORNERS = 96;

const indexBounds = new WeakMap<THREE.BufferAttribute, { version: number; max: number }>();

/** `traced`: rays meet the mesh. What only the camera draws needs no look at all its corners, which takes milliseconds a
 *  frame where a large one is written again for each. */
export function geometryIssue(mesh: THREE.Mesh, traced = mesh.userData.threeRTTraced !== false) {
  const g = mesh.geometry, p = g.getAttribute("position"), index = g.index;
  if (g.indirect) return "indirect-draw";
  if ((mesh as THREE.BatchedMesh).isBatchedMesh) return "batched-mesh";
  if (mesh instanceof THREE.InstancedMesh && instanceMorphIssue(mesh)) return "instanced-morph";
  if (mesh instanceof THREE.SkinnedMesh && (!mesh.skeleton || !g.hasAttribute("skinIndex") ||
      !g.hasAttribute("skinWeight"))) return "skin-attributes";
  // (three.js makes four components of the three in a storage buffer.)
  const width = stored(p) && !(mesh instanceof THREE.SkinnedMesh) && !mesh.morphTargetInfluences?.length ? 4 : 3;
  if (!(p instanceof THREE.BufferAttribute || p instanceof THREE.InterleavedBufferAttribute) || p.itemSize < 3 || p.itemSize > width ||
      (p instanceof THREE.StorageBufferAttribute && width < 4) || p instanceof THREE.InstancedBufferAttribute ||
      p.count < 3 || !Number.isInteger(p.count)) return "position-attribute";
  // A program on the GPU writes those of a storage buffer. The script has none to look at.
  if ((!stored(p) && !hasValues(p)) || (index && !hasValues(index))) return "dropped-values";
  const shape = traced && !stored(p) && shapeIssue(mesh, p);
  if (shape) return shape;
  if (!index) return;
  if (index.itemSize !== 1 || index instanceof THREE.StorageBufferAttribute ||
      !(index.array instanceof Uint16Array || index.array instanceof Uint32Array)) return "index-format";
  // The host has checked what it has read.
  if (isStreamed(g) || !traced) return;
  // Reject corrupt BLAS inputs before uploading. One scan per static upload.
  let bounds = indexBounds.get(index);
  if (!bounds || bounds.version !== index.version || index.usage === THREE.DynamicDrawUsage) {
    let max = 0;
    for (let i = 0; i < index.count; i++) max = Math.max(max, index.array[i]);
    bounds = { version: index.version, max };
    indexBounds.set(index, bounds);
  }
  if (bounds.max >= p.count) return "index-out-of-bounds";
}

/** A material class with a vertex program of its own. Only the camera's pass and the G-buffer can run it. */
export function ownVertices(material: THREE.Material) {
  const m = material as THREE.NodeMaterial;
  return !!m.isNodeMaterial && m.setupPosition !== THREE.NodeMaterial.prototype.setupPosition;
}

/** Where a vertex of such a program, or of a `positionNode`, was a frame ago, in the world: `material.userData.threeRTCameFrom`,
 * a vec3 node for the vertex stage. The program alone knows how a crowd's limbs move: the matrices of its copies only tell
 * how each went. */
export function cameFromOf(material: THREE.Material) {
  return ownVertices(material) || (material as Surface).positionNode ? material.userData.threeRTCameFrom as THREE.Node<"vec3"> | undefined : undefined;
}

/** Whole numbers that stay with the copies of an instanced mesh that only the camera sees, in the order of its matrices:
 * `mesh.userData.threeRTKeys`. A list that is sorted or culled anew for each frame has other copies at the same places. -1 for a copy that
 * lies still. */
export function copyKeys(mesh: THREE.Object3D) {
  return mesh.userData.threeRTKeys as Int32Array | undefined;
}

/** Whether the camera can draw it in the light of the rays although no ray meets it. The G-buffer then has it from its own
 *  vertex and coverage graphs, so it needs neither positions on the CPU nor an acceleration structure. */
export function receivesOnly(mesh: THREE.Mesh, material: THREE.Material) {
  const m = material as Surface, g = mesh.geometry;
  return m.visible && !m.transparent && m.depthWrite && m.depthTest && m.colorWrite && !m.stencilWrite && !m.polygonOffset &&
    m.blending === THREE.NormalBlending && !transmits(m) && !m.vertexNode && !m.geometryNode && !m.depthNode && !m.displacementMap &&
    !(m.fragmentNode && cutout(m)) && !m.userData.threeRTComposite && !m.userData.threeRTDecal &&
    !mesh.userData.threeRTComposite && !mesh.userData.threeRTDecal && !!g.getAttribute("position") &&
    !(mesh instanceof THREE.SkinnedMesh && (!mesh.skeleton || !g.hasAttribute("skinIndex") || !g.hasAttribute("skinWeight")));
}

export type BlendLayer = "normal" | "node" | "additive" | "multiply" | "subtract" | "custom";

// Keep camera-space overlays and special blend equations on the raster path.
// Standard meshes have a world-space surface. Emissive effects opt in.
export function cutout(material: THREE.Material) {
  const m = material as Surface;
  return m.alphaTest > 0 || !!m.alphaTestNode || !!m.maskNode || m.alphaHash || !!m.wireframe ||
    (m.alphaToCoverage && !m.transparent);
}

// Shadow-only masks also require non-opaque BLAS candidates. They must
// never turn an opaque camera draw into an alpha-tested draw.
/** What a ray evaluates where it meets a surface: `material.userData.threeRTHitMaterial`, else the drawn material. A
 * graph too costly or too camera-bound for ray hits can be drawn with its own material and be traced with a plain one. */
export function hitMaterial(material: THREE.Material): THREE.Material {
  const hit = material.userData.threeRTHitMaterial as THREE.Material | undefined;
  return hit?.isMaterial ? hit : material;
}

/** The surface is a graph of its own, which the rays read from a program made of it. */
export function hasSurfaceGraph(material: THREE.Material) {
  const m = material as Surface;
  return !!(m.positionNode || m.vertexNode || m.colorNode || m.opacityNode || m.fragmentNode || m.alphaTestNode);
}

export function rayCutout(material: THREE.Material) {
  const m = material as Surface;
  return cutout(material) || !!(m.maskShadowNode || m.castShadowNode);
}

export function nodeCoverage(m: Surface) {
  return !!(m.maskNode || m.alphaTestNode || ((m.alphaTest > 0 || m.alphaHash || m.alphaToCoverage || m.transparent || m.blending === THREE.CustomBlending) && (m.opacityNode || m.colorNode || m.fragmentNode || m.outputNode)));
}

export function transmits(material: THREE.Material) {
  const m = material as Surface;
  return m.transmission > 0 || !!m.transmissionNode;
}

export function blendLayer(object: THREE.Object3D, material: THREE.Material, proxy = false, unmarked = 0): BlendLayer | undefined {
  const m = material as Surface;
  if ((!m.transparent && !proxy && m.blending !== THREE.CustomBlending) || !m.depthTest || !m.colorWrite || m.stencilWrite || m.polygonOffset ||
      transmits(m) || (m.premultipliedAlpha && m.outputNode)) return;
  // Line2 implements coverage and the optional opaque background read
  // inside its shader. Secondary segments use analytic coverage.
  if (proxy && material instanceof THREE.Line2NodeMaterial && material.blending === THREE.NoBlending) return "node";
  // A ray has a single coverage sample. Keep the sprite's opacity and
  // alpha test at that sample. MSAA smoothing belongs to the camera pass.
  if (m.alphaToCoverage && !proxy && !(object instanceof THREE.Mesh)) return;
  // Blended copies that a vertexNode places are particles, a million of them in a cloud of splats.
  if (m.vertexNode && !proxy && object instanceof THREE.Mesh && drawInstances(object) > 1 && !effectSettings(object,m,unmarked)) return;
  // Three premultiplies the output itself, then switches the source
  // factor to One. Here the hit still contains straight radiance.
  const normal = m.opacityNode || m.colorNode || m.fragmentNode || m.outputNode ? "node" : "normal";
  if (m.blending === THREE.NormalBlending) return normal;
  if (!proxy && !effectSettings(object,m,unmarked)) return;
  if (m.blending === THREE.AdditiveBlending) return "additive";
  if (m.premultipliedAlpha && m.blending === THREE.MultiplyBlending) return "multiply";
  if (m.premultipliedAlpha && m.blending === THREE.SubtractiveBlending) return "subtract";
  if (m.blending === THREE.CustomBlending && m.blendEquation === THREE.AddEquation &&
      m.blendSrc === (m.premultipliedAlpha ? THREE.OneFactor : THREE.SrcAlphaFactor)) {
    if (m.blendDst === THREE.OneFactor) return "additive";
    if (m.blendDst === THREE.OneMinusSrcAlphaFactor) return normal;
  }
  if (customBlendCode(m) !== undefined) return "custom";
}

export function materialIssue(material: THREE.Material, bounce: boolean, decal?: Decal, preparedPosition = false,
    layer?: BlendLayer) {
  const m = material as Surface;
  if (m.positionNode && !preparedPosition) return "positionNode";
  // Back faces that a vertexNode places are a sky or the outline around another mesh, whose rays would start inside it.
  if (m.vertexNode && (!preparedPosition || m.side === THREE.BackSide)) return "vertexNode";
  if (m.geometryNode) return "geometryNode";
  if (m.depthNode) return "depthNode";
  if (m.displacementMap && !preparedPosition) return "displacementMap";
  if (!bounce && transmits(m)) return "transmission";
  if (decal && !bounce) return "decal-visibility";
  if (decal && (transmits(m) || m.blending !== THREE.NormalBlending)) return "decal-blending";
  const transparentGlass = transmits(m) && m.transparent && m.depthTest && m.colorWrite &&
    !m.premultipliedAlpha && !m.stencilWrite && m.blending === THREE.NormalBlending;
  if (m.blending === THREE.CustomBlending && !layer && !decal) return "custom-blend";
  if (m.transparent && !decal && !layer && !transparentGlass) return "transparent";
  if (!m.depthWrite && !decal && !layer && !transparentGlass) return "depthWrite";
  if (cutout(m)) {
    if (m.fragmentNode) return "custom-alpha";
  }
}

function needsSections(g: THREE.BufferGeometry, start: number, count: number, material: THREE.Material) {
  return start !== 0 || count !== (g.index?.count ?? g.getAttribute("position").count) || rayCutout(material);
}

// The lower bits of the TLAS mask are common to the whole object. Glass in a
// mixed BLAS is a candidate so that shadow/AO rays can pass through that group.
export function sectionFlags({ material, decal, layer, discards }: DrawSection, mixed: boolean, mixedGlass: boolean) {
  return Number(!!layer || discards || (decal && mixed) || rayCutout(material) || (mixedGlass && transmits(material)));
}

export function sectionPacket(g: THREE.BufferGeometry, parts: DrawSection[], mixedGlass: boolean, previous?: Uint32Array) {
  if (parts.length === 1 && !parts[0].layer && !parts[0].discards && !needsSections(g, parts[0].start, parts[0].count, parts[0].traced ?? parts[0].material)) return;
  // Published packets are immutable. Their identity can safely participate in
  // a retained slot's dependencies, even across an abandoned gather.
  const size = parts.length * 3;
  let packet = previous?.length === size ? previous : new Uint32Array(size);
  const mixed = parts.some(part => !part.decal);
  for (let i = 0; i < parts.length; i++) {
    const { start, count } = parts[i], flags = sectionFlags(parts[i], mixed, mixedGlass);
    if (packet === previous) {
      if (packet[i*3] === start && packet[i*3+1] === count && packet[i*3+2] === flags) continue;
      packet = previous.slice();
    }
    packet[i*3] = start;
    packet[i*3+1] = count;
    packet[i*3+2] = flags;
  }
  return packet;
}

/** The bits after an instance's mask: rays that cull meet the front of its triangles only, or their back, for which the
 * instance is turned round. Without them they meet both. */
export const FRONT_FACES = 0x100, BACK_FACES = 0x300;
/** The side that all of these parts show. What light passes through needs both, and sheets compare theirs at each hit. */
export function facesOf(parts: readonly (DrawSection & { side: THREE.Side; traced: THREE.Material })[], grouped: boolean) {
  const { side } = parts[0];
  for (const p of parts) {
    if (p.side !== side || p.decal || p.layer || transmits(p.traced)) return 0;
    // The hits' own material may have been left at the default.
    if (side === THREE.FrontSide && p.material.side !== side) return 0;
  }
  // A hit on several rows cannot tell that its instance was turned (passes/hits/paths.ts).
  return side === THREE.FrontSide ? FRONT_FACES : side === THREE.BackSide && !grouped ? BACK_FACES : 0;
}
