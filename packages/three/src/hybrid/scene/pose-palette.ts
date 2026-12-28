// Shared static pose geometries for an InstancedMesh. Each copy picks one pose
// by index, keeping a stable TLAS slot, motion history and instance tint while
// sharing one static BLAS per pose across the crowd.
import * as THREE from "three/webgpu";
import { attributeBuffer } from "../../three-compat.ts";
import { isStreamed } from "../../streaming/geometry.ts";
import type { BounceMaterials, HitRecord } from "../tracing/bounce.ts";
import type { OwnShape } from "../view/motion.ts";
import type { RayGeometry } from "./geometry.ts";
import { sectionPacket, type DrawSection } from "./sections.ts";

export type PoseIndexArray =
  | Uint8Array
  | Uint16Array
  | Uint32Array
  | Int8Array
  | Int16Array
  | Int32Array;

/** Set on InstancedMesh.userData.threeRTPoses. Each copy picks one of the
 *  shared static pose geometries for ray tracing. Negative or out-of-range
 *  indices hide that copy from rays. */
export interface HybridPosePalette {
  readonly geometries: readonly THREE.BufferGeometry[];
  readonly indices: PoseIndexArray;
  readonly version?: number;
}

function isPoseIndexArray(value: unknown): value is PoseIndexArray {
  return (
    value instanceof Uint8Array ||
    value instanceof Uint16Array ||
    value instanceof Uint32Array ||
    value instanceof Int8Array ||
    value instanceof Int16Array ||
    value instanceof Int32Array
  );
}

export function posePalette(object: THREE.Mesh): HybridPosePalette | undefined {
  if (!(object instanceof THREE.InstancedMesh)) return;
  const value = object.userData.threeRTPoses;
  if (value === undefined || value === null) return;
  const palette = value as Partial<HybridPosePalette>;
  if (
    typeof palette !== "object" ||
    !Array.isArray(palette.geometries) ||
    palette.geometries.length === 0 ||
    !isPoseIndexArray(palette.indices) ||
    (palette.version !== undefined && !Number.isFinite(palette.version))
  ) {
    throw new RangeError("Invalid threeRTPoses: expected non-empty geometries array and integer typed indices");
  }
  for (let i = 0; i < palette.geometries.length; i++) {
    if (!(palette.geometries[i] instanceof THREE.BufferGeometry)) {
      throw new RangeError("Invalid threeRTPoses: every pose must be a BufferGeometry");
    }
  }
  return palette as HybridPosePalette;
}

const poseIndexBounds = new WeakMap<THREE.BufferAttribute, { version: number; max: number }>();

export function poseGeometryIssue(g: THREE.BufferGeometry) {
  if (g.indirect) return "indirect-draw";
  const p = g.getAttribute("position"), index = g.index;
  if (
    !(p instanceof THREE.BufferAttribute) ||
    !(p.array instanceof Float32Array) ||
    p instanceof THREE.StorageBufferAttribute ||
    p instanceof THREE.InstancedBufferAttribute ||
    p.itemSize < 3 ||
    p.itemSize > 4 ||
    p.count < 3 ||
    !Number.isInteger(p.count)
  ) {
    return "position-attribute";
  }
  if (index) {
    if (
      index.itemSize !== 1 ||
      index instanceof THREE.StorageBufferAttribute ||
      !(index.array instanceof Uint16Array || index.array instanceof Uint32Array)
    ) {
      return "index-format";
    }
    if (!isStreamed(g)) {
      let bounds = poseIndexBounds.get(index);
      if (!bounds || bounds.version !== index.version || index.usage === THREE.DynamicDrawUsage) {
        let max = 0;
        for (let i = 0; i < index.count; i++) max = Math.max(max, index.array[i]);
        bounds = { version: index.version, max };
        poseIndexBounds.set(index, bounds);
      }
      if (bounds.max >= p.count) return "index-out-of-bounds";
    }
  }
  const total = index?.count ?? p.count;
  const start = Math.max(0, g.drawRange.start);
  const end = Math.min(total, g.drawRange.start + g.drawRange.count);
  if (!Number.isInteger(start) || start % 3 !== 0 || end < start + 3) return "draw-range";
}

export function posePaletteIssue(palette: HybridPosePalette, count: number) {
  if (palette.indices.length < count) {
    throw new RangeError("Invalid threeRTPoses: indices length is smaller than mesh.count");
  }
  for (let i = 0; i < palette.geometries.length; i++) {
    const issue = poseGeometryIssue(palette.geometries[i]);
    if (issue) return issue;
  }
}

export interface PoseEntry {
  geometry: THREE.BufferGeometry;
  posAttr: THREE.BufferAttribute;
  idxAttr: THREE.BufferAttribute | null;
  start: number;
  count: number;
  triangles: number;
  positions: GPUBuffer | null;
  indices: GPUBuffer | null;
  pv: number;
  iv: number;
  sections?: Uint32Array;
  hit?: HitRecord;
  surface?: Float32Array;
  activeCount: number;
  /** Monotonic form revision whenever this pose's geometry or buffers change. */
  geoForm: number;
  lastPv: number;
  lastIv: number;
}

function sameFloats(a: Float32Array, b: Float32Array) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/** Per-InstancedMesh runtime state for `userData.threeRTPoses`. */
export class PosePaletteState {
  readonly entries: PoseEntry[] = [];
  matrices: THREE.InstancedBufferAttribute;
  private poseOfInst = new Int32Array(0);
  private prevPose = new Int32Array(0);
  private prevForm = new Uint32Array(0);
  private revisions = new Uint32Array(0);
  private prevCount = 0;
  private forms = 0;
  private readonly own: OwnShape = { revision: 0, boundingSphere: null };
  private readonly scratchSection: DrawSection[] = [{ material: null as unknown as THREE.Material, group: -1, start: 0, count: 0 }];
  sameSurface = false;
  anySurface?: Float32Array;

  constructor(capacity: number) {
    const cap = Math.max(1, capacity);
    this.matrices = new THREE.InstancedBufferAttribute(new Float32Array(cap * 16), 16);
    this.ensureCapacity(cap);
  }

  private ensureCapacity(count: number) {
    if (this.poseOfInst.length >= count && this.matrices.count >= count) return;
    let cap = Math.max(16, this.poseOfInst.length);
    while (cap < count) cap *= 2;
    const growI32 = (old: Int32Array, fill: number) => {
      const next = new Int32Array(cap);
      next.fill(fill);
      next.set(old);
      return next;
    };
    const growU32 = (old: Uint32Array) => {
      const next = new Uint32Array(cap);
      next.set(old);
      return next;
    };
    this.poseOfInst = growI32(this.poseOfInst, -1);
    this.prevPose = growI32(this.prevPose, -2);
    this.prevForm = growU32(this.prevForm);
    this.revisions = growU32(this.revisions);
    if (this.matrices.count < cap) {
      this.matrices = new THREE.InstancedBufferAttribute(new Float32Array(cap * 16), 16);
    }
  }

  /** Synchronize pose geometries, per-pose hit records and packed matrices. */
  prepare(
    mesh: THREE.InstancedMesh,
    palette: HybridPosePalette,
    count: number,
    part: DrawSection,
    mixedGlass: boolean,
    hits?: BounceMaterials,
    baseHit?: HitRecord
  ) {
    const { geometries, indices } = palette;
    const poseCount = geometries.length;
    this.ensureCapacity(count);

    // Update pose metadata and reserve per-pose hit tables (normals/UVs).
    const { entries } = this;
    entries.length = poseCount;
    const scratch = this.scratchSection;
    scratch[0] = {
      material: part.material,
      traced: part.traced,
      group: -1,
      start: 0,
      count: 0,
      decal: part.decal,
      layer: part.layer,
      discards: part.discards,
    };
    for (let p = 0; p < poseCount; p++) {
      const g = geometries[p];
      const posAttr = g.getAttribute("position") as THREE.BufferAttribute;
      const idxAttr = g.index;
      const total = idxAttr?.count ?? posAttr.count;
      const start = Math.max(0, g.drawRange.start);
      const end = Math.min(total, g.drawRange.start + g.drawRange.count);
      const drawCount = Math.floor((end - start) / 3) * 3;
      scratch[0].start = start;
      scratch[0].count = drawCount;
      const prev = entries[p];
      const sections = sectionPacket(g, scratch, mixedGlass, prev?.sections);
      const pv = posAttr.version;
      const iv = idxAttr?.version ?? 0;
      const dynamic = posAttr.usage === THREE.DynamicDrawUsage || idxAttr?.usage === THREE.DynamicDrawUsage;
      const changed =
        !prev ||
        prev.geometry !== g ||
        prev.posAttr !== posAttr ||
        prev.idxAttr !== idxAttr ||
        prev.start !== start ||
        prev.count !== drawCount ||
        prev.sections !== sections ||
        prev.lastPv !== pv ||
        prev.lastIv !== iv ||
        dynamic;
      const geoForm = changed ? ++this.forms : prev.geoForm;
      const entry: PoseEntry = prev ?? {
        geometry: g,
        posAttr,
        idxAttr,
        start,
        count: drawCount,
        triangles: drawCount / 3,
        positions: null,
        indices: null,
        pv: 0,
        iv: 0,
        sections,
        hit: undefined,
        surface: undefined,
        activeCount: 0,
        geoForm,
        lastPv: pv,
        lastIv: iv,
      };
      entry.geometry = g;
      entry.posAttr = posAttr;
      entry.idxAttr = idxAttr;
      entry.start = start;
      entry.count = drawCount;
      entry.triangles = drawCount / 3;
      entry.sections = sections;
      entry.geoForm = geoForm;
      entry.lastPv = pv;
      entry.lastIv = iv;
      entry.activeCount = 0;
      entry.hit = hits
        ? g === mesh.geometry && baseHit
          ? baseHit
          : hits.reserve(part.traced ?? part.material, g, mesh, part, undefined, 1, false, g)
        : undefined;
      entries[p] = entry;
    }

    // Copy instance matrices into the private shadow buffer and encode each
    // copy's pose revision into element [3] (-0 vs +0) without touching source.
    const src = mesh.instanceMatrix.array as Float32Array;
    const dst = this.matrices.array as Float32Array;
    dst.set(src.subarray(0, count * 16));

    const { poseOfInst, prevPose, prevForm, revisions } = this;
    if (count < this.prevCount) prevPose.fill(-2, count, this.prevCount);
    this.prevCount = count;

    for (let i = 0; i < count; i++) {
      const raw = indices[i];
      const p = raw >= 0 && raw < poseCount ? raw : -1;
      poseOfInst[i] = p;
      const at = i * 16;
      if (p < 0) {
        if (prevPose[i] !== -1) {
          prevPose[i] = -1;
          prevForm[i] = 0;
          revisions[i]++;
        }
        dst.fill(0, at, at + 16);
      } else {
        const entry = entries[p];
        entry.activeCount++;
        const form = entry.geoForm;
        if (prevPose[i] !== p || prevForm[i] !== form) {
          prevPose[i] = p;
          prevForm[i] = form;
          revisions[i]++;
        }
        // Copies are compared by the bits of their matrices. The last row says
        // nothing about an affine placement, so the sign of its first zero marks
        // a pose switch without perturbing float equality in motion deltas.
        dst[at + 3] = revisions[i] & 1 ? -0 : 0;
      }
    }
  }

  /** Resolve GPU buffers and per-pose surface rows for active poses in `submit`. */
  prepareSubmit(
    renderer: THREE.WebGPURenderer,
    geometryTracker: RayGeometry,
    hits: BounceMaterials,
    part: DrawSection & { side: THREE.Side; hit?: HitRecord },
    mask: number,
    frame: number
  ) {
    let sameSurface = !!part.hit;
    let anySurface: Float32Array | undefined;
    for (let p = 0; p < this.entries.length; p++) {
      const entry = this.entries[p];
      if (entry.activeCount === 0) {
        entry.positions = null;
        entry.indices = null;
        entry.surface = undefined;
        continue;
      }
      if (mask) {
        geometryTracker.track(entry.geometry, entry.posAttr, entry.idxAttr);
        entry.positions = attributeBuffer(renderer, entry.posAttr, 1);
        entry.indices = entry.idxAttr ? attributeBuffer(renderer, entry.idxAttr, 2) : null;
        entry.pv = entry.posAttr.usage === THREE.DynamicDrawUsage ? frame : entry.posAttr.version;
        entry.iv = entry.idxAttr?.usage === THREE.DynamicDrawUsage ? frame : (entry.idxAttr?.version ?? 0);
      } else {
        entry.positions = null;
        entry.indices = null;
      }
      if (part.hit && entry.hit) {
        const row = hits.surface(entry.hit, entry.start / 3, part.decal, part.side, part.layer);
        if (!entry.surface || !sameFloats(entry.surface, row)) {
          sameSurface = false;
          (entry.surface ??= new Float32Array(row.length)).set(row);
        }
        anySurface ??= entry.surface;
      }
    }
    this.sameSurface = sameSurface && !!anySurface;
    this.anySurface = anySurface;
  }

  poseOf(instance: number): PoseEntry | undefined {
    const p = this.poseOfInst[instance];
    return p >= 0 ? this.entries[p] : undefined;
  }

  geometryOf(instance: number): THREE.BufferGeometry | undefined {
    return this.poseOf(instance)?.geometry;
  }

  surfaceOf(instance: number): Float32Array | undefined {
    return this.poseOf(instance)?.surface;
  }

  motion(instance: number): OwnShape {
    const entry = this.poseOf(instance);
    const geo = entry?.geometry;
    if (geo && !geo.boundingSphere) geo.computeBoundingSphere();
    this.own.revision = this.revisions[instance];
    this.own.boundingSphere = geo?.boundingSphere ?? null;
    return this.own;
  }

  submittedTriangles(slots: Int32Array | undefined, count: number): number {
    let total = 0;
    const { poseOfInst, entries } = this;
    for (let i = 0; i < count; i++) {
      if (slots && slots[i] < 0) continue;
      const p = poseOfInst[i];
      if (p >= 0) total += entries[p].triangles;
    }
    return total;
  }
}
