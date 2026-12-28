import assert from "node:assert/strict";
import test from "node:test";
import * as T from "three/webgpu";
import { RayUpdates } from "../../../webgpu/js/ray-updates.ts";
import { BounceMaterials } from "../src/hybrid/tracing/bounce.ts";
import { DeformationPass } from "../src/hybrid/scene/deform.ts";
import { RayEffects } from "../src/hybrid/scene/effects.ts";
import { SceneDraws } from "../src/hybrid/gather.ts";
import { emptyStats } from "../src/hybrid/settings/options.ts";
import { ParticlePass } from "../src/hybrid/scene/particles.ts";
import { MotionTable } from "../src/hybrid/view/motion.ts";
import type { NativeWorld, RayScene } from "../src/three-compat.ts";
import {
  DIRTY_COLOR,
  DIRTY_MOVED,
  DIRTY_STOPPED,
  DIRTY_TRANSFORM,
  DIRTY_VALID,
  SYNC_FORCE_ALL,
  SYNC_HAS_COLORS,
  SYNC_RAY_BATCH,
  SYNC_RESET_HISTORY,
  SYNC_WORLD_UNCHANGED,
  WORLD_SYNC_STRIDE,
} from "../src/hybrid/scene/instances.ts";
import { ViewParams } from "../src/hybrid/view/view.ts";
import type { HybridPosePalette } from "../src/hybrid.ts";

function makePoseGeometry(segments: number, scale: number) {
  const g = new T.BoxGeometry(scale, scale * 1.8, scale, segments, segments, segments);
  g.computeBoundingSphere();
  return g;
}

function makeFixture(withWorld = false) {
  const scene = new T.Scene();
  const camera = new T.PerspectiveCamera();
  const device = { limits: { maxSampledTexturesPerShaderStage: 16, maxStorageBuffersPerShaderStage: 16 } } as GPUDevice;
  let nextBufId = 1;
  const buffers = new WeakMap<object, GPUBuffer>();
  const bufIds = new WeakMap<GPUBuffer, number>();
  const deletedAttrs: object[] = [];
  const renderer = {
    getDrawingBufferSize: (v: T.Vector2) => v.set(64, 64),
    getRenderTarget: () => null,
    initTexture() {},
    shadowMap: { transmitted: false },
    _attributes: {
      has: (a: object) => buffers.has(a),
      get: () => ({}),
      update() {},
      delete(a: object) {
        deletedAttrs.push(a);
        buffers.delete(a);
      },
    },
    backend: {
      get(a: object) {
        let buf = buffers.get(a);
        if (!buf) {
          buf = { label: `buf-${nextBufId}` } as GPUBuffer;
          bufIds.set(buf, nextBufId++);
          buffers.set(a, buf);
        }
        return { buffer: buf };
      },
    },
  } as unknown as T.WebGPURenderer;
  const unused = (): never => {
    throw Error("unexpected GPU allocation");
  };
  const hits = new BounceMaterials(renderer, device, unused);
  const motion = new MotionTable(true);
  const deformations = new DeformationPass(device, renderer, unused, unused);
  const effects = new RayEffects();
  const particles = new ParticlePass();
  const updates = new RayUpdates();
  const submitted: { key: number; pos: GPUBuffer; verts: number; idx: GPUBuffer | null; ic: number; slot: number }[] = [];
  const retained: number[] = [];
  const syncFlagsSeen: number[] = [];
  const addedSurfaces = new Map<number, Float32Array>();

  const origHitsAdd = hits.add.bind(hits);
  hits.add = (surface, slot, tint, index, id, group) => {
    origHitsAdd(surface, slot, tint, index, id, group);
    // Snapshot the written row from BounceMaterials (including per-pose normal/UV offsets and tint)
    const copy = surface.slice();
    if (tint && index !== undefined) {
      copy[0] *= tint.getX(index);
      copy[1] *= tint.getY(index);
      copy[2] *= tint.getZ(index);
    }
    addedSurfaces.set(slot, copy);
  };

  let world: NativeWorld | undefined;
  let removedPrims = 0;
  if (withWorld) {
    let nextId = 1;
    type Prim = {
      count: number;
      parent?: T.Matrix4;
      prevWorld: T.Matrix4[];
      hasPrev: boolean[];
      wasMoving: boolean[];
      valid: boolean[];
      localBits: Uint32Array;
      colorBits: Uint32Array;
      hasColor: boolean;
    };
    const prims = new Map<number, Prim>();
    const mWorld = new T.Matrix4(), mLocal = new T.Matrix4(), mCurr = new T.Matrix4(), mInv = new T.Matrix4(), mDelta = new T.Matrix4();
    const write3x4 = (dst: Float32Array, off: number, m: T.Matrix4) => {
      const e = m.elements;
      dst[off] = e[0]; dst[off + 1] = e[4]; dst[off + 2] = e[8]; dst[off + 3] = e[12];
      dst[off + 4] = e[1]; dst[off + 5] = e[5]; dst[off + 6] = e[9]; dst[off + 7] = e[13];
      dst[off + 8] = e[2]; dst[off + 9] = e[6]; dst[off + 10] = e[10]; dst[off + 11] = e[14];
    };
    const ident3x4 = (dst: Float32Array, off: number) => {
      dst.fill(0, off, off + 12);
      dst[off] = dst[off + 5] = dst[off + 10] = 1;
    };
    world = {
      parentMatrixBytes: 128,
      beginFrame: () => 1,
      commitFrame: () => {},
      upsertMesh: id => id || nextId++,
      removeMesh: () => {},
      upsertMaterial: id => id || nextId++,
      removeMaterial: () => {},
      upsertPrimitive: (id, _oid, _f, _layers, _m, _mesh, _mat, count) => {
        const pid = id || nextId++;
        const cur = prims.get(pid);
        if (!cur) {
          prims.set(pid, {
            count,
            prevWorld: Array.from({ length: count }, () => new T.Matrix4()),
            hasPrev: new Array(count).fill(false),
            wasMoving: new Array(count).fill(false),
            valid: new Array(count).fill(false),
            localBits: new Uint32Array(count * 16),
            colorBits: new Uint32Array(0),
            hasColor: false,
          });
        } else if (cur.count !== count) {
          const keep = Math.min(cur.count, count);
          const nextLocal = new Uint32Array(count * 16);
          nextLocal.set(cur.localBits.subarray(0, keep * 16));
          cur.localBits = nextLocal;
          while (cur.prevWorld.length < count) cur.prevWorld.push(new T.Matrix4());
          cur.prevWorld.length = count;
          while (cur.hasPrev.length < count) cur.hasPrev.push(false);
          cur.hasPrev.length = count;
          while (cur.wasMoving.length < count) cur.wasMoving.push(false);
          cur.wasMoving.length = count;
          while (cur.valid.length < count) cur.valid.push(false);
          cur.valid.length = count;
          if (cur.hasColor) {
            const nextCol = new Uint32Array(count * 3);
            nextCol.set(cur.colorBits.subarray(0, keep * 3));
            cur.colorBits = nextCol;
          }
          cur.count = count;
        }
        return pid;
      },
      removePrimitive: id => { if (prims.delete(id)) removedPrims++; },
      bindSlots: (id, slots, count) => updates.bindBatch(id, slots, count),
      retainBatch: (id, slots, count, moved) => updates.retainBatch(id, slots, count, moved),
      syncInstanced: (primId, syncFlags, worldMat, localMats, localCols, count, outWords) => {
        syncFlagsSeen.push(syncFlags);
        const p = prims.get(primId);
        if (!p || p.count !== count) return 0xffff_ffff;
        const forceAll = (syncFlags & SYNC_FORCE_ALL) !== 0;
        if (syncFlags & SYNC_RESET_HISTORY) {
          p.hasPrev.fill(false);
          p.wasMoving.fill(false);
          p.valid.fill(false);
        }
        const hasCols = (syncFlags & SYNC_HAS_COLORS) !== 0 && !!localCols;
        if (hasCols && p.colorBits.length !== count * 3) p.colorBits = new Uint32Array(count * 3);
        const localU32 = new Uint32Array(localMats.buffer, localMats.byteOffset, count * 16);
        const colU32 = hasCols ? new Uint32Array(localCols!.buffer, localCols!.byteOffset, count * 3) : null;
        const outF32 = new Float32Array(outWords.buffer, outWords.byteOffset, outWords.length);
        if (p.parent && (syncFlags & SYNC_WORLD_UNCHANGED)) mWorld.copy(p.parent);
        else mWorld.fromArray(worldMat);
        const parentChanged = !p.parent?.equals(mWorld);
        if (parentChanged) (p.parent ??= new T.Matrix4()).copy(mWorld);
        let emitted = 0;
        for (let i = 0; i < count; i++) {
          let localChanged = !p.hasPrev[i];
          for (let k = 0; k < 16; k++) {
            const v = localU32[i * 16 + k];
            if (p.localBits[i * 16 + k] !== v) { p.localBits[i * 16 + k] = v; localChanged = true; }
          }
          let colorChanged = false;
          if (colU32) {
            if (!p.hasColor || !p.hasPrev[i]) colorChanged = true;
            for (let k = 0; k < 3; k++) {
              const v = colU32[i * 3 + k];
              if (p.colorBits[i * 3 + k] !== v) { p.colorBits[i * 3 + k] = v; colorChanged = true; }
            }
          } else if (p.hasColor) colorChanged = true;
          if (!localChanged && !parentChanged) {
            const stopped = p.wasMoving[i];
            if (stopped) p.wasMoving[i] = false;
            if (forceAll || colorChanged || stopped) {
              const off = emitted * WORLD_SYNC_STRIDE;
              outWords[off] = i;
              outWords[off + 1] =
                (p.valid[i] ? DIRTY_VALID : 0) |
                (stopped ? DIRTY_STOPPED : 0) |
                (colorChanged ? DIRTY_COLOR : 0) |
                (forceAll ? DIRTY_TRANSFORM : 0);
              write3x4(outF32, off + 2, p.prevWorld[i]);
              ident3x4(outF32, off + 14);
              emitted++;
            }
            continue;
          }
          mLocal.fromArray(localMats, i * 16);
          mCurr.multiplyMatrices(mWorld, mLocal);
          const det = mCurr.determinant();
          const off = emitted * WORLD_SYNC_STRIDE;
          outWords[off] = i;
          if (Number.isFinite(det) && det !== 0) {
            const moved = p.hasPrev[i] && p.valid[i] && !p.prevWorld[i].equals(mCurr);
            const stopped = !moved && p.wasMoving[i];
            write3x4(outF32, off + 2, mCurr);
            if (moved) {
              mInv.copy(mCurr).invert();
              mDelta.multiplyMatrices(p.prevWorld[i], mInv);
              write3x4(outF32, off + 14, mDelta);
              p.wasMoving[i] = true;
            } else {
              ident3x4(outF32, off + 14);
              p.wasMoving[i] = false;
            }
            outWords[off + 1] =
              DIRTY_VALID | DIRTY_TRANSFORM | (moved ? DIRTY_MOVED : 0) | (stopped ? DIRTY_STOPPED : 0) | (colorChanged ? DIRTY_COLOR : 0);
            p.prevWorld[i].copy(mCurr);
            p.hasPrev[i] = true;
            p.valid[i] = true;
          } else {
            outWords[off + 1] = DIRTY_TRANSFORM | (p.wasMoving[i] ? DIRTY_STOPPED : 0) | (colorChanged ? DIRTY_COLOR : 0);
            p.hasPrev[i] = true;
            p.wasMoving[i] = false;
            p.valid[i] = false;
          }
          emitted++;
        }
        p.hasColor = hasCols;
        return emitted;
      },
    };
  }

  const rays = {
    supportsSections: true,
    supportsSides: true,
    world,
    build() { return updates.build(() => 0); },
    abort() { updates.abort(); },
    begin() {
      updates.begin();
      submitted.length = retained.length = 0;
    },
    add(key, pos, verts, pv, idx, ic, iw, iv, mask, worldMat, sections, deforming) {
      const slot = updates.add(key, bufIds.get(pos)!, verts, pv, idx ? bufIds.get(idx)! : 0, ic, iw, iv, mask, worldMat, sections, deforming);
      submitted.push({ key, pos, verts, idx, ic, slot });
      return slot;
    },
    addRowMajor(key, pos, verts, pv, idx, ic, iw, iv, mask, world3x4, offset, sections, deforming) {
      const slot = updates.addRowMajor(key, bufIds.get(pos)!, verts, pv, idx ? bufIds.get(idx)! : 0, ic, iw, iv, mask, world3x4, offset, sections, deforming);
      submitted.push({ key, pos, verts, idx, ic, slot });
      return slot;
    },
    retain(slot: number) {
      updates.retain(slot);
      retained.push(slot);
    },
    retainRange(ids: Int32Array, start: number, end: number) {
      retained.push(...ids.subarray(start, end));
      return updates.retainRange(ids, start, end);
    },
  } as RayScene;

  const draws = new SceneDraws({
    renderer,
    device,
    rays,
    motion,
    deformations,
    shadows: true,
    traceReflections: true,
    materialGuides: false,
    fixedLights: 3,
    effects: "world",
    bounce: true,
    occlusion: true,
  });
  const params = ViewParams.create();

  function frame(commit = true) {
    const stats = emptyStats();
    const view = draws.collect(scene, camera, {
      stats,
      hits,
      effects,
      particles,
      lights: [],
      params,
      sky: null,
      glass: false,
      air: false,
      origins: false,
      vertexMotion: false,
    });
    hits.layout(1 << 20);
    draws.submit(camera, view);
    if (commit) draws.build();
    return stats;
  }

  return {
    scene, camera, frame, draws, hits, motion, buffers, deletedAttrs,
    submitted, retained, syncFlagsSeen, addedSurfaces,
    get removedPrims() { return removedPrims; },
  };
}

for (const withWorld of [false, true]) {
  const mode = withWorld ? "native world" : "JS fallback";

  test(`pose palette shares static pose geometries across instances and swaps only changed poses (${mode})`, () => {
    const f = makeFixture(withWorld);
    const poses = [makePoseGeometry(1, 0.5), makePoseGeometry(2, 0.7), makePoseGeometry(3, 0.9)];
    const tris = poses.map(g => g.index!.count / 3);
    const mat = new T.MeshStandardMaterial({ color: 0xffffff, roughness: 0.9 });
    const count = 12;
    const mesh = new T.InstancedMesh(poses[0], mat, 20);
    mesh.count = count;
    const m = new T.Matrix4();
    const indices = new Uint8Array(20);
    const color = new T.Color();
    for (let i = 0; i < count; i++) {
      m.makeTranslation(i * 2, 0, 0);
      mesh.setMatrixAt(i, m);
      color.setRGB(i % 2 === 0 ? 0.9 : 0.2, 0.2, i % 2 === 0 ? 0.1 : 0.8);
      mesh.setColorAt(i, color);
      indices[i] = i % 3;
    }
    const palette: HybridPosePalette = { geometries: poses, indices };
    mesh.userData.threeRTPoses = palette;
    f.scene.add(mesh);

    // Frame 1: all 12 instances submit with their assigned pose buffers (only 3 unique buffers!)
    const s1 = f.frame();
    assert.equal(s1.instances, count);
    assert.equal(s1.reusedInstances, 0);
    assert.equal(s1.triangles, 4 * (tris[0] + tris[1] + tris[2]));
    assert.equal(f.submitted.length, count);
    const uniquePosBuffers = new Set(f.submitted.map(s => s.pos));
    assert.equal(uniquePosBuffers.size, 3);
    for (let i = 0; i < count; i++) {
      assert.equal(f.submitted[i].pos, f.buffers.get(poses[i % 3].getAttribute("position")));
      assert.equal(f.submitted[i].verts, poses[i % 3].getAttribute("position").count);
    }
    // Verify per-pose normal/UV hit records differ across poses and carry instance tint!
    const slot0 = f.submitted[0].slot;
    const slot1 = f.submitted[1].slot;
    const slot2 = f.submitted[2].slot;
    assert.notEqual(f.addedSurfaces.get(slot0)![8], f.addedSurfaces.get(slot1)![8], "pose 0 and pose 1 must have distinct HitNormals offsets");
    assert.notEqual(f.addedSurfaces.get(slot1)![8], f.addedSurfaces.get(slot2)![8], "pose 1 and pose 2 must have distinct HitNormals offsets");
    assert.ok(f.addedSurfaces.get(slot0)![0] > 0.8 && f.addedSurfaces.get(slot1)![0] < 0.3, "instanceColor tint must reach surface rows");

    // Frame 2: steady state — 100% retained, 0 re-submissions!
    const s2 = f.frame();
    assert.equal(s2.instances, count);
    assert.equal(s2.reusedInstances, count);
    assert.equal(s2.triangles, 4 * (tris[0] + tris[1] + tris[2]));
    assert.equal(f.submitted.length, 0);
    if (withWorld) {
      assert.ok(f.syncFlagsSeen.every(fl => (fl & SYNC_RAY_BATCH) === 0), "pose palette must never enable SYNC_RAY_BATCH");
    }

    // Frame 3: switch poseIndex ONLY for instances 1 and 7; source instanceMatrix must remain untouched!
    const srcElem3Before = Object.is(mesh.instanceMatrix.array[1 * 16 + 3], -0);
    indices[1] = 2; // was 1
    indices[7] = 0; // was 1
    const s3 = f.frame();
    assert.equal(s3.instances, count);
    assert.equal(s3.reusedInstances, count - 2);
    assert.equal(f.submitted.length, 2);
    assert.equal(f.submitted[0].slot, slot1, "pose switch must reuse the same TLAS slot");
    assert.equal(f.submitted[0].pos, f.buffers.get(poses[2].getAttribute("position")));
    assert.equal(f.submitted[1].pos, f.buffers.get(poses[0].getAttribute("position")));
    assert.equal(s3.triangles, 5 * tris[0] + 2 * tris[1] + 5 * tris[2]);
    assert.equal(Object.is(mesh.instanceMatrix.array[1 * 16 + 3], -0), srcElem3Before, "source instanceMatrix must not be mutated");

    // Frame 4: steady again after switch
    const s4 = f.frame();
    assert.equal(s4.reusedInstances, count);
    assert.equal(f.submitted.length, 0);

    // Frame 5: change color of instance 0 without changing pose or transform
    mesh.setColorAt(0, new T.Color(0.1, 0.9, 0.2));
    mesh.instanceColor!.needsUpdate = true;
    const s5 = f.frame();
    assert.equal(s5.instances, count);
    assert.ok(f.addedSurfaces.get(slot0)![1] > 0.8);

    // Frame 6: shrink count and hide an instance with negative poseIndex
    mesh.count = 6;
    indices[2] = 255; // out-of-range -> hidden
    const s6 = f.frame();
    assert.equal(s6.instances, 5);

    // Frame 7: grow count back and restore hidden instance
    mesh.count = 8;
    indices[2] = 1;
    indices[6] = 0;
    indices[7] = 2;
    const s7 = f.frame();
    assert.equal(s7.instances, 8);

    // Dispose poses and scene cleanly — zero leaks
    f.scene.remove(mesh);
    assert.equal(f.frame().instances, 0);
    if (withWorld) assert.equal(f.removedPrims, 1);
    for (const g of poses) g.dispose();
    assert.ok(f.deletedAttrs.includes(poses[1].getAttribute("position")), "disposing a pose geometry releases its ray-only buffer");
    f.draws.dispose();
  });
}

test("pose palette tracks rigid motion per instance and works on proxy-only meshes and after opaqueCache", () => {
  const f = makeFixture(true);
  const poses = [makePoseGeometry(1, 0.5), makePoseGeometry(2, 0.7)];
  const mat = new T.MeshStandardMaterial({ color: 0xaa4433, roughness: 0.95 });

  // Proxy-only InstancedMesh on an off-camera layer (the typical VAT crowd ray proxy)
  const proxy = new T.InstancedMesh(poses[0], mat, 4);
  proxy.layers.set(7);
  proxy.userData.threeRTTraced = "only";
  const indices = new Int16Array([0, 1, -1, 0]);
  proxy.userData.threeRTPoses = { geometries: poses, indices } satisfies HybridPosePalette;
  const m = new T.Matrix4();
  for (let i = 0; i < 4; i++) {
    m.makeTranslation(i * 3, 0, 0);
    proxy.setMatrixAt(i, m);
  }
  f.scene.add(proxy);

  // Regular opaque InstancedMesh cached in opaqueCache first, then given threeRTPoses later
  const live = new T.InstancedMesh(poses[0], mat, 2);
  live.setMatrixAt(0, m.makeTranslation(0, 0, 5));
  live.setMatrixAt(1, m.makeTranslation(2, 0, 5));
  f.scene.add(live);

  // Frame 1 & 2: proxy has 3 active instances (index 2 is -1 -> hidden), live has 2
  const s1 = f.frame();
  assert.equal(s1.instances, 5);
  const s2 = f.frame();
  assert.equal(s2.reusedInstances, 5);

  // Frame 3: attach threeRTPoses dynamically to `live` (must bypass opaqueCache!)
  const liveIndices = new Uint16Array([0, 1]);
  live.userData.threeRTPoses = { geometries: poses, indices: liveIndices } satisfies HybridPosePalette;
  const s3 = f.frame();
  assert.equal(s3.instances, 5);
  assert.ok(f.submitted.some(s => s.pos === f.buffers.get(poses[1].getAttribute("position"))));

  // Frame 4: move live[0] while keeping its pose -> continuous rigid motion
  live.setMatrixAt(0, m.makeTranslation(1, 0, 5));
  f.frame();
  assert.equal(f.motion.moving, 1);

  // Frame 5: switch live[0]'s pose while standing still -> no rigid motion, clean history reset
  liveIndices[0] = 1;
  f.frame();
  assert.equal(f.motion.moving, 0);

  f.draws.dispose();
});

test("pose palette validates inputs and rejects invalid pose geometries", () => {
  const f = makeFixture(false);
  const valid = makePoseGeometry(1, 0.5);
  const mat = new T.MeshStandardMaterial();
  const mesh = new T.InstancedMesh(valid, mat, 4);
  mesh.count = 3;
  f.scene.add(mesh);

  mesh.userData.threeRTPoses = { geometries: [], indices: new Uint8Array(4) };
  assert.throws(() => f.frame(), /threeRTPoses/);

  mesh.userData.threeRTPoses = { geometries: [valid], indices: new Uint8Array(2) };
  assert.throws(() => f.frame(), /indices length/);

  // Bad pose geometry (out-of-bounds index) is skipped cleanly instead of crashing
  const bad = new T.BufferGeometry();
  bad.setAttribute("position", new T.BufferAttribute(new Float32Array(9), 3));
  bad.setIndex(new T.BufferAttribute(new Uint16Array([0, 1, 99]), 1));
  mesh.userData.threeRTPoses = { geometries: [valid, bad], indices: new Uint8Array(4) };
  const s = f.frame();
  assert.equal(s.instances, 0);
  assert.equal(s.skippedMeshes, 1);

  f.draws.dispose();
});

test("pose palette scales cleanly to 2,000 instances sharing 16 static poses", () => {
  const f = makeFixture(true);
  const poseCount = 16;
  const count = 2000;
  const poses = Array.from({ length: poseCount }, (_, p) => makePoseGeometry(1, 0.5 + p * 0.02));
  const mat = new T.MeshStandardMaterial({ color: 0xffffff, roughness: 0.9 });
  const mesh = new T.InstancedMesh(poses[0], mat, count);
  const indices = new Uint8Array(count);
  const m = new T.Matrix4();
  const c = new T.Color();
  for (let i = 0; i < count; i++) {
    m.makeTranslation((i % 50) * 1.5, 0, Math.floor(i / 50) * 1.5);
    mesh.setMatrixAt(i, m);
    c.setRGB(i & 1 ? 0.85 : 0.15, 0.16, i & 1 ? 0.1 : 0.17);
    mesh.setColorAt(i, c);
    indices[i] = i % poseCount;
  }
  mesh.userData.threeRTPoses = { geometries: poses, indices } satisfies HybridPosePalette;
  f.scene.add(mesh);

  const s1 = f.frame();
  assert.equal(s1.instances, count);
  assert.equal(new Set(f.submitted.map(s => s.pos)).size, poseCount);

  const s2 = f.frame();
  assert.equal(s2.reusedInstances, count);
  assert.equal(f.submitted.length, 0);

  // Switch 400 instances to a new pose -> exactly 400 submitted, 1600 retained
  for (let i = 0; i < 400; i++) indices[i * 5] = (indices[i * 5] + 1) % poseCount;
  const s3 = f.frame();
  assert.equal(s3.instances, count);
  assert.equal(s3.reusedInstances, count - 400);
  assert.equal(f.submitted.length, 400);

  f.draws.dispose();
});
