import assert from "node:assert/strict";
import { test } from "node:test";
import * as THREE from "three/webgpu";
import { DepthSeed } from "../src/hybrid/passes/surfaces/depth-seed.ts";
import { rayTracingOptions } from "../src/hybrid/settings/options.ts";

test("one draw with a callback keeps the depth of the G-buffer out of the camera pass, unless the application vouches for it", () => {
  const depth = new THREE.DepthTexture(4, 4), scene = new THREE.Scene();
  const mesh = new THREE.Mesh(), material = new THREE.MeshStandardMaterial();
  for (const trusted of [false, true]) {
    const seed = new DepthSeed(false, trusted);
    seed.begin(scene);
    seed.add(mesh, material, true, () => false);
    assert.equal(seed.of(depth), seed.mesh);
    mesh.onBeforeRender = () => {};
    seed.add(mesh, material, true, () => false);
    assert.equal(seed.of(depth), trusted ? seed.mesh : undefined);
    mesh.onBeforeRender = THREE.Object3D.prototype.onBeforeRender;
    seed.begin(scene);
    seed.add(mesh, material, true, () => true);
    assert.equal(!!seed.of(depth), trusted);
    seed.dispose();
  }
  assert.throws(() => rayTracingOptions({ trustDepth: 1 } as object), /trustDepth/);
});
