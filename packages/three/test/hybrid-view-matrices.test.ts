import assert from "node:assert/strict";
import test from "node:test";
import * as T from "three/webgpu";
import { VisibilityPass } from "../src/hybrid/pass.ts";

test("the lit draw leaves the matrices that the rays were given, a compile brings its own", () => {
  const shade = (VisibilityPass.prototype as unknown as { shade(...args: unknown[]): void }).shade;
  const scene = new T.Scene(), box = new T.Mesh(), seen: number[] = [];
  scene.add(box);
  scene.updateMatrixWorld();
  const renderer = { contextNode: 1, shadowMap: { enabled: true }, getRenderTarget: () => null, getMRT: () => null };
  const pass = {
    renderer, meshes: { batched: false, spare: {} }, features: { parts: {} }, lighting: { state: {} },
    context: () => 2, depthSeed: () => undefined,
    // What Three does as it starts a draw.
    drawScene() {
      if (scene.matrixWorldAutoUpdate) scene.updateMatrixWorld();
      seen.push(box.matrixWorld.elements[12]);
      if (box.position.x === 3) throw new Error("no draw");
    },
  };
  const view = { stats: {}, variant: {}, on: {}, collect: undefined as unknown };
  box.position.x = 1;
  shade.call(pass, scene, null, view);
  view.collect = [];
  shade.call(pass, scene, null, view);
  view.collect = undefined;
  assert.deepEqual(seen, [0, 1]);
  box.position.x = 3;
  assert.throws(() => shade.call(pass, scene, null, view), /no draw/);
  assert.equal(scene.matrixWorldAutoUpdate, true);
  assert.equal(renderer.contextNode, 1);
});
