import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import test from "node:test";
import * as T from "three/webgpu";
import * as TSL from "three/tsl";
import { buildSteps, ShaderSteps, type Builder, type Nodes, type RenderObject } from "../src/shader-steps.ts";

// (The types of three.js do not have all of these.)
const { Fn, If, Loop, float, positionLocal, normalLocal, texture, uniform, uv, vec3 } = TSL as any;

function material(k: number) {
  const wave = Fn(([p]: [any]) => {
    const sum = float(0).toVar();
    Loop(3, ({ i }: { i: any }) => { sum.addAssign(p.x.mul(float(i).add(k)).sin()); });
    If(sum.greaterThan(1), () => { sum.assign(1); });
    return sum;
  });
  const m = new T.MeshStandardNodeMaterial();
  const map = texture(new T.DataTexture(new Uint8Array(4), 1, 1), uv());
  Object.assign(m, {
    colorNode: map.rgb.mul(uniform(new T.Color(k, 1, 1))),
    roughnessNode: wave(uv()),
    positionNode: positionLocal.add(normalLocal.mul(wave(positionLocal))),
    emissiveNode: vec3(wave(positionLocal).mul(k)),
  });
  return m;
}

function setup() {
  const target = new T.RenderTarget(1, 1);
  const renderer = new T.WebGPURenderer({ canvas: { width: 1, height: 1, style: {} } as HTMLCanvasElement });
  Object.assign(renderer, {
    getRenderTarget: () => target, getMRT: () => null, shadowMap: { enabled: true, type: T.PCFShadowMap },
    hasFeature: () => false, hasCompatibility: () => false, _bindings: { getSharedBindGroup: (group: unknown) => group },
  });
  return (m: T.Material) => {
    const builder = new T.WGSLNodeBuilder(new T.Mesh(new T.PlaneGeometry(), m), renderer) as unknown as Builder & {
      build(): void; vertexShader: string; fragmentShader: string; updateNodes: unknown[] };
    const lights = new T.LightsNode().setLights([new T.DirectionalLight(), new T.PointLight()]);
    return Object.assign(builder, { camera: new T.PerspectiveCamera(), scene: new T.Scene(), lightsNode: lights });
  };
}

test("shaders built in steps are those that Three builds, also with others built in between", () => {
  const make = setup();
  const whole = [1, 2, 3].map(k => {
    const builder = make(material(k));
    builder.build();
    return builder;
  });
  const parts = [1, 2, 3].map(k => make(material(k)));
  const open = parts.map(buildSteps);
  let steps = 0;
  for (let left = open.length; left;) {
    left = 0;
    for (const work of open) if (!work.next().done) { left++; steps++; }
    make(material(4)).build();
  }
  // (Each of these bodies has more statements than there are shaders and stages.)
  assert.ok(steps >= 3 * 40, String(steps));
  for (const [i, builder] of parts.entries()) {
    assert.ok(whole[i].fragmentShader.length > 5000);
    assert.equal(builder.fragmentShader, whole[i].fragmentShader);
    assert.equal(builder.vertexShader, whole[i].vertexShader);
    assert.equal(builder.updateNodes.length, whole[i].updateNodes.length);
  }
});

function nodes(objectSpecific = false) {
  const make = setup(), data = new WeakMap<object, { nodeBuilderState?: any }>();
  let made = 0;
  const all: Nodes & { made: number } = {
    get made() { return made; },
    get: o => { let d = data.get(o); if (!d) data.set(o, d = {}); return d; },
    nodeBuilderCache: new Map(),
    getForRenderCacheKey: o => o.initialCacheKey,
    _createNodeBuilder: (_, m) => { made++; return Object.assign(make(m), { objectSpecific }); },
    _createNodeBuilderState: b => ({ usedTimes: 0, text: (b as unknown as { fragmentShader: string }).fragmentShader }) as { usedTimes: number },
  };
  return all;
}

test("a draw finds what the steps have built", () => {
  for (const own of [false, true]) {
    const all = nodes(own), steps = new ShaderSteps(() => all), object: RenderObject = { initialCacheKey: 7, material: material(1), version: 0 };
    let calls = 1;
    assert.equal(steps.advance(object, 0), false);
    assert.equal(all.made, 0);
    while (!steps.advance(object, 1e-9)) calls++;
    assert.ok(calls >= 6, String(calls));
    assert.equal(all.made, 1);
    const state = own ? all.get(object).nodeBuilderState : all.nodeBuilderCache.get(7);
    assert.equal(state!.usedTimes, own ? 1 : 0);
    assert.ok(steps.advance(object, 1e-9));
    assert.equal(all.made, 1);
  }
});

test("an edit starts again, enough time does all, and a failure is left to the draw", () => {
  const all = nodes(), steps = new ShaderSteps(() => all), object: RenderObject = { initialCacheKey: 1, material: material(1), version: 0 };
  assert.equal(steps.advance(object, 1e-9), false);
  object.initialCacheKey = 2;
  assert.equal(steps.advance(object, 1e-9), false);
  assert.equal(all.made, 2);
  object.material.needsUpdate = true;
  assert.equal(steps.advance(object, Infinity), true);
  assert.equal(all.made, 3);
  assert.ok(all.nodeBuilderCache.has(2) && !all.nodeBuilderCache.has(1));
  all._createNodeBuilder = () => { throw new Error("no"); };
  assert.equal(steps.advance({ ...object, initialCacheKey: 3 }, 1e-9), true);
  assert.ok(!all.nodeBuilderCache.has(3));
});

// `buildSteps` repeats this method. When it changes, look at both.
test("Three builds as it did", () => {
  const file = createRequire(import.meta.url).resolve("three/src/nodes/core/NodeBuilder.js");
  const text = readFileSync(file, "utf8");
  const build = /\n\tbuild\(\) \{\n([^]*?)\n\t\}\n/.exec(text)![1].replace(/\/\/.*/g, "").replace(/\s+/g, "");
  assert.equal(build, "this.prebuild();for(constbuildStageofdefaultBuildStages){this.setBuildStage(buildStage);" +
    "if(this.context.position&&this.context.position.isNode){this.flowNodeFromShaderStage('vertex',this.context.position);}" +
    "conststages=buildStage==='analyze'?_analyzeShaderStages:shaderStages;for(constshaderStageofstages){this.setShaderStage(shaderStage);" +
    "constflowNodes=this.flowNodes[shaderStage];for(constnodeofflowNodes){if(buildStage==='generate'){this.flowNode(node);}" +
    "else{node.build(this);}}}}this.setBuildStage(null);this.setShaderStage(null);this.buildCode();this.buildUpdateNodes();returnthis;");
  assert.match(text, /const _analyzeShaderStages = \[ 'fragment', 'vertex', 'compute' \];/);
});
