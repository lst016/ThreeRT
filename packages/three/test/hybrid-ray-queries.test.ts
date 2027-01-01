/// <reference types="@webgpu/types" />
import assert from "node:assert/strict";
import test from "node:test";
import * as T from "three/webgpu";
import { uv } from "three/tsl";
import { LightLists } from "../src/hybrid/tables/lights/light-lists.ts";
import { LightList, maxLights, maxSkies, rowSize } from "../src/hybrid/tables/lights/light-table.ts";
import { candidateBudget } from "../src/hybrid/passes/hits/alpha.ts";
import { BounceMaterials } from "../src/hybrid/tables/bounce.ts";
import { traits } from "../src/hybrid/tables/materials/programs.ts";
import { planRayGrid } from "../src/hybrid/settings/options.ts";
import { ViewParams } from "../src/hybrid/shared/view.ts";
import type { ViewProgram } from "../src/hybrid/shared/program.ts";
import { shadersOf } from "./view-program.ts";

const features = ["cutouts", "layers", "tinted", "decals", "soft"] as const;
type Feature = typeof features[number];

/** The shaders with rays of a scene that has all of this in it. */
function shadersWith(has: readonly Feature[], sharesRadiance: boolean, extra: Partial<ViewProgram> = {}) {
  const hits = new BounceMaterials({ shadowMap: { transmitted: has.includes("tinted") } } as T.WebGPURenderer,
    { limits: { maxSampledTexturesPerShaderStage: 16, maxTextureArrayLayers: 256 } } as GPUDevice,
    () => { throw new Error("unexpected GPU query"); });
  hits.sharesRadiance = sharesRadiance;
  hits.begin(new T.Scene(), new T.PerspectiveCamera(), ViewParams.create(), 0);
  const geometry = new T.PlaneGeometry();
  const add = (material: T.MeshStandardNodeMaterial) => hits.reserve(material, geometry, new T.Mesh(geometry, material));
  add(new T.MeshStandardNodeMaterial());
  if (has.length) {
    const leaves = new T.MeshStandardNodeMaterial({ alphaTest: 0.5 });
    leaves.opacityNode = uv().x;
    add(leaves);
    hits.ask(traits.candidates | traits.solidCandidates);
  }
  if (has.includes("layers")) add(new T.MeshStandardNodeMaterial({ transparent: true, opacity: 0.4 }));
  if (has.includes("layers") || has.includes("soft")) hits.ask(traits.layers);
  if (has.includes("tinted")) hits.ask(traits.tintedShadows);
  if (has.includes("decals")) hits.ask(traits.decals);
  if (has.includes("soft")) hits.ask(traits.particles | traits.soft);
  hits.layout(1 << 20);
  hits.assemble();
  const tinted = has.includes("tinted"), { coverage, paths } = hits;
  const view = { coverage, tinted, colored: tinted, occlusion: true, motion: true };
  const lit = { paths, radianceCache: sharesRadiance };
  return [
    {}, { cutoutPass: true }, lit, { ...lit, materialBinning: true },
    { ...lit, grid: planRayGrid({ rayScale: 0.5 }) },
    ...sharesRadiance ? [{ ...lit, probes: true, lightVolume: true, volumetricFog: true }] : [],
  ].flatMap(options => Object.entries(shadersOf({ ...view, ...options, ...extra }))).filter(([, code]) => code.includes("rayQueryInitialize("));
}

/** The text from the brace at or after `start` to the one that closes it. */
function block(code: string, start: number) {
  const from = code.indexOf("{", start);
  for (let i = from, depth = 0; ; i++) {
    if (code[i] === "{") depth++;
    else if (code[i] === "}" && --depth === 0) return code.slice(from, i + 1);
  }
}

test("no ray query is left before its end", () => {
  let loops = 0, singles = 0;
  for (const has of [[], ...features.map(feature => [feature]), features]) for (const cache of [false, true]) for (const [name, text] of shadersWith(has, cache)) {
    const code = text.replaceAll(/\/\/.*/g, ""), at = `${name} with ${has.join()}`;
    assert.equal(code.split("var<private> rayCandidates").length, 2, `${at}: all rays of an invocation share one budget`);
    for (const { index } of code.matchAll(/rayQueryProceed\(/g)) {
      const line = code.slice(code.lastIndexOf("\n", index) + 1, index).trim();
      if (line.startsWith("while (")) {
        loops++;
        let body = block(code, index);
        assert.doesNotMatch(body, /\breturn\b/, at);
        // A break may only leave a loop inside this one.
        for (let inner; (inner = /\bfor \(/.exec(body.slice(1)));) body = body.replace(block(body, inner.index + 1), "").replace("for (", "each (");
        assert.doesNotMatch(body, /\bbreak\b/, at);
        assert.match(body, /if \(rayBudgetSpent\(\)/, at);
        continue;
      }
      singles++;
      assert.equal(line, "", at);
      // One call ends a query that has nothing to ask: all is opaque, or what is not is left out.
      const flags = [...code.slice(0, index).matchAll(/RayDesc\((\w+)u(?: \| \w+)?,/g)].at(-1)![1];
      assert.ok(Number(flags) & 0x81, `${at}: flags ${flags}`);
    }
    for (const [, head] of code.matchAll(/\b(?:for|while) \((.*)\) \{/g))
      assert.doesNotMatch(head.replaceAll(/\bmin\([\w.]+, ?\d+u\)/g, ""), /atomicLoad|\.(added|skies|count|stride|mediaCount|emitterCount)\b/, `${at}: a loop believes a number in a buffer`);
  }
  assert.ok(loops > 100 && singles > 60, `${loops} loops, ${singles} single calls`);
});

test("what has used up its budget stops at anything that can stop it, and looks at no material", () => {
  assert.deepEqual([true, false].map(candidateBudget), [4096, 16384]);
  for (const candidates of [4096, 16384]) for (const sampling of [false, true, undefined]) {
    const extra = { candidates, counters: sampling === undefined ? undefined : { sampling } };
    for (const [name, code] of shadersWith(features, true, extra)) {
      const spends = block(code, code.indexOf("fn rayBudgetSpent("));
      assert.match(spends, new RegExp(`return rayCandidates > ${candidates}u;`), name);
      // An invocation counts once, with the first candidate that is too many. That needs the counters, in every shader.
      assert.equal(spends.includes(`if (rayCandidates == ${candidates + 1}u) { atomicAdd(&rayCounts[27], 1u); }`), !!sampling, name);
      assert.equal(code.split("var<storage, read_write> rayCounts").length, sampling === undefined ? 1 : 2, name);
    }
  }
  const shaders = Object.fromEntries(shadersWith(features, true)), code = shaders["receiver rays"];
  const spent = [...code.matchAll(/if \(rayBudgetSpent\(\)/g)].map(({ index }) => block(code, index));
  assert.ok(spent.length >= 3);
  for (const text of spent) {
    assert.match(text, /rayQueryConfirmIntersection\(&\w+\);/);
    assert.match(text, /continue;\s*\}$/);
    assert.doesNotMatch(text, /covered|candidateColor|readSurface|textureSample|mapAt/);
  }
  // A surface that is nothing to the ray does not stop it: decals, and from behind what has only a front.
  const kinds = block(code, code.indexOf("fn blocks("));
  assert.match(kinds, /row\.optics\.z < 0\.0/);
  assert.match(kinds, /!acceptsFace\(row,front\)/);
  assert.doesNotMatch(kinds, /mapAt|properties\[/);
});

test("a list has no more lights than a shader reads", () => {
  const lists = new LightLists(), camera = new T.PerspectiveCamera(), row = new Float32Array(rowSize / 4);
  const set = lists.rows.set.bind(lists.rows);
  lists.rows.set = (slot, data) => {
    if (slot === 0) row.set(data as Float32Array);
    set(slot, data);
  };
  lists.begin();
  const lights = Array.from({ length: maxLights + 3 }, (_, i) => new T.PointLight(0xffffff, 1, 1 + i % 3));
  lists.scene.push(...lights, ...Array.from({ length: maxSkies + 2 }, () => new T.HemisphereLight()));
  lists.finishScene(camera);
  const { count, skies, first } = LightList.view(row.buffer);
  assert.deepEqual([count, skies, first], [maxLights, maxSkies, 1 + maxSkies + 2]);
  assert.deepEqual(lists.sceneMissing, [`more than ${maxLights} lights`, `more than ${maxSkies} HemisphereLights`]);
});

test("no query of a decal has a material in it", () => {
  for (const cache of [false, true]) for (const [name, code] of shadersWith(["decals"], cache)) {
    if (!code.includes("fn projected(")) continue;
    const decals = block(code, code.indexOf("fn projected("));
    const query = block(decals, decals.indexOf("while (rayQueryProceed("));
    assert.doesNotMatch(query, /readSurface|decalSurface|mapAt|texture|properties\[/, name);
    assert.match(decals.slice(decals.indexOf(query) + query.length), /decalSurface/, name);
  }
});

test("a pixel blends its four highest decals that are not transparent, whatever order the ray meets them in", () => {
  /** The WGSL of the two loops, as a function of plain numbers. An owner is one number here. */
  const js = (text: string) => text.replaceAll(/\/\/.*/g, "").replaceAll(/\b(\d+)u\b/g, "$1").replaceAll(/\bvar\b/g, "let")
    .replaceAll(/all\((owners\[i\]) == owner\)/g, "$1 === owner").replaceAll("firstTrailingBit(left)", "(31 - Math.clz32(left & -left))");
  const code = Object.fromEntries(shadersWith(["decals"], false))["receiver rays"];
  const decals = block(code, code.indexOf("fn projected("));
  const part = (from: string, to: string) => decals.slice(decals.indexOf(from), decals.indexOf(to));
  const run = new Function("candidates", "transparent", `
    const decalAbove = (a, x, b, y) => a > b || (a === b && x > y);
    const hits = [], orders = [], owners = [], layers = [];
    let count = 0, found = 0;
    for (const { order, owner, distance } of candidates) {
      ${js(part("var place = ", "orders[place] = order;"))}
      orders[place] = order; owners[place] = owner; hits[place] = { distance };
    }
    ${js(part("var left = ", "let hit = hits[top];"))}
      if (transparent.has(owners[top])) continue;
      layers[found++] = [owners[top], hits[top].distance];
    }
    return layers;`) as (candidates: { order: number; owner: number; distance: number }[], transparent: Set<number>) => number[][];
  let seed = 3;
  const random = (n: number) => (seed = seed * 48271 % 0x7fffffff) % n;
  for (let round = 0; round < 3000; round++) {
    const orders = Array.from({ length: 12 }, () => random(4));
    const candidates = Array.from({ length: random(16) }, () => {
      const owner = random(1 + round % 12);
      return { owner, order: orders[owner], distance: random(1000) };
    });
    const transparent = new Set(Array.from({ length: random(4) }, () => random(12)));
    const nearest = new Map<number, number>();
    for (const { owner, distance } of candidates) nearest.set(owner, Math.min(distance, nearest.get(owner) ?? Infinity));
    const expected = [...nearest].sort(([a], [b]) => orders[b] - orders[a] || b - a).slice(0, 6)
      .filter(([owner]) => !transparent.has(owner)).slice(0, 4);
    assert.deepEqual(run(candidates, transparent), expected);
  }
});
