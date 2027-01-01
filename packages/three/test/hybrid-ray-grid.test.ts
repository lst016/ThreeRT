import assert from "node:assert/strict";
import test from "node:test";
import { planRayGrid, planSampling, rayTracingOptions, type RayTracingOptions } from "../src/hybrid/settings/options.ts";
import { shadersOf } from "./view-program.ts";

test("per-effect grids inherit the profile and reject unsupported scales", () => {
  for (const key of ["shadowRayScale", "aoRayScale", "diffuseRayScale", "reflectionRayScale"] as const) {
    for (const value of [null, 0, 0.25, 0.75, 2, NaN, "1"]) {
      assert.throws(() => rayTracingOptions({ [key]: value }), new RegExp(key));
    }
  }
  const base = rayTracingOptions({ quality: "low", shadowRayScale: 0.5, diffuseSamples: 1, reflectionSamples: 1 });
  assert.deepEqual(planRayGrid(base), { shadow: 2, occlusion: 2, diffuse: 2, reflection: 2, receivers: 2, dispatch: 2, hasHalf: true, mixed: false });
  assert.deepEqual(planRayGrid({ ...base, reflectionRayScale: 1 }),
    { shadow: 2, occlusion: 2, diffuse: 2, reflection: 1, receivers: 1, dispatch: 1, hasHalf: true, mixed: true });
});

test("the shadow rays of a pixel stay its own when a game lowers the common ray scale", () => {
  // Without rays for light there is a single grid, that of the shadows.
  assert.deepEqual(planRayGrid(rayTracingOptions({ quality: "low", rayScale: 0.5 })),
    { shadow: 1, occlusion: 1, diffuse: 1, reflection: 1, receivers: 1, dispatch: 1, hasHalf: false, mixed: false });
  for (const quality of ["medium", "high"] as const) {
    const pixels = { shadow: 1, occlusion: 1, diffuse: 2, reflection: 2, receivers: 2, dispatch: 1, hasHalf: true, mixed: true };
    assert.deepEqual(planRayGrid(rayTracingOptions({ quality })), pixels);
    assert.deepEqual(planRayGrid(rayTracingOptions({ quality, rayScale: 0.5 })), pixels);
    assert.equal(planRayGrid(rayTracingOptions({ quality, shadowRayScale: 0.5 })).shadow, 2);
    // A joint denoiser always has full grids, and its share of these rays is no smaller.
    const { spread } = planSampling(rayTracingOptions({ quality, denoiser: "dlss-rr" })).rays.provided;
    assert.deepEqual(spread, { shadow: 1, occlusion: 1, diffuse: 0.25, reflection: 0.25 });
  }
});

test("finer shadows leave the rays for reflections and diffuse light on their own grid", () => {
  const strides = (options: RayTracingOptions) => {
    const { shadows, "receiver rays": rays, resolve } = shadersOf({
      paths: () => "// secondary lighting", motion: true, grid: planRayGrid(rayTracingOptions(options)),
    });
    assert.doesNotMatch(rays, /const (diffuse|reflection)Stride = 1i/);
    assert.match(resolve, /textureLoad\(raw, q \/ shadowStride[^]*textureLoad\(specularIn, q \/ receiverStride/);
    return [shadows, rays].map(code => code.match(/const stride = (.)i/)![1]);
  };
  assert.deepEqual(strides({ quality: "high" }), ["1", "2"]);
  assert.deepEqual(strides({ quality: "high", globalIllumination: false }), ["1", "2"]);
  assert.deepEqual(strides({ quality: "high", reflections: false }), ["1", "2"]);
  assert.deepEqual(strides({ quality: "high", shadowRayScale: 0.5 }), ["2", "2"]);
});

test("inactive lobes cannot enlarge the dispatch or enable an extra resolve", () => {
  const off = rayTracingOptions({ quality: "low", denoiser: "off", shadowRayScale: 0.5, reflections: false, globalIllumination: false,
    reflectionRayScale: 1, diffuseRayScale: 1 });
  assert.equal(planRayGrid(off).dispatch, 2);
  assert.equal(planRayGrid(off).mixed, false);
  const onlyMirror = { ...off, shadows: false, aoRadius: 0, reflectionSamples: 1 };
  const resolves = (options: typeof onlyMirror) => !!shadersOf({ grid: planRayGrid(options), denoiser: "off" }).resolve;
  assert.equal(resolves(onlyMirror), false);
  assert.equal(resolves({ ...onlyMirror, aoRadius: 1, aoSamples: 1 }), true);
  assert.equal(planRayGrid({ ...onlyMirror, aoSamples: 0, shadowRayScale: 0.5 }).mixed, false);
});

test("the occlusion can be coarser than the shadows, never finer", () => {
  const base = { aoSamples: 4, diffuseSamples: 1, reflectionSamples: 1 };
  assert.equal(planRayGrid(base).occlusion, 1);
  assert.equal(planRayGrid({ ...base, shadowRayScale: 0.5, aoRayScale: 1 }).occlusion, 2);
  // Its own dispatch leaves the one of the other rays uniform, but needs the resolve.
  assert.deepEqual(planRayGrid({ ...base, aoRayScale: 0.5 }),
    { shadow: 1, occlusion: 2, receivers: 1, diffuse: 1, reflection: 1, dispatch: 1, hasHalf: true, mixed: false });
  assert.equal(planRayGrid({ ...base, aoSamples: 0, aoRayScale: 0.5 }).hasHalf, false);
  assert.ok(shadersOf({ grid: planRayGrid({ ...base, aoRayScale: 0.5 }), denoiser: "off" }).resolve);
  // A provider that takes out the noise wants rays of every pixel. The samples of a cell are spread over them.
  const { own, provided } = planSampling({ ...base, denoiser: "dlss-rr", aoRayScale: 0.5 }).rays;
  assert.deepEqual([own.grid.occlusion, provided.grid.occlusion, provided.spread.occlusion], [2, 1, 1 / 4]);
});

test("shadows for every pixel leave the indirect light on its own grid", () => {
  const settings = { aoSamples: 4, diffuseSamples: 1, reflectionSamples: 1, rayScale: 0.5 } as const;
  assert.deepEqual(planRayGrid({ ...settings, shadowRayScale: 1 }),
    { shadow: 1, occlusion: 1, receivers: 2, diffuse: 2, reflection: 2, dispatch: 1, hasHalf: true, mixed: true });
  // An effect that is off must not make the other one finer.
  assert.equal(planRayGrid({ ...settings, reflectionSamples: 0, shadowRayScale: 1 }).reflection, 2);
  const code = (shadowRayScale: 1 | 0.5) => shadersOf({ grid: planRayGrid({ ...settings, shadowRayScale }), occlusion: true, screenProbes: true,
    radianceCache: true, paths: () => "// secondary lighting", motion: true });
  const half = code(0.5), full = code(1), stride = (text: string) => /const stride = (\d)i;/.exec(text)![1];
  // The width of the cells follows the grid of the light, so that the cache holds as many as before.
  for (const name of ["receiver rays", "probes", "radiance cache"]) assert.equal(stride(full[name]), "2", name);
  assert.equal(full["receiver rays"].replace("shadowStride = 1i", "shadowStride = 2i"), half["receiver rays"]);
  assert.equal(stride(full.shadows), "1");
});

test("a coarse occlusion joins the mask in the resolve, and a surface that its grid missed takes what is around it", () => {
  for (const rays of [1, 0.5] as const) {
    const settings = { aoSamples: 4, diffuseSamples: 1, reflectionSamples: 1, shadowRayScale: 1, rayScale: rays } as const;
    const code = (aoRayScale: 1 | 0.5) => shadersOf({ grid: planRayGrid({ ...settings, aoRayScale }), occlusion: true,
      paths: () => "// secondary lighting", motion: true });
    const fine = code(1), coarse = code(0.5);
    assert.match(fine.shadows, /let open = textureLoad\(occlusionIn/);
    assert.doesNotMatch(fine.resolve, /occlusionIn/);
    assert.doesNotMatch(coarse.shadows, /occlusionIn/);
    assert.match(coarse.occlusion, /const stride = 2i;/);
    assert.match(coarse.resolve, /let w = [^;]*otherSurface\(deltaPixel\);[^}]*openness \+= vec2f\(textureLoad\(occlusionIn, tile, 0\)\.r, 1\.0\) \* w;/);
    assert.match(coarse.resolve, /masks\.a = openness\.x \/ openness\.y/);
  }
});

test("the resolve weighs shadows only where the pixels around differ, and only where nothing else is in their taps", () => {
  const settings = { aoSamples: 4, diffuseSamples: 1, reflectionSamples: 1, shadowRayScale: 1, rayScale: 0.5, aoRayScale: 0.5 } as const;
  const skips = (options: object, view: object = {}) => /if \(even\)/.test(shadersOf({ grid: planRayGrid({ ...settings, ...options }),
    occlusion: true, paths: () => "// secondary lighting", motion: true, ...view }).resolve);
  assert.ok(skips({}));
  assert.ok(skips({ aoRayScale: 1 }, { occlusion: false }));
  // The occlusion of every pixel is noise, so its mask is never even.
  assert.ok(!skips({ aoRayScale: 1 }));
  assert.ok(!skips({ shadowRayScale: 0.5 }));
  assert.ok(!skips({ reflectionRayScale: 1 }));
  assert.ok(skips({}, { colored: true }) && !skips({}, { lightSlots: 7 }));
});

test("probes trace a part of their rays in turn, and by default all of them", () => {
  for (const value of [0, 2, 0.75, NaN, "0.5"]) assert.throws(() => rayTracingOptions({ probeRayShare: value } as object), /probeRayShare/);
  for (const value of [0, 2, "0.5"]) assert.throws(() => rayTracingOptions({ radianceRayShare: value } as object), /radianceRayShare/);
  const cells = (radianceTurns?: number) => shadersOf({ paths: () => "// secondary lighting", radianceCache: true, radianceTurns })["radiance cache"];
  assert.equal(cells(), cells(1));
  assert.match(cells(4), /ages\.w, 1280u, 4u/);
  assert.match(cells(4), /shaded\.z, 2048u, 64u/);
  const code = (probeTurns?: 1 | 2 | 4) => shadersOf({ grid: planRayGrid({ rayScale: 0.5, diffuseSamples: 1, reflectionSamples: 1 }),
    paths: () => "// secondary lighting", motion: true, screenProbes: true, radianceCache: true, probeTurns }).probes;
  // With a queue the passes after the first one know the turns too.
  const queued = shadersOf({ paths: () => "// secondary lighting", motion: true, screenProbes: true, radianceCache: true, materialBinning: true, probeTurns: 2 }).probes;
  assert.match(queued, /fn gatherProbes[\s\S]*recallProbe\(probe, lit, lane\);/);
  assert.equal(code(), code(1));
  assert.doesNotMatch(code(), /probeTurn|PROBE_WAITS\b(?! =)/);
  for (const turns of [2, 4] as const) {
    assert.match(code(turns), new RegExp(`select\\(${64 / turns}u, 64u, whole_\\)`));
    assert.match(code(turns), new RegExp(`% ${8 / turns}u == 0u`));
    // A whole ray counts four quarters and a quarter one; the last frame fills up what is missing.
    assert.match(code(turns), /probeGathered\[target_\]\[3\], select\(1u, 4u, whole\)/);
    assert.match(code(turns), /probeRecall\[lane\]\.rgb \* max\(0\.0, 1\.0 - rays\)\) \/ max\(rays, 1\.0\)/);
  }
  assert.doesNotMatch(code(), /1\.0 - rays/);
  // Every direction has its turn within two rounds of the jitter, and never waits for as long as a cell of the cache keeps.
  for (const turns of [2, 4]) for (let texel = 0; texel < 64; texel++) for (let tile = 0; tile < 4; tile++) {
    const x = (texel % 8) ^ (tile % 2), y = (texel >> 3) ^ (tile >> 1), last = [] as number[];
    for (let frame = 0; frame < 64; frame++) {
      const turn = frame + (frame >> 3);
      if (turns === 2 ? ((x ^ y ^ turn) & 1) === 0 : ((x & 1) | ((y & 1) << 1)) === (turn & 3)) last.push(frame);
    }
    assert.ok(last[0] < 8 && last.every((frame, i) => !i || frame - last[i - 1] <= 8));
  }
});

test("uniform overrides compile the same sampling and filter programs as rayScale", () => {
  for (const scale of [0.5, 1] as const) {
    const settings = { diffuseSamples: 1, reflectionSamples: 1 };
    const grid = planRayGrid({ ...settings, rayScale: scale });
    const explicit = planRayGrid({ ...settings, shadowRayScale: scale, diffuseRayScale: scale, reflectionRayScale: scale });
    const code = (grid: typeof explicit) => shadersOf({ grid, paths: () => "// secondary lighting", motion: true, sampling: "adaptive" });
    assert.deepEqual(code(explicit), code(grid));
    assert.equal(code(grid).resolve.match(/for \(var y = -radius/g)?.length, 1);
  }
});

test("the interleaved bounce brings its wide estimate, and nothing else pays for it", () => {
  const settings = { shadowSamples: 1, aoSamples: 1, aoRadius: 1.5, interleavedAO: true, interleavedGI: true,
    denoiser: "temporal" } as const;
  assert.equal(planSampling({ ...settings, diffuseSamples: 0, reflectionSamples: 0 }).interleavedGI, true);
  const code = (interleavedAO: boolean, interleavedGI: boolean) =>
    Object.values(shadersOf({ motion: true, interleavedAO, interleavedGI })).join("");
  for (const entry of ["fn widenRows", "fn widenColumns", "wideIn"]) {
    assert.ok(code(true, true).includes(entry), entry);
    assert.ok(!code(true, false).includes(entry) && !code(false, false).includes(entry), entry);
  }
});
