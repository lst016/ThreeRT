/// <reference types="@webgpu/types" />
import assert from "node:assert/strict";
import test from "node:test";
import { RenderGraph } from "../src/hybrid/graph/graph.ts";
import { Shader } from "../src/hybrid/graph/shader.ts";
import { areaOf, countedWGSL, firstLevel, gridOf, nextTiles, TileMemory, tilesOf, type Tile } from "../src/hybrid/graph/tiles.ts";

Object.assign(globalThis, {
  GPUTextureUsage: { COPY_SRC: 1, COPY_DST: 2, TEXTURE_BINDING: 4, STORAGE_BINDING: 8, RENDER_ATTACHMENT: 16 },
  GPUBufferUsage: { COPY_DST: 8, UNIFORM: 64 },
  GPUShaderStage: { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 },
});

const sizes = [[160, 90], [139, 79], [320, 200], [7, 90], [1, 1], [43, 1], [3, 5]] as const;

function covers(tiles: Tile[], x: number, y: number) {
  const hits = new Uint8Array(x * y);
  for (const tile of tiles) {
    const { left, top, right, bottom } = areaOf(tile, x, y);
    assert.ok(right > left && bottom > top, "no tile is empty");
    for (let v = top; v < bottom; v++) for (let u = left; u < right; u++) hits[v * x + u]++;
  }
  assert.ok(hits.every(count => count === 1), `${x}x${y}: every workgroup is in one tile`);
}

test("the tiles of every grid cover the dispatch once", () => {
  for (const [x, y] of sizes) for (let level = 0; level <= 9; level++) covers(tilesOf(level, x, y), x, y);
  assert.deepEqual(gridOf(6, 160, 90), { columns: 8, rows: 8 });
});

test("so do the tiles after any times", () => {
  let seed = 7;
  const random = () => (seed = seed * 48271 % 0x7fffffff) / 0x7fffffff;
  for (const [x, y] of sizes) {
    let tiles = tilesOf(firstLevel(x, y), x, y);
    const memory = new TileMemory();
    for (let frame = 0; frame < 200; frame++) {
      const busy = random();
      memory.recording = frame;
      tiles = nextTiles(tiles, x, y, tiles.map(() => random() < busy * 0.3 ? random() * 80 : random() * 3), 256, memory);
      covers(tiles, x, y);
      const levels = tiles.map(({ level }) => level);
      assert.ok(tiles.length <= 256 + 1);
      if (tiles.length < 200) assert.ok(Math.max(...levels) - Math.min(...levels) <= 3);
    }
  }
});

/** The times of all tiles, when the workgroup at `u`, `v` takes `cost`. */
const run = (tiles: Tile[], x: number, y: number, cost: (u: number, v: number) => number) => tiles.map(tile => {
  const { left, top, right, bottom } = areaOf(tile, x, y);
  let time = 0;
  for (let v = top; v < bottom; v++) for (let u = left; u < right; u++) time += cost(u, v);
  return time;
});

test("an ordinary step goes from small tiles to a whole one, and stays there", () => {
  const [x, y] = [160, 90], counts: number[] = [];
  let tiles = tilesOf(firstLevel(x, y), x, y);
  for (let frame = 0; frame < 9; frame++) {
    counts.push(tiles.length);
    tiles = nextTiles(tiles, x, y, run(tiles, x, y, () => 6 / (x * y)));
  }
  assert.deepEqual(counts, [64, 32, 16, 8, 4, 2, 1, 1, 1]);
});

test("a step that gets long is cut where it is long, until no tile takes over 8 ms", () => {
  const [x, y] = [160, 90];
  // All of the extra time is in one corner, as where a camera looks along water.
  const cost = (u: number, v: number) => (u < 20 && v > 78 ? 60 / 220 : 3 / (x * y));
  const longest: number[] = [];
  let tiles = tilesOf(0, x, y);
  const memory = new TileMemory();
  for (; memory.recording < 60; memory.recording++) {
    const times = run(tiles, x, y, cost);
    longest.push(Math.max(...times));
    tiles = nextTiles(tiles, x, y, times, 256, memory);
  }
  assert.ok(longest[0] > 60);
  // Two parts that take a little too long together are tried once as one.
  assert.ok(longest.slice(4).every(time => time <= 12), longest.map(time => time.toFixed(1)).join());
  assert.ok(longest.slice(4).filter(time => time > 8).length <= 6, longest.map(time => time.toFixed(1)).join());
  assert.equal(tiles, nextTiles(tiles, x, y, run(tiles, x, y, cost), 256, memory), "it does not swing");
  assert.ok(tiles.length < 160, `${tiles.length} tiles`);
  // The first frames of a view begin with small tiles, those of a scene with smaller ones.
  assert.deepEqual([false, true].map(start => tilesOf(firstLevel(x, y, start), x, y).length), [64, 256]);
  assert.ok(Math.max(...run(tilesOf(firstLevel(x, y, true), x, y), x, y, cost)) < 17);
});

/** The number of tiles and the longest one of every frame, when a tile takes `time`. */
function follow(x: number, y: number, frames: number, time: (area: ReturnType<typeof areaOf>, frame: number) => number) {
  let tiles = tilesOf(firstLevel(x, y, true), x, y);
  const memory = new TileMemory(), counts: number[] = [], longest: number[] = [];
  for (; memory.recording < frames; memory.recording++) {
    const times = tiles.map(tile => time(areaOf(tile, x, y), memory.recording));
    counts.push(tiles.length);
    longest.push(Math.max(...times));
    tiles = nextTiles(tiles, x, y, times, 256, memory);
  }
  return { counts, longest };
}
const share = ({ left, right, top, bottom }: ReturnType<typeof areaOf>, x: number, y: number) => (right - left) * (bottom - top) / (x * y);

test("a tile that stays as long however small it is does not keep the grid small", () => {
  const [x, y] = [160, 90];
  // One bundle of rays takes 12 ms, wherever the edges of its tile are.
  const { counts, longest } = follow(x, y, 120, area => 2 * share(area, x, y) + 0.05 +
    (area.left <= 33 && area.right > 33 && area.top <= 41 && area.bottom > 41 ? 12 : 0));
  assert.ok(counts.slice(20).every(count => count >= 8), "a long step keeps eight tiles");
  const usual = counts.slice(40).toSorted((a, b) => a - b)[40];
  assert.ok(usual <= 16, counts.join());
  assert.ok(longest.every(time => time < 15));
});

test("a cut is not blamed for a view that takes longer in the next frame", () => {
  const [x, y] = [160, 90];
  // Eight tiles of 7.5 ms get a little too long and are cut. In the next frame everything takes twice as long, so that
  // each half takes what the whole did, and it goes on to 100 ms for an eighth.
  const total = (frame: number) => frame < 20 ? 60 : frame === 20 ? 70 : Math.min(800, 150 * 1.2 ** (frame - 21));
  const { counts, longest } = follow(x, y, 60, (area, frame) => share(area, x, y) * total(frame));
  assert.deepEqual(counts.slice(19, 23), [8, 8, 16, 32]);
  assert.ok(Math.max(...longest) < 12, longest.map(time => time.toFixed(1)).join());
  assert.ok(longest.slice(34).every(time => time <= 8), longest.map(time => time.toFixed(1)).join());
});

test("a tile that no cut helped is cut again once it takes longer", () => {
  const tile = { level: 3, column: 1, row: 0 }, memory = new TileMemory();
  memory.keepWhole(tile, 12);
  assert.deepEqual([5, 12, 15, 15.1, 100].map(time => memory.staysWhole(tile, time)), [true, true, true, false, false]);
  memory.recording = 64;
  assert.equal(memory.staysWhole(tile, 12), false, "nor does it last for ever");
  // Of twice the work in the parts nothing follows about the cut, of the same work it does.
  for (const [parts, whole] of [[[11, 13], false], [[11, 2], true]] as const) {
    const memory = new TileMemory(), all = tilesOf(3, 160, 90), times = all.map(() => 1);
    times[0] = 12;
    const cut = nextTiles(all, 160, 90, times, 256, memory);
    assert.equal(cut.length, 9);
    const next = nextTiles(cut, 160, 90, cut.map(({ level }, i) => level === 4 ? parts[i] : 1), 256, memory);
    assert.equal(next.some(({ level, column, row }) => level === 3 && !column && !row), whole, `${parts}`);
  }
});

test("tiles with a large cost of their own become fewer, as long as each is short", () => {
  const [x, y] = [160, 90];
  // Together 40 ms, and 3 ms more for every tile: 64 of them would take 232 ms.
  const { counts, longest } = follow(x, y, 120, area => 40 * share(area, x, y) + 3);
  const last = counts.at(-1)!;
  assert.ok(last >= 8 && last <= 16, counts.join());
  assert.ok(longest.slice(60).filter(time => time > 8).length <= 12, longest.map(time => time.toFixed(1)).join());
});

test("a step that takes longer than one tile may has at least eight of them", () => {
  const { counts } = follow(160, 90, 60, area => 9 * share(area, 160, 90));
  assert.equal(counts.at(-1), 8);
  assert.equal(follow(160, 90, 60, area => 6 * share(area, 160, 90)).counts.at(-1), 1);
  assert.equal(firstLevel(20, 12, false, 26), 5, "a tile of the fog has all layers");
  assert.equal(tilesOf(firstLevel(3, 2, true, 1000), 3, 2).length <= 6, true);
});

const traced = /* wgsl */ `
@group(0) var scene: acceleration_structure;
@group(0) var light: texture_storage_2d<rgba16float, write>;
fn ray() { var query: ray_query; rayQueryInitialize(&query, scene, RayDesc()); }
@compute @workgroup_size(8, 4)
fn trace(@builtin(global_invocation_id) id: vec3u, @builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  ray();
  textureStore(light, id.xy, vec4f(0));
}
@compute @workgroup_size(8, 8)
fn filter_(@builtin(global_invocation_id) id: vec3u) { textureStore(light, id.xy, vec4f(0)); }
`;

test("only entry points with rays get the start of their tile, and only where they are cut", () => {
  const plain = new Shader("plain", traced);
  assert.equal(plain.kernel("trace").tile, -1);
  assert.ok(!plain.code.includes("InTile"));
  const { code, ...shader } = new Shader("tiled", traced, true), tiled = new Shader("tiled", traced, true);
  assert.ok(shader);
  assert.match(code, /@builtin\(global_invocation_id\) idInTile: vec3u, @builtin\(workgroup_id\) groupInTile: vec3u/);
  assert.match(code, /let id = idInTile \+ rayTileStart\.xyz \* vec3u\(8u, 4u, 1u\);/);
  assert.match(code, /let group = groupInTile \+ rayTileStart\.xyz;/);
  assert.equal(tiled.kernel("filter_").tile, -1);
  const { bindings, tile } = tiled.kernel("trace");
  assert.deepEqual(bindings[tile].layout, { buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: 16 } });
  assert.throws(() => new Shader("count", traced.replace("local_invocation_index) lane: u32", "num_workgroups) lane: vec3u"), true), /num_workgroups/);
});

/** The text that the GPU compiles, run here for so many invocations. */
function cutCounted(size: number[], cuts: number[], invocations: number) {
  const code = countedWGSL.replace(/@group[^\n]*\n|@compute[^\n]*\n/g, "").replace(/fn (\w+)\(.*\) \{/, "function $1(id) {")
    .replace(/\blet\b/g, "const").replace(/\b(\d+)u\b/g, "$1").replace(/= (groups [^;]*);/g, "= u32($1);");
  assert.doesNotMatch(code.replaceAll("u32(", ""), /@|\bfn\b|\bvar\b|u32|: /, "a word that this does not translate");
  assert.equal(code.split("/").length, code.split("u32(").length, "a division that is not rounded");
  const parts: number[] = [];
  const run = new Function("size", "cuts", "parts", "u32", code + "return cutCounted;")(size, cuts, parts, (v: number) => {
    assert.ok(v < 2 ** 32, "past the end of a u32");
    return Math.floor(v);
  });
  for (let x = 0; x < invocations; x++) run({ x });
  return parts;
}

function fixture(fixed?: [number, number]) {
  const written = new Map<number, number[]>(), passes: { tile?: number[]; start: number[]; size: number[]; label?: string; group?: any; indirect?: [any, number] }[] = [];
  const answers: number[] = [];
  let starts = 0;
  const device = {
    limits: { minUniformBufferOffsetAlignment: 256 },
    rayTiles: { fixed, take: () => [starts, ...answers.splice(0)] },
    queue: { submit() {}, writeBuffer: (buffer: any, offset: number, data: Uint32Array) => {
      if (buffer.label === "ThreeRT tiles") written.set(offset, [...data]);
      else buffer.words = [...data];
    } },
    createCommandEncoder: () => encoder,
    createBuffer: (descriptor: object) => ({ ...descriptor, destroy() {} }),
    createBindGroupLayout: () => ({}), createPipelineLayout: () => ({}), createShaderModule: () => ({}),
    createComputePipeline: () => ({}), createBindGroup: ({ entries }: { entries: unknown[] }) => ({ entries }),
  } as unknown as GPUDevice;
  const encoder = {
    finish: () => ({}),
    beginComputePass({ tile, label }: { tile?: number[]; label?: string }) {
      const pass: typeof passes[number] = { tile, label, start: [], size: [] };
      passes.push(pass);
      return { setPipeline() {}, end() {}, dispatchWorkgroups: (...size: number[]) => { pass.size = size; },
        dispatchWorkgroupsIndirect: (buffer: any, offset: number) => { pass.indirect = [buffer, offset]; },
        setBindGroup: (_: number, group: unknown, offsets?: number[]) => { pass.group = group; pass.start = offsets && written.get(offsets[0]) || offsets || []; } };
    },
  } as unknown as GPUCommandEncoder;
  const graph = new RenderGraph(device), kernel = new Shader("tiled", traced, true).kernel("trace");
  const light = { createView: () => ({}) } as unknown as GPUTexture, scene = {} as GPUBindingResource;
  /** Records a frame, and says what the GPU took for each of its tiles. */
  const frame = (time: (count: number) => number, cut = false, steps = 1, size?: GPUBuffer) => {
    passes.length = 0;
    graph.beginRecording(1, cut);
    graph.setPicture(1280, 720);
    for (let i = 0; i < steps; i++) {
      const resources = { scene, light: graph.import("light", light) };
      if (size) graph.addDispatchIndirect(kernel, resources, graph.import("size", size), 16);
      else graph.addDispatch(kernel, resources, 160, 90);
    }
    graph.endRecordingAndExecute();
    const tiles = passes.filter(({ tile }) => tile);
    for (const { tile } of tiles) answers.push(tile![0], tile![1], time(tiles.length));
    return tiles.length;
  };
  return { frame, passes, restart: () => { starts++; } };
}

test("the graph runs a dispatch with rays in as many passes as the last frame asks for", () => {
  const { frame, passes, restart } = fixture(), quick = (count: number) => 5 / count;
  assert.equal(frame(quick), 256, "nothing is known yet");
  assert.equal(passes.reduce((sum, { size }) => sum + size[0] * size[1], 0), 160 * 90);
  assert.deepEqual([1, 2].map(() => frame(quick)), [128, 64]);
  assert.deepEqual(passes[9].tile!.slice(1), [9, 64, 160, 88, 160, 88]);
  assert.deepEqual(passes[9].start, [20, 11, 0, 0]);
  assert.deepEqual([1, 2, 3, 4, 5, 6, 7].map(() => frame(quick)), [32, 16, 8, 4, 2, 1, 1]);
  frame(() => 20);
  assert.equal(frame(() => 5), 8, "20 ms are cut, and a long step has eight tiles");
  assert.equal(frame(() => 5), 8);
  restart();
  assert.equal(frame(quick), 256, "after an interruption");
  for (let i = 0; i < 10; i++) frame(quick);
  assert.equal(frame(quick, true), 64, "after a camera cut");
  assert.equal(frame(quick, true), 32, "a camera that keeps moving fast begins anew only once");
});

test("a fixed grid stays", () => {
  const { frame, passes } = fixture([8, 4]);
  for (let i = 0; i < 3; i++) assert.equal(frame(() => 50), 32);
  assert.deepEqual(passes[31].tile!.slice(1), [31, 32, 1120, 536, 160, 184]);
});

test("many steps share the command buffers that there are", () => {
  const { frame, passes } = fixture();
  assert.ok(frame(() => 50, false, 12) <= 1024 + 12);
  assert.equal(new Set(passes.map(({ tile }) => tile![0])).size, 12, "each has tiles of its own");
  for (let i = 0; i < 12; i++) assert.ok(frame(() => 50, false, 12) <= 1536 + 12);
});

test("a dispatch whose size only the GPU knows is cut into shares of it", () => {
  const { frame, passes } = fixture(), size = { label: "size" } as unknown as GPUBuffer, quick = () => 1;
  assert.equal(frame(quick, false, 1, size), 32, "nothing is known yet");
  const [cut, ...tiles] = passes, { cuts, parts } = Object.fromEntries(cut.group.entries.map(({ resource }: any) => [resource.buffer?.label === "ThreeRT cuts" ? "cuts" : resource.buffer?.label === "ThreeRT parts" ? "parts" : "size", resource.buffer]));
  assert.equal(cut.label, "ThreeRT parts");
  assert.equal(cut.tile, undefined, "it has no rays");
  assert.deepEqual(cuts.words.slice(0, 4), [32, 4, 64, 0]);
  // What the shader makes of the edges: every group is in one part, whatever their number is.
  for (const groups of [0, 1, 5, 31, 255, 256, 257, 700, 65535]) {
    const blocks = cutCounted([9, 9, 9, 9, groups, 3, 2], cuts.words, 33);
    let next = 0;
    for (let i = 0; i < 32; i++) {
      const [left, y, z, , width, height, depth] = blocks.slice(64 * i);
      assert.deepEqual([left, y, z, height, depth], [next, 0, 0, 3, 2], `part ${i} of ${groups}`);
      next += width;
    }
    assert.equal(next, groups);
    assert.equal(blocks.length, 31 * 64 + 7, "nothing after the last one");
  }
  tiles.forEach((pass, i) => {
    assert.deepEqual(pass.start, [256 * i], "the block of its part");
    assert.deepEqual(pass.indirect, [parts, 256 * i + 16]);
    assert.deepEqual(pass.tile!.slice(1), [i, 32, 8 * i, 0, 8, 1]);
  });
  for (let i = 0; i < 8; i++) frame(quick, false, 1, size);
  assert.equal(frame(quick, false, 1, size), 1);
  assert.equal(passes.length, 1, "as a whole it needs nothing else");
  assert.deepEqual(passes[0].indirect, [size, 16]);
  assert.deepEqual(passes[0].start, [0, 0, 0, 0]);
  frame(() => 12, false, 1, size);
  assert.equal(frame(() => 1, false, 1, size), 8, "a long one is cut");
});
