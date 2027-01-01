import assert from "node:assert/strict";
import test, { type TestContext } from "node:test";
import * as T from "three/webgpu";
import { RayUpdates, RAY_REBOUND, RAY_STRIDE } from "../../../webgpu/js/ray-updates.ts";
import { checkWGSL, confirmBuild, LOST, ShapeChecks, shapeVerdict, type CheckedShape, type CheckPlace } from "../src/hybrid/scene/shape-check.ts";

type Vec = { x: number; y: number; z: number };
const vec = (x: number, y: number, z: number): Vec => ({ x, y, z });

// The text that the GPU compiles, run here: it has only scalars, so few words differ from TypeScript.
function program() {
  const code = checkWGSL
    .replace(/struct Check[^\n]*\n|@group[^\n]*\n/g, "")
    .replace(/fn (\w+)\(([^)]*)\) -> [\w<>]+/g, (_, name: string, args: string) => `function ${name}(${args.replace(/: \w+/g, "")})`)
    .replace(/bitcast<u32>/g, "bits").replace(/\blet\b/g, "const").replace(/\b(0x[\da-f]+|\d+)u\b/g, "$1")
    .replace(/>>/g, ">>>").replace(/&checks\[at\]\.(\w+)/g, 'checks, at, "$1"');
  assert.doesNotMatch(code, /[<@]\w+[,>]|\bvar\b|\bfn\b/, "a word that this does not translate");
  const cell = new DataView(new ArrayBuffer(4));
  const fields = { lost: 0, key: 1, spread: 2 };
  type Field = keyof typeof fields;
  const run = new Function("checks", "bits", "vec3f", "f32", "select", "atomicAdd", "atomicMax", "atomicLoad", "atomicStore", code + "return checkedCorner;");
  return (words: Uint32Array) => {
    const change = (put: (old: number, v: number) => number) => (all: Uint32Array, at: number, field: Field, v: number) => {
      const i = at * 4 + fields[field], old = all[i];
      all[i] = put(old, v >>> 0);
      return old;
    };
    return run(words, (v: number) => (cell.setFloat32(0, v), cell.getUint32(0)), vec, Number, <V>(a: V, b: V, which: boolean) => which ? b : a,
      change((a, b) => a + b), change(Math.max), change(a => a), change((_, b) => b)) as (at: number, id: number, p: Vec, before: Vec) => Vec;
  };
}
const compiled = program();

/** What becomes of corners, and the verdict on them. */
function check(corners: Vec[], before = corners.map((_, i) => vec(i, 1, 1)), at = 3) {
  const words = new Uint32Array(20), corner = compiled(words);
  const out = corners.map((p, i) => corner(at, i, p, before[i]));
  assert.ok(out.every(p => [p.x, p.y, p.z].every(v => Math.abs(v) <= 1.001e18)), "all that is built from is finite");
  return { out, lost: words[at * 4], verdict: shapeVerdict(words, at * 4, corners.length) };
}
const grid = (n: number) => Array.from({ length: n }, (_, i) => vec(i % 10, Math.floor(i / 10), 0));

test("a corner that is no number is moved to a line, where its triangle has no area", () => {
  const flag = grid(8);
  assert.deepEqual(check(flag), { out: flag, lost: 0, verdict: null });
  for (const bad of [NaN, Infinity, -Infinity, 1.1e18, -3e30]) for (const axis of ["x", "y", "z"] as const) {
    const { out, lost, verdict } = check(flag.map(p => ({ ...p, [axis]: bad })));
    assert.deepEqual([lost, verdict], [8, "deformed-not-finite"], `${axis} ${bad}`);
    assert.ok(out.every(p => p.y === LOST && p.z === LOST));
    assert.equal(new Set(out.map(p => p.x)).size, 8, "not all in one point");
  }
  assert.equal(Math.fround(LOST), LOST);
  // Its input may be as bad.
  assert.equal(new Set(check(grid(8).map(() => vec(NaN, NaN, NaN)), grid(8).map(() => vec(NaN, 0, 0))).out.map(p => p.x)).size, 8);
  // A flag in any plane of its object keeps its width on the line.
  for (const flat of [vec(0, 1, 1), vec(1, 0, 1), vec(1, 1, 0)])
    assert.equal(new Set(check(grid(8).map(() => vec(NaN, 0, 0)), grid(8).map((_, i) => vec(flat.x * i, flat.y * i, flat.z * i))).out.map(p => p.x)).size, 8);
  assert.equal(check([vec(9.9e17, -9.9e17, 0), vec(1, 2, 3)]).verdict, null);
});

test("one bad corner moves alone, and is enough", () => {
  const { out, lost, verdict } = check(grid(200).map((p, i) => i === 77 ? vec(p.x, NaN, p.z) : p));
  assert.deepEqual([lost, verdict], [1, "deformed-not-finite"]);
  assert.deepEqual(out.filter((p, i) => i !== 77), grid(200).filter((_, i) => i !== 77));
  assert.deepEqual(out[77], vec(79, LOST, LOST));
});

test("all corners in one point are found, and so is the second point", () => {
  assert.equal(check(grid(200).map(() => vec(1, 2, 3))).verdict, "deformed-one-point");
  assert.equal(check(grid(200).map((_, i) => vec(i % 2 ? -0 : 0, 0, i % 3 ? -0 : 0))).verdict, "deformed-one-point", "scaled by zero");
  assert.equal(check(grid(96).map(() => vec(1, 2, 3))).verdict, null, "too few to matter");
  assert.equal(check(grid(200).map((_, i) => vec(1, 2, i === 199 ? 3.0001 : 3))).verdict, null);
  const box = new T.BoxGeometry(2, 2, 2, 4, 4, 4).getAttribute("position");
  assert.equal(check(Array.from({ length: box.count }, (_, i) => vec(box.getX(i), box.getY(i), box.getZ(i)))).verdict, null);
  assert.equal(shapeVerdict([0, 0, 0, 0], 0, 200), undefined, "the program did not run");
});

function fixture(t: TestContext) {
  const constants = { GPUBufferUsage: { STORAGE: 1, COPY_DST: 2, UNIFORM: 4, COPY_SRC: 8, MAP_READ: 16 }, GPUMapMode: { READ: 1 } };
  for (const [name, value] of Object.entries(constants)) if (!(name in globalThis)) {
    Object.defineProperty(globalThis, name, { value, configurable: true });
    t.after(() => { Reflect.deleteProperty(globalThis, name); });
  }
  const warnings: string[] = [], warn = console.warn;
  console.warn = (text: string) => { warnings.push(text); };
  t.after(() => { console.warn = warn; });
  type Fake = GPUBuffer & { words: Uint32Array; mapState: string; arrive?: () => void };
  const buffers: Fake[] = [];
  const device = { createBuffer({ size }: GPUBufferDescriptor) {
    const b = { size, words: new Uint32Array(size / 4), mapState: "unmapped", destroy() {},
      mapAsync: () => new Promise<void>(resolve => { b.mapState = "pending"; b.arrive = () => { b.mapState = "mapped"; resolve(); }; }),
      getMappedRange: () => b.words.slice().buffer, unmap() { b.mapState = "unmapped"; } } as unknown as Fake;
    buffers.push(b);
    return b;
  } } as unknown as GPUDevice;
  const encoder = {
    clearBuffer(b: Fake, at: number, size: number) { b.words.fill(0, at / 4, (at + size) / 4); },
    copyBufferToBuffer(from: Fake, a: number, to: Fake, b: number, size: number) { to.words.set(from.words.subarray(a / 4, (a + size) / 4), b / 4); },
  } as unknown as GPUCommandEncoder;
  const checks = new ShapeChecks(device);
  const shape = (name: string): CheckedShape & { place: CheckPlace } => ({ mesh: Object.assign(new T.Object3D(), { name }), total: 200, place: checks.place() });
  /** One dispatch over shapes with what their programs leave. */
  const run = (shapes: [CheckedShape & { place: CheckPlace }, ...number[]][]) => {
    const all = shapes.map(([s]) => s);
    checks.clear(encoder, all);
    for (const [s, ...words] of shapes) (s.place.page.buffer as Fake).words.set(words, s.place.index * 4);
    checks.copy(encoder, all);
  };
  const arrive = () => { for (const b of buffers) if (b.mapState === "pending") b.arrive!(); };
  return { checks, shape, run, arrive, warnings, buffers };
}
const GOOD = [0, 7, 1], BAD = [8, 7, 1], FLAT = [0, 7, 0];

test("a shape is out while it is broken, is named once, and comes back whole", t => {
  const { checks, shape, run, arrive, warnings } = fixture(t);
  const flag = shape("flag"), other = shape("other");
  const frame = (...of: Parameters<typeof run>[0]) => { run(of); checks.ask(); assert.deepEqual(checks.arrived(), [], "not back yet"); arrive(); return checks.arrived(); };
  assert.deepEqual(frame([flag, ...GOOD], [other, ...GOOD]), []);
  assert.deepEqual(frame([flag, ...BAD], [other, ...GOOD]), [flag]);
  assert.deepEqual([flag.issue, other.issue], ["deformed-not-finite", undefined]);
  // Out already: its rays need no further build.
  assert.deepEqual(frame([flag, ...BAD]), []);
  assert.deepEqual(warnings, ['ThreeRT: rays do not meet "flag": its vertex program puts 8 of its 200 corners at a position that is not finite.']);
  // A stopped command buffer says nothing about it.
  assert.deepEqual([frame([flag, 0, 0, 0]), flag.issue], [[], "deformed-not-finite"]);
  assert.deepEqual([frame([flag, ...GOOD]), flag.issue], [[], undefined]);
  assert.deepEqual(frame([flag, ...FLAT]), [flag]);
  assert.match(warnings[1], /all of its corners in one point/);
  assert.equal(warnings.length, 2);
});

test("instances that are hidden in one point are out without a warning", t => {
  const { checks, shape, run, arrive, warnings } = fixture(t);
  const pool = Object.assign(shape("pool"), { instances: {} });
  run([[pool, ...FLAT]]);
  checks.ask();
  arrive();
  checks.arrived();
  assert.deepEqual([pool.issue, warnings], ["deformed-one-point", []]);
});

test("the queue gets the looks nobody has read, and learns which of its answers have come back", async t => {
  const { checks, shape, run, arrive } = fixture(t);
  const flag = shape("flag"), other = Object.assign(shape("other"), { total: 12 });
  const first = checks.looksOf().scene;
  checks.begin();
  run([[flag, ...BAD], [other, ...GOOD]]);
  let looks = checks.looksOf();
  assert.deepEqual(looks.shapes.map(({ places, many }) => ({ places, many })), [{ places: [0, 1], many: [true, false] }]);
  assert.deepEqual([looks.scene, looks.number, looks.known], [first, 1, 0]);
  checks.ask();
  checks.handOver();
  // The next frame begins before the answer is there. It has no program to run, and the shape is still in its scene.
  checks.begin();
  looks = checks.looksOf();
  assert.deepEqual([looks.number, looks.known, looks.shapes], [2, 0, []]);
  checks.handOver();
  assert.equal(checks.missedRays(), false);
  arrive();
  await Promise.resolve();
  // Known, but not out of the scene before the next one is gathered.
  assert.deepEqual([flag.issue, checks.looksOf().known], ["deformed-not-finite", 0]);
  checks.begin();
  assert.deepEqual([checks.looksOf().number, checks.looksOf().known], [3, 2]);
  assert.deepEqual([checks.missedRays(), checks.missedRays()], [true, false]);
  // A shape that is out is checked for itself, and holds no rays back.
  run([[flag, ...BAD], [other, ...GOOD]]);
  assert.deepEqual(checks.looksOf().shapes[0].places, [1]);
});

test("a look that was asked for without a confirmed scene goes to the next one", t => {
  const { checks, shape, run } = fixture(t);
  run([[shape("flag"), ...BAD]]);
  checks.begin();
  assert.equal(checks.looksOf().shapes.length, 1, "its shape is in the scene all the same");
});

test("where nothing waits for the GPU the checks arrive on their own", async t => {
  const { checks, shape, run, arrive } = fixture(t);
  const flag = shape("flag");
  run([[flag, ...BAD]]);
  checks.ask();
  // The frames go on, and each has a copy of its own.
  run([[flag, ...GOOD]]);
  assert.equal(flag.issue, undefined);
  arrive();
  await Promise.resolve();
  assert.equal(flag.issue, "deformed-not-finite");
  checks.ask();
  arrive();
  await Promise.resolve();
  assert.equal(flag.issue, undefined);
});

test("meshes keep their place, and a place is given again", t => {
  const { checks, shape, buffers } = fixture(t);
  const all = Array.from({ length: 1025 }, (_, i) => shape(String(i)));
  assert.equal(buffers.length, 2);
  assert.equal(new Set(all.map(s => `${buffers.indexOf(s.place.page.buffer as never)}:${s.place.index}`)).size, 1025);
  checks.release(all[5].place);
  assert.deepEqual(checks.place(), all[5].place);
});

test("a broken shape leaves the built scene with one more wait, and no other frame has one", () => {
  const log: string[] = [];
  let broken: GPUBuffer[] = [], failed = false;
  const rays = { confirms: true, confirm: () => (log.push("confirm"), failed ? "gpu-interrupted" as const : null), hide: (p: readonly GPUBuffer[]) => (log.push("hide"), p.length > 0) };
  const looks = { scene: 1, number: 1, known: 0, shapes: [] };
  const shapes = { looks: () => looks, handOver: () => { log.push("hand over"); }, askShapes: () => { log.push("ask"); }, brokenShapes: () => (log.push("read"), broken) };
  const go = (r: Parameters<typeof confirmBuild>[0] = rays) => (log.length = 0, [confirmBuild(r, shapes), log.join(" ")]);
  assert.deepEqual(go(), [null, "ask confirm read"]);
  broken = [{} as GPUBuffer];
  assert.deepEqual(go(), [null, "ask confirm read hide confirm"]);
  failed = true;
  assert.deepEqual(go(), ["gpu-interrupted", "ask confirm"]);
  assert.deepEqual(go({ confirms: true, handed: true, confirm: got => (assert.equal(got, looks), log.push("confirm"), null) }), [null, "ask confirm hand over"], "the queue waits");
  assert.deepEqual(go({ confirm: got => (assert.equal(got, undefined), null) }), [null, ""]);
  assert.deepEqual(go({}), [null, ""]);
});

test("hiding sends the committed instances again with an empty mask", () => {
  const updates = new RayUpdates(), world = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
  const sections = new Uint32Array([0, 3, 1]);
  const add = (key: number, position: number, mask: number, parts?: Uint32Array) => updates.add(key, position, 3, 5, 0, 0, 0, 0, mask, world, parts, !!parts);
  const frame = (mask: number) => { updates.begin(); add(1, 10, 55); add(2, 20, mask, sections); add(3, 20, mask); };
  frame(54);
  updates.build(() => [1, 0, 0, 0, 0]);
  assert.equal(updates.hide(new Set([99]), () => assert.fail("nothing to hide")), false);
  const { version } = updates;
  assert.throws(() => updates.hide(new Set([20]), () => { throw Error("rejected"); }), /rejected/);
  assert.ok(updates.hide(new Set([20]), (words, length, layout) => {
    assert.equal(length, 2 * RAY_STRIDE);
    assert.deepEqual([words[0] & 0xff, words[1], words[3], words[8], new Float32Array(words.buffer)[9]], [1, 20, 5, 0, 1]);
    assert.deepEqual([words[RAY_STRIDE], words[RAY_STRIDE + 8]], [2, 0]);
    assert.deepEqual(layout, new Uint32Array([1, 1, 0, 3, 1]));
    return [RAY_REBOUND, 0, 0, 0, 0];
  }));
  assert.equal(updates.version, version + 1);
  assert.equal(updates.hide(new Set([20]), () => assert.fail("hidden already")), false);
  // The next frame sees what the scene has, and brings them back or removes them.
  frame(54);
  updates.build((words, length) => (assert.equal(length, 2 * RAY_STRIDE), assert.equal(words[8], 54), [0, 0, 0, 0, 0]));
  updates.hide(new Set([20]), () => [0, 0, 0, 0, 0]);
  frame(0);
  updates.build(() => assert.fail("nothing changed"));
});
