/// <reference types="@webgpu/types" />
import type { Kernel } from "./shader.ts";

// macOS stops a command buffer that keeps the GPU too long, and after a hung one it resets the GPU. Rays can suddenly
// take many times as long as in the last frame. So there a dispatch with rays over the picture is cut into tiles, each
// a pass and so a command buffer of its own, and as many of them as the last frame shows to be needed. The shader adds
// the first workgroup of its tile to its ids (shader.ts), so that every pixel comes out as without tiles.

/** Milliseconds. A longer tile is cut. */
const limit = 8;
/** What a cut aims at, and what two tiles may take together to become one. Below the limit, or they would swing. */
const cutTo = 6, joinBelow = 7.2;
/** The workgroups of the tiles to begin with: after a camera cut or with another shader, and at the very start or after an
 * interruption. Each tile costs a round trip to the GPU, so a cut does not get the smallest ones. */
const small = 256, smallest = 64;
/** So many tiles at most in one step. */
const most = 256;
/** All steps of a recording begin with so many together, and those that get long share so many more. A tile takes two
 * command buffers, and Metal has 4096. */
const mostAtFirst = 1024, mostLater = 512;
/** No tile is cut more often than another one by more than this: the camera turns, and what took long moves into it. */
const spread = 3;
/** A step that did not run for so many recordings, or for so long, knows nothing about the next one. */
const staleRecordings = 4, staleTime = 2000;
/** After so many recordings without a cut, the next one is a cut again. For as long a start is a start. */
const smoothRecordings = 8;
/** A step that takes longer than the limit has no fewer tiles than this level gives, eight: what takes a few milliseconds
 * now can take many times as long in the next frame, and then most of it is still in the tiles of other surfaces. */
const longLevel = 3;
/** A cut has to make the longest part at least this much shorter. Some tiles take so long because of a few rays. */
const worthCutting = 0.75;
/** Parts that together take more than so many times what the tile did have more to do than it had: the view is another,
 * and nothing shows whether the cut helped. For the same reason a tile stays whole only up to so many times the time that
 * it had when a cut did not help. */
const moreWork = 1.25;
/** For so many recordings a cut or a join that did not help is not tried again, and twice as long after each time. */
const patience = 64, mostPatience = 1024;

/** A dispatch whose size only the GPU knows is cut into shares of so many, along x. Until its times are known each counts
 * as so many workgroups. */
const shares = 256, shareGroups = 8;

/** Turns the size of a dispatch into those of its parts, each with its first workgroup and in the same places of a
 * block. `cuts` has the number of parts, where the size is in its buffer, the words of a block, and the edges. */
export const countedWGSL = /* wgsl */ `
@group(0) var<storage, read> size: array<u32>;
@group(0) var<storage, read> cuts: array<u32>;
@group(0) var<storage, read_write> parts: array<u32>;
@compute @workgroup_size(64)
fn cutCounted(@builtin(global_invocation_id) id: vec3u) {
  let i = id.x;
  if (i >= cuts[0]) { return; }
  let first = cuts[1];
  let groups = size[first];
  let left = groups * cuts[4u + 2u * i] / ${shares}u;
  let right = groups * cuts[5u + 2u * i] / ${shares}u;
  let at = i * cuts[2];
  parts[at] = left;
  parts[at + 1u] = 0u;
  parts[at + 2u] = 0u;
  parts[at + 3u] = 0u;
  parts[at + 4u] = right - left;
  parts[at + 5u] = size[first + 1u];
  parts[at + 6u] = size[first + 2u];
}
`;
/** Where the size of a part is in its block, in bytes */
export const partSize = 16;

export interface Grid { columns: number; rows: number }
/** One of the grid after `level` cuts */
export interface Tile { level: number; column: number; row: number }

/** The grid after `level` cuts, each in two across the longer side of a tile. A tile of one level is two of the next. */
export function gridOf(level: number, x: number, y: number): Grid {
  let columns = 1, rows = 1;
  for (; level > 0; level--) {
    const wide = columns * 2 <= x, high = rows * 2 <= y;
    if (wide && (x / columns >= y / rows || !high)) columns *= 2;
    else if (high) rows *= 2;
    else break;
  }
  return { columns, rows };
}

const edge = (i: number, count: number, size: number) => Math.floor(i * size / count);

/** The workgroups of a tile, of `x` × `y`. `right` and `bottom` are outside. */
export function areaOf({ level, column, row }: Tile, x: number, y: number) {
  const { columns, rows } = gridOf(level, x, y);
  return { left: edge(column, columns, x), top: edge(row, rows, y), right: edge(column + 1, columns, x), bottom: edge(row + 1, rows, y) };
}

/** All tiles of a grid. */
export function tilesOf(level: number, x: number, y: number): Tile[] {
  const { columns, rows } = gridOf(level, x, y);
  // Levels that no cut leads to do not exist.
  while (level > 0 && sameGrid(gridOf(level - 1, x, y), { columns, rows })) level--;
  return Array.from({ length: columns * rows }, (_, i) => ({ level, column: i % columns, row: Math.floor(i / columns) }));
}

const sameGrid = (a: Grid, b: Grid) => a.columns === b.columns && a.rows === b.rows;

/** The level to begin with, when nothing is known about this view (`start`: or about the scene). A tile has all `z`
 * layers of a dispatch. */
export function firstLevel(x: number, y: number, start = false, z = 1) {
  return Math.ceil(Math.log2(Math.min(most, x * y, Math.max(1, x * y * z / (start ? smallest : small)))));
}

/** What earlier frames found out about the tiles of a step. How long a tile takes says little about its halves: each has
 * a cost of its own, and a few long rays stay as long as they are. So a cut and a join are only tried. */
export class TileMemory {
  recording = 0;
  /** The times of tiles before they were cut in the last frame. */
  readonly cuts = new Map<string, { tile: Tile; time: number }>();
  /** Until when a tile is left as it is, and the two parts of it. */
  private readonly whole = new Map<string, { until: number; wait: number; time: number }>();
  private readonly apart = new Map<string, { until: number; wait: number }>();

  /** `time`: what it takes now. */
  staysWhole(tile: Tile, time: number) { return this.rests(this.whole, tile) && time <= moreWork * this.whole.get(keyOf(tile))!.time; }
  staysApart(tile: Tile) { return this.rests(this.apart, tile); }
  keepWhole(tile: Tile, time: number) { this.whole.set(keyOf(tile), { ...this.rest(this.whole, tile), time }); }
  keepApart(tile: Tile) { this.apart.set(keyOf(tile), this.rest(this.apart, tile)); }

  private rests(list: Map<string, { until: number }>, tile: Tile) {
    return (list.get(keyOf(tile))?.until ?? -1) > this.recording;
  }
  private rest(list: Map<string, { until: number; wait: number }>, tile: Tile) {
    const last = list.get(keyOf(tile));
    const wait = last && this.recording - last.until < last.wait ? Math.min(mostPatience, 2 * last.wait) : patience;
    return { until: this.recording + wait, wait };
  }
}
const keyOf = ({ level, column, row }: Tile) => `${level},${column},${row}`;

/** Whether a tile is a part of another one, or that one itself. */
function within(tile: Tile, whole: Tile, x: number, y: number) {
  const a = areaOf(tile, x, y), b = areaOf(whole, x, y);
  return tile.level >= whole.level && a.left >= b.left && a.right <= b.right && a.top >= b.top && a.bottom <= b.bottom;
}

/** The two tiles that a cut makes of one, or the tile itself when it is a single workgroup across. */
function halves(tile: Tile, x: number, y: number): Tile[] {
  const own = gridOf(tile.level, x, y), next = gridOf(tile.level + 1, x, y), level = tile.level + 1;
  if (sameGrid(own, next)) return [tile];
  const across = next.columns > own.columns, column = tile.column * (across ? 2 : 1), row = tile.row * (across ? 1 : 2);
  return [{ level, column, row }, across ? { level, column: column + 1, row } : { level, column, row: row + 1 }];
}

/** The tiles for the next frame, from the times of all of them in this one. The same array if nothing changes. */
export function nextTiles(tiles: Tile[], x: number, y: number, times: ArrayLike<number>, room = most, memory = new TileMemory()): Tile[] {
  let parts = tiles.map((tile, i) => ({ tile, time: times[i] }));
  let changed = false;
  // First, whether the last cuts were of any use. A tile whose parts take as long as it did is better off as a whole.
  for (const { tile, time } of memory.cuts.values()) {
    const own = parts.filter(part => within(part.tile, tile, x, y));
    const longest = own.reduce((most, part) => Math.max(most, part.time), 0);
    if (own.length < 2 || longest <= limit || longest <= worthCutting * time) continue;
    if (own.reduce((sum, part) => sum + part.time, 0) > moreWork * time) continue;
    memory.keepWhole(tile, time);
    parts = [...parts.filter(part => !own.includes(part)), { tile, time }];
    changed = true;
  }
  memory.cuts.clear();

  const total = parts.reduce((sum, { time }) => sum + time, 0), next: typeof parts = [];
  let count = parts.length;
  const cut = (tile: Tile, time: number, cuts: number) => {
    const two = cuts > 0 && count < room ? halves(tile, x, y) : [tile];
    if (two.length < 2) next.push({ tile, time });
    else {
      changed = true;
      count++;
      // Where in the tile it took so long shows in the next frame, and then it is cut again.
      for (const part of two) cut(part, time / 2, cuts - 1);
    }
  };
  const lowest = total > limit ? Math.min(longLevel, Math.floor(Math.log2(room))) : 0;
  for (const { tile, time } of parts) {
    const wanted = time > limit && !memory.staysWhole(tile, time) ? Math.ceil(Math.log2(time / cutTo)) : 0;
    if (wanted) {
      memory.cuts.set(keyOf(tile), { tile, time });
      memory.keepApart(tile);
    }
    cut(tile, time, Math.max(wanted, lowest - tile.level));
  }
  const least = next.reduce((most, { tile }) => Math.max(most, tile.level), 0) - spread;
  if (next.some(({ tile }) => tile.level < least)) for (const { tile, time } of next.splice(0)) cut(tile, time, least - tile.level);
  if (changed) return next.map(({ tile }) => tile);

  // Only one level at a time: the first frames of a view are the least known ones. Two tiles that together are short
  // enough become one. Of the others, a few that are short by themselves are tried in every frame.
  const at = new Map(next.map(part => [keyOf(part.tile), part]));
  const pairs: { whole: Tile; two: typeof next; time: number }[] = [];
  for (const part of next) {
    const { level, column, row } = part.tile;
    if (level <= Math.max(lowest, least)) continue;
    const coarse = gridOf(level - 1, x, y), across = gridOf(level, x, y).columns > coarse.columns;
    if (across ? column & 1 : row & 1) continue;
    const other = at.get(keyOf(across ? { level, column: column + 1, row } : { level, column, row: row + 1 }));
    if (other) pairs.push({ whole: { level: level - 1, column: across ? column >> 1 : column, row: across ? row : row >> 1 }, two: [part, other], time: part.time + other.time });
  }
  const short = pairs.filter(({ time }) => time <= joinBelow);
  const tried = pairs.filter(({ time, two, whole }) => time > joinBelow && two.every(part => part.time <= cutTo) && !memory.staysApart(whole))
    .sort((a, b) => a.time - b.time).slice(0, Math.max(1, tiles.length >> 3));
  // One that no cut makes shorter takes in what is short beside it. Its small size would keep all others small.
  for (const pair of pairs) {
    const [a, b] = pair.two, long = a.time > b.time ? a : b;
    if (long.time <= limit || !memory.staysWhole(long.tile, long.time) || pair.time > long.time / worthCutting) continue;
    memory.keepWhole(pair.whole, pair.time);
    tried.push(pair);
  }
  if (!short.length && !tried.length) return tiles;
  const joined = new Map([...short, ...tried].flatMap(({ whole, two }) => [[two[0], whole], [two[1], undefined]] as const));
  return next.flatMap(part => joined.has(part) ? joined.get(part) ?? [] : part.tile);
}

/** The tiles of one step of a view. */
interface Plan {
  /** Another one whenever the tiles change, so that no time counts for an earlier one. */
  id: number;
  tiles: Tile[];
  areas: ReturnType<typeof areaOf>[];
  x: number;
  y: number;
  times: Float64Array;
  missing: number;
  recording: number;
  at: number;
  memory: TileMemory;
  counted?: Counted;
}

/** The buffers of a dispatch whose size only the GPU knows */
interface Counted { id: number; offset: number; cuts: GPUBuffer; parts: GPUBuffer; binding: GPUBufferBinding; stride: number }

/** What the engine offers where a dispatch has to be cut (webgpu/js/webgpu.ts). */
export interface TileTimes {
  /** Always this grid, for a test. */
  readonly fixed?: readonly [columns: number, rows: number];
  /** [starts, (plan, index, milliseconds)…] since the last call. Other `starts` than before: earlier times say nothing. */
  take(): ArrayLike<number>;
}

const slots = 1024;
let ids = 0;
/** Of every view: whoever asks first gets the times of all of them. */
const plansById = new Map<number, Plan>();

function record(times: ArrayLike<number>) {
  for (let i = 1; i + 2 < times.length; i += 3) {
    const plan = plansById.get(times[i]), index = times[i + 1];
    if (!plan || !(index < plan.times.length)) continue;
    const known = plan.times[index];
    if (Number.isNaN(known)) plan.missing--;
    // The longest one, if several frames came back at once.
    plan.times[index] = Number.isNaN(known) ? times[i + 2] : Math.max(known, times[i + 2]);
  }
}

export class Tiles {
  private readonly device: GPUDevice;
  private readonly times: TileTimes;
  private readonly stride: number;
  /** A kernel can run several times in a recording. */
  private readonly plans = new Map<Kernel, Plan[]>();
  private readonly runs = new Map<Kernel, number>();
  /** The tiles of this recording so far, and what a step may have in it. */
  private used = 0;
  private room = most;
  private recording = 0;
  private now = 0;
  private starts = -1;
  private lastStart = 0;
  private lastCut = -Infinity;
  /** The first workgroup of each tile that was ever asked for. */
  private buffer?: GPUBuffer;
  private readonly offsets = new Map<string, number>();
  /** The size of the output, in whose pixels the log tells where a tile is. */
  picture = { width: 0, height: 0 };

  constructor(device: GPUDevice, times: TileTimes) {
    this.device = device;
    this.times = times;
    this.stride = Math.max(16, device.limits.minUniformBufferOffsetAlignment);
  }

  /** `cut`: what the view shows has nothing to do with its last frame. */
  begin(cut: boolean, now = performance.now()) {
    this.recording++;
    this.now = now;
    this.runs.clear();
    this.used = 0;
    const times = this.times.take();
    record(times);
    // A camera that keeps moving fast counts as cut in every frame. Only the first one begins anew.
    if (times[0] !== this.starts || cut && this.recording - this.lastCut > smoothRecordings) this.forget();
    if (times[0] !== this.starts) this.lastStart = this.recording;
    this.starts = times[0];
    if (cut) this.lastCut = this.recording;
    let steps = 1;
    for (const plans of this.plans.values()) steps += plans.length;
    this.room = Math.min(most, Math.floor(mostLater / steps));
    for (const [kernel, plans] of this.plans) {
      if (plans.some(plan => this.recording - plan.recording > staleRecordings)) {
        for (const plan of plans) plansById.delete(plan.id);
        this.plans.delete(kernel);
        continue;
      }
      for (const plan of plans) {
        if (plan.missing) continue;
        plan.memory.recording = this.recording;
        const tiles = this.times.fixed ? plan.tiles : nextTiles(plan.tiles, plan.x, plan.y, plan.times, this.room, plan.memory);
        if (tiles !== plan.tiles) this.change(plan, tiles);
        else {
          plan.times.fill(NaN);
          plan.missing = plan.times.length;
        }
      }
    }
  }

  /** The parts of a dispatch whose size only the GPU knows. Their areas are shares of it, out of 256. */
  planCounted(kernel: Kernel) { return this.plan(kernel, shares, 1, shareGroups); }

  /** What the shader above needs to cut it. The size is `offset` bytes into its buffer. */
  counted(plan: Plan, offset: number): Counted {
    if (plan.counted?.id === plan.id && plan.counted.offset === offset) return plan.counted;
    // New buffers for new parts: passes that are recorded and not submitted may still use the old ones.
    const { areas, id } = plan, { stride, device } = this, { STORAGE, COPY_DST, UNIFORM, INDIRECT } = GPUBufferUsage;
    const words = new Uint32Array([areas.length, offset / 4, stride / 4, 0, ...areas.flatMap(({ left, right }) => [left, right])]);
    const cuts = device.createBuffer({ label: "ThreeRT cuts", size: words.byteLength, usage: STORAGE | COPY_DST });
    device.queue.writeBuffer(cuts, 0, words);
    const parts = device.createBuffer({ label: "ThreeRT parts", size: areas.length * stride, usage: STORAGE | UNIFORM | INDIRECT });
    return plan.counted = { id, offset, cuts, parts, binding: { buffer: parts, offset: 0, size: 16 }, stride };
  }

  /** The tiles of this dispatch, with the number that their passes have. */
  plan(kernel: Kernel, x: number, y: number, z = 1): Plan {
    const nth = this.runs.get(kernel) ?? 0;
    this.runs.set(kernel, nth + 1);
    let plans = this.plans.get(kernel);
    if (!plans) this.plans.set(kernel, plans = []);
    let plan = plans[nth];
    if (!plan || this.now - plan.at > staleTime) {
      if (plan) plansById.delete(plan.id);
      plan = plans[nth] = { id: 0, tiles: [], areas: [], x, y, times: new Float64Array(), missing: 0, recording: 0, at: 0, memory: new TileMemory() };
      this.change(plan, this.fill(firstLevel(x, y, this.recording - this.lastStart < smoothRecordings, z), x, y));
    } else if (plan.x !== x || plan.y !== y) {
      // The same picture in another size. A larger one gets more tiles at once.
      const deepest = plan.tiles.reduce((most, { level }) => Math.max(most, level), 0);
      const more = Math.max(0, Math.ceil(Math.log2(x * y / (plan.x * plan.y)) - 0.25));
      const same = !more && sameGrid(gridOf(deepest, x, y), gridOf(deepest, plan.x, plan.y));
      plan.x = x;
      plan.y = y;
      plan.memory = new TileMemory();
      this.change(plan, same ? plan.tiles : this.fill(Math.min(deepest + more, Math.log2(most)), x, y));
    }
    plan.recording = this.recording;
    plan.at = this.now;
    this.used += plan.areas.length;
    return plan;
  }

  /** The steps after this one need some too. */
  private fill(level: number, x: number, y: number) {
    return tilesOf(Math.max(0, Math.min(level, Math.floor(Math.log2(Math.max(1, mostAtFirst - this.used) / 2)))), x, y);
  }

  private change(plan: Plan, tiles: Tile[]) {
    const { x, y } = plan, { fixed } = this.times;
    plansById.delete(plan.id);
    plan.tiles = tiles;
    if (fixed) {
      const columns = Math.min(fixed[0], x), rows = Math.min(fixed[1], y);
      plan.areas = Array.from({ length: columns * rows }, (_, i) => {
        const column = i % columns, row = Math.floor(i / columns);
        return { left: edge(column, columns, x), top: edge(row, rows, y), right: edge(column + 1, columns, x), bottom: edge(row + 1, rows, y) };
      });
    } else plan.areas = tiles.map(tile => areaOf(tile, x, y));
    // The numbers go through a u32.
    plan.id = ids = ids % 0xfffffffe + 1;
    plan.times = new Float64Array(plan.areas.length).fill(NaN);
    plan.missing = plan.times.length;
    plansById.set(plan.id, plan);
  }

  private forget() {
    for (const plans of this.plans.values()) for (const plan of plans) plansById.delete(plan.id);
    this.plans.clear();
  }

  /** Has the first workgroup of a tile, at the offsets below. */
  get binding(): GPUBufferBinding {
    this.buffer ??= this.device.createBuffer({ label: "ThreeRT tiles", size: slots * this.stride, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    return this.bound ??= { buffer: this.buffer, offset: 0, size: 16 };
  }
  private bound?: GPUBufferBinding;

  /** Makes room for so many new offsets. The binding can be another one afterwards. */
  reserve(count: number) {
    if (this.offsets.size + count <= slots) return;
    // Passes that are recorded and not submitted may still use the old buffer.
    this.buffer = this.bound = undefined;
    this.offsets.clear();
  }

  offset(x: number, y: number) {
    const key = `${x},${y}`;
    let offset = this.offsets.get(key);
    if (offset === undefined) {
      this.offsets.set(key, offset = this.offsets.size * this.stride);
      const { buffer } = this.binding;
      this.device.queue.writeBuffer(buffer, offset, new Uint32Array([x, y, 0, 0]));
    }
    return offset;
  }

  dispose() {
    this.buffer?.destroy();
    this.buffer = this.bound = undefined;
    this.offsets.clear();
    this.forget();
  }
}
