// What a vertex program works out on the GPU goes straight into an acceleration structure. Building one from corners that
// are no numbers reports nothing, but its boxes then say nothing either: a ray tests every triangle or never comes to an
// end, and the GPU hangs. So every corner is looked at where it is written, and a shape that is broken meets no ray. This is
// for Metal. Vulkan and Direct3D leave out a triangle whose corner is no number, and build from the others: there nothing
// is checked, and only that triangle meets no ray.
import type * as T from "three/webgpu";
import type { RayLooks, RayScene } from "../../three-compat.ts";

/** The second and third coordinate of a corner that was no number, exact as an f32. All such corners of a mesh are on
 *  this line, which is as good as the axis of the object. A triangle on a line has no area, so no ray meets it, and its
 *  corners stay apart along the line: in a single point they would be one box that holds every triangle. */
export const LOST = 2 ** -100;
/** The bits of an exponent and a fraction beyond which a coordinate is none: those of 1e18, whose square an f32 still
 *  holds. Infinity and NaN are above. */
const FAR = "0x5d5e0b6bu";
/** Up to so many corners in one point cost a ray nothing. */
const FEW_CORNERS = 96;

/** Whether a coordinate is one. It compares bits: Metal compiles with fast math, which may assume that no number is NaN and
 *  drop a comparison that asks for one. Also a test for all bits of the exponent can be rewritten into such a question, one
 *  for a range cannot. */
export const reachWGSL = /* wgsl */ `
fn withinReach(v: f32) -> bool { return (bitcast<u32>(v) & 0x7fffffffu) <= ${FAR}; }
fn allWithinReach(p: vec3f) -> bool { return withinReach(p.x) && withinReach(p.y) && withinReach(p.z); }
fn lostCorner(id: u32) -> vec3f { return vec3f(f32(id)*0.001, ${LOST}, ${LOST}); }
`;

/** `checkedCorner` returns the corner to write. A shape in one point is one whose corners all have the same key, and once two
 *  differ no more than a load is left of that. */
export const checkWGSL = /* wgsl */ `${reachWGSL}struct Check { lost: atomic<u32>, key: atomic<u32>, spread: atomic<u32>, unused: u32 }
@group(0) var<storage,read_write> checks: array<Check>;
fn plainBits(v: f32) -> u32 { return select(bitcast<u32>(v), 0u, (bitcast<u32>(v) & 0x7fffffffu) == 0u); }
fn cornerKey(p: vec3f) -> u32 {
  let y = plainBits(p.y);
  let z = plainBits(p.z);
  return (plainBits(p.x) ^ ((y << 11u) | (y >> 21u)) ^ ((z << 22u) | (z >> 10u))) | 1u;
}
fn checkedCorner(at: u32, id: u32, p: vec3f, before: vec3f) -> vec3f {
  if (!allWithinReach(p)) {
    atomicAdd(&checks[at].lost, 1u);
    let along = before.x + before.y + before.z;
    return select(lostCorner(id), vec3f(along, ${LOST}, ${LOST}), withinReach(along));
  }
  if (atomicLoad(&checks[at].spread) == 0u) {
    let key = cornerKey(p);
    let other = atomicMax(&checks[at].key, key);
    if (other != 0u && other != key) { atomicStore(&checks[at].spread, 1u); }
  }
  return p;
}
`;

export type ShapeIssue = "deformed-not-finite" | "deformed-one-point";
/** What `checkedCorner` left of a mesh with `total` corners. Undefined if the GPU has not run its program. */
export function shapeVerdict(words: ArrayLike<number>, at: number, total: number): ShapeIssue | null | undefined {
  if (words[at]) return "deformed-not-finite";
  if (!words[at + 1]) return;
  return !words[at + 2] && total > FEW_CORNERS ? "deformed-one-point" : null;
}
let scenes = 0;

const told = new WeakMap<T.Object3D, ShapeIssue>();
function tell(o: T.Object3D, issue: ShapeIssue, lost: number, total: number) {
  if (told.get(o) === issue) return;
  told.set(o, issue);
  const text = issue === "deformed-not-finite"
    ? `its vertex program puts ${lost} of its ${total} corners at a position that is not finite`
    : "its vertex program puts all of its corners in one point";
  console.warn(`ThreeRT: rays do not meet "${o.name || o.parent?.name || o.type}": ${text}.`);
}

/** Copies hidden by a matrix of zeros are common, and a few cost nothing. But every ray that begins at that point, or goes
 * through it, tests all their triangles. */
const MANY_STACKED = 4096;
const toldStacked = new WeakSet<T.Object3D>();
export function tellStacked(o: T.Object3D, stacked: number, copies: number, corners: number) {
  if (2 * stacked <= copies || stacked * corners < MANY_STACKED || toldStacked.has(o)) return;
  toldStacked.add(o);
  console.warn(`ThreeRT: ${stacked} of the ${copies} copies of "${o.name || o.parent?.name || o.type}" have a matrix of zeros, so all their ` +
    "triangles are in one point, where every ray that passes tests them. Lower its count instead.");
}

export interface CheckedShape {
  mesh?: T.Object3D;
  readonly total: number;
  /** Instances whose matrix hides them may all be in one point on purpose. */
  readonly instances?: unknown;
  issue?: ShapeIssue;
}
export interface CheckPlace { page: Page; index: number }
interface Page { buffer: GPUBuffer; used: number; free: number[] }
interface Look { page: Page; buffer: GPUBuffer; shapes: { shape: CheckedShape; index: number; total: number }[]; asked: boolean;
  /** The build that the queue confirms with this look, or 0. */
  handed: number }

const WORDS = 4;
const PAGE = 1024;

/** The checks of all meshes, and the copies that bring them back. A copy belongs to the commands of its frame, and is read
 *  when something has waited for these or the GPU has come to it. Nothing waits for a copy. */
export class ShapeChecks {
  private readonly device: GPUDevice;
  private readonly scene = ++scenes;
  private handed = 0;
  private known = 0;
  private missed = false;
  private readonly pages: Page[] = [];
  private looks: Look[] = [];
  private spare: GPUBuffer[] = [];

  constructor(device: GPUDevice) { this.device = device; }

  /** Room for one mesh. It keeps it for as long as it lives, so its bindings stay. */
  place(): CheckPlace {
    let page = this.pages.find(p => p.free.length || p.used < PAGE);
    if (!page) {
      page = { used: 0, free: [], buffer: this.device.createBuffer({ label: "ThreeRT shape checks", size: PAGE * WORDS * 4,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST }) };
      this.pages.push(page);
    }
    return { page, index: page.free.pop() ?? page.used++ };
  }

  release({ page, index }: CheckPlace) { page.free.push(index); }

  /** Before the programs run. */
  clear(encoder: GPUCommandEncoder, shapes: readonly { place: CheckPlace }[]) {
    for (const page of this.pages) if (shapes.some(s => s.place.page === page))
      encoder.clearBuffer(page.buffer, 0, page.used * WORDS * 4);
  }

  /** After the programs have run. */
  copy(encoder: GPUCommandEncoder, shapes: readonly (CheckedShape & { place: CheckPlace })[]) {
    for (const page of this.pages) {
      const own = shapes.filter(s => s.place.page === page).map(shape => ({ shape, index: shape.place.index, total: shape.total }));
      if (!own.length) continue;
      const buffer = this.spare.pop() ?? this.device.createBuffer({ label: "ThreeRT shape checks read", size: PAGE * WORDS * 4,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      encoder.copyBufferToBuffer(page.buffer, 0, buffer, 0, page.used * WORDS * 4);
      this.looks.push({ page, buffer, shapes: own, asked: false, handed: 0 });
    }
  }

  /** Asks for the copies made so far. This ends a submission, so it comes where one ends anyway. */
  ask() {
    for (const look of this.looks) if (!look.asked) {
      look.asked = true;
      look.buffer.mapAsync(GPUMapMode.READ).then(() => { this.read(look); }, () => {
        // The device is lost, or this pass is gone.
        this.looks = this.looks.filter(l => l !== look);
        look.buffer.destroy();
      });
    }
  }

  /** A frame begins: the meshes known to be broken now are out of its scene. */
  begin() {
    this.ask();
    this.known = this.looks.reduce((known, l) => l.handed ? Math.min(known, l.handed - 1) : known, this.handed);
  }

  /** What the queue has to read before it lets rays through the scene of this frame go. A shape that is out of the scene is of
   *  no interest. */
  looksOf(): RayLooks {
    const shapes = this.looks.filter(l => !l.handed).map(({ buffer, shapes }) => {
      const own = shapes.filter(s => !s.shape.issue);
      return { buffer, places: own.map(s => s.index), many: own.map(s => s.total > FEW_CORNERS) };
    });
    return { scene: this.scene, number: this.handed + 1, known: this.known, shapes };
  }

  /** The queue has taken over with these looks. */
  handOver() {
    this.handed++;
    for (const look of this.looks) look.handed ||= this.handed;
  }

  /** Whether frames were left without rays since this was last asked, because of a shape that is known to be broken now. */
  missedRays() {
    const { missed } = this;
    this.missed = false;
    return missed;
  }

  /** Reads what has come back, and returns the shapes that turned out broken since they were last looked at. */
  arrived(): CheckedShape[] {
    return this.looks.filter(l => l.buffer.mapState === "mapped").flatMap(l => this.read(l));
  }

  private read(look: Look): CheckedShape[] {
    if (!this.looks.includes(look)) return [];
    this.looks = this.looks.filter(l => l !== look);
    const words = new Uint32Array(look.buffer.getMappedRange()), broken: CheckedShape[] = [];
    for (const { shape, index, total } of look.shapes) {
      const at = index * WORDS, issue = shapeVerdict(words, at, total);
      if (issue === undefined) continue;
      if (issue && !shape.issue) broken.push(shape);
      shape.issue = issue ?? undefined;
      if (issue && shape.mesh && !(issue === "deformed-one-point" && shape.instances)) tell(shape.mesh, issue, words[at], total);
    }
    look.buffer.unmap();
    this.spare.push(look.buffer);
    if (look.handed && broken.length) this.missed = true;
    return broken;
  }

  dispose() {
    for (const { buffer } of this.pages) buffer.destroy();
    for (const buffer of this.spare) buffer.destroy();
    for (const { buffer } of this.looks) buffer.destroy();
    this.pages.length = this.spare.length = 0;
    this.looks = [];
  }
}

/** Whether the scene that was just built may be traced. Where the queue confirms that by itself, nothing is waited for: it
 *  leaves out the rays of this frame if they may not go. Where this waits for the GPU, the checks of the shapes it worked out
 *  come back with it, and one that is broken is out of the scene before the first ray. Only then is there a second wait. */
export function confirmBuild(rays: Pick<RayScene, "confirm" | "confirms" | "hide" | "handed">,
    shapes: { looks(): RayLooks | undefined; handOver(): void; askShapes(): void; brokenShapes(): GPUBuffer[] }) {
  const looks = rays.confirms ? shapes.looks() : undefined;
  if (rays.confirms) shapes.askShapes();
  const issue = rays.confirm?.(looks) ?? null;
  if (rays.handed) {
    shapes.handOver();
    return null;
  }
  if (issue || !rays.confirms) return issue;
  const broken = shapes.brokenShapes();
  return broken.length && rays.hide?.(broken) ? rays.confirm!() : null;
}
