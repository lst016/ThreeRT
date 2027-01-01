// Reconstruct a view at display resolution from smaller, jittered frames. Every output pixel keeps a running average
// of the samples that fell close to it, with their total weight, so a still picture converges to a supersampled one
// at the display's own resolution. This is the resolve of a view with temporalFilter "averaged".
//
// The first pass runs at the size of the scene: the motion of the nearest surface around each sample, and whether
// what was there a frame ago is still in sight. The second one filters the samples onto the output grid.
import * as THREE from "three/webgpu";
import type { RenderGraph } from "../../graph/graph.ts";
import { Shader } from "../../graph/shader.ts";
import { f32, struct, vec2f, vec4f } from "../../graph/struct.ts";

/** Samples an output pixel can hold at rest. A longer memory converges further, and follows light more slowly. */
const MEMORY = 14;

const View = struct("View", {
  size: vec2f,
  outputSize: vec2f,
  jitter: vec2f,
  oldJitter: vec2f,
  /** The lens: x scale, y scale, x shift, y shift. */
  lens: vec4f,
  depthScale: f32,
  depthOffset: f32,
  /** 1 without a past, -1 without the distances of one. */
  reset: f32,
  /** Where a point of this view was in the previous one: its distance, and its clip coordinates. */
  old: vec4f,
  oldX: vec4f,
  oldY: vec4f,
  /** From a stored motion to one in the picture's coordinates. */
  motionScale: vec2f,
});

const shaders: Shader[] = [];
/** `sure`: a texture says where the motion of a surface is known at every vertex, and not only as that of a rigid body. */
const shader = (sure: boolean) => shaders[Number(sure)] ??= new Shader(`ThreeRT averaged resolution${sure ? ", known motion" : ""}`, /* wgsl */ `
${View.wgsl}@group(0) var<uniform> view: View;
@vertex fn corner(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  return vec4f(vec2f(f32(i & 1u), f32(i >> 1u)) * 4.0 - 1.0, 0.0, 1.0);
}

@group(0) var depth: texture_depth_2d;
@group(0) var velocity: texture_2d<f32>;
@group(0) var before: texture_2d<f32>;
${sure ? "@group(0) var vertexDelta: texture_2d<f32>;" : ""}
// The distance is below zero where a surface moves by itself.
struct Surface { @location(0) motion: vec4f, @location(1) distance: f32 }
// Either direction of the depth range. The far end of an endless one divides by zero.
fn away(z: f32) -> f32 {
  let d = view.depthOffset / (z + view.depthScale);
  return select(1e6, d, d > 0.0 && d < 1e6);
}
@fragment fn surface(@builtin(position) at: vec4f) -> Surface {
  let last = vec2i(view.size) - 1;
  let p = vec2i(at.xy);
  let own = away(textureLoad(depth, p, 0));
  var near = own;
  var far = own;
  var nearest = p;
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      let q = clamp(p + vec2i(i, j), vec2i(0), last);
      let d = away(textureLoad(depth, q, 0));
      if (d < near) { near = d; nearest = q; }
      far = max(far, d);
    }
  }
  let motion = textureLoad(velocity, nearest, 0).xy * view.motionScale;
  let uv = (at.xy + view.jitter) / view.size;
  let old = (uv - motion) * view.size - view.oldJitter - 0.5;
  // The range of distances seen here has to meet the one that was there. A layer that is only next to this sample
  // can leave its color in the history: the color bounds of the second pass deal with that.
  let q = vec2i(floor(old));
  var oldNear = 1e6;
  var oldFar = 0.0;
  var passed = 1e6;
  for (var j = 0; j < 2; j++) {
    for (var i = 0; i < 2; i++) {
      let seen = textureLoad(before, clamp(q + vec2i(i, j), vec2i(0), last), 0).x;
      let d = abs(seen);
      if (seen < 0.0) { passed = min(passed, d); }
      oldNear = min(oldNear, d);
      oldFar = max(oldFar, d);
    }
  }
  let ndc = uv * vec2f(2.0, -2.0) + vec2f(-1.0, 1.0);
  let here = vec4f((ndc + view.lens.zw) / view.lens.xy, -1.0, 1.0 / own);
  let expected = dot(view.old, here);
  let gap = max(near * expected - oldFar, oldNear - far * expected) / max(near * expected, 1e-4);
  // After a change of the input's size there are no distances to compare, but the history is still good.
  let met = select(1.0 - smoothstep(0.02, 0.08, gap), 1.0, view.reset < 0.0) * (1.0 - max(view.reset, 0.0));
  // Something that moved by itself was in front of this, if only in part. Its edge would stay on the ground as an outline.
  let known = select(met, 0.0, passed < own * expected * 0.985 && view.reset == 0.0);
  // How far this went by itself, in pixels of the output, apart from what the camera's own motion explains.
  let there = vec4f((ndc + view.lens.zw) / view.lens.xy, -1.0, 1.0 / near);
  let still = (ndc - vec2f(dot(view.oldX, there), dot(view.oldY, there)) / max(dot(view.old, there), 1e-4)) * vec2f(0.5, -0.5);
  let itself = length((motion - still) * view.outputSize);
  let stood = (ndc - vec2f(dot(view.oldX, here), dot(view.oldY, here)) / max(expected, 1e-4)) * vec2f(0.5, -0.5);
  let went = length((textureLoad(velocity, p, 0).xy * view.motionScale - stood) * view.outputSize);
  // Below zero: this is where the surface was, however it bent. Its history shows the same thing.
  return Surface(vec4f(motion, known, ${sure ? "select(itself, -max(itself, 1e-3), textureLoad(vertexDelta, nearest, 0).w > 0.5 && own < near * 1.02)" : "itself"}), select(own, -own, went > 1.0));
}

@group(0) var scene: texture_2d<f32>;
@group(0) var motions: texture_2d<f32>;
@group(0) var history: texture_2d<f32>;
@group(0) var linear: sampler;
struct Resolved { @location(0) color: vec4f, @location(1) history: vec4f }

// Average in a space where one bright sample does not outweigh all others, and bound along luma and chroma.
fn encode(c: vec3f) -> vec3f {
  let rgb = c / (1.0 + dot(c, vec3f(0.2126, 0.7152, 0.0722)));
  return vec3f(dot(rgb, vec3f(0.25, 0.5, 0.25)), rgb.r - rgb.b, rgb.g - 0.5 * (rgb.r + rgb.b));
}
fn decode(c: vec3f) -> vec3f {
  let g = c.x + 0.5 * c.z;
  let m = c.x - 0.5 * c.z;
  let rgb = max(vec3f(m + 0.5 * c.y, g, m - 0.5 * c.y), vec3f(0.0));
  return rgb / max(1.0 - dot(rgb, vec3f(0.2126, 0.7152, 0.0722)), 1e-3);
}
// Catmull-Rom from five bilinear reads, or a sharper cubic with a slope below -0.5. Repeated linear filtering would
// blur whatever moves.
fn remember(uv: vec2f, a: f32) -> vec4f {
  let p = uv * view.outputSize;
  let c = floor(p - 0.5) + 0.5;
  let f = p - c;
  let w0 = a * f * (1.0 - f) * (1.0 - f);
  let w1 = 1.0 + f * f * ((a + 2.0) * f - a - 3.0);
  let w3 = a * f * f * (1.0 - f);
  let w2 = 1.0 - w0 - w1 - w3;
  let w12 = w1 + w2;
  let e = (c - 1.0) / view.outputSize;
  let b = (c + w2 / w12) / view.outputSize;
  let d = (c + 2.0) / view.outputSize;
  let middle = textureSampleLevel(history, linear, b, 0.0);
  let sum = vec4f(middle.rgb, 1.0) * (w12.x * w12.y)
    + vec4f(textureSampleLevel(history, linear, vec2f(b.x, e.y), 0.0).rgb, 1.0) * (w12.x * w0.y)
    + vec4f(textureSampleLevel(history, linear, vec2f(e.x, b.y), 0.0).rgb, 1.0) * (w0.x * w12.y)
    + vec4f(textureSampleLevel(history, linear, vec2f(d.x, b.y), 0.0).rgb, 1.0) * (w3.x * w12.y)
    + vec4f(textureSampleLevel(history, linear, vec2f(b.x, d.y), 0.0).rgb, 1.0) * (w12.x * w3.y);
  // A sharper curve overshoots beside an edge, and every frame would add to it. The four texels around say how far it can go.
  let last = vec2i(view.outputSize) - 1;
  let q = vec2i(c - 0.5);
  let t0 = textureLoad(history, clamp(q, vec2i(0), last), 0).rgb;
  let t1 = textureLoad(history, clamp(q + vec2i(1, 0), vec2i(0), last), 0).rgb;
  let t2 = textureLoad(history, clamp(q + vec2i(0, 1), vec2i(0), last), 0).rgb;
  let t3 = textureLoad(history, clamp(q + vec2i(1, 1), vec2i(0), last), 0).rgb;
  let sharp = sum.rgb / sum.w;
  let safe = clamp(sharp, min(min(t0, t1), min(t2, t3)), max(max(t0, t1), max(t2, t3)));
  return vec4f(select(sharp, safe, a < -0.501), middle.a);
}

@fragment fn resolve(@builtin(position) at: vec4f) -> Resolved {
  let last = vec2i(view.size) - 1;
  let uv = at.xy / view.outputSize;
  let p = uv * view.size - view.jitter;
  let base = floor(p);
  let f = p - base - 0.5;
  let motion = textureLoad(motions, clamp(vec2i(base), vec2i(0), last), 0);
  let past = uv - motion.xy;
  let inside = all(past >= vec2f(0.0)) && all(past <= vec2f(1.0));
  let speed = length(motion.xy * view.outputSize);
  let moving = saturate(speed * 0.5);
  // What moves by itself also turns and bends: its older samples show something else, unless its motion says how.
  let changing = saturate(motion.w * 0.4);
  let alive = saturate(abs(motion.w) * 0.4);
  // Something that moved by itself, and said how. Its past is read back between its pixels in every frame, and each time
  // wears its texture down. Fewer frames, and a sharper curve the faster it goes, keep more of it than a long average.
  let told = motion.w < -0.5;
  // How much the closest sample of this frame says about this output pixel.
  let off = f * view.outputSize / view.size;
  var old = vec4f(0.0);
  if (inside && motion.z > 0.0) {
    if (speed < 0.02) { old = textureLoad(history, vec2i(at.xy), 0); }
    else { old = remember(past, select(-0.5, mix(-0.5, -0.75, saturate(speed)), told)); }
  }
  old.a *= motion.z;
  let close = exp(-select(2.0, 2.0 - moving, told) * dot(off, off));
  // What just came into sight has only a few samples. Were each of them to count by its place, their grid would show.
  let fresh = max(close, mix(0.5, 0.08 * moving, saturate(old.a * 0.3)));
  // Samples of a surface that just came into sight are alone. A wider filter hides their size and their aliasing.
  let tight = mix(mix(1.1, 1.5, changing), 2.3, saturate(old.a * 0.3));
  var mean = vec3f(0.0);
  var square = vec3f(0.0);
  var low = vec3f(1e4);
  var high = vec3f(-1e4);
  var sharp = vec4f(0.0);
  var soft = vec4f(0.0);
  var alpha = 0.0;
  var around = 0.0;
  for (var j = -1; j <= 1; j++) {
    for (var i = -1; i <= 1; i++) {
      let texel = textureLoad(scene, clamp(vec2i(base) + vec2i(i, j), vec2i(0), last), 0);
      let c = encode(min(max(texel.rgb, vec3f(0.0)), vec3f(6e4)));
      let d = vec2f(f32(i), f32(j)) - f;
      let r = min(dot(d, d), 4.0);
      // Lanczos over two texels without its sine.
      let k = 0.4 * r - 1.0;
      let l = 0.25 * r - 1.0;
      let w = (1.5625 * k * k - 0.5625) * l * l;
      let g = exp(-tight * r);
      sharp += vec4f(c * w, w);
      soft += vec4f(c * g, g);
      alpha += texel.a * g;
      // The bounds follow the output pixel. Bounds of whole samples would show their squares.
      let near = exp(-0.9 * r);
      mean += c * near;
      square += c * c * near;
      around += near;
      low = min(low, c);
      high = max(high, c);
    }
  }
  mean /= around;
  let spread = sqrt(max(square / around - mean * mean, vec3f(0.0)));
  // Under a camera that moves, what stands still keeps the wider bounds: its fine texture is in the history alone.
  let strict = max(alive, moving * 0.25);
  let width = spread * mix(1.9, 1.3, strict) + 1e-4;
  // At rest any color of the neighbourhood can be the right one: a line thinner than a sample is hit now and then.
  let lower = mix(min(low, mean - width), mean - width, strict);
  let upper = mix(max(high, mean + width), mean + width, strict);
  let bounded = clamp(old.rgb, lower, upper);
  let refused = abs(old.x - bounded.x) / (max(old.x, bounded.x) + 0.02);
  let memory = mix(mix(${MEMORY}.0, select(9.0, 3.0, told), saturate(speed * select(0.1, 2.0, told))), 0.0, changing);
  let weight = min(old.a, memory) * (1.0 - 0.95 * smoothstep(0.04, 0.3, refused));
  // Without a history the wide filter hides the size of the samples.
  let now = mix(soft.rgb / soft.w, clamp(sharp.rgb / sharp.w, low, high), saturate(weight * 0.4));
  let total = weight + fresh;
  var color = mix(bounded, now, fresh / max(total, 1e-3));
  if (!(all(abs(color) < vec3f(4.0)))) { color = now; }
  return Resolved(vec4f(decode(color), alpha / soft.w), vec4f(color, total));
}
`);

interface AveragedInput {
  color: GPUTexture;
  depth: GPUTexture;
  velocity: GPUTexture;
  /** From a stored motion to one in the picture's coordinates. */
  motionScale: readonly [number, number];
  /** Its fourth channel is above zero where the velocity is that of every vertex, as the G-buffer's vertex motion. */
  known?: GPUTexture;
  output: GPUTexture;
  camera: THREE.PerspectiveCamera;
  /** The camera's projection without jitter. */
  projection: THREE.Matrix4;
  /** Of the samples, in input pixels. */
  dx: number;
  dy: number;
  reset: boolean;
}

export class AveragedResolution {
  private readonly device: GPUDevice;
  private readonly buffer: GPUBuffer;
  private readonly view = View.create();
  private readonly sampler: GPUSampler;
  private distances: GPUTexture[] = [];
  private histories: GPUTexture[] = [];
  private flip = 0;
  private readonly inverse = new THREE.Matrix4();
  private readonly previous = new THREE.Matrix4();

  constructor(device: GPUDevice) {
    this.device = device;
    this.buffer = device.createBuffer({ size: View.size, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.sampler = device.createSampler({ minFilter: "linear", magFilter: "linear" });
  }

  record(graph: RenderGraph, input: AveragedInput) {
    const { device, view } = this, { color, output, camera, projection: { elements: p } } = input;
    const resized = this.resize(input);
    const reset = input.reset || resized === "display" ? 1 : resized ? -1 : 0;
    const before = this.flip, now = this.flip ^= 1;
    view.size.set([color.width, color.height]);
    view.outputSize.set([output.width, output.height]);
    view.oldJitter.set(view.jitter);
    view.jitter.set([input.dx, input.dy]);
    view.motionScale.set(input.motionScale);
    const [scaleX, scaleY, shiftX, shiftY] = view.lens;
    view.lens.set([p[0]!, p[5]!, p[8]!, p[9]!]);
    view.depthScale = p[10]!;
    view.depthOffset = p[14]!;
    view.reset = reset;
    // The previous view's axes, read from this one.
    const old = this.inverse.multiplyMatrices(this.previous, camera.matrixWorld).elements;
    for (let i = 0; i < 4; i++) {
      view.old[i] = -old[4 * i + 2]!;
      view.oldX[i] = scaleX! * old[4 * i]! + shiftX! * old[4 * i + 2]!;
      view.oldY[i] = scaleY! * old[4 * i + 1]! + shiftY! * old[4 * i + 2]!;
    }
    this.previous.copy(camera.matrixWorldInverse);
    device.queue.writeBuffer(this.buffer, 0, View.bytes(view));
    const settings = graph.import("resolve settings", this.buffer);
    const motions = graph.createTexture({ name: "surface motion", width: color.width, height: color.height, format: "rgba16float" });
    const program = shader(!!input.known);
    graph.addBlit(program.blit("corner", "surface", ["rgba16float", "r32float"], "ThreeRT surface motion"), {
      view: settings, depth: graph.import("depth", input.depth), velocity: graph.import("velocity", input.velocity),
      before: graph.import("last distances", this.distances[before]!),
      ...(input.known && { vertexDelta: graph.import("vertex motion", input.known) }),
    }, motions, graph.import("distances", this.distances[now]!));
    graph.addBlit(program.blit("corner", "resolve", [output.format, "rgba16float"]), {
      view: settings, scene: graph.import("rendered picture", color), motions, linear: this.sampler,
      history: graph.import("last samples", this.histories[before]!),
    }, graph.import("picture", output), graph.import("samples", this.histories[now]!));
  }

  /** What a new size leaves without a past: the whole display, or only the distances of the input. */
  private resize({ color, output }: AveragedInput): "display" | "input" | undefined {
    const pair = (old: GPUTexture[], { width, height }: GPUTexture, format: GPUTextureFormat) => {
      if (old[0]?.width === width && old[0].height === height) return old;
      for (const texture of old) texture.destroy();
      return [0, 1].map(() => this.device.createTexture({
        size: [width, height], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      }));
    };
    const { distances, histories } = this;
    this.distances = pair(distances, color, "r32float");
    this.histories = pair(histories, output, "rgba16float");
    return histories !== this.histories ? "display" : distances !== this.distances ? "input" : undefined;
  }

  dispose() {
    for (const texture of [...this.distances, ...this.histories]) texture.destroy();
    this.distances = [];
    this.histories = [];
    this.buffer.destroy();
  }
}
