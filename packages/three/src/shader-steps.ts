// Builds the shaders of one draw in steps that a page can spread over frames.
//
// Three translates a node material in one go, inside the draw that needs it first. A large material takes tens of
// milliseconds of the main thread then. `NodeBuilder.build` already works in stages, and between two of them everything
// it knows is in the builder: this runs the same stages and stops between them. The text is the same.
import type * as THREE from "three/webgpu";
import * as TSL from "three/tsl";

const { getCurrentStack, setCurrentStack } = TSL as unknown as { getCurrentStack(): object | null; setCurrentStack(stack: object | null): void };

type Stage = "setup" | "analyze" | "generate";
type ShaderStage = "fragment" | "vertex" | "compute";
interface NodeData {
  forceDeclaration?: boolean; assign?: boolean; statement?: boolean;
  stages?: Partial<Record<ShaderStage, ({ isStackNode?: boolean } | null)[]>>;
}
interface FlowNode {
  isStackNode?: boolean; isVarNode?: boolean; assignable?: boolean;
  build(builder: Builder, output?: unknown): unknown;
  getNodeType(builder: Builder): string;
  isDeadCode(builder: Builder): boolean;
}
interface Stack extends FlowNode {
  nodes: FlowNode[];
  outputNode: FlowNode | null;
  unusedCalls: Set<FlowNode> | null;
  _setupInspector(builder: Builder): void;
  _buildNode(builder: Builder, node: FlowNode, output?: unknown): void;
  _setupUnusedCalls(builder: Builder): void;
}
interface Flow { code: string; result?: unknown }
/** The part of `NodeBuilder` that `build` uses. */
export interface Builder {
  context: { position?: { isNode?: boolean } };
  flowNodes: Record<ShaderStage, FlowNode[]>;
  flowsData: { set(node: object, flow: Flow): void };
  flow: Flow;
  shaderStage: ShaderStage | null;
  objectSpecific: boolean;
  getDataFromNode(node: object, stage?: "any"): NodeData;
  getNodeProperties(node: object): { callsFunction?: boolean };
  isContextAssign(): boolean;
  setActiveStack(stack: object): void;
  removeActiveStack(stack: object): void;
  prebuild(): void;
  setBuildStage(stage: Stage | null): void;
  setShaderStage(stage: ShaderStage | null): void;
  flowNodeFromShaderStage(stage: ShaderStage, node: unknown): unknown;
  flowNode(node: FlowNode): unknown;
  buildCode(): void;
  buildUpdateNodes(): void;
}
interface State { usedTimes: number }
export interface RenderObject { initialCacheKey: unknown; material: THREE.Material; version: number }
export interface Nodes {
  get(object: object): { nodeBuilderState?: State };
  nodeBuilderCache: Map<unknown, State>;
  getForRenderCacheKey(object: RenderObject): unknown;
  _createNodeBuilder(object: RenderObject, material: THREE.Material): Builder;
  _createNodeBuilderState(builder: Builder): State;
}

/** Three has the same order in every stage. */
const shaders = ["fragment", "vertex", "compute"] as const;

/** Whether a value that can be assigned never was: it is generated where it is used. */
const expression = (builder: Builder, node: FlowNode) => {
  if (node.assignable !== true) return false;
  const data = builder.getDataFromNode(node);
  return data.forceDeclaration !== true && data.assign !== true && data.statement !== true;
};
const dead = (builder: Builder, node: FlowNode) => builder.getNodeProperties(node).callsFunction !== true && node.isDeadCode(builder);
const isStack = (node: FlowNode): node is Stack => node.isStackNode === true && !!(node as Stack).outputNode;

/** `StackNode.build` in the stages that take the statements in order. The body of a shader is one such stack, and its light
 * alone is as much work as many other shaders. */
function* stackSteps(builder: Builder, stack: Stack, stage: "setup" | "generate", output?: unknown): Generator<void, unknown> {
  const inside = <T>(work: () => T): T => {
    const previous = getCurrentStack();
    setCurrentStack(stack);
    builder.setActiveStack(stack);
    try {
      return work();
    } finally {
      setCurrentStack(previous);
      builder.removeActiveStack(stack);
    }
  };
  stack._setupInspector(builder);
  // (A statement can put others in front of it.)
  for (let i = 0; i < stack.nodes.length; i++) {
    const node = stack.nodes[i];
    if (expression(builder, node)) continue;
    if (stage === "generate") {
      if (dead(builder, node)) continue;
      const parents = builder.getDataFromNode(node, "any").stages?.[builder.shaderStage!];
      // What only a varying uses.
      if (node.isVarNode && parents?.length === 1 && parents[0]?.isStackNode) continue;
      inside(() => stack._buildNode(builder, node, "void"));
    } else inside(() => stack._buildNode(builder, node));
    yield;
  }
  return inside(() => {
    const out = stack.outputNode!;
    // (Three hands on what it was given, which for a setup is nothing.)
    const built = stage === "generate" ? out.build(builder, output) : out.build(builder);
    if (stage === "setup" && stack.unusedCalls !== null) stack._setupUnusedCalls(builder);
    return stage !== "generate" || out.getNodeType(builder) !== "void" ? built : undefined;
  });
}

/** `NodeBuilder.flowNode` of a stack. */
function* flowSteps(builder: Builder, stack: Stack): Generator<void, void> {
  const flow: Flow = { code: "" }, steps = stackSteps(builder, stack, "generate", stack.getNodeType(builder));
  for (;;) {
    const previous = builder.flow;
    builder.flow = flow;
    let step;
    try {
      step = steps.next();
    } finally {
      builder.flow = previous;
    }
    if (step.done) {
      flow.result = step.value;
      break;
    }
    yield;
  }
  builder.flowsData.set(stack, flow);
}

/** `NodeBuilder.build` of Three r188, which stops after each statement of a shader. */
export function* buildSteps(builder: Builder): Generator<void, void> {
  builder.prebuild();
  for (const stage of ["setup", "analyze", "generate"] as const) {
    builder.setBuildStage(stage);
    const { position } = builder.context;
    if (position?.isNode) builder.flowNodeFromShaderStage("vertex", position);
    for (const shader of shaders) {
      builder.setShaderStage(shader);
      for (const node of builder.flowNodes[shader]) {
        const apart = stage !== "analyze" && isStack(node) && !builder.isContextAssign();
        if (stage === "generate") {
          if (apart) yield* flowSteps(builder, node as Stack);
          else builder.flowNode(node);
        } else if (apart) yield* stackSteps(builder, node as Stack, "setup");
        else node.build(builder);
        yield;
      }
    }
  }
  builder.setBuildStage(null);
  builder.setShaderStage(null);
  builder.buildCode();
  builder.buildUpdateNodes();
}

/** The shaders that are being built. */
export class ShaderSteps {
  private readonly nodes: () => Nodes | undefined;
  private readonly now: () => number;
  private readonly open = new WeakMap<object, { key: unknown; version: number; builder: Builder; steps: Generator<void, void> }>();

  constructor(nodes: () => Nodes | undefined, now = () => performance.now()) {
    this.nodes = nodes;
    this.now = now;
  }

  /** Goes on with the shaders of a draw for about `ms`, at least one step, and none for 0. True once the draw finds them
   * built, or has to build them itself. */
  advance(object: RenderObject, ms: number): boolean {
    const nodes = this.nodes();
    if (!nodes) return true;
    const data = nodes.get(object), key = nodes.getForRenderCacheKey(object);
    if (data.nodeBuilderState || nodes.nodeBuilderCache.has(key)) {
      this.open.delete(object);
      return true;
    }
    if (ms <= 0) return false;
    const start = this.now();
    let work = this.open.get(object);
    try {
      // What was edited meanwhile starts again.
      if (work?.key !== key || work?.version !== object.material.version) {
        const builder = nodes._createNodeBuilder(object, object.material);
        work = { key, version: object.material.version, builder, steps: buildSteps(builder) };
        this.open.set(object, work);
      }
      do {
        if (!work!.steps.next().done) continue;
        this.open.delete(object);
        const state = nodes._createNodeBuilderState(work!.builder);
        if (work!.builder.objectSpecific) {
          state.usedTimes++;
          data.nodeBuilderState = state;
        } else nodes.nodeBuilderCache.set(key, state);
        return true;
      } while (this.now() - start < ms);
      return false;
    } catch {
      // The draw builds it in one go, and reports what is wrong with it.
      this.open.delete(object);
      return true;
    }
  }
}
