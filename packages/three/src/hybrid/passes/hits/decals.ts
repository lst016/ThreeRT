import { decalIn, hitIn, materialIn, materialOf } from "../../tables/materials/layout.ts";

const row = hitIn("row"), decal = decalIn("row"), props = materialIn("props");
// Reuse the hardware spatial index, geometry and material tables. Bit 8
// isolates projected surfaces from physical occluders. ForceNonOpaque lets
// us test depth, orientation and coverage before blending in render order.
// The query only finds out which surfaces those are, and their materials come after its end. A whole material with its
// textures would be a lot to do in the middle of a traversal, for every surface that it meets. One that turns out to be
// transparent there has taken a place, so a pixel keeps some more than the four that it blends.
const kept = 6, blended = 4;
export const decalsWGSL = /* wgsl */ `
struct DecalHit {
  // The transposed matrix. Its inverse is made again from it.
  model: mat3x4f,
  b: vec2f, t: f32, distance: f32,
  part: u32, primitive: u32, front: u32,
}
struct DecalLayer { base: vec4f, emission: vec3f, normal: vec3f, finish: vec4f }

// The place in the render order: the order itself, and the slot and group of equal ones.
fn decalAbove(order: f32, owner: vec2u, other: f32, otherOwner: vec2u) -> bool {
  return order > other || (order == other && (owner.x > otherOwner.x || (owner.x == otherOwner.x && owner.y > otherOwner.y)));
}
fn decalInverse(m: mat4x3f) -> mat4x3f {
  let x = cross(m[1], m[2]);
  let y = cross(m[2], m[0]);
  let z = cross(m[0], m[1]);
  let turn = transpose(mat3x3f(x, y, z)) * (1.0 / dot(m[0], x));
  return mat4x3f(turn[0], turn[1], turn[2], -(turn * m[3]));
}

fn projected(p: vec3f, ng: vec3f, view: vec3f, base: HitMaterial, depth: u32) -> HitMaterial {
  let reach = params.decalDepth;
  var hits: array<DecalHit, ${kept}>;
  var orders: array<f32, ${kept}>;
  var owners: array<vec2u, ${kept}>;
  var count = 0u;
  var q: ray_query;
  rayQueryInitialize(&q, scene, RayDesc(2u, 8u, 0.0, 2.0 * reach, p + ng * reach, -ng));
  while (rayQueryProceed(&q)) {
    // Nothing reads what this query commits. It only ends sooner.
    if (rayBudgetSpent()) { rayQueryConfirmIntersection(&q); continue; }
    let c = rayQueryGetCandidateIntersection(&q);
    let resolved = resolveHit(c.instance_custom_data, c.geometry_index, c.primitive_index);
    let row = resolved.row;
    let distance = abs(reach - c.t);
    if (${decal.depth} >= 0.0 || distance > -${decal.depth}) { continue; }
    let side = floor(${decal.facing} * 0.5);
    if ((side == 0.0 && !c.front_face) || (side == 1.0 && c.front_face)) { continue; }
    let tri = triangles[placeOf(${row.normals}) + resolved.copyOffset + resolved.triangle];
    let normal = normalize((transpose(c.world_to_object) * unpack(tri.w)).xyz);
    if (abs(dot(normal,ng)) < ${decal.facing} - side*2.0) { continue; }
    let order = ${decal.order};
    let owner = vec2u(c.instance_custom_data, resolved.group);
    // It takes the place of its own surface if it is closer, a free one, or the one of the lowest.
    var place = ${kept}u;
    var lowest = 0u;
    for (var i = 0u; i < count; i++) {
      if (all(owners[i] == owner)) { place = i; }
      if (decalAbove(orders[lowest], owners[lowest], orders[i], owners[i])) { lowest = i; }
    }
    if (place < count) {
      if (hits[place].distance <= distance) { continue; }
    } else if (count < ${kept}u) {
      place = count;
      count += 1u;
    } else {
      if (!decalAbove(order, owner, orders[lowest], owners[lowest])) { continue; }
      place = lowest;
    }
    orders[place] = order;
    owners[place] = owner;
    hits[place] = DecalHit(transpose(c.object_to_world), c.barycentrics, c.t, distance,
      c.geometry_index, c.primitive_index, select(0u, 1u, c.front_face));
  }
  if (count == 0u) { return base; }

  let prior = hitState();
  var layers: array<DecalLayer, ${blended}>;
  var found = 0u;
  var left = (1u << count) - 1u;
  // From the highest one down.
  for (var n = 0u; n < count && found < ${blended}u; n++) {
    var top = firstTrailingBit(left);
    for (var i = top + 1u; i < count; i++) {
      if ((left & (1u << i)) != 0u && decalAbove(orders[i], owners[i], orders[top], owners[top])) { top = i; }
    }
    left &= ~(1u << top);
    let hit = hits[top];
    rayFront = hit.front != 0u;
    rayModel = transpose(hit.model);
    rayInverse = decalInverse(rayModel);
    let h = readSurface(resolveHit(owners[top].x, hit.part, hit.primitive), hit.b, p + ng * (reach-hit.t), -view, depth);
    let row = h.row;
    let props = ${materialOf("row")};
    let finish = decalSurface(h.input,row,props);
    let m = finish.value;
    let a = saturate(m.opacity * ${props.opacity} * h.input.custom.w *
      mapAt(${props.alphaMap}, h.uv, true).r);
    if (!finish.fx.keep || finish.fx.drop || a <= finish.fx.cut) { continue; }
    let lit = ${row.unlit} < 0.5;
    layers[found] = DecalLayer(vec4f(select(vec3f(0),m.base,lit),a),m.emissive,
      select(base.value.normal,m.normal,${props.normalMap} > 0.0),
      vec4f(m.roughness,m.metallic,select(0.0,m.specular,lit),finish.coat.x));
    found += 1u;
  }
  restoreHit(prior);
  var out = base;
  for (var j = found; j > 0u; j--) {
    let layer = layers[j-1u];
    let a = layer.base.w;
    out.value.base = mix(out.value.base, layer.base.xyz, a);
    out.value.emissive = mix(out.value.emissive, layer.emission, a);
    out.value.roughness = mix(out.value.roughness, layer.finish.x, a);
    out.value.metallic = mix(out.value.metallic, layer.finish.y, a);
    out.value.specular = mix(out.value.specular, layer.finish.z, a);
    out.value.normal = normalize(mix(out.value.normal, layer.normal, a));
    out.coat.x = mix(out.coat.x, layer.finish.w, a);
  }
  return out;
}
`;
