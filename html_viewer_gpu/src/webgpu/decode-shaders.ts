import { shader } from "../shader-source.js";
import { scan256Inclusive } from "./radix-sort.js";

export const EPSILON = 1e-8;
export const WORKGROUP = 256;
export const SCAN_KPT = 4;
export const SCAN_BLOCK = WORKGROUP * SCAN_KPT;
// Per-splat position record: world xyz plus the coarse delta packed as two
// f16 pairs. Nothing pads it — a wider stride is pure read bandwidth.
export const POSITION_RECORD_F32 = 5;
export const progressiveDecodeDefaultBits = {
  positionDetail: 1 << 0,
  baseColor: 1 << 1,
  opacity: 1 << 2,
  scales: 1 << 3,
  rotations: 1 << 4,
} as const;

export const worldDecodeShader = shader`
const EPSILON: f32 = ${EPSILON};

struct Uniforms {
  head: vec4<u32>,          // gridSide, activeCount, progressive defaults, _
  obsA: vec4<f32>,          // meansLo, meansHi, opacityLo, opacityHi
  obsB: vec4<f32>,          // scaleLo, scaleHi, quatLo, quatHi
  obsC: vec4<f32>,          // sh0Lo, sh0Hi, opacityMin, opacityMax
  meansMin: vec4<f32>,
  meansMax: vec4<f32>,
  scaleMin: vec4<f32>,
  scaleMax: vec4<f32>,
  quatMin: vec4<f32>,       // channel order = stored (w, x, y, z)
  quatMax: vec4<f32>,
  sh0Min: vec4<f32>,
  sh0Max: vec4<f32>,
  scenePos: vec4<f32>,      // scene translation (xyz)
  sceneRot: vec4<f32>,      // scene rotation quaternion (x, y, z, w), normalized
  coarseObs: vec4<f32>,     // meansLo, meansHi, _, _
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> activeIndices: array<u32>;
@group(0) @binding(2) var<storage, read_write> outPositions: array<f32>;
@group(0) @binding(3) var<storage, read_write> outQuats: array<u32>;
@group(0) @binding(4) var<storage, read_write> outScales: array<u32>;
// sh0.xyz + opacity interleaved (vec4 stride) — keeps Stage-1 within the
// 8-storage-buffers-per-stage WebGPU default limit.
@group(0) @binding(5) var<storage, read_write> outSh0Opacity: array<u32>;
@group(0) @binding(6) var meansLowTex: texture_2d<f32>;
@group(0) @binding(7) var meansHighTex: texture_2d<f32>;
@group(0) @binding(8) var opacitiesTex: texture_2d<f32>;
@group(0) @binding(9) var scalesTex: texture_2d<f32>;
@group(0) @binding(10) var quatsTex: texture_2d<f32>;
@group(0) @binding(11) var sh0Tex: texture_2d<f32>;

fn normObs(value: f32, lo: f32, hi: f32) -> f32 {
  return (value - lo) / (hi - lo + EPSILON);
}
fn lerpf(a: f32, b: f32, t: f32) -> f32 { return a * (1.0 - t) + b * t; }
fn bytes3(texel: vec4<f32>) -> vec3<f32> { return round(texel.xyz * 255.0); }
fn bytes4(texel: vec4<f32>) -> vec4<f32> { return round(texel * 255.0); }
fn signedExpm1(v: f32) -> f32 { return sign(v) * (exp(abs(v)) - 1.0); }
fn normalizeQuat(q: vec4<f32>) -> vec4<f32> {
  let l = length(q);
  if (l == 0.0) { return q; }
  return q / l;
}
fn rotateVecByQuat(v: vec3<f32>, qin: vec4<f32>) -> vec3<f32> {
  let q = normalizeQuat(qin);
  let xyz = q.xyz;
  let w = q.w;
  return 2.0 * dot(xyz, v) * xyz + (w * w - dot(xyz, xyz)) * v + 2.0 * w * cross(xyz, v);
}
fn mulQuat(a: vec4<f32>, b: vec4<f32>) -> vec4<f32> {
  return normalizeQuat(vec4<f32>(
    a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
    a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
    a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
    a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
  ));
}
fn useDefault(bit: u32) -> bool { return (u.head.z & bit) != 0u; }

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let activeCount = u.head.y;
  if (i >= activeCount) { return; }

  let gridSide = u.head.x;
  let src = activeIndices[i];
  let c = vec2<i32>(i32(src % gridSide), i32(src / gridSide));

  let meansLo = u.obsA.x; let meansHi = u.obsA.y;
  let opacityLo = u.obsA.z; let opacityHi = u.obsA.w;
  let scaleLo = u.obsB.x; let scaleHi = u.obsB.y;
  let quatLo = u.obsB.z; let quatHi = u.obsB.w;
  let sh0Lo = u.obsC.x; let sh0Hi = u.obsC.y;
  let opacityMin = u.obsC.z; let opacityMax = u.obsC.w;

  let mLow = select(
    bytes3(textureLoad(meansLowTex, c, 0)),
    vec3<f32>(128.0),
    useDefault(${progressiveDecodeDefaultBits.positionDetail}u),
  );
  let mHigh = bytes3(textureLoad(meansHighTex, c, 0));
  let combined = mLow + 256.0 * mHigh;
  let combinedCoarse = vec3<f32>(128.0) + 256.0 * mHigh;

  let sc = bytes3(textureLoad(scalesTex, c, 0));
  let qq = bytes4(textureLoad(quatsTex, c, 0));
  let dc = bytes3(textureLoad(sh0Tex, c, 0));
  let op = round(textureLoad(opacitiesTex, c, 0).x * 255.0);

  var localMean: vec3<f32>;
  var localCoarseMean: vec3<f32>;
  var scaleOut: vec3<f32>;
  var sh0Out: vec3<f32>;
  for (var k = 0u; k < 3u; k += 1u) {
    let mNorm = normObs(combined[k], meansLo, meansHi);
    localMean[k] = signedExpm1(lerpf(u.meansMin[k], u.meansMax[k], mNorm));
    let coarseNorm = normObs(combinedCoarse[k], u.coarseObs.x, u.coarseObs.y);
    localCoarseMean[k] = signedExpm1(lerpf(u.meansMin[k], u.meansMax[k], coarseNorm));

    let sNorm = normObs(sc[k], scaleLo, scaleHi);
    scaleOut[k] = select(
      exp(lerpf(u.scaleMin[k], u.scaleMax[k], sNorm)),
      0.002,
      useDefault(${progressiveDecodeDefaultBits.scales}u),
    );

    let dNorm = normObs(dc[k], sh0Lo, sh0Hi);
    sh0Out[k] = select(
      lerpf(u.sh0Min[k], u.sh0Max[k], dNorm),
      0.0,
      useDefault(${progressiveDecodeDefaultBits.baseColor}u),
    );
  }

  // quaternion: stored (w, x, y, z); keep decoded magnitude, reorder to
  // (x, y, z, w) to match the reference's localQuats before scene compose.
  var enc: vec4<f32>;
  for (var k = 0u; k < 4u; k += 1u) {
    let qNorm = normObs(qq[k], quatLo, quatHi);
    enc[k] = lerpf(u.quatMin[k], u.quatMax[k], qNorm);
  }
  let localQuatXyzw = select(
    vec4<f32>(enc.y, enc.z, enc.w, enc.x),
    vec4<f32>(0.0, 0.0, 0.0, 1.0),
    useDefault(${progressiveDecodeDefaultBits.rotations}u),
  );

  // Bake the scene transform: world mean = rotate(local) + translate,
  // world quat = sceneRot * localQuat (normalized). Mirrors sog-xt-splats.js.
  let worldMean = rotateVecByQuat(localMean, u.sceneRot) + u.scenePos.xyz;
  let coarseWorldMean = rotateVecByQuat(localCoarseMean, u.sceneRot) + u.scenePos.xyz;
  let worldQuat = mulQuat(u.sceneRot, localQuatXyzw);

  let oNorm = normObs(op, opacityLo, opacityHi);
  let logit = lerpf(opacityMin, opacityMax, oNorm);
  let opacity = select(
    1.0 / (1.0 + exp(-logit)),
    1.0,
    useDefault(${progressiveDecodeDefaultBits.opacity}u),
  );

  let o3 = i * ${POSITION_RECORD_F32}u;
  outPositions[o3 + 0u] = worldMean.x;
  outPositions[o3 + 1u] = worldMean.y;
  outPositions[o3 + 2u] = worldMean.z;
  let detail = worldMean - coarseWorldMean;
  outPositions[o3 + 3u] = bitcast<f32>(pack2x16float(detail.xy));
  outPositions[o3 + 4u] = bitcast<f32>(pack2x16float(vec2<f32>(detail.z, 0.0)));
  let o2 = i * 2u;
  outScales[o2 + 0u] = pack2x16float(scaleOut.xy);
  outScales[o2 + 1u] = pack2x16float(vec2<f32>(scaleOut.z, 0.0));
  outSh0Opacity[o2 + 0u] = pack2x16float(sh0Out.xy);
  outSh0Opacity[o2 + 1u] = pack2x16float(vec2<f32>(sh0Out.z, opacity));
  outQuats[o2 + 0u] = pack2x16float(worldQuat.xy);
  outQuats[o2 + 1u] = pack2x16float(worldQuat.zw);
}
`;

// Builds the 12-vec4 shared uniform block (obs + meta ranges) used by both
// decode variants. Returns an ArrayBuffer sized `bytes` (>= 192).

export const shPaletteShader = shader`
const EPSILON: f32 = ${EPSILON};

struct Uniforms {
  head: vec4<u32>,   // centroidSide, tileRows, tileCols, totalScalars
  base: vec4<u32>,   // paletteOffset (in u32 elements), _, _, _
  obs: vec4<f32>,    // observedLo, observedHi, _, _
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> ranges: array<f32>;  // mins[coeffCount], maxs[coeffCount]
@group(0) @binding(2) var<storage, read_write> shData: array<u32>;
@group(0) @binding(3) var centroidsTex: texture_2d<f32>;

fn decodeScalar(idx: u32) -> f32 {
  let centroidSide = u.head.x;
  let tileRows = u.head.y;
  let tileCols = u.head.z;
  let tileArea = tileRows * tileCols;
  let coeffCount = tileArea * 3u;

  let centroid = idx / coeffCount;
  let k = idx % coeffCount;          // channel * tileArea + tileCoeff
  let channel = k / tileArea;
  let tileCoeff = k % tileArea;
  let tileRow = tileCoeff / tileCols;
  let tileCol = tileCoeff % tileCols;
  let row = centroid / centroidSide;
  let col = centroid % centroidSide;

  let px = vec2<i32>(
    i32(tileCol * centroidSide + col),
    i32(tileRow * centroidSide + row),
  );
  let raw = round(textureLoad(centroidsTex, px, 0)[channel] * 255.0);
  let norm = (raw - u.obs.x) / (u.obs.y - u.obs.x + EPSILON);
  return mix(ranges[k], ranges[coeffCount + k], norm);
}

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let word = gid.x;
  let tileArea = u.head.y * u.head.z;
  let coeffCount = tileArea * 3u;
  let packedCoeffCount = (coeffCount + 1u) / 2u;
  let centroid = word / packedCoeffCount;
  let pairInRow = word % packedCoeffCount;
  let scalar0 = centroid * coeffCount + pairInRow * 2u;
  if (scalar0 >= u.head.w) { return; }

  let scalar1 = scalar0 + 1u;
  let lo = decodeScalar(scalar0);
  var hi = 0.0;
  if (pairInRow * 2u + 1u < coeffCount) {
    hi = decodeScalar(scalar1);
  }
  shData[u.base.x + word] = pack2x16float(vec2<f32>(lo, hi));
}
`;

// Per-splat SH label lookup: shData[i] = labels(g)·centroidSide + labels(r),
// the palette row index for splat i (mirrors the reference's paletteBase).
export const shLabelShader = shader`
struct Uniforms {
  head: vec4<u32>,   // gridSide, activeCount, centroidSide, _
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<storage, read> activeIndices: array<u32>;
@group(0) @binding(2) var<storage, read_write> shData: array<u32>;
@group(0) @binding(3) var labelsTex: texture_2d<f32>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= u.head.y) { return; }
  let src = activeIndices[i];
  let c = vec2<i32>(i32(src % u.head.x), i32(src / u.head.x));
  let texel = vec4<u32>(round(textureLoad(labelsTex, c, 0) * 255.0));
  shData[i] = texel.y * u.head.z + texel.x;
}
`;

const loadPrepConstants = shader`
const WG: u32 = ${WORKGROUP}u;
const SCAN_KPT: u32 = ${SCAN_KPT}u;
const SCAN_BLOCK: u32 = ${SCAN_BLOCK}u;

struct Prep {
  gridEntries: u32,
  gridSide: u32,
  blockCount: u32,
  topBlockCount: u32,
};
`;

export const maskLocalScanShader = shader`
${loadPrepConstants}
@group(0) @binding(0) var<uniform> prep: Prep;
@group(0) @binding(1) var maskTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> localRanks: array<u32>;
@group(0) @binding(3) var<storage, read_write> blockSums: array<u32>;
@group(0) @binding(4) var<storage, read_write> activeCount: atomic<u32>;

var<workgroup> part: array<u32, WG>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let idx = wid.x * WG + tid;
  var isActive = 0u;
  if (idx < prep.gridEntries) {
    let c = vec2<i32>(i32(idx % prep.gridSide), i32(idx / prep.gridSide));
    isActive = select(0u, 1u, round(textureLoad(maskTex, c, 0).x * 255.0) > 0.0);
  }
  part[tid] = isActive;
  workgroupBarrier();
${scan256Inclusive("part")}
  if (idx < prep.gridEntries) {
    localRanks[idx] = part[tid] - isActive;
  }
  if (tid == WG - 1u) {
    blockSums[wid.x] = part[tid];
    atomicAdd(&activeCount, part[tid]);
  }
}
`;

export const scanBlockSumsShader = shader`
${loadPrepConstants}
@group(0) @binding(0) var<uniform> prep: Prep;
@group(0) @binding(1) var<storage, read_write> blockSums: array<u32>;
@group(0) @binding(2) var<storage, read_write> topSums: array<u32>;

var<workgroup> part: array<u32, WG>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let base = wid.x * SCAN_BLOCK;
  var vals: array<u32, SCAN_KPT>;
  var pref: array<u32, SCAN_KPT>;
  var running = 0u;
  for (var k = 0u; k < SCAN_KPT; k += 1u) {
    let slot = base + tid * SCAN_KPT + k;
    var v = 0u;
    if (slot < prep.blockCount) { v = blockSums[slot]; }
    vals[k] = v;
    pref[k] = running;
    running += v;
  }
  part[tid] = running;
  workgroupBarrier();
${scan256Inclusive("part")}
  let threadBase = part[tid] - running;
  if (tid == WG - 1u) { topSums[wid.x] = part[tid]; }
  for (var k = 0u; k < SCAN_KPT; k += 1u) {
    let slot = base + tid * SCAN_KPT + k;
    if (slot < prep.blockCount) { blockSums[slot] = threadBase + pref[k]; }
  }
}
`;

export const scanTopSumsShader = shader`
${loadPrepConstants}
@group(0) @binding(0) var<uniform> prep: Prep;
@group(0) @binding(1) var<storage, read_write> topSums: array<u32>;

var<workgroup> part: array<u32, WG>;

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  var vals: array<u32, SCAN_KPT>;
  var pref: array<u32, SCAN_KPT>;
  var running = 0u;
  for (var k = 0u; k < SCAN_KPT; k += 1u) {
    let slot = tid * SCAN_KPT + k;
    var v = 0u;
    if (slot < prep.topBlockCount) { v = topSums[slot]; }
    vals[k] = v;
    pref[k] = running;
    running += v;
  }
  part[tid] = running;
  workgroupBarrier();
${scan256Inclusive("part")}
  let threadBase = part[tid] - running;
  for (var k = 0u; k < SCAN_KPT; k += 1u) {
    let slot = tid * SCAN_KPT + k;
    if (slot < prep.topBlockCount) { topSums[slot] = threadBase + pref[k]; }
  }
}
`;

export const addBlockOffsetsShader = shader`
${loadPrepConstants}
@group(0) @binding(0) var<uniform> prep: Prep;
@group(0) @binding(1) var<storage, read_write> blockSums: array<u32>;
@group(0) @binding(2) var<storage, read> topSums: array<u32>;

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let block = gid.x;
  if (block >= prep.blockCount) { return; }
  blockSums[block] = blockSums[block] + topSums[block / SCAN_BLOCK];
}
`;

export const scatterActiveShader = shader`
${loadPrepConstants}
@group(0) @binding(0) var<uniform> prep: Prep;
@group(0) @binding(1) var maskTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> localRanks: array<u32>;
@group(0) @binding(3) var<storage, read> blockSums: array<u32>;
@group(0) @binding(4) var<storage, read_write> activeIndices: array<u32>;

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= prep.gridEntries) { return; }
  let c = vec2<i32>(i32(idx % prep.gridSide), i32(idx / prep.gridSide));
  if (round(textureLoad(maskTex, c, 0).x * 255.0) <= 0.0) { return; }
  let block = idx / WG;
  activeIndices[blockSums[block] + localRanks[idx]] = idx;
}
`;

export const observedReduceShader = shader`
${loadPrepConstants}
@group(0) @binding(0) var<uniform> prep: Prep;
@group(0) @binding(1) var meansLowTex: texture_2d<f32>;
@group(0) @binding(2) var meansHighTex: texture_2d<f32>;
@group(0) @binding(3) var opacitiesTex: texture_2d<f32>;
@group(0) @binding(4) var scalesTex: texture_2d<f32>;
@group(0) @binding(5) var quatsTex: texture_2d<f32>;
@group(0) @binding(6) var sh0Tex: texture_2d<f32>;
@group(0) @binding(7) var<storage, read_write> observed: array<atomic<u32>>;

fn b4(t: vec4<f32>) -> vec4<u32> { return vec4<u32>(round(t * 255.0)); }
fn minmax(slot: u32, v: u32) {
  atomicMin(&observed[slot * 2u], v);
  atomicMax(&observed[slot * 2u + 1u], v);
}

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= prep.gridEntries) { return; }
  let c = vec2<i32>(i32(idx % prep.gridSide), i32(idx / prep.gridSide));
  let ml = b4(textureLoad(meansLowTex, c, 0));
  let mh = b4(textureLoad(meansHighTex, c, 0));
  let op = b4(textureLoad(opacitiesTex, c, 0));
  let sc = b4(textureLoad(scalesTex, c, 0));
  let qq = b4(textureLoad(quatsTex, c, 0));
  let dc = b4(textureLoad(sh0Tex, c, 0));
  for (var k = 0u; k < 3u; k += 1u) { minmax(0u, ml[k] + 256u * mh[k]); }
  minmax(1u, op.x);
  for (var k = 0u; k < 3u; k += 1u) { minmax(2u, sc[k]); }
  for (var k = 0u; k < 4u; k += 1u) { minmax(3u, qq[k]); }
  for (var k = 0u; k < 3u; k += 1u) { minmax(4u, dc[k]); }
}
`;

export const centroidObservedReduceShader = shader`
const WG: u32 = ${WORKGROUP}u;

struct Plane {
  entries: u32,
  width: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> plane: Plane;
@group(0) @binding(1) var shNTex: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> observed: array<atomic<u32>>;

fn b4(t: vec4<f32>) -> vec4<u32> { return vec4<u32>(round(t * 255.0)); }
fn minmax(slot: u32, v: u32) {
  atomicMin(&observed[slot * 2u], v);
  atomicMax(&observed[slot * 2u + 1u], v);
}

@compute @workgroup_size(WG)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx >= plane.entries) { return; }
  let c = vec2<i32>(i32(idx % plane.width), i32(idx / plane.width));
  let sh = b4(textureLoad(shNTex, c, 0));
  for (var k = 0u; k < 3u; k += 1u) { minmax(5u, sh[k]); }
}
`;
