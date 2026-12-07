// The copyright in this software is being made available under the Clear BSD License, see LICENSE.
// No patent rights, trademark rights and/or other Intellectual Property Rights other than the copyrights
// concerning the Software are granted under this license.
//
// Copyright (c) 2025-2026, Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V. & The ffsplat Authors.
// SPDX-License-Identifier: BSD-3-Clause-Clear AND MIT
// Contains blocks adapted from the PlayCanvas engine (MIT, Copyright (c) 2011-2026 PlayCanvas Ltd.), marked in
// place; see THIRD_PARTY_NOTICES.md.

// Stage-1 compute pass: cull + project + shade, one thread per splat.
//
// Mirrors the WebGL2 projection and its gsplat-matching footprint (eps2d
// dilation, opacity-aware quad extent). It runs once per splat in a compute
// pass instead of per-vertex. Each survivor atomically
// appends to the visible set and writes:
//   - a pre-shaded render record { centerClip, axis1, axis2, colorLinear,
//     alpha, uvScale } consumed by the vertex-pulling draw, and
//   - a sort record: key = positive camera depth mapped so that an
//     ASCENDING sort orders farthest-first (correct back-to-front for the
//     premultiplied "over" blend), value = splatId.
// Records are keyed by splatId so that the sorted value list can be reused
// while the camera moves. Culled splats leave an alpha-zero record behind.
//
// Color = 0.5 + sh0·SH_C0 + evalSH(view dir), clamped ≥ 0, evaluated with the
// view direction rotated into the scene's LOCAL frame (the SH coefficients are
// stored pre-scene-transform), exactly as the WebGL2 backend does. The color is
// stored and blended in the as-trained ("gamma") space — the same space gsplat
// and the WebGL2 backend blend in — and the presenter blit passes it through
// without sRGB re-encoding.
//
// Record layout: stride 16 floats (64 bytes) per splat, one cache line.
// Written and read as four aligned vec4s:
//   [0] centerClip.xyzw
//   [1] axis1.xy, axis2.xy  (clip-space half-extents, already ×clip)
//   [2] color.rgb, alpha    (as-trained space, blended directly; 0 = culled)
//   [3] uvScale, pad, pad, pad  (Gaussian-uv extent = the opacity clip factor)

import { POSITION_RECORD_F32 } from "./decode-shaders.js";
import { shader } from "../shader-source.js";
import { SH_C0 } from "../sog-xt-splats.js";

export const RECORD_STRIDE_F32 = 16;
// The record is addressed as four vec4s rather than sixteen floats: the stride
// is 16 floats and the buffer base is aligned, so every record starts on a vec4
// boundary and the whole 64 B is four aligned vector accesses.
export const RECORD_STRIDE_VEC4 = RECORD_STRIDE_F32 / 4;
const DEFAULT_ATTRIBUTE_FADES = [1, 1, 1, 1, 1] as const;
const stage1CameraScratch = new ArrayBuffer(256);
const stage1CameraFloats = new Float32Array(stage1CameraScratch);
const stage1CameraUint32 = new Uint32Array(stage1CameraScratch);

const stage1Shader = (radiusClip: number) => shader`
const SH_C0: f32 = ${SH_C0};
const REC: u32 = ${RECORD_STRIDE_VEC4}u;
const SQRT_8: f32 = 2.8284271247461903;
const RADIUS_CLIP: f32 = ${radiusClip};
const GUARD_BAND: f32 = 1.15;

struct Cam {
  view: mat4x4<f32>,
  proj: mat4x4<f32>,
  viewport: vec4<f32>,     // width, height, 1/width, 1/height
  cameraPos: vec4<f32>,    // xyz, _
  sceneRotInv: vec4<f32>,  // inverse scene rotation (xyzw), normalized
  misc: vec4<u32>,         // count, unused, shTileArea, sort/morph flags
  depthRange: vec4<f32>,   // log(minDepth), 1/logDepthRange, unused, unused
  recordBase: u32,
  fadeAlpha: f32,
  attributeFades: vec4<f32>, // shDc, shAc, scales, rotations
  opacityFade: f32,
  pointScale: f32,
  selectedIndex: u32,
  positionDetailFade: f32,
};

// 8 storage buffers — exactly the WebGPU default per-stage limit; sh0+opacity
// share a vec4-stride buffer and the SH palette rides in shData (indices in
// [0, count), palette scalars as packed f16 pairs from element count on).
@group(0) @binding(0) var<uniform> cam: Cam;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read> quats: array<u32>;
@group(0) @binding(3) var<storage, read> scales: array<u32>;
@group(0) @binding(4) var<storage, read> sh0Opacity: array<u32>;
@group(0) @binding(5) var<storage, read> shData: array<u32>;
@group(0) @binding(6) var<storage, read_write> records: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> keys: array<u32>;
struct Survivors {
  counter: atomic<u32>,
  pad: array<u32, 63>,
  values: array<u32>,
};
@group(0) @binding(8) var<storage, read_write> survivors: Survivors;

// Scalar-first (w, x, y, z). Same code as the WebGL2 renderer's quatWxyzToMat3,
// which is adapted from the PlayCanvas engine (MIT),
// src/scene/shader-lib/glsl/chunks/gsplat/vert/gsplatQuatToMat3.js (quatToMat3).
fn quatWxyzToMat3(quaternionWxyz: vec4<f32>) -> mat3x3<f32> {
  let q = quaternionWxyz;
  let q2 = q + q;
  let x = q2.x * q.w;
  let y = q2.y * q;
  let z = q2.z * q;
  let w = q2.w * q.w;
  return mat3x3<f32>(
    1.0 - z.z - w,
    y.z + x,
    y.w - z.x,
    y.z - x,
    1.0 - y.y - w,
    z.w + y.x,
    y.w + z.x,
    z.w - y.x,
    1.0 - y.y - z.z,
  );
}

// rotateVector expects vector-first (x, y, z, w). Ported verbatim from the
// WebGL2 renderer's rotateVectorByQuaternionXyzw.
fn rotateVecByQuatXyzw(vector: vec3<f32>, quaternionXyzw: vec4<f32>) -> vec3<f32> {
  let q = normalize(quaternionXyzw);
  let xyz = q.xyz;
  let w = q.w;
  return 2.0 * dot(xyz, vector) * xyz +
    (w * w - dot(xyz, xyz)) * vector +
    2.0 * w * cross(xyz, vector);
}

fn unpackLow(word: u32) -> f32 { return unpack2x16float(word).x; }
fn unpackScalar(base: u32, scalar: u32) -> f32 {
  let pair = unpack2x16float(shData[base + scalar / 2u]);
  return select(pair.x, pair.y, (scalar & 1u) == 1u);
}

// SH-rest palette fetch: palette rows are channel-major per centroid
// ([R0..R14, G0..G14, B0..B14]); coefficient k of splat-row base as vec3.
// Palette scalars live in shData as packed f16 pairs (see decode).
fn shCoeff(base: u32, tileArea: u32, k: u32) -> vec3<f32> {
  return vec3<f32>(
    unpackScalar(base, k),
    unpackScalar(base, tileArea + k),
    unpackScalar(base, 2u * tileArea + k),
  );
}

// Degree-3 SH-rest evaluation (15 coefficients), the same as the WebGL2
// renderer's evalSH, whose coefficient order and signs are adapted from the
// PlayCanvas engine (MIT), src/scene/shader-lib/glsl/chunks/gsplat/vert/gsplatEvalSH.js.
// Returns 0 when no SH-rest data is bound.
fn evalSH(i: u32, dir: vec3<f32>) -> vec3<f32> {
  let tileArea = cam.misc.z;
  if (tileArea < 15u) { return vec3<f32>(0.0); }
  // shData[i] = palette row; rows start after the count row-indices.
  let packedRowWords = (tileArea * 3u + 1u) / 2u;
  let base = cam.misc.x + shData[i] * packedRowWords;

  let x = dir.x;
  let y = dir.y;
  let z = dir.z;

  var result = 0.4886025119029199 *
    (-shCoeff(base, tileArea, 0u) * y +
      shCoeff(base, tileArea, 1u) * z -
      shCoeff(base, tileArea, 2u) * x);

  let xx = x * x;
  let yy = y * y;
  let zz = z * z;
  let xy = x * y;
  let yz = y * z;
  let xz = x * z;

  result +=
    shCoeff(base, tileArea, 3u) * (1.0925484305920792 * xy) +
    shCoeff(base, tileArea, 4u) * (-1.0925484305920792 * yz) +
    shCoeff(base, tileArea, 5u) *
      (0.31539156525252005 * (2.0 * zz - xx - yy)) +
    shCoeff(base, tileArea, 6u) * (-1.0925484305920792 * xz) +
    shCoeff(base, tileArea, 7u) * (0.5462742152960396 * (xx - yy));

  result +=
    shCoeff(base, tileArea, 8u) *
      (-0.5900435899266435 * y * (3.0 * xx - yy)) +
    shCoeff(base, tileArea, 9u) * (2.890611442640554 * xy * z) +
    shCoeff(base, tileArea, 10u) *
      (-0.4570457994644658 * y * (4.0 * zz - xx - yy)) +
    shCoeff(base, tileArea, 11u) *
      (0.3731763325901154 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy)) +
    shCoeff(base, tileArea, 12u) *
      (-0.4570457994644658 * x * (4.0 * zz - xx - yy)) +
    shCoeff(base, tileArea, 13u) *
      (1.445305721320277 * z * (xx - yy)) +
    shCoeff(base, tileArea, 14u) *
      (-0.5900435899266435 * x * (xx - 3.0 * yy));

  return result;
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= cam.misc.x) { return; }

  // Every in-range thread clears its stable record slot before any cull.
  let recordIndex = cam.recordBase + i;
  let recordOffset = recordIndex * REC;
  let morphFade = select(
    1.0,
    records[recordOffset + 2u].w,
    (cam.misc.w & 2u) != 0u,
  );
  records[recordOffset + 2u].w = 0.0;

  let packedBase = i * 2u;
  let sh0xy = unpack2x16float(sh0Opacity[packedBase]);
  let sh0zOpacity = unpack2x16float(sh0Opacity[packedBase + 1u]);
  let storedOpacity = sh0zOpacity.y;
  var opac = 1.0;
  if (cam.opacityFade >= 1.0) {
    opac = storedOpacity;
  } else if (cam.opacityFade > 0.0) {
    opac = mix(1.0, storedOpacity, cam.opacityFade);
  }
  if (255.0 * opac <= 1.0) { return; }

  let positionBase = i * ${POSITION_RECORD_F32}u;
  let fullMean = vec3<f32>(positions[positionBase], positions[positionBase + 1u], positions[positionBase + 2u]);
  let detailXy = unpack2x16float(bitcast<u32>(positions[positionBase + 3u]));
  let detailZ = unpack2x16float(bitcast<u32>(positions[positionBase + 4u])).x;
  let detail = vec3<f32>(detailXy, detailZ);
  let coarseMean = fullMean - detail;
  let mean = coarseMean + detail * cam.positionDetailFade;
  let centerView = cam.view * vec4<f32>(mean, 1.0);
  if (centerView.z > -0.01) { return; }

  var centerClip = cam.proj * centerView;

  let quatXy = unpack2x16float(quats[packedBase]);
  let quatZw = unpack2x16float(quats[packedBase + 1u]);
  let storedQuat = vec4<f32>(quatXy, quatZw);
  var quat = vec4<f32>(0.0, 0.0, 0.0, 1.0);
  if (cam.attributeFades.w >= 1.0) {
    quat = storedQuat;
  } else if (cam.attributeFades.w > 0.0) {
    let shortQuat = select(storedQuat, -storedQuat, storedQuat.w < 0.0);
    quat = normalize(mix(quat, shortQuat, cam.attributeFades.w));
  }
  let scaleXy = unpack2x16float(scales[packedBase]);
  let decodedScale = max(
    vec3<f32>(scaleXy, unpackLow(scales[packedBase + 1u])),
    vec3<f32>(0.0005),
  );
  var scl = vec3<f32>(cam.pointScale);
  if (cam.attributeFades.z >= 1.0) {
    scl = decodedScale;
  } else if (cam.attributeFades.z > 0.0) {
    scl = mix(scl, decodedScale, cam.attributeFades.z);
  }

  // Covariance projection, eigen decomposition and corner axes follow the
  // WebGL2 renderer, which adapts them from the PlayCanvas engine (MIT),
  // src/scene/shader-lib/glsl/chunks/gsplat/vert/gsplatCorner.js (computeCovariance, initCornerCov).
  let rotation = quatWxyzToMat3(vec4<f32>(quat.w, quat.x, quat.y, quat.z));
  let M = transpose(mat3x3<f32>(
    scl.x * rotation[0],
    scl.y * rotation[1],
    scl.z * rotation[2],
  ));
  let covA = vec3<f32>(dot(M[0], M[0]), dot(M[0], M[1]), dot(M[0], M[2]));
  let covB = vec3<f32>(dot(M[1], M[1]), dot(M[1], M[2]), dot(M[2], M[2]));
  let Vrk = mat3x3<f32>(
    covA.x, covA.y, covA.z,
    covA.y, covB.x, covB.y,
    covA.z, covB.y, covB.z,
  );

  let focal = cam.viewport.x * cam.proj[0][0];
  let v = centerView.xyz;
  let slopeLimit = vec2<f32>(1.3 / cam.proj[0][0], 1.3 / cam.proj[1][1]);
  let clampedSlope = clamp(v.xy / -v.z, -slopeLimit, slopeLimit);
  let projectedVxy = clampedSlope * -v.z;
  let J1 = focal / v.z;
  let J2 = -J1 / v.z * projectedVxy;
  let J = mat3x3<f32>(
    J1, 0.0, J2.x,
    0.0, J1, J2.y,
    0.0, 0.0, 0.0,
  );
  let W = transpose(mat3x3<f32>(
    cam.view[0].xyz,
    cam.view[1].xyz,
    cam.view[2].xyz,
  ));
  let T = W * J;
  let cov = transpose(T) * Vrk * T;

  let eps2d = 1.2;

  let diagonal1 = cov[0][0] + eps2d;
  let diagonal2 = cov[1][1] + eps2d;
  let offDiagonal = cov[0][1];
  let mid = 0.5 * (diagonal1 + diagonal2);
  let radius = length(vec2<f32>((diagonal1 - diagonal2) * 0.5, offDiagonal));
  let lambda1 = mid + radius;
  let lambda2 = max(mid - radius, 0.1);
  let vmin = min(1024.0, min(cam.viewport.x, cam.viewport.y));
  let minPx = 2.0 * (1.0 - cam.attributeFades.z);
  let l1 = max(2.0 * min(sqrt(2.0 * lambda1), vmin), minPx);
  let l2 = max(2.0 * min(sqrt(2.0 * lambda2), vmin), minPx);
  if (l1 < 2.0 * RADIUS_CLIP && l2 < 2.0 * RADIUS_CLIP) { return; }

  let clipScale = centerClip.ww * cam.viewport.zw;
  let clipExtent = vec2<f32>(max(l1, l2)) * clipScale;
  // Off-band splats are never drawn: the draw walks the survivor list, and only
  // in-band splats are appended below. So everything past this point — the
  // 15-fetch SH evaluation above all — would be dead work. Bail out instead of
  // reaching the append and being dropped there.
  //
  // The record slot keeps the alpha = 0 written at the top of the shader, which
  // matters on frames that reuse the previous sort order (sort flag == 0): a splat
  // that was in-band when the order was built and has since drifted out stays in
  // the stale survivor list and is drawn with a stale record. Alpha 0 makes it
  // invisible, which is what "outside the guard band" already means — the band
  // is the viewport plus the splat's own extent, widened by GUARD_BAND.
  if (any(abs(centerClip.xy) > (centerClip.ww + clipExtent) * GUARD_BAND)) {
    return;
  }

  let diagonalVector = normalize(vec2<f32>(offDiagonal, lambda1 - diagonal1));
  let v1 = l1 * diagonalVector;
  let v2 = l2 * vec2<f32>(diagonalVector.y, -diagonalVector.x);

  let storedDc = vec3<f32>(sh0xy, sh0zOpacity.x);
  var dc = vec3<f32>(0.0);
  if (cam.attributeFades.x >= 1.0) {
    dc = storedDc;
  } else if (cam.attributeFades.x > 0.0) {
    dc = mix(vec3<f32>(0.0), storedDc, cam.attributeFades.x);
  }
  // View-dependent color, and the only reason this shader needs a view
  // direction at all. Both are behind the fade: at fade 0 the result would be
  // multiplied away, and evaluating it anyway costs 45 palette scalar loads per
  // splat. The fade is a uniform, so this branch is uniform across the
  // dispatch and costs no divergence. It is 0 for every splat during the
  // progressive load's early stages and whenever the viewer's view-dependent
  // colour switch is off.
  var ac = vec3<f32>(0.0);
  if (cam.attributeFades.y > 0.0) {
    // SH is evaluated in the scene's LOCAL frame (the coefficients are stored
    // pre-scene-transform), so rotate the world view direction back by the
    // inverse scene rotation. Mirrors the WebGL2 renderer, down to the second
    // normalize the rotation makes mathematically redundant: three ops are not
    // worth breaking bit-parity between two backends a parity test compares.
    let localViewDir = normalize(rotateVecByQuatXyzw(
      normalize(mean - cam.cameraPos.xyz),
      cam.sceneRotInv,
    ));
    let storedAc = evalSH(i, localViewDir);
    if (cam.attributeFades.y >= 1.0) {
      ac = storedAc;
    } else {
      ac = mix(vec3<f32>(0.0), storedAc, cam.attributeFades.y);
    }
  }
  // As-trained ("gamma") space, blended directly — matches gsplat + WebGL2.
  var color = max(
    vec3<f32>(0.0),
    vec3<f32>(0.5) + dc * SH_C0 + ac,
  );
  let selected = i == cam.selectedIndex;
  color = select(color, vec3<f32>(1.0, 0.22, 0.03), selected);

  // As the WebGL2 renderer's clipCorner, adapted from the PlayCanvas engine
  // (MIT), src/scene/shader-lib/glsl/chunks/gsplat/vert/gsplatCommon.js.
  let clip = min(3.33 / SQRT_8, sqrt(log(255.0 * opac)) * 0.5);
  var axis1 = v1 * clipScale * clip;
  var axis2 = v2 * clipScale * clip;
  if (selected) {
    axis1 *= 1.6;
    axis2 *= 1.6;
  }
  let alpha = opac * cam.fadeAlpha * morphFade;

  // Depth is unused (blending only, no depth test). Force z/w into [0,1] so the
  // splat survives WebGPU clip-space z clipping regardless of the projection's
  // depth convention.
  centerClip.z = 0.5 * centerClip.w;

  let base = recordOffset;
  records[base + 0u] = centerClip;
  records[base + 1u] = vec4<f32>(axis1, axis2);
  records[base + 2u] = vec4<f32>(color, alpha);
  records[base + 3u] = vec4<f32>(clip * SQRT_8, 0.0, 0.0, 0.0);

  if ((cam.misc.w & 1u) != 0u) {
    let slot = atomicAdd(&survivors.counter, 1u);
    // Quantized sort key: ascending order = farthest first. Quantization is
    // logarithmic in camera depth (depthRange = [log(minDepth), 1/logRange]):
    // constant RELATIVE depth resolution, because scene bounds include log-
    // encoded background thousands of meters out — a linear mapping would
    // collapse the whole foreground into a handful of buckets.
    let d = -centerView.z;
    let normalized = clamp(
      (log(max(d, 1e-6)) - cam.depthRange.x) * cam.depthRange.y, 0.0, 1.0);
    // 24-bit keys (3 radix passes): the WebGL2 CPU sorter uses the same width.
    // 16 bits left tie groups big enough that the nondeterministic Stage-1
    // compaction order caused visible run-to-run popping (metric 0.055 > 0.05).
    keys[slot] = 16777215u - u32(normalized * 16777215.0);
    survivors.values[slot] = recordIndex;
  }
}
`;

/**
 * @param {GPUDevice} device
 * @param {object} io - resident buffers wired to this pass.
 *   inputs: positions, quats, scales, sh0Opacity, shData
 *   (from decodeSogXtSceneToGpu); outputs: records, keys, values
 * @returns {{ setCamera(ArrayBuffer): void, encode(GPUCommandEncoder, number, object?): void, destroy(): void }}
 */
export interface Stage1Buffers {
  readonly positions: GPUBuffer;
  readonly quats: GPUBuffer;
  readonly scales: GPUBuffer;
  readonly sh0Opacity: GPUBuffer;
  readonly shData: GPUBuffer;
  readonly records: GPUBuffer;
  readonly keys: GPUBuffer;
  readonly values: GPUBuffer;
}

export interface Stage1Camera {
  readonly view: Float32Array;
  readonly proj: Float32Array;
  readonly width: number;
  readonly height: number;
  readonly cameraPos: readonly number[];
  readonly count: number;
  readonly sceneRotInv: readonly number[];
  readonly shTileArea?: number;
  readonly minDepth?: number;
  readonly maxDepth?: number;
  readonly sortThisFrame?: boolean;
  readonly morphActive?: boolean;
  readonly recordBase?: number;
  readonly fadeAlpha?: number;
  readonly attributeFades?: readonly number[];
  readonly pointScale?: number;
  readonly positionDetailFade?: number;
  readonly selectedIndex?: number;
}

interface Stage1Pipeline {
  readonly shaderModule: GPUShaderModule;
  readonly pipeline: GPUComputePipeline;
}

const devicePipelines = new WeakMap<GPUDevice, Map<number, Stage1Pipeline>>();

const getStage1Pipeline = (
  device: GPUDevice,
  radiusClip = 0,
): Stage1Pipeline => {
  let cache = devicePipelines.get(device);
  if (!cache) {
    cache = new Map<number, Stage1Pipeline>();
    devicePipelines.set(device, cache);
  }
  const cached = cache.get(radiusClip);
  if (cached) return cached;

  const shaderModule = device.createShaderModule({
    code: stage1Shader(radiusClip),
  });
  const created = {
    shaderModule,
    pipeline: device.createComputePipeline({
      layout: "auto",
      compute: {
        module: shaderModule,
        entryPoint: "main",
      },
    }),
  };
  cache.set(radiusClip, created);
  return created;
};

export const createStage1Pass = (
  device: GPUDevice,
  sceneIo: readonly Stage1Buffers[],
  radiusClip = 0,
) => {
  const { pipeline } = getStage1Pipeline(device, radiusClip);

  const scenes = sceneIo.map((io) => {
    const uniformBuffer = device.createBuffer({
      size: 256,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: { buffer: io.positions } },
        { binding: 2, resource: { buffer: io.quats } },
        { binding: 3, resource: { buffer: io.scales } },
        { binding: 4, resource: { buffer: io.sh0Opacity } },
        { binding: 5, resource: { buffer: io.shData } },
        { binding: 6, resource: { buffer: io.records } },
        { binding: 7, resource: { buffer: io.keys } },
        { binding: 8, resource: { buffer: io.values } },
      ],
    });
    return { uniformBuffer, bindGroup };
  });

  return {
    setCamera(index: number, uniformArrayBuffer: ArrayBuffer) {
      device.queue.writeBuffer(
        scenes[index].uniformBuffer,
        0,
        uniformArrayBuffer,
      );
    },
    encode(
      encoder: GPUCommandEncoder,
      counts: readonly number[],
      {
        timestampWrites,
      }: { timestampWrites?: GPUComputePassTimestampWrites } = {},
    ) {
      const desc: GPUComputePassDescriptor = {};
      if (timestampWrites) {
        desc.timestampWrites = timestampWrites;
      }
      const pass = encoder.beginComputePass(desc);
      pass.setPipeline(pipeline);
      for (let i = 0; i < scenes.length; i += 1) {
        pass.setBindGroup(0, scenes[i].bindGroup);
        pass.dispatchWorkgroups(Math.ceil(counts[i] / 256));
      }
      pass.end();
    },
    destroy() {
      for (const scene of scenes) scene.uniformBuffer.destroy();
    },
  };
};

/**
 * Builds the 256-byte camera uniform ArrayBuffer for the Stage-1 pass.
 * @param {object} p - { view (Float32Array 16, column-major), proj (Float32Array 16),
 *   width, height, cameraPos [3], sceneRotInv [4] (xyzw, inverse scene
 *   rotation for local-frame SH evaluation), count,
 *   shTileArea (SH-rest coefficients per channel; 0 disables SH-rest),
 *   sortThisFrame, recordBase, fadeAlpha }
 */
export const buildStage1Camera = ({
  view,
  proj,
  width,
  height,
  cameraPos,
  count,
  sceneRotInv,
  shTileArea = 0,
  minDepth = 0,
  maxDepth = 1,
  sortThisFrame = true,
  morphActive = false,
  recordBase = 0,
  fadeAlpha = 1,
  attributeFades = DEFAULT_ATTRIBUTE_FADES,
  pointScale = 0.002,
  positionDetailFade = 1,
  selectedIndex = -1,
}: Stage1Camera): ArrayBuffer => {
  stage1CameraFloats.set(view, 0);
  stage1CameraFloats.set(proj, 16);
  stage1CameraFloats[32] = width;
  stage1CameraFloats[33] = height;
  stage1CameraFloats[34] = 1 / width;
  stage1CameraFloats[35] = 1 / height;
  stage1CameraFloats[36] = cameraPos[0];
  stage1CameraFloats[37] = cameraPos[1];
  stage1CameraFloats[38] = cameraPos[2];
  stage1CameraFloats[39] = 0;
  stage1CameraFloats[40] = sceneRotInv[0];
  stage1CameraFloats[41] = sceneRotInv[1];
  stage1CameraFloats[42] = sceneRotInv[2];
  stage1CameraFloats[43] = sceneRotInv[3];
  stage1CameraUint32[44] = count >>> 0;
  stage1CameraUint32[46] = shTileArea >>> 0;
  stage1CameraUint32[47] = (sortThisFrame ? 1 : 0) | (morphActive ? 2 : 0);
  // Log-quantization coefficients for the 24-bit sort key. Depth is floored at
  // 1 mm so a camera-inside-bounds minimum cannot consume the whole log range.
  const logMin = Math.log(Math.max(minDepth, 1e-3));
  const logRange = Math.log(Math.max(maxDepth, 2e-3)) - logMin;
  stage1CameraFloats[48] = logMin;
  stage1CameraFloats[49] = logRange > 1e-6 ? 1 / logRange : 0;
  stage1CameraUint32[52] = recordBase >>> 0;
  stage1CameraFloats[53] = fadeAlpha;
  stage1CameraFloats[56] = attributeFades[0];
  stage1CameraFloats[57] = attributeFades[1];
  stage1CameraFloats[58] = attributeFades[2];
  stage1CameraFloats[59] = attributeFades[3];
  stage1CameraFloats[60] = attributeFades[4];
  stage1CameraFloats[61] = pointScale;
  stage1CameraUint32[62] = selectedIndex >>> 0;
  stage1CameraFloats[63] = positionDetailFade;
  return stage1CameraScratch;
};
