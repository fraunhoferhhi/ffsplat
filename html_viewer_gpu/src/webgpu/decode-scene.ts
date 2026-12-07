import { normalizeQuaternion } from "../math.js";
import {
  POSITION_RECORD_F32,
  WORKGROUP,
  shLabelShader,
  shPaletteShader,
  worldDecodeShader,
} from "./decode-shaders.js";
import type {
  DecodeMeta,
  DecodePlanes,
  GpuTexturePlane,
} from "./decode-textures.js";
import {
  runComputeOnce,
  runLoadPrep,
  type ObservedRanges,
} from "./load-prep.js";
import type { SceneTransform } from "../scene-input.js";

export type { ObservedRanges };

interface ShDecodeInput {
  readonly planes: {
    readonly centroids: GpuTexturePlane;
    readonly labels: GpuTexturePlane;
  };
  readonly centroidSide: number;
  readonly tileRows: number;
  readonly tileCols: number;
  readonly centroidsMins: number[];
  readonly centroidsMaxs: number[];
  readonly observedLo?: number;
  readonly observedHi?: number;
}

export interface SceneDecodeInput {
  readonly gridSide: number;
  readonly activeMask: GpuTexturePlane;
  readonly planes: DecodePlanes;
  readonly meta: DecodeMeta;
  readonly observed?: ObservedRanges;
  readonly scene: SceneTransform;
  readonly shN?: ShDecodeInput;
  readonly shCapacity?: {
    readonly centroidSide: number;
    readonly tileRows: number;
    readonly tileCols: number;
  };
  readonly progressiveDefaults?: number;
  readonly coarseMeansObserved?: readonly [number, number];
}

export interface DecodedGpuScene {
  readonly activeCount: number;
  readonly positions: GPUBuffer;
  readonly quats: GPUBuffer;
  readonly scales: GPUBuffer;
  readonly sh0Opacity: GPUBuffer;
  readonly shData: GPUBuffer;
  shTileArea: number;
  readonly sceneRotation: number[];
  readonly sceneBounds: { readonly center: number[]; readonly radius: number };
  readonly runtimeBytes: Record<
    "positions" | "quats" | "scales" | "sh0Opacity" | "shData",
    number
  >;
  readonly observed: ObservedRanges;
  readonly shObserved: {
    readonly observedLo: number;
    readonly observedHi: number;
  } | null;
  destroyed: boolean;
  destroy(): void;
}

const buildDecodeUniform = (
  bytes: number,
  gridSide: number,
  activeCount: number,
  meta: {
    opacityMin: number;
    opacityMax: number;
    meansMins: number[];
    meansMaxs: number[];
    scaleMins: number[];
    scaleMaxs: number[];
    quatMins: number[];
    quatMaxs: number[];
    sh0Mins: number[];
    sh0Maxs: number[];
  },
  observed: {
    meansLo: number;
    meansHi: number;
    opacityLo: number;
    opacityHi: number;
    scaleLo: number;
    scaleHi: number;
    quatLo: number;
    quatHi: number;
    sh0Lo: number;
    sh0Hi: number;
  },
) => {
  const uni = new ArrayBuffer(bytes);
  const h = new Uint32Array(uni, 0, 4);
  h[0] = gridSide;
  h[1] = activeCount;
  const f = new Float32Array(uni);
  f.set(
    [
      observed.meansLo,
      observed.meansHi,
      observed.opacityLo,
      observed.opacityHi,
    ],
    4,
  );
  f.set(
    [observed.scaleLo, observed.scaleHi, observed.quatLo, observed.quatHi],
    8,
  );
  f.set([observed.sh0Lo, observed.sh0Hi, meta.opacityMin, meta.opacityMax], 12);
  f.set([meta.meansMins[0], meta.meansMins[1], meta.meansMins[2], 0], 16);
  f.set([meta.meansMaxs[0], meta.meansMaxs[1], meta.meansMaxs[2], 0], 20);
  f.set([meta.scaleMins[0], meta.scaleMins[1], meta.scaleMins[2], 0], 24);
  f.set([meta.scaleMaxs[0], meta.scaleMaxs[1], meta.scaleMaxs[2], 0], 28);
  f.set(
    [meta.quatMins[0], meta.quatMins[1], meta.quatMins[2], meta.quatMins[3]],
    32,
  );
  f.set(
    [meta.quatMaxs[0], meta.quatMaxs[1], meta.quatMaxs[2], meta.quatMaxs[3]],
    36,
  );
  f.set([meta.sh0Mins[0], meta.sh0Mins[1], meta.sh0Mins[2], 0], 40);
  f.set([meta.sh0Maxs[0], meta.sh0Maxs[1], meta.sh0Maxs[2], 0], 44);
  return { uni, f };
};

const rotatePointJs = (
  v: readonly number[],
  q: readonly number[],
): number[] => {
  const [x, y, z, w] = q;
  const t = [
    2 * (y * v[2] - z * v[1]),
    2 * (z * v[0] - x * v[2]),
    2 * (x * v[1] - y * v[0]),
  ];
  return [
    v[0] + w * t[0] + y * t[2] - z * t[1],
    v[1] + w * t[1] + z * t[0] - x * t[2],
    v[2] + w * t[2] + x * t[1] - y * t[0],
  ];
};

// meansMins/Maxs live in the LOG domain — local coordinates come out of
// signedExpm1(lerp(min, max, norm)) in the decode shaders. signedExpm1 is
// monotonic, so mapping the range endpoints yields the local-space box.
const signedExpm1Js = (v: number) => Math.sign(v) * (Math.exp(Math.abs(v)) - 1);

const sceneBounds = (meta: DecodeMeta, scene: SceneTransform) => {
  const { position } = scene;
  const rotation = normalizeQuaternion(scene.rotation);
  const corners: number[][] = [];
  for (const x of [meta.meansMins[0], meta.meansMaxs[0]]) {
    for (const y of [meta.meansMins[1], meta.meansMaxs[1]]) {
      for (const z of [meta.meansMins[2], meta.meansMaxs[2]]) {
        const point = rotatePointJs(
          [signedExpm1Js(x), signedExpm1Js(y), signedExpm1Js(z)],
          rotation,
        );
        corners.push([
          point[0] + position[0],
          point[1] + position[1],
          point[2] + position[2],
        ]);
      }
    }
  }
  const center = [0, 0, 0];
  for (const point of corners) {
    center[0] += point[0];
    center[1] += point[1];
    center[2] += point[2];
  }
  center[0] /= corners.length;
  center[1] /= corners.length;
  center[2] /= corners.length;
  const radius = Math.max(
    ...corners.map((point) =>
      Math.hypot(
        point[0] - center[0],
        point[1] - center[1],
        point[2] - center[2],
      ),
    ),
  );
  return { center, radius };
};

// SH-rest centroid-palette decode. Mirrors decodeShCentroidPalette in
// sog-xt-splats.js: the centroids plane is a
// (tileRows·centroidSide) × (tileCols·centroidSide) mosaic where tile (r, c)
// holds coefficient r·tileCols+c for every centroid; palette layout per
// centroid is [R0..R14, G0..G14, B0..B14] (channel-major), lerped between the
// per-coefficient centroidsMins/Maxs after observed-range normalization.
//
// The palette and the per-splat row indices share ONE u32 storage buffer
// (shData): [0, activeCount) holds each splat's palette row index, and from
// paletteOffset (= activeCount) on the palette scalars are stored as f16 pairs
// packed into u32 words. Integer loads keep the packed half bits from being
// denormal-flushed. The single buffer keeps Stage-1 within the
// 8-storage-buffers-per-stage WebGPU default limit.
/**
 * GPU-resident, world-space SOG-XT decode. Returns storage buffers that stay on
 * the GPU (no CPU readback) for the Stage-1 compute pass to consume.
 *
 * @param {GPUDevice} device
 * @param {object} input - decoded planes as `{texture}` GPU texture wrappers
 *   and metadata, optionally with caller-supplied `observed` ranges; omitted
 *   ranges and the active indices are computed on GPU from the rgba8unorm
 *   textures. Also accepts `scene: { position:[3], rotation:[4] (xyzw) }` and
 *   optionally `shN: { planes: { centroids, labels }, centroidSide, tileRows,
 *   tileCols, centroidsMins[], centroidsMaxs[], observedLo, observedHi }`
 *   (per-coefficient mins/maxs arrays of length tileRows·tileCols·3).
 * @returns {{ activeCount, positions, quats, scales, sh0Opacity, shData,
 *   shTileArea, sceneRotation, runtimeBytes }} where each attribute is a
 *   GPUBuffer (STORAGE | COPY_SRC), positions/quats world-space. positions is
 *   8 words/splat: full f32 xyz, then packed f16 (full - coarse) xyz. quats is
 *   2 u32/splat: xy, zw. scales is 2 u32/splat: xy, z0.
 *   sh0Opacity is 2 u32/splat: sh0.xy, sh0.z+opacity. shData is u32: per-splat
 *   palette row indices in [0, activeCount), then the decoded centroid palette
 *   (centroidSide²·tileArea·3 f16 scalars packed pairwise, channel-major per
 *   centroid) from element activeCount on. Without shN, shData holds one zeroed
 *   entry and shTileArea is 0. Caller owns and destroys the buffers.
 */
export const decodeSogXtSceneToGpu = async (
  device: GPUDevice,
  input: SceneDecodeInput,
): Promise<DecodedGpuScene> => {
  const { gridSide, planes, meta, scene, shN } = input;
  const scenePos = scene.position;
  const sceneRot = normalizeQuaternion(scene.rotation);

  const prep = await runLoadPrep(device, gridSide, {
    mask: input.activeMask.texture,
    meansLow: planes.meansLow.texture,
    meansHigh: planes.meansHigh.texture,
    opacities: planes.opacities.texture,
    scales: planes.scales.texture,
    quats: planes.quats.texture,
    sh0: planes.sh0.texture,
    shCentroids: shN ? shN.planes.centroids : null,
  });
  const activeCount = prep.activeCount;
  const observed = input.observed ?? prep.observed;
  const shObserved =
    shN && Number.isFinite(shN.observedLo) && Number.isFinite(shN.observedHi)
      ? { observedLo: shN.observedLo!, observedHi: shN.observedHi! }
      : prep.shObserved;
  const indicesBuffer = prep.activeIndices;

  const UNIFORM_BYTES = 240; // 15 vec4 (12 shared + scene transform + coarse range)
  const { uni, f } = buildDecodeUniform(
    UNIFORM_BYTES,
    gridSide,
    activeCount,
    meta,
    observed,
  );
  f.set([scenePos[0], scenePos[1], scenePos[2], 0], 48);
  f.set([sceneRot[0], sceneRot[1], sceneRot[2], sceneRot[3]], 52);
  new Uint32Array(uni, 0, 4)[2] = input.progressiveDefaults ?? 0;
  f.set(input.coarseMeansObserved ?? [observed.meansLo, observed.meansHi], 56);

  const uniformBuffer = device.createBuffer({
    size: UNIFORM_BYTES,
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(uniformBuffer, 0, uni);

  const mkBytes = (bytes: number) =>
    device.createBuffer({
      size: Math.max(4, bytes),
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    });
  const runtimeBytes = {
    positions: activeCount * POSITION_RECORD_F32 * 4,
    quats: activeCount * 2 * 4,
    scales: activeCount * 2 * 4,
    sh0Opacity: activeCount * 2 * 4,
    shData: 4,
  };
  const positions = mkBytes(runtimeBytes.positions);
  const quats = mkBytes(runtimeBytes.quats);
  const scales = mkBytes(runtimeBytes.scales);
  const sh0Opacity = mkBytes(runtimeBytes.sh0Opacity);

  const module = device.createShaderModule({ code: worldDecodeShader });
  const pipeline = device.createComputePipeline({
    layout: "auto",
    compute: { module, entryPoint: "main" },
  });
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: uniformBuffer } },
      { binding: 1, resource: { buffer: indicesBuffer } },
      { binding: 2, resource: { buffer: positions } },
      { binding: 3, resource: { buffer: quats } },
      { binding: 4, resource: { buffer: scales } },
      { binding: 5, resource: { buffer: sh0Opacity } },
      { binding: 6, resource: planes.meansLow.texture.createView() },
      { binding: 7, resource: planes.meansHigh.texture.createView() },
      { binding: 8, resource: planes.opacities.texture.createView() },
      { binding: 9, resource: planes.scales.texture.createView() },
      { binding: 10, resource: planes.quats.texture.createView() },
      { binding: 11, resource: planes.sh0.texture.createView() },
    ],
  });

  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(Math.ceil(activeCount / WORKGROUP));
  pass.end();

  // SH-rest: decode per-splat palette row indices + the centroid palette into
  // the single shData buffer (indices in [0, activeCount), palette f32-bits
  // after). Without shN data, leave a single-entry zeroed buffer so Stage-1
  // can bind it unconditionally.
  const shTileArea = shN ? shN.tileRows * shN.tileCols : 0;
  const shCoeffCount = shTileArea * 3;
  const shPackedPaletteWords = shN
    ? shN.centroidSide * shN.centroidSide * Math.ceil(shCoeffCount / 2)
    : 0;
  const capacity = input.shCapacity;
  const capacityWords = capacity
    ? activeCount +
      capacity.centroidSide *
        capacity.centroidSide *
        Math.ceil((capacity.tileRows * capacity.tileCols * 3) / 2)
    : 1;
  runtimeBytes.shData =
    Math.max(capacityWords, shN ? activeCount + shPackedPaletteWords : 1) * 4;
  const shData = device.createBuffer({
    size: Math.max(4, runtimeBytes.shData),
    usage:
      GPUBufferUsage.STORAGE |
      GPUBufferUsage.COPY_SRC |
      GPUBufferUsage.COPY_DST,
  });
  const shTransients: GPUBuffer[] = [];
  if (shN) {
    const totalScalars = shN.centroidSide * shN.centroidSide * shCoeffCount;
    const paletteUniform = new ArrayBuffer(48);
    {
      const h = new Uint32Array(paletteUniform, 0, 8);
      h[0] = shN.centroidSide;
      h[1] = shN.tileRows;
      h[2] = shN.tileCols;
      h[3] = totalScalars;
      h[4] = activeCount; // paletteOffset within shData
      const f = new Float32Array(paletteUniform, 32, 4);
      f[0] = shObserved!.observedLo;
      f[1] = shObserved!.observedHi;
    }
    const paletteUniformBuf = device.createBuffer({
      size: 48,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(paletteUniformBuf, 0, paletteUniform);

    const ranges = new Float32Array(shCoeffCount * 2);
    ranges.set(shN.centroidsMins, 0);
    ranges.set(shN.centroidsMaxs, shCoeffCount);
    const rangesBuf = device.createBuffer({
      size: ranges.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(rangesBuf, 0, ranges);

    const labelUniform = new Uint32Array([
      gridSide,
      activeCount,
      shN.centroidSide,
      0,
    ]);
    const labelUniformBuf = device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(labelUniformBuf, 0, labelUniform);

    const palettePipeline = device.createComputePipeline({
      layout: "auto",
      compute: {
        module: device.createShaderModule({ code: shPaletteShader }),
        entryPoint: "main",
      },
    });
    runComputeOnce(
      device,
      palettePipeline,
      [
        { binding: 0, resource: { buffer: paletteUniformBuf } },
        { binding: 1, resource: { buffer: rangesBuf } },
        { binding: 2, resource: { buffer: shData } },
        { binding: 3, resource: shN.planes.centroids.texture.createView() },
      ],
      shPackedPaletteWords,
      encoder,
    );

    const labelPipeline = device.createComputePipeline({
      layout: "auto",
      compute: {
        module: device.createShaderModule({ code: shLabelShader }),
        entryPoint: "main",
      },
    });
    runComputeOnce(
      device,
      labelPipeline,
      [
        { binding: 0, resource: { buffer: labelUniformBuf } },
        { binding: 1, resource: { buffer: indicesBuffer } },
        { binding: 2, resource: { buffer: shData } },
        { binding: 3, resource: shN.planes.labels.texture.createView() },
      ],
      activeCount,
      encoder,
    );

    shTransients.push(paletteUniformBuf, rangesBuf, labelUniformBuf);
  }

  device.queue.submit([encoder.finish()]);

  // Per-run scratch is transient; the attribute buffers stay resident for the
  // caller and the input textures belong to the caller. Free the transients
  // only once this decode submit has completed (destroying while still
  // in-flight is invalid).
  device.queue.onSubmittedWorkDone().then(
    () => {
      for (const b of shTransients) {
        b.destroy();
      }
      indicesBuffer.destroy();
      uniformBuffer.destroy();
    },
    () => {},
  );

  const result: DecodedGpuScene = {
    activeCount,
    positions,
    quats,
    scales,
    sh0Opacity,
    shData,
    shTileArea,
    sceneRotation: sceneRot,
    sceneBounds: sceneBounds(meta, scene),
    runtimeBytes,
    observed,
    shObserved,
    destroyed: false,
    destroy() {
      for (const buffer of [positions, quats, scales, sh0Opacity, shData]) {
        buffer.destroy();
      }
      result.destroyed = true;
    },
  };
  return result;
};
