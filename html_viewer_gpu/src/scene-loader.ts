import { decodeSogXtSceneToGpu } from "./webgpu/decode-scene.js";
import { progressiveDecodeDefaultBits } from "./webgpu/decode-shaders.js";
import type { DecodedGpuScene, ObservedRanges } from "./webgpu/decode-scene.js";
import { decodeImageBytesToRgba, expandSogXtRange } from "./sog-xt-bundle.js";
import type { SogXtMeta } from "./sog-xt-bundle.js";
import {
  loadProgressiveScenePlanes,
  type ProgressiveSceneBootstrap,
  type ProgressiveSceneProgress,
} from "./progressive-scene-loader.js";
import { scenePlaneNames } from "./scene-manifest.js";
import type { ScenePlaneName } from "./scene-manifest.js";
import type { SceneTransform, SceneInput } from "./scene-input.js";

interface UploadedTexture {
  readonly texture: GPUTexture;
  readonly width: number;
  readonly height: number;
}
export interface PreparedScene {
  readonly meta: SogXtMeta;
  readonly planes: Readonly<Record<ScenePlaneName, Uint8Array>>;
  readonly loadTimings: {
    readonly fetchMs: number;
  };
}

export interface PrepareSceneOptions {
  readonly onBootstrapReady?: (
    bootstrap: ProgressiveSceneBootstrap,
  ) => void | Promise<void>;
  readonly onProgress?: (progress: ProgressiveSceneProgress) => void;
}

export const currentDecoderPlaneNames = {
  mask: "active_mask.webp",
  positionCoarse: "means_bytes_1.webp",
  positionDetail: "means_bytes_0.webp",
  baseColor: "f_dc.webp",
  opacity: "opacities.webp",
  scales: "scales.webp",
  rotations: "quaternions.webp",
  shCentroids: "f_rest_centroids.webp",
  shLabels: "f_rest_labels.webp",
} as const satisfies Record<ScenePlaneName, string>;

export const currentDecoderFilenames = (
  meta: SogXtMeta,
): Readonly<Record<ScenePlaneName, string>> => ({
  mask: meta.mask.files[0],
  positionCoarse: meta.means.files[1],
  positionDetail: meta.means.files[0],
  baseColor: meta.sh0.files[0],
  opacity: meta.opacities.files[0],
  scales: meta.scales.files[0],
  rotations: meta.quats.files[0],
  shCentroids: meta.shN.files[0],
  shLabels: meta.shN.files[1],
});

const getDecodeInput = (
  meta: SogXtMeta,
  planes: Readonly<Record<ScenePlaneName, UploadedTexture>>,
  scene: SceneTransform,
) => {
  const shTileArea = meta.shN.tileRows * meta.shN.tileCols;
  return {
    gridSide: meta.gridSide,
    activeMask: planes.mask,
    scene,
    planes: {
      meansLow: planes.positionDetail,
      meansHigh: planes.positionCoarse,
      opacities: planes.opacity,
      scales: planes.scales,
      quats: planes.rotations,
      sh0: planes.baseColor,
    },
    meta: {
      meansMins: expandSogXtRange(meta.means.mins, 3),
      meansMaxs: expandSogXtRange(meta.means.maxs, 3),
      opacityMin: expandSogXtRange(meta.opacities.mins, 1)[0],
      opacityMax: expandSogXtRange(meta.opacities.maxs, 1)[0],
      scaleMins: expandSogXtRange(meta.scales.mins, 3),
      scaleMaxs: expandSogXtRange(meta.scales.maxs, 3),
      quatMins: expandSogXtRange(meta.quats.mins, 4),
      quatMaxs: expandSogXtRange(meta.quats.maxs, 4),
      sh0Mins: expandSogXtRange(meta.sh0.mins, 3),
      sh0Maxs: expandSogXtRange(meta.sh0.maxs, 3),
    },
    shN: {
      planes: { centroids: planes.shCentroids, labels: planes.shLabels },
      centroidSide: meta.shN.centroidSide,
      tileRows: meta.shN.tileRows,
      tileCols: meta.shN.tileCols,
      centroidsMins: expandSogXtRange(meta.shN.centroidsMins, shTileArea * 3),
      centroidsMaxs: expandSogXtRange(meta.shN.centroidsMaxs, shTileArea * 3),
    },
    shCapacity: {
      centroidSide: meta.shN.centroidSide,
      tileRows: meta.shN.tileRows,
      tileCols: meta.shN.tileCols,
    },
  };
};

const getProgressiveDecodeInput = (
  meta: SogXtMeta,
  planes: Readonly<Record<ScenePlaneName, UploadedTexture>>,
  scene: SceneTransform,
  shReady: boolean,
  progressiveDefaults: number,
  observed?: ObservedRanges,
  coarseObserved?: ObservedRanges,
) => {
  const input = getDecodeInput(meta, planes, scene);
  return {
    ...input,
    shN: shReady ? input.shN : undefined,
    observed,
    progressiveDefaults,
    coarseMeansObserved: coarseObserved
      ? ([coarseObserved.meansLo, coarseObserved.meansHi] as const)
      : undefined,
  };
};

const destroyUploadedTextures = (
  device: GPUDevice,
  uploaded: ReadonlyMap<string, UploadedTexture>,
) => {
  device.queue.onSubmittedWorkDone().then(
    () => {
      for (const value of uploaded.values()) {
        value.texture.destroy();
      }
    },
    () => {},
  );
};

export { loadImageElement as decodeSceneImage } from "./sog-xt-bundle.js";

export const uploadImageBytesToTexture = async (
  device: GPUDevice,
  bytes: BlobPart,
): Promise<UploadedTexture> => {
  const decoded = await decodeImageBytesToRgba(bytes);
  const texture = device.createTexture({
    size: [decoded.width, decoded.height],
    format: "rgba8unorm",
    usage:
      GPUTextureUsage.COPY_DST |
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.RENDER_ATTACHMENT |
      GPUTextureUsage.COPY_SRC,
  });
  const data = new Uint8Array(
    decoded.data.buffer,
    decoded.data.byteOffset,
    decoded.data.byteLength,
  );
  device.queue.writeTexture(
    { texture },
    data,
    { bytesPerRow: decoded.width * 4 },
    [decoded.width, decoded.height],
  );
  return {
    texture,
    width: decoded.width,
    height: decoded.height,
  };
};

export const getProgressiveDecodeDefaults = (
  planes: Readonly<Partial<Record<ScenePlaneName, unknown>>>,
): number =>
  (planes.positionDetail !== undefined
    ? 0
    : progressiveDecodeDefaultBits.positionDetail) |
  (planes.baseColor !== undefined
    ? 0
    : progressiveDecodeDefaultBits.baseColor) |
  (planes.opacity !== undefined ? 0 : progressiveDecodeDefaultBits.opacity) |
  (planes.scales !== undefined ? 0 : progressiveDecodeDefaultBits.scales) |
  (planes.rotations !== undefined ? 0 : progressiveDecodeDefaultBits.rotations);

export const shouldApplyProgressiveUpdate = (
  target: Pick<DecodedGpuScene, "destroyed">,
  isCurrent?: () => boolean,
): boolean => !target.destroyed && (isCurrent?.() ?? true);

const createFallbackTexture = (
  device: GPUDevice,
  width: number,
  height: number,
  value: number,
): UploadedTexture => {
  const texture = device.createTexture({
    size: [width, height],
    format: "rgba8unorm",
    usage:
      GPUTextureUsage.COPY_DST |
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.RENDER_ATTACHMENT |
      GPUTextureUsage.COPY_SRC,
  });
  const data = new Uint8Array(width * height * 4).fill(value);
  device.queue.writeTexture({ texture }, data, { bytesPerRow: width * 4 }, [
    width,
    height,
  ]);
  return { texture, width, height };
};

const uploadProgressivePlanes = async (
  device: GPUDevice,
  planes: Readonly<Partial<Record<ScenePlaneName, Uint8Array>>>,
): Promise<Record<ScenePlaneName, UploadedTexture>> => {
  const coarse = await uploadImageBytesToTexture(
    device,
    planes.positionCoarse!,
  );
  const uploaded = { positionCoarse: coarse } as Partial<
    Record<ScenePlaneName, UploadedTexture>
  >;
  const results = await Promise.allSettled(
    scenePlaneNames
      .filter((name) => name !== "positionCoarse")
      .map(async (name) => {
        uploaded[name] = planes[name]
          ? await uploadImageBytesToTexture(device, planes[name])
          : createFallbackTexture(
              device,
              coarse.width,
              coarse.height,
              name === "positionDetail" ? 128 : 0,
            );
      }),
  );
  const failure = results.find(
    (result): result is PromiseRejectedResult => result.status === "rejected",
  );
  if (failure) {
    destroyUploadedTextures(device, new Map(Object.entries(uploaded)));
    throw failure.reason;
  }
  return uploaded as Record<ScenePlaneName, UploadedTexture>;
};

export const loadProgressiveSceneToGpu = async (
  device: GPUDevice,
  {
    meta,
    planes,
    scene,
    observed,
    coarseObserved,
  }: {
    readonly meta: SogXtMeta;
    readonly planes: Readonly<Partial<Record<ScenePlaneName, Uint8Array>>>;
    readonly scene: SceneTransform;
    readonly observed?: ObservedRanges;
    readonly coarseObserved?: ObservedRanges;
  },
): Promise<DecodedGpuScene> => {
  const uploaded = await uploadProgressivePlanes(device, planes);
  try {
    return await decodeSogXtSceneToGpu(
      device,
      getProgressiveDecodeInput(
        meta,
        uploaded,
        scene,
        planes.shCentroids !== undefined && planes.shLabels !== undefined,
        getProgressiveDecodeDefaults(planes),
        observed,
        coarseObserved,
      ),
    );
  } finally {
    destroyUploadedTextures(device, new Map(Object.entries(uploaded)));
  }
};

export const updateProgressiveGpuScene = async (
  device: GPUDevice,
  target: DecodedGpuScene,
  input: {
    readonly meta: SogXtMeta;
    readonly planes: Readonly<Partial<Record<ScenePlaneName, Uint8Array>>>;
    readonly scene: SceneTransform;
    readonly isCurrent?: () => boolean;
    readonly observed?: ObservedRanges;
    readonly coarseObserved?: ObservedRanges;
    readonly buffers?: readonly (keyof DecodedGpuScene["runtimeBytes"])[];
  },
): Promise<void> => {
  const update = await loadProgressiveSceneToGpu(device, input);
  if (!shouldApplyProgressiveUpdate(target, input.isCurrent)) {
    update.destroy();
    return;
  }
  const encoder = device.createCommandEncoder();
  for (const key of input.buffers ?? [
    "positions",
    "quats",
    "scales",
    "sh0Opacity",
    "shData",
  ]) {
    encoder.copyBufferToBuffer(
      update[key],
      0,
      target[key],
      0,
      target.runtimeBytes[key],
    );
  }
  device.queue.submit([encoder.finish()]);
  target.shTileArea = update.shTileArea;
  device.queue.onSubmittedWorkDone().then(
    () => update.destroy(),
    () => {},
  );
};

export const prepareScene = async (
  source: SceneInput,
  options: PrepareSceneOptions = {},
): Promise<PreparedScene> => {
  const totalStart = performance.now();
  const loaded = await loadProgressiveScenePlanes(source, options);
  return {
    meta: loaded.meta,
    planes: loaded.planes,
    loadTimings: { fetchMs: performance.now() - totalStart },
  };
};
