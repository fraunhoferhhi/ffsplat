import type { SceneTransform } from "./scene-input.js";
import { add, clamp, normalizeQuaternion } from "./math.js";
import {
  expandSogXtRange,
  type DecodedTexture,
  type SogXtField,
  type SogXtMeta,
  type SogXtRange,
  type SogXtShField,
} from "./sog-xt-bundle.js";

const EPSILON = 1e-8;
const SH_C0 = 0.28209479177387814;
type Vec3 = readonly [number, number, number];
type Quaternion = readonly [number, number, number, number];
type NumericArray = ArrayLike<number>;
type PixelTexture = DecodedTexture & { readonly data: Uint8ClampedArray };

/** The CPU-side splat attributes both backends' decode paths produce. */
export interface DecodedSplats {
  readonly activeCount: number;
  readonly means: Float32Array;
  readonly localMeans?: Float32Array;
  readonly positionDetailDelta?: Float32Array;
  readonly quats: Float32Array;
  readonly localQuats?: Float32Array;
  readonly localPositionDetailDelta?: Float32Array;
  readonly scales: Float32Array;
  readonly opacities: Float32Array;
  readonly sh0: Float32Array;
  readonly shRest: Float32Array;
}

export interface DecodedSceneView {
  readonly scene: SceneTransform;
}

export type ProgressiveDecodedPlane =
  | "positionDetail"
  | "baseColor"
  | "opacity"
  | "scales"
  | "rotations"
  | "sh"
  | "shCentroids"
  | "shLabels";

export type DecodedSogXtSplats = DecodedSplats & {
  readonly activeIndices: Uint32Array;
  readonly localMeans: Float32Array;
  readonly localPositionDetailDelta: Float32Array;
  readonly localQuats: Float32Array;
  readonly positionDetailDelta: Float32Array;
  readonly scalesLog: Float32Array;
  readonly opacityLogits: Float32Array;
  readonly colors: Float32Array;
};

interface ObservedRange {
  readonly lo: number;
  readonly hi: number;
}

interface ProgressiveDecodeState {
  readonly activeIndices: Uint32Array;
  readonly activeCount: number;
  readonly meansCombined: Uint16Array;
  readonly meansObserved: ObservedRange;
  readonly coarseObserved: ObservedRange;
  readonly opacityObserved: ObservedRange | null;
  readonly scaleObserved: ObservedRange | null;
  readonly quatObserved: ObservedRange | null;
  readonly sh0Observed: ObservedRange | null;
  readonly shRestPalette: Float32Array | null;
}

const progressiveDecodeStates = new WeakMap<
  DecodedSplats,
  ProgressiveDecodeState
>();

interface RequiredField extends SogXtField {
  readonly files: readonly string[];
  readonly mins: SogXtRange;
  readonly maxs: SogXtRange;
}

interface RequiredShField extends SogXtShField {
  readonly files: readonly string[];
  readonly centroidSide: number;
  readonly tileRows: number;
  readonly tileCols: number;
  readonly centroidsMins: SogXtRange;
  readonly centroidsMaxs: SogXtRange;
}

interface SplatMeta extends SogXtMeta {
  readonly gridSide: number;
  readonly mask: RequiredField;
  readonly means: RequiredField;
  readonly opacities: RequiredField;
  readonly scales: RequiredField;
  readonly quats: RequiredField;
  readonly sh0: RequiredField;
  readonly shN: RequiredShField;
}

interface SplatImages {
  readonly mask: PixelTexture;
  readonly meansLow: PixelTexture;
  readonly meansHigh: PixelTexture;
  readonly opacities: PixelTexture;
  readonly scales: PixelTexture;
  readonly quats: PixelTexture;
  readonly sh0: PixelTexture;
  readonly shCentroids: PixelTexture;
  readonly shLabels: PixelTexture;
}

type ProgressiveSplatImages = Pick<SplatImages, "mask" | "meansHigh"> &
  Partial<Omit<SplatImages, "mask" | "meansHigh">>;

const normalizeObserved = (value: number, lo: number, hi: number) =>
  (value - lo) / (hi - lo + EPSILON);

const lerp = (minValue: number, maxValue: number, alpha: number) =>
  minValue * (1 - alpha) + maxValue * alpha;

const signedExpm1 = (value: number) =>
  Math.sign(value) * (Math.exp(Math.abs(value)) - 1);

const logistic = (value: number) => 1 / (1 + Math.exp(-value));

const observedMinMax = (data: NumericArray, channels: number) => {
  let lo = Number.POSITIVE_INFINITY;
  let hi = Number.NEGATIVE_INFINITY;
  for (let index = 0; index < data.length; index += 4) {
    for (let channel = 0; channel < channels; channel += 1) {
      const value = data[index + channel];
      lo = Math.min(lo, value);
      hi = Math.max(hi, value);
    }
  }
  return { lo, hi };
};

// SOG-XT encodes quaternions as scalar-first `(w, x, y, z)`.
// Keep the decoded magnitude here. Lite normalizes later during packing, and
// doing it early breaks raw per-index parity checks.
const decodeSogXtQuaternionWxyzToXyzw = ([
  w,
  x,
  y,
  z,
]: Quaternion): Quaternion => [x, y, z, w];

const multiplyQuaternionsXyzw = (
  [ax, ay, az, aw]: Quaternion,
  [bx, by, bz, bw]: Quaternion,
): Quaternion =>
  normalizeQuaternion([
    aw * bx + ax * bw + ay * bz - az * by,
    aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw,
    aw * bw - ax * bx - ay * by - az * bz,
  ]);

const rotateVectorByQuaternionXyzw = (
  vector: Vec3,
  quaternionXyzw: Quaternion,
): Vec3 => {
  const [x, y, z, w] = normalizeQuaternion(quaternionXyzw);
  const [vx, vy, vz] = vector;
  const dot = x * vx + y * vy + z * vz;
  const cross = [y * vz - z * vy, z * vx - x * vz, x * vy - y * vx];
  return [
    2 * dot * x + (w * w - (x * x + y * y + z * z)) * vx + 2 * w * cross[0],
    2 * dot * y + (w * w - (x * x + y * y + z * z)) * vy + 2 * w * cross[1],
    2 * dot * z + (w * w - (x * x + y * y + z * z)) * vz + 2 * w * cross[2],
  ];
};

const requireSplatTexture = (
  textureMap: ReadonlyMap<string, DecodedTexture>,
  filename: string,
): PixelTexture => {
  const texture = textureMap.get(filename);
  if (!texture || !texture.data) {
    throw new Error(`Splat texture pixels missing: ${filename}`);
  }
  return texture as PixelTexture;
};

const collectSplatTextureFilenames = (meta: SogXtMeta): string[] =>
  [
    meta.mask?.files?.[0],
    meta.means?.files?.[0],
    meta.means?.files?.[1],
    meta.opacities?.files?.[0],
    meta.scales?.files?.[0],
    meta.quats?.files?.[0],
    meta.sh0?.files?.[0],
    meta.shN?.files?.[0],
    meta.shN?.files?.[1],
  ].filter((filename): filename is string => filename !== undefined);

const resolveSplatTextures = (
  meta: SplatMeta,
  textureMap: ReadonlyMap<string, DecodedTexture>,
): SplatImages | null => {
  const filenames = collectSplatTextureFilenames(meta);
  if (filenames.length === 0) {
    return null;
  }
  return {
    mask: requireSplatTexture(textureMap, meta.mask.files[0]),
    meansLow: requireSplatTexture(textureMap, meta.means.files[0]),
    meansHigh: requireSplatTexture(textureMap, meta.means.files[1]),
    opacities: requireSplatTexture(textureMap, meta.opacities.files[0]),
    scales: requireSplatTexture(textureMap, meta.scales.files[0]),
    quats: requireSplatTexture(textureMap, meta.quats.files[0]),
    sh0: requireSplatTexture(textureMap, meta.sh0.files[0]),
    shCentroids: requireSplatTexture(textureMap, meta.shN.files[0]),
    shLabels: requireSplatTexture(textureMap, meta.shN.files[1]),
  };
};

const decodeShCentroidPalette = (
  meta: SplatMeta,
  images: SplatImages,
): Float32Array => {
  const centroidSide = meta.shN.centroidSide;
  const tileRows = meta.shN.tileRows;
  const tileCols = meta.shN.tileCols;
  const coeffCount = tileRows * tileCols * 3;
  const shCentroidObserved = observedMinMax(images.shCentroids.data, 3);
  const normalizedPixels = new Float32Array(images.shCentroids.data.length);
  for (let index = 0; index < images.shCentroids.data.length; index += 4) {
    normalizedPixels[index + 0] = normalizeObserved(
      images.shCentroids.data[index + 0],
      shCentroidObserved.lo,
      shCentroidObserved.hi,
    );
    normalizedPixels[index + 1] = normalizeObserved(
      images.shCentroids.data[index + 1],
      shCentroidObserved.lo,
      shCentroidObserved.hi,
    );
    normalizedPixels[index + 2] = normalizeObserved(
      images.shCentroids.data[index + 2],
      shCentroidObserved.lo,
      shCentroidObserved.hi,
    );
  }

  const centroidTiles = new Float32Array(
    centroidSide * centroidSide * coeffCount,
  );
  const centroidArea = tileRows * tileCols;
  for (let row = 0; row < centroidSide; row += 1) {
    for (let column = 0; column < centroidSide; column += 1) {
      const centroidBase = (row * centroidSide + column) * coeffCount;
      for (let tileRow = 0; tileRow < tileRows; tileRow += 1) {
        for (let tileColumn = 0; tileColumn < tileCols; tileColumn += 1) {
          const pixelBase =
            4 *
            ((tileRow * centroidSide + row) * centroidSide * tileCols +
              (tileColumn * centroidSide + column));
          const coeffIndex = tileRow * tileCols + tileColumn;
          centroidTiles[centroidBase + 0 * centroidArea + coeffIndex] =
            normalizedPixels[pixelBase + 0];
          centroidTiles[centroidBase + 1 * centroidArea + coeffIndex] =
            normalizedPixels[pixelBase + 1];
          centroidTiles[centroidBase + 2 * centroidArea + coeffIndex] =
            normalizedPixels[pixelBase + 2];
        }
      }
    }
  }

  const centroidMins = expandSogXtRange(meta.shN.centroidsMins, coeffCount);
  const centroidMaxs = expandSogXtRange(meta.shN.centroidsMaxs, coeffCount);
  const palette = new Float32Array(centroidSide * centroidSide * coeffCount);
  for (
    let centroidIndex = 0;
    centroidIndex < centroidSide * centroidSide;
    centroidIndex += 1
  ) {
    const paletteBase = centroidIndex * coeffCount;
    for (let coeffIndex = 0; coeffIndex < coeffCount; coeffIndex += 1) {
      palette[paletteBase + coeffIndex] = lerp(
        centroidMins[coeffIndex],
        centroidMaxs[coeffIndex],
        centroidTiles[paletteBase + coeffIndex],
      );
    }
  }
  return palette;
};

const decodeActiveIndices = (
  meta: SplatMeta,
  mask: PixelTexture,
): Uint32Array => {
  const gridEntries = meta.gridSide * meta.gridSide;
  const activeIndices: number[] = [];
  for (let index = 0; index < gridEntries; index += 1) {
    if (mask.data[index * 4] > 0) activeIndices.push(index);
  }
  return Uint32Array.from(activeIndices);
};

const decodeMeansState = (
  meta: SplatMeta,
  images: ProgressiveSplatImages,
  coarseObserved?: ObservedRange,
) => {
  const gridEntries = meta.gridSide * meta.gridSide;
  const meansCombined = new Uint16Array(gridEntries * 3);
  let meansLo = Number.POSITIVE_INFINITY;
  let meansHi = Number.NEGATIVE_INFINITY;
  // The coarse-only values need their own observed range, because that is the
  // range a progressive load sees while the detail plane is still missing. The
  // WebGPU backend captures exactly this range at the coarse stage and replays
  // it as `coarseObserved` when the detail plane lands, so reusing the
  // full-precision range here would shift and rescale the whole coarse cloud
  // relative to what the viewer showed before detail arrived.
  let coarseLo = coarseObserved?.lo ?? Number.POSITIVE_INFINITY;
  let coarseHi = coarseObserved?.hi ?? Number.NEGATIVE_INFINITY;
  const observeCoarse = coarseObserved === undefined;
  for (let index = 0; index < gridEntries; index += 1) {
    const srcBase = index * 4;
    const dstBase = index * 3;
    for (let channel = 0; channel < 3; channel += 1) {
      const coarse = 128 + 256 * images.meansHigh.data[srcBase + channel];
      const value =
        (images.meansLow?.data[srcBase + channel] ?? 128) +
        256 * images.meansHigh.data[srcBase + channel];
      meansCombined[dstBase + channel] = value;
      meansLo = Math.min(meansLo, value);
      meansHi = Math.max(meansHi, value);
      if (observeCoarse) {
        coarseLo = Math.min(coarseLo, coarse);
        coarseHi = Math.max(coarseHi, coarse);
      }
    }
  }
  return {
    meansCombined,
    meansObserved: { lo: meansLo, hi: meansHi },
    coarseObserved: { lo: coarseLo, hi: coarseHi },
  };
};

const createProgressiveDecodeState = (
  meta: SplatMeta,
  images: ProgressiveSplatImages,
): ProgressiveDecodeState => {
  const activeIndices = decodeActiveIndices(meta, images.mask);
  const meansState = decodeMeansState(meta, images);
  return {
    activeIndices,
    activeCount: activeIndices.length,
    ...meansState,
    opacityObserved: images.opacities
      ? observedMinMax(images.opacities.data, 1)
      : null,
    scaleObserved: images.scales ? observedMinMax(images.scales.data, 3) : null,
    quatObserved: images.quats ? observedMinMax(images.quats.data, 4) : null,
    sh0Observed: images.sh0 ? observedMinMax(images.sh0.data, 3) : null,
    shRestPalette:
      images.shCentroids && images.shLabels
        ? decodeShCentroidPalette(meta, images as SplatImages)
        : null,
  };
};

const decodeMeans = (
  meta: SplatMeta,
  images: ProgressiveSplatImages,
  view: DecodedSceneView,
  state: ProgressiveDecodeState,
) => {
  const meansMins = expandSogXtRange(meta.means.mins, 3);
  const meansMaxs = expandSogXtRange(meta.means.maxs, 3);
  const localMeans = new Float32Array(state.activeCount * 3);
  const localPositionDetailDelta = new Float32Array(state.activeCount * 3);
  const means = new Float32Array(state.activeCount * 3);
  const positionDetailDelta = new Float32Array(state.activeCount * 3);
  const scenePosition = view.scene.position;
  const sceneRotationXyzw = normalizeQuaternion(view.scene.rotation);

  for (let pointIndex = 0; pointIndex < state.activeCount; pointIndex += 1) {
    const srcIndex = state.activeIndices[pointIndex];
    const srcBase = srcIndex * 4;
    const meansBase = srcIndex * 3;
    const dst3 = pointIndex * 3;
    const localMean: [number, number, number] = [0, 0, 0];
    const localCoarseMean: [number, number, number] = [0, 0, 0];
    for (let channel = 0; channel < 3; channel += 1) {
      const meansNorm = normalizeObserved(
        state.meansCombined[meansBase + channel],
        state.meansObserved.lo,
        state.meansObserved.hi,
      );
      localMean[channel] = signedExpm1(
        lerp(meansMins[channel], meansMaxs[channel], meansNorm),
      );
      const coarseMeansNorm = normalizeObserved(
        128 + 256 * images.meansHigh.data[srcBase + channel],
        state.coarseObserved.lo,
        state.coarseObserved.hi,
      );
      localCoarseMean[channel] = signedExpm1(
        lerp(meansMins[channel], meansMaxs[channel], coarseMeansNorm),
      );
    }

    const worldMean = add(
      rotateVectorByQuaternionXyzw(localMean, sceneRotationXyzw),
      scenePosition,
    );
    const coarseWorldMean = add(
      rotateVectorByQuaternionXyzw(localCoarseMean, sceneRotationXyzw),
      scenePosition,
    );
    localMeans[dst3 + 0] = localMean[0];
    localMeans[dst3 + 1] = localMean[1];
    localMeans[dst3 + 2] = localMean[2];
    means[dst3 + 0] = worldMean[0];
    means[dst3 + 1] = worldMean[1];
    means[dst3 + 2] = worldMean[2];
    for (let channel = 0; channel < 3; channel += 1) {
      localPositionDetailDelta[dst3 + channel] =
        localMean[channel] - localCoarseMean[channel];
      positionDetailDelta[dst3 + channel] =
        worldMean[channel] - coarseWorldMean[channel];
    }
  }

  return {
    localMeans,
    localPositionDetailDelta,
    means,
    positionDetailDelta,
  };
};

const decodeQuats = (
  meta: SplatMeta,
  images: ProgressiveSplatImages,
  view: DecodedSceneView,
  state: ProgressiveDecodeState,
) => {
  const quatMins = expandSogXtRange(meta.quats.mins, 4);
  const quatMaxs = expandSogXtRange(meta.quats.maxs, 4);
  const localQuats = new Float32Array(state.activeCount * 4);
  const quats = new Float32Array(state.activeCount * 4);
  const sceneRotationXyzw = normalizeQuaternion(view.scene.rotation);

  for (let pointIndex = 0; pointIndex < state.activeCount; pointIndex += 1) {
    const srcIndex = state.activeIndices[pointIndex];
    const srcBase = srcIndex * 4;
    const dst4 = pointIndex * 4;
    const localQuatXyzw: Quaternion = images.quats
      ? decodeSogXtQuaternionWxyzToXyzw(
          [0, 1, 2, 3].map((channel) =>
            lerp(
              quatMins[channel],
              quatMaxs[channel],
              normalizeObserved(
                images.quats!.data[srcBase + channel],
                state.quatObserved!.lo,
                state.quatObserved!.hi,
              ),
            ),
          ) as [number, number, number, number],
        )
      : [0, 0, 0, 1];
    const worldQuatXyzw = multiplyQuaternionsXyzw(
      sceneRotationXyzw,
      localQuatXyzw,
    );
    localQuats[dst4 + 0] = localQuatXyzw[0];
    localQuats[dst4 + 1] = localQuatXyzw[1];
    localQuats[dst4 + 2] = localQuatXyzw[2];
    localQuats[dst4 + 3] = localQuatXyzw[3];
    quats[dst4 + 0] = worldQuatXyzw[0];
    quats[dst4 + 1] = worldQuatXyzw[1];
    quats[dst4 + 2] = worldQuatXyzw[2];
    quats[dst4 + 3] = worldQuatXyzw[3];
  }

  return { localQuats, quats };
};

const decodeScales = (
  meta: SplatMeta,
  images: ProgressiveSplatImages,
  state: ProgressiveDecodeState,
) => {
  const scaleMins = expandSogXtRange(meta.scales.mins, 3);
  const scaleMaxs = expandSogXtRange(meta.scales.maxs, 3);
  const scalesLog = new Float32Array(state.activeCount * 3);
  const scales = new Float32Array(state.activeCount * 3);

  for (let pointIndex = 0; pointIndex < state.activeCount; pointIndex += 1) {
    const srcIndex = state.activeIndices[pointIndex];
    const srcBase = srcIndex * 4;
    const dst3 = pointIndex * 3;
    for (let channel = 0; channel < 3; channel += 1) {
      const scaleLog = images.scales
        ? lerp(
            scaleMins[channel],
            scaleMaxs[channel],
            normalizeObserved(
              images.scales.data[srcBase + channel],
              state.scaleObserved!.lo,
              state.scaleObserved!.hi,
            ),
          )
        : 0;
      scalesLog[dst3 + channel] = scaleLog;
      scales[dst3 + channel] = images.scales ? Math.exp(scaleLog) : 1;
    }
  }

  return { scalesLog, scales };
};

const decodeBaseColor = (
  meta: SplatMeta,
  images: ProgressiveSplatImages,
  state: ProgressiveDecodeState,
) => {
  const sh0Mins = expandSogXtRange(meta.sh0.mins, 3);
  const sh0Maxs = expandSogXtRange(meta.sh0.maxs, 3);
  const sh0 = new Float32Array(state.activeCount * 3);
  const colors = new Float32Array(state.activeCount * 3);

  for (let pointIndex = 0; pointIndex < state.activeCount; pointIndex += 1) {
    const srcIndex = state.activeIndices[pointIndex];
    const srcBase = srcIndex * 4;
    const dst3 = pointIndex * 3;
    for (let channel = 0; channel < 3; channel += 1) {
      const sh0Value = images.sh0
        ? lerp(
            sh0Mins[channel],
            sh0Maxs[channel],
            normalizeObserved(
              images.sh0.data[srcBase + channel],
              state.sh0Observed!.lo,
              state.sh0Observed!.hi,
            ),
          )
        : 0;
      sh0[dst3 + channel] = sh0Value;
      colors[dst3 + channel] = clamp(0.5 + sh0Value * SH_C0, 0, 1);
    }
  }

  return { sh0, colors };
};

const decodeOpacities = (
  meta: SplatMeta,
  images: ProgressiveSplatImages,
  state: ProgressiveDecodeState,
) => {
  const opacityMins = expandSogXtRange(meta.opacities.mins, 1);
  const opacityMaxs = expandSogXtRange(meta.opacities.maxs, 1);
  const opacityLogits = new Float32Array(state.activeCount);
  const opacities = new Float32Array(state.activeCount);

  for (let pointIndex = 0; pointIndex < state.activeCount; pointIndex += 1) {
    const srcIndex = state.activeIndices[pointIndex];
    const srcBase = srcIndex * 4;
    const opacityLogit = images.opacities
      ? lerp(
          opacityMins[0],
          opacityMaxs[0],
          normalizeObserved(
            images.opacities.data[srcBase],
            state.opacityObserved!.lo,
            state.opacityObserved!.hi,
          ),
        )
      : Number.POSITIVE_INFINITY;
    opacityLogits[pointIndex] = opacityLogit;
    opacities[pointIndex] = images.opacities ? logistic(opacityLogit) : 1;
  }

  return { opacityLogits, opacities };
};

const decodeShRest = (
  meta: SplatMeta,
  images: ProgressiveSplatImages,
  state: ProgressiveDecodeState,
): Float32Array => {
  const shRestStride = meta.shN.tileRows * meta.shN.tileCols * 3;
  const shRest = new Float32Array(state.activeCount * shRestStride);
  if (!images.shCentroids || !images.shLabels || !state.shRestPalette)
    return shRest;

  const shLabelGridSide = meta.shN.centroidSide;
  for (let pointIndex = 0; pointIndex < state.activeCount; pointIndex += 1) {
    const srcIndex = state.activeIndices[pointIndex];
    const srcBase = srcIndex * 4;
    const shRestBase = pointIndex * shRestStride;
    const centroidLabel = images.shLabels.data[srcBase + 0];
    const centroidSlice = images.shLabels.data[srcBase + 1];
    const paletteBase =
      (centroidSlice * shLabelGridSide + centroidLabel) * shRestStride;
    for (let coeffIndex = 0; coeffIndex < shRestStride; coeffIndex += 1) {
      shRest[shRestBase + coeffIndex] =
        state.shRestPalette[paletteBase + coeffIndex];
    }
  }
  return shRest;
};

const createDecodedSogXtSplats = (
  meta: SplatMeta,
  images: ProgressiveSplatImages,
  view: DecodedSceneView,
  state: ProgressiveDecodeState,
): DecodedSogXtSplats => {
  const splats = {
    activeCount: state.activeCount,
    activeIndices: state.activeIndices,
    ...decodeMeans(meta, images, view, state),
    ...decodeQuats(meta, images, view, state),
    ...decodeScales(meta, images, state),
    ...decodeOpacities(meta, images, state),
    ...decodeBaseColor(meta, images, state),
    shRest: decodeShRest(meta, images, state),
  };
  progressiveDecodeStates.set(splats, state);
  return splats;
};

const decodeSogXtSplats = (
  meta: SplatMeta,
  images: ProgressiveSplatImages,
  view: DecodedSceneView,
): DecodedSogXtSplats =>
  createDecodedSogXtSplats(
    meta,
    images,
    view,
    createProgressiveDecodeState(meta, images),
  );

const resolveProgressiveSplatTextures = (
  meta: SplatMeta,
  textureMap: ReadonlyMap<string, DecodedTexture>,
): ProgressiveSplatImages | null => {
  const get = (filename: string) => {
    const texture = textureMap.get(filename);
    return texture?.data ? (texture as PixelTexture) : undefined;
  };
  const mask = get(meta.mask.files[0]);
  const meansHigh = get(meta.means.files[1]);
  if (!mask || !meansHigh) return null;
  return {
    mask,
    meansHigh,
    meansLow: get(meta.means.files[0]),
    opacities: get(meta.opacities.files[0]),
    scales: get(meta.scales.files[0]),
    quats: get(meta.quats.files[0]),
    sh0: get(meta.sh0.files[0]),
    shCentroids: get(meta.shN.files[0]),
    shLabels: get(meta.shN.files[1]),
  };
};

const hasProgressivePlane = (
  changedPlanes: ReadonlySet<ProgressiveDecodedPlane>,
  plane: ProgressiveDecodedPlane,
) => changedPlanes.has(plane);

const updateProgressiveDecodedSceneSplats = (
  previous: DecodedSplats,
  {
    meta,
    images: textureMap,
    view,
    changedPlanes,
  }: {
    readonly meta: SogXtMeta;
    readonly images: ReadonlyMap<string, DecodedTexture>;
    readonly view: DecodedSceneView;
    readonly changedPlanes: Iterable<ProgressiveDecodedPlane>;
  },
): DecodedSogXtSplats => {
  const splatMeta = meta as SplatMeta;
  const splatImages = resolveProgressiveSplatTextures(splatMeta, textureMap);
  if (!splatImages) {
    throw new Error(
      "Progressive WebGL2 scene decode did not produce splat images",
    );
  }
  const previousState = progressiveDecodeStates.get(previous);
  if (!previousState) {
    throw new Error("Progressive WebGL2 scene decode state missing");
  }
  const previousSplats = previous as DecodedSogXtSplats;
  const changed = new Set(changedPlanes);
  const positionDetailChanged = hasProgressivePlane(changed, "positionDetail");
  const baseColorChanged = hasProgressivePlane(changed, "baseColor");
  const opacityChanged = hasProgressivePlane(changed, "opacity");
  const scalesChanged = hasProgressivePlane(changed, "scales");
  const rotationsChanged = hasProgressivePlane(changed, "rotations");
  const shChanged =
    hasProgressivePlane(changed, "sh") ||
    changed.has("shCentroids") ||
    changed.has("shLabels");
  const meansState = positionDetailChanged
    ? decodeMeansState(splatMeta, splatImages, previousState.coarseObserved)
    : previousState;
  const nextState: ProgressiveDecodeState = {
    ...previousState,
    ...meansState,
    opacityObserved: opacityChanged
      ? splatImages.opacities
        ? observedMinMax(splatImages.opacities.data, 1)
        : null
      : previousState.opacityObserved,
    scaleObserved: scalesChanged
      ? splatImages.scales
        ? observedMinMax(splatImages.scales.data, 3)
        : null
      : previousState.scaleObserved,
    quatObserved: rotationsChanged
      ? splatImages.quats
        ? observedMinMax(splatImages.quats.data, 4)
        : null
      : previousState.quatObserved,
    sh0Observed: baseColorChanged
      ? splatImages.sh0
        ? observedMinMax(splatImages.sh0.data, 3)
        : null
      : previousState.sh0Observed,
    shRestPalette: shChanged
      ? splatImages.shCentroids && splatImages.shLabels
        ? decodeShCentroidPalette(splatMeta, splatImages as SplatImages)
        : null
      : previousState.shRestPalette,
  };
  const next = {
    activeCount: previousSplats.activeCount,
    activeIndices: previousSplats.activeIndices,
    ...(positionDetailChanged
      ? decodeMeans(splatMeta, splatImages, view, nextState)
      : {
          localMeans: previousSplats.localMeans,
          localPositionDetailDelta: previousSplats.localPositionDetailDelta,
          means: previousSplats.means,
          positionDetailDelta: previousSplats.positionDetailDelta,
        }),
    ...(rotationsChanged
      ? decodeQuats(splatMeta, splatImages, view, nextState)
      : {
          localQuats: previousSplats.localQuats,
          quats: previousSplats.quats,
        }),
    ...(scalesChanged
      ? decodeScales(splatMeta, splatImages, nextState)
      : {
          scalesLog: previousSplats.scalesLog,
          scales: previousSplats.scales,
        }),
    ...(opacityChanged
      ? decodeOpacities(splatMeta, splatImages, nextState)
      : {
          opacityLogits: previousSplats.opacityLogits,
          opacities: previousSplats.opacities,
        }),
    ...(baseColorChanged
      ? decodeBaseColor(splatMeta, splatImages, nextState)
      : {
          sh0: previousSplats.sh0,
          colors: previousSplats.colors,
        }),
    shRest: shChanged
      ? decodeShRest(splatMeta, splatImages, nextState)
      : previousSplats.shRest,
  };
  progressiveDecodeStates.set(next, nextState);
  return next;
};

const createDecodedSceneSplats = (
  meta: SogXtMeta,
  textureMap: ReadonlyMap<string, DecodedTexture>,
  view: DecodedSceneView,
) => {
  const splatMeta = meta as SplatMeta;
  const splatTextures = resolveSplatTextures(splatMeta, textureMap);
  if (!splatTextures) {
    return null;
  }
  return decodeSogXtSplats(splatMeta, splatTextures, view);
};

const createProgressiveDecodedSceneSplats = (
  meta: SogXtMeta,
  textureMap: ReadonlyMap<string, DecodedTexture>,
  view: DecodedSceneView,
) => {
  const splatMeta = meta as SplatMeta;
  const splatImages = resolveProgressiveSplatTextures(splatMeta, textureMap);
  if (!splatImages) return null;
  return decodeSogXtSplats(splatMeta, splatImages, view);
};

export {
  SH_C0,
  createDecodedSceneSplats,
  createProgressiveDecodedSceneSplats,
  updateProgressiveDecodedSceneSplats,
};
