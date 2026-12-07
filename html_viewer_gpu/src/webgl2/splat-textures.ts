import { SH_C0, type DecodedSplats } from "../sog-xt-splats.js";

export const SH_COEFFICIENTS = 15;
const floatView = new Float32Array(1);
const intView = new Int32Array(floatView.buffer);

export type SplatTextureName =
  | "meansOpacity"
  | "positionDetail"
  | "quats"
  | "scales"
  | "sh0"
  | "shRest";

export interface PackedSplatTextures {
  readonly meansOpacity: Float32Array;
  readonly positionDetail: Float32Array;
  readonly quats: Float32Array;
  readonly scales: Float32Array;
  readonly sh0: Float32Array;
  readonly shRest: Float32Array;
}

const halfToFloat = (bits: number): number => {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >> 10) & 0x1f;
  const mantissa = bits & 0x03ff;
  if (exponent === 0)
    return mantissa === 0 ? sign * 0 : sign * 2 ** -14 * (mantissa / 1024);
  if (exponent === 0x1f) return mantissa === 0 ? sign * Infinity : Number.NaN;
  return sign * 2 ** (exponent - 15) * (1 + mantissa / 1024);
};

const floatToHalf = (value: number): number => {
  floatView[0] = value;
  const encoded = intView[0];
  let bits = (encoded >> 16) & 0x8000;
  let mantissa = (encoded >> 12) & 0x07ff;
  const exponent = (encoded >> 23) & 0xff;
  if (exponent < 103) return bits;
  if (exponent > 142)
    return bits | 0x7c00 | ((exponent === 255 ? 0 : 1) && encoded & 0x007fffff);
  if (exponent < 113) {
    mantissa |= 0x0800;
    return (
      bits |
      ((mantissa >> (114 - exponent)) + ((mantissa >> (113 - exponent)) & 1))
    );
  }
  bits |= ((exponent - 112) << 10) | (mantissa >> 1);
  return bits + (mantissa & 1);
};

export const half = (value: number): number => halfToFloat(floatToHalf(value));
const quantizeSh0 = (value: number): number => half(0.5 + value * SH_C0);
const quantizeSigned = (value: number, maximum: number): number => {
  const quantized = Math.max(
    0,
    Math.min(maximum, Math.floor((value * 0.5 + 0.5) * maximum + 0.5)),
  );
  return (quantized / maximum) * 2 - 1;
};

const quantizeQuaternion = (
  values: readonly [number, number, number, number],
): Float32Array => {
  const length = Math.hypot(...values) || 1;
  const sign = values[3] < 0 ? -1 : 1;
  const x = half((values[0] / length) * sign);
  const y = half((values[1] / length) * sign);
  const z = half((values[2] / length) * sign);
  return new Float32Array([x, y, z, 0]);
};

const quantizeShRest = (source: Float32Array, base: number): Float32Array => {
  let maximum = 0;
  for (let coefficient = 0; coefficient < SH_COEFFICIENTS; coefficient += 1) {
    maximum = Math.max(
      maximum,
      Math.abs(source[base + coefficient]),
      Math.abs(source[base + SH_COEFFICIENTS + coefficient]),
      Math.abs(source[base + 2 * SH_COEFFICIENTS + coefficient]),
    );
  }
  const result = new Float32Array(SH_COEFFICIENTS * 3);
  if (maximum === 0) return result;
  const limits = [2047, 1023, 2047] as const;
  for (let channel = 0; channel < 3; channel += 1) {
    for (let coefficient = 0; coefficient < SH_COEFFICIENTS; coefficient += 1) {
      const offset = channel * SH_COEFFICIENTS + coefficient;
      result[offset] = half(
        quantizeSigned(source[base + offset] / maximum, limits[channel]) *
          maximum,
      );
    }
  }
  return result;
};

type PartialPackedSplatTextures = Partial<
  Record<SplatTextureName, Float32Array>
>;

export const packSplatTextureAttributes = (
  splats: DecodedSplats,
  splatTexelCount: number,
  shTexelCount: number,
  attributes: readonly SplatTextureName[],
): PartialPackedSplatTextures => {
  const requested = new Set(attributes);
  const packed: PartialPackedSplatTextures = {};
  const means = splats.localMeans ?? splats.means;
  const positionDetailDelta = splats.localPositionDetailDelta;
  const meansOpacity = requested.has("meansOpacity")
    ? new Float32Array(splatTexelCount * 4)
    : undefined;
  const positionDetail = requested.has("positionDetail")
    ? new Float32Array(splatTexelCount * 4)
    : undefined;
  if (meansOpacity || positionDetail) {
    for (let index = 0; index < splats.activeCount; index += 1) {
      const source3 = index * 3;
      const source4 = index * 4;
      const detailX = positionDetailDelta?.[source3] ?? 0;
      const detailY = positionDetailDelta?.[source3 + 1] ?? 0;
      const detailZ = positionDetailDelta?.[source3 + 2] ?? 0;
      // Shader interpolation may round coarse + detail differently than full.
      meansOpacity?.set(
        [
          means[source3] - detailX,
          means[source3 + 1] - detailY,
          means[source3 + 2] - detailZ,
          half(splats.opacities[index]),
        ],
        source4,
      );
      positionDetail?.set([detailX, detailY, detailZ, 0], source4);
    }
  }
  if (meansOpacity) packed.meansOpacity = meansOpacity;
  if (positionDetail) packed.positionDetail = positionDetail;

  if (requested.has("quats")) {
    const sourceQuats = splats.localQuats ?? splats.quats;
    const quats = new Float32Array(splatTexelCount * 4);
    for (let index = 0; index < splats.activeCount; index += 1) {
      const source4 = index * 4;
      quats.set(
        quantizeQuaternion([
          sourceQuats[source4],
          sourceQuats[source4 + 1],
          sourceQuats[source4 + 2],
          sourceQuats[source4 + 3],
        ]),
        source4,
      );
    }
    packed.quats = quats;
  }

  if (requested.has("scales")) {
    const scales = new Float32Array(splatTexelCount * 4);
    for (let index = 0; index < splats.activeCount; index += 1) {
      const source3 = index * 3;
      const source4 = index * 4;
      scales.set(
        [
          half(splats.scales[source3]),
          half(splats.scales[source3 + 1]),
          half(splats.scales[source3 + 2]),
          1,
        ],
        source4,
      );
    }
    packed.scales = scales;
  }

  if (requested.has("sh0")) {
    const sh0 = new Float32Array(splatTexelCount * 4);
    for (let index = 0; index < splats.activeCount; index += 1) {
      const source3 = index * 3;
      const source4 = index * 4;
      sh0.set(
        [
          quantizeSh0(splats.sh0[source3]),
          quantizeSh0(splats.sh0[source3 + 1]),
          quantizeSh0(splats.sh0[source3 + 2]),
          1,
        ],
        source4,
      );
    }
    packed.sh0 = sh0;
  }

  if (requested.has("shRest")) {
    const shRest = new Float32Array(shTexelCount * 4);
    for (let index = 0; index < splats.activeCount; index += 1) {
      const shBase = index * SH_COEFFICIENTS * 3;
      const coefficients = quantizeShRest(splats.shRest, shBase);
      for (
        let coefficient = 0;
        coefficient < SH_COEFFICIENTS;
        coefficient += 1
      ) {
        const destination = (index * SH_COEFFICIENTS + coefficient) * 4;
        shRest.set(
          [
            coefficients[coefficient],
            coefficients[SH_COEFFICIENTS + coefficient],
            coefficients[2 * SH_COEFFICIENTS + coefficient],
            1,
          ],
          destination,
        );
      }
    }
    packed.shRest = shRest;
  }

  return packed;
};

export const packSplatTextureData = (
  splats: DecodedSplats,
  splatTexelCount: number,
  shTexelCount: number,
): PackedSplatTextures => {
  const packed = packSplatTextureAttributes(
    splats,
    splatTexelCount,
    shTexelCount,
    ["meansOpacity", "positionDetail", "quats", "scales", "sh0", "shRest"],
  );
  return packed as PackedSplatTextures;
};
