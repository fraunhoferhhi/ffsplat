import { describe, expect, it } from "vitest";

import { SH_C0, type DecodedSplats } from "../src/sog-xt-splats.js";
import { half, packSplatTextureData } from "../src/webgl2/splat-textures.js";

const splatCount = 12;
const shCoefficientCount = 15;
const mix = (from: number, to: number, fade: number): number =>
  from * (1 - fade) + to * fade;

const syntheticSplats = (): DecodedSplats => {
  const means = new Float32Array(splatCount * 3);
  const quats = new Float32Array(splatCount * 4);
  const scales = new Float32Array(splatCount * 3);
  const opacities = new Float32Array(splatCount);
  const sh0 = new Float32Array(splatCount * 3);
  const shRest = new Float32Array(splatCount * shCoefficientCount * 3);
  for (let index = 0; index < splatCount; index += 1) {
    const source3 = index * 3;
    const source4 = index * 4;
    means.set([index - 5, index % 2 === 0 ? 0 : -index, 1], source3);
    quats.set(
      index === 0
        ? [0.2, -0.3, 0.4, -0.8]
        : [
            index % 3 === 0 ? -0.25 : 0.1 * index,
            index % 2 === 0 ? 0 : -0.15,
            0.05 * (index - 4),
            index % 4 === 0 ? -0.9 : 0.7,
          ],
      source4,
    );
    scales.set(
      [
        index % 2 === 0 ? -0.01 * index : 0.02 * index,
        index === 1 ? 0 : -0.03 * index,
        0.04 * (index - 3),
      ],
      source3,
    );
    opacities[index] = index % 2 === 0 ? 0 : 0.1 * index;
    sh0.set(
      [
        index === 0 ? 0 : -0.2 * index,
        index % 2 === 0 ? 0.15 : 0,
        0.1 * (index - 6),
      ],
      source3,
    );
    const shBase = index * shCoefficientCount * 3;
    for (
      let coefficient = 0;
      coefficient < shCoefficientCount * 3;
      coefficient += 1
    ) {
      shRest[shBase + coefficient] =
        coefficient % 3 === 0 ? -0.002 * (index + 1) : 0.001 * coefficient;
    }
  }
  return {
    activeCount: splatCount,
    means,
    quats,
    scales,
    opacities,
    sh0,
    shRest,
  };
};

const expectHalfExact = (values: Float32Array): void => {
  // RGBA16F upload is lossless only when every packed float already round-trips through half.
  for (const value of values) expect(half(value)).toBe(value);
};

describe("WebGL2 half-precision texture packing", () => {
  const splats = syntheticSplats();
  const packed = packSplatTextureData(
    splats,
    splatCount,
    splatCount * shCoefficientCount,
  );

  it("packs every RGBA16F texture value exactly in half precision", () => {
    expectHalfExact(packed.quats);
    expectHalfExact(packed.scales);
    expectHalfExact(packed.sh0);
    expectHalfExact(packed.shRest);
  });

  it("reconstructs quaternion w from the stored half-exact xyz", () => {
    for (let index = 0; index < splatCount; index += 1) {
      const offset = index * 4;
      const x = packed.quats[offset];
      const y = packed.quats[offset + 1];
      const z = packed.quats[offset + 2];
      const reconstructedW = Math.sqrt(Math.max(0, 1 - x * x - y * y - z * z));
      expect(packed.quats[offset + 3]).toBe(0);
      expect(Math.hypot(x, y, z, reconstructedW)).toBeCloseTo(1, 6);
    }
    expect(packed.quats[0]).toBeLessThan(0);
  });

  it("stores sh0 in its pre-mapped half-exact form", () => {
    for (let index = 0; index < splatCount; index += 1) {
      const source = index * 3;
      const stored = index * 4;
      for (let channel = 0; channel < 3; channel += 1) {
        const expected = half(0.5 + splats.sh0[source + channel] * SH_C0);
        expect(packed.sh0[stored + channel]).toBe(expected);
        expect(mix(0.5, packed.sh0[stored + channel], 0)).toBe(0.5);
        expect(mix(0.5, packed.sh0[stored + channel], 1)).toBe(
          packed.sh0[stored + channel],
        );
      }
    }
  });
});
