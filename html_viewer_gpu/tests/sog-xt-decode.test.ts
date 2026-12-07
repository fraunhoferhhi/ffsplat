import { describe, expect, it } from "vitest";

import { createProgressiveDecodedScenePayload } from "../src/decoded-scene.js";
import { expandSogXtRange } from "../src/sog-xt-bundle.js";
import { packSplatTextureData } from "../src/webgl2/splat-textures.js";

describe("SOG-XT decode regressions", () => {
  it("expands scalar metadata ranges without producing undefined values", () => {
    expect(expandSogXtRange(-2.5, 3)).toEqual([-2.5, -2.5, -2.5]);
    expect(expandSogXtRange([1, 2, 3], 3)).toEqual([1, 2, 3]);
    expect(expandSogXtRange([4], 4)).toEqual([4, 4, 4, 4]);
  });

  it("packs one complete WebGL2 splat into exact-capacity textures", () => {
    const packed = packSplatTextureData(
      {
        activeCount: 1,
        means: new Float32Array([1, 2, 3]),
        quats: new Float32Array([0, 0, 0, 1]),
        scales: new Float32Array([1, 1, 1]),
        opacities: new Float32Array([0.75]),
        sh0: new Float32Array([0.1, 0.2, 0.3]),
        shRest: new Float32Array(45),
      },
      1,
      15,
    );
    expect(packed.meansOpacity.length).toBe(4);
    expect(packed.positionDetail.length).toBe(4);
    expect(packed.shRest.length).toBe(60);
    expect(packed).not.toHaveProperty("quantized");
  });

  it("decodes position detail deltas from the quantized mean planes", () => {
    const texture = (filename: string, data: number[]) => ({
      filename,
      width: 2,
      height: 2,
      data: Uint8ClampedArray.from(data),
    });
    const meta = {
      format: "sog-xt",
      profile: "test",
      count: 2,
      gridSide: 2,
      mask: { files: ["mask"], mins: 0, maxs: 255 },
      means: {
        files: ["meansLow", "meansHigh"],
        mins: [-1, -2, -3],
        maxs: [1, 2, 3],
      },
      opacities: { files: ["opacities"], mins: 0, maxs: 255 },
      scales: { files: ["scales"], mins: -1, maxs: 1 },
      quats: { files: ["quats"], mins: -1, maxs: 1 },
      sh0: { files: ["sh0"], mins: -1, maxs: 1 },
      shN: {
        files: ["shCentroids", "shLabels"],
        mins: 0,
        maxs: 255,
        centroidSide: 1,
        tileRows: 1,
        tileCols: 1,
        centroidsMins: 0,
        centroidsMaxs: 1,
      },
    };
    const scene = createProgressiveDecodedScenePayload({
      meta,
      textures: [
        texture("mask", [255, 0, 0, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        texture("meansHigh", [1, 1, 1, 0, 2, 3, 4, 0, 3, 4, 5, 0, 0, 0, 0, 0]),
        texture(
          "meansLow",
          [128, 128, 128, 0, 0, 64, 255, 0, 128, 128, 128, 0, 128, 128, 128, 0],
        ),
      ],
      scene: { position: [10, 20, 30], rotation: [0, 0, 0, 1] },
    });
    const splats = scene.splats!;
    expect(Array.from(splats.localPositionDetailDelta!).slice(0, 3)).toEqual([
      0, 0, 0,
    ]);
    expect(
      Array.from(splats.localPositionDetailDelta!)
        .slice(3)
        .every((value) => value !== 0),
    ).toBe(true);
    expect(
      Array.from(splats.positionDetailDelta!)
        .slice(3)
        .every((value) => value !== 0),
    ).toBe(true);

    const meansHigh = [1, 1, 1, 0, 2, 3, 4, 0, 3, 4, 5, 0, 0, 0, 0, 0];
    // Coarse values carry their own observed range: it is what a progressive
    // load sees while the detail plane is absent, and it is what the WebGPU
    // backend replays as `coarseObserved`. Normalizing the coarse value with
    // the full-precision range instead shifts the whole coarse cloud.
    const coarseCombined: number[] = [];
    for (let index = 0; index < meansHigh.length; index += 4) {
      for (let channel = 0; channel < 3; channel += 1) {
        coarseCombined.push(128 + 256 * meansHigh[index + channel]);
      }
    }
    const coarseLo = Math.min(...coarseCombined);
    const coarseHi = Math.max(...coarseCombined);
    const reconstruct = (value: number, min: number, max: number) => {
      const norm = (value - coarseLo) / (coarseHi - coarseLo + 1e-8);
      const transformed = min * (1 - norm) + max * norm;
      return Math.sign(transformed) * (Math.exp(Math.abs(transformed)) - 1);
    };
    const localMeans = splats.localMeans!;
    const localPositionDetailDelta = splats.localPositionDetailDelta!;
    for (let channel = 0; channel < 3; channel += 1) {
      const coarse = reconstruct(
        128 + 256 * [1, 1, 1][channel],
        [-1, -2, -3][channel],
        [1, 2, 3][channel],
      );
      expect(
        localMeans[channel] - localPositionDetailDelta[channel],
      ).toBeCloseTo(coarse, 5);
    }
  });
});
