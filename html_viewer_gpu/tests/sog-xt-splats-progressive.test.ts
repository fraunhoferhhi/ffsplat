import { describe, expect, it } from "vitest";
import {
  createDecodedSceneSplats,
  createProgressiveDecodedSceneSplats,
  updateProgressiveDecodedSceneSplats,
  type DecodedSceneView,
  type DecodedSogXtSplats,
  type ProgressiveDecodedPlane,
} from "../src/sog-xt-splats.js";
import type {
  DecodedTexture,
  SogXtMeta,
  SogXtRange,
} from "../src/sog-xt-bundle.js";

const field = (
  files: readonly string[],
  mins: SogXtRange,
  maxs: SogXtRange,
) => ({ files, mins, maxs });

const meta: SogXtMeta = {
  gridSide: 2,
  mask: field(["mask"], 0, 255),
  means: field(["meansLow", "meansHigh"], [-1, -2, -3], [1, 2, 3]),
  opacities: field(["opacities"], -2, 2),
  scales: field(["scales"], [-1, -2, -3], [1, 2, 3]),
  quats: field(["quats"], -1, 1),
  sh0: field(["sh0"], [-1, -2, -3], [1, 2, 3]),
  shN: {
    ...field(["shCentroids", "shLabels"], 0, 255),
    centroidSide: 2,
    tileRows: 1,
    tileCols: 1,
    centroidsMins: [-1, -2, -3],
    centroidsMaxs: [1, 2, 3],
  },
  count: 3,
  format: "SOG",
  profile: "test",
};

const view: DecodedSceneView = {
  scene: {
    position: [10, 20, 30],
    rotation: [0, 0, 0, 1],
  },
};

const texture = (
  filename: string,
  values: readonly number[],
): DecodedTexture => ({
  filename,
  width: 2,
  height: 2,
  data: new Uint8ClampedArray(values),
});

const textures = [
  texture("mask", [255, 0, 0, 0, 0, 0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0]),
  texture(
    "meansHigh",
    [1, 10, 20, 0, 2, 30, 40, 0, 3, 50, 60, 0, 4, 70, 80, 0],
  ),
  texture(
    "meansLow",
    [100, 110, 120, 0, 20, 30, 40, 0, 80, 90, 100, 0, 10, 20, 30, 0],
  ),
  texture("opacities", [10, 0, 0, 0, 50, 0, 0, 0, 90, 0, 0, 0, 130, 0, 0, 0]),
  texture(
    "scales",
    [10, 20, 30, 0, 40, 50, 60, 0, 70, 80, 90, 0, 100, 110, 120, 0],
  ),
  texture(
    "quats",
    [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160],
  ),
  texture(
    "sh0",
    [10, 20, 30, 0, 40, 50, 60, 0, 70, 80, 90, 0, 100, 110, 120, 0],
  ),
  texture(
    "shCentroids",
    [10, 20, 30, 0, 40, 50, 60, 0, 70, 80, 90, 0, 100, 110, 120, 0],
  ),
  texture("shLabels", [0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0]),
] as const;

const textureByName = new Map<string, DecodedTexture>(
  textures.map((next) => [next.filename, next]),
);

const stageTextures: Readonly<
  Record<ProgressiveDecodedPlane, readonly string[]>
> = {
  positionDetail: ["meansLow"],
  baseColor: ["sh0"],
  opacity: ["opacities"],
  scales: ["scales"],
  rotations: ["quats"],
  sh: ["shCentroids", "shLabels"],
  shCentroids: ["shCentroids"],
  shLabels: ["shLabels"],
};

const outputArrays = (
  splats: DecodedSogXtSplats,
): readonly ArrayLike<number>[] => [
  splats.activeIndices,
  splats.means,
  splats.localMeans,
  splats.positionDetailDelta,
  splats.localPositionDetailDelta,
  splats.quats,
  splats.localQuats,
  splats.scales,
  splats.scalesLog,
  splats.opacityLogits,
  splats.opacities,
  splats.sh0,
  splats.colors,
  splats.shRest,
];

const expectEquivalent = (
  actual: DecodedSogXtSplats,
  expected: DecodedSogXtSplats,
) => {
  expect(actual.activeCount).toBe(expected.activeCount);
  for (const [actualArray, expectedArray] of outputArrays(actual).map(
    (array, index) => [array, outputArrays(expected)[index]] as const,
  )) {
    expect(Array.from(actualArray)).toEqual(Array.from(expectedArray));
  }
};

const decodeIncrementally = (
  stages: readonly ProgressiveDecodedPlane[],
): {
  readonly images: Map<string, DecodedTexture>;
  readonly splats: DecodedSogXtSplats;
} => {
  const images = new Map<string, DecodedTexture>([
    ["mask", textureByName.get("mask")!],
    ["meansHigh", textureByName.get("meansHigh")!],
  ]);
  let splats = createProgressiveDecodedSceneSplats(meta, images, view)!;
  for (const stage of stages) {
    for (const filename of stageTextures[stage]) {
      images.set(filename, textureByName.get(filename)!);
    }
    splats = updateProgressiveDecodedSceneSplats(splats, {
      meta,
      images,
      view,
      changedPlanes: [stage],
    });
  }
  return { images, splats };
};

describe("incremental SOG-XT WebGL2 decoding", () => {
  it("matches a full decode in real stage order, element for element", () => {
    const incremental = decodeIncrementally([
      "positionDetail",
      "baseColor",
      "opacity",
      "scales",
      "rotations",
      "sh",
    ]);
    const full = createDecodedSceneSplats(
      meta,
      new Map(textures.map((next) => [next.filename, next])),
      view,
    )!;

    expectEquivalent(incremental.splats, full);
  });

  it("matches a full decode when an optional plane never arrives", () => {
    const incremental = decodeIncrementally([
      "positionDetail",
      "baseColor",
      "opacity",
      "scales",
      "sh",
    ]);
    const full = createProgressiveDecodedSceneSplats(
      meta,
      incremental.images,
      view,
    )!;

    expectEquivalent(incremental.splats, full);
  });

  it("matches a full decode when stages arrive out of order", () => {
    const incremental = decodeIncrementally([
      "scales",
      "baseColor",
      "positionDetail",
      "sh",
      "rotations",
      "opacity",
    ]);
    const full = createDecodedSceneSplats(
      meta,
      new Map(textures.map((next) => [next.filename, next])),
      view,
    )!;

    expectEquivalent(incremental.splats, full);
  });
});
