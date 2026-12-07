import { describe, expect, it } from "vitest";

import type { ViewerSceneOption } from "../src/viewer-contracts.js";
import {
  defaultSceneIndex,
  defaultSizeIndex,
  detectSceneSizeAxis,
  nextSceneInSize,
  parseSizeToken,
} from "../src/viewer-scene-size.js";
import { groupScenesByDataset } from "../src/viewer-ui-scenes.js";

const scene = (name: string): ViewerSceneOption => ({
  name,
  source: { kind: "embedded", manifest: {} } as never,
});

describe("scene size axis", () => {
  it("parses the letter ladder, numbers, and rejects junk", () => {
    expect(
      ["XXXS", "XXS", "XS", "S", "M", "L", "XL", "XXL", "XXXL"].map((key) =>
        parseSizeToken(key),
      ),
    ).toEqual([
      { kind: "letter", rank: -4 },
      { kind: "letter", rank: -3 },
      { kind: "letter", rank: -2 },
      { kind: "letter", rank: -1 },
      { kind: "letter", rank: 0 },
      { kind: "letter", rank: 1 },
      { kind: "letter", rank: 2 },
      { kind: "letter", rank: 3 },
      { kind: "letter", rank: 4 },
    ]);
    expect(parseSizeToken("xxs")).toEqual({ kind: "letter", rank: -3 });
    expect(parseSizeToken("-2")).toEqual({ kind: "number", rank: -2 });
    expect(parseSizeToken("1.5")).toEqual({ kind: "number", rank: 1.5 });
    for (const junk of ["", "nested", "XY", "SX", "XXM"])
      expect(parseSizeToken(junk)).toBeNull();
  });

  it("detects ordered keys for a shuffled seven-size grid", () => {
    const scenes = [
      scene("XL/MipNeRF360-Bicycle"),
      scene("XXS/TanksAndTemples-Truck"),
      scene("M/MipNeRF360-Bicycle"),
      scene("XXL/TanksAndTemples-Truck"),
      scene("S/MipNeRF360-Bicycle"),
      scene("L/TanksAndTemples-Truck"),
      scene("XS/MipNeRF360-Bicycle"),
      scene("XXS/MipNeRF360-Bicycle"),
      scene("M/TanksAndTemples-Truck"),
      scene("XL/TanksAndTemples-Truck"),
      scene("XS/TanksAndTemples-Truck"),
      scene("XXL/MipNeRF360-Bicycle"),
      scene("S/TanksAndTemples-Truck"),
      scene("L/MipNeRF360-Bicycle"),
    ];

    expect(detectSceneSizeAxis(scenes)?.keys).toEqual([
      "XXS",
      "XS",
      "S",
      "M",
      "L",
      "XL",
      "XXL",
    ]);
  });

  it("fails closed for non-size prefixes and incomplete axes", () => {
    expect(detectSceneSizeAxis([scene("M/scene"), scene("scene")])).toBeNull();
    expect(
      detectSceneSizeAxis([scene("nested/ant"), scene("nested/bat")]),
    ).toBeNull();
    expect(
      detectSceneSizeAxis([scene("M/scene"), scene("2/scene")]),
    ).toBeNull();
    expect(
      detectSceneSizeAxis([scene("M/first"), scene("M/second")]),
    ).toBeNull();
  });

  it("chooses the middle size index", () => {
    expect(defaultSizeIndex(7)).toBe(3);
    expect(defaultSizeIndex(6)).toBe(2);
  });

  it("chooses the first default-size scene in manifest order", () => {
    expect(
      defaultSceneIndex([
        scene("L/MipNeRF360-Bicycle"),
        scene("M/MipNeRF360-Kitchen"),
        scene("S/MipNeRF360-Bicycle"),
        scene("M/MipNeRF360-Bicycle"),
      ]),
    ).toBe(1);
  });

  it("advances through one size cohort and wraps", () => {
    const scenes = [
      scene("S/MipNeRF360-Bicycle"),
      scene("M/MipNeRF360-Bicycle"),
      scene("S/MipNeRF360-Kitchen"),
      scene("M/MipNeRF360-Kitchen"),
      scene("S/MipNeRF360-Garden"),
      scene("M/MipNeRF360-Garden"),
    ];
    const axis = detectSceneSizeAxis(scenes)!;
    let current = 0;
    const visited: number[] = [];
    for (let step = 0; step < 3; step += 1) {
      current = nextSceneInSize(axis, scenes.length, current);
      visited.push(current);
    }
    expect(visited).toEqual([2, 4, 0]);
    expect(visited.every((index) => axis.keyByIndex[index] === "S")).toBe(true);
  });

  it("groups one pill per scene with an index for each available size", () => {
    const scenes = [
      scene("L/MipNeRF360-Bicycle"),
      scene("M/MipNeRF360-Kitchen"),
      scene("S/MipNeRF360-Bicycle"),
      scene("M/MipNeRF360-Bicycle"),
      scene("S/MipNeRF360-Kitchen"),
      scene("L/MipNeRF360-Kitchen"),
    ];
    const axis = detectSceneSizeAxis(scenes)!;
    const groups = groupScenesByDataset(scenes, axis);

    expect(groups).toHaveLength(1);
    expect(groups[0].scenes).toEqual([
      {
        index: 3,
        label: "Bicycle",
        indexBySize: { L: 0, S: 2, M: 3 },
      },
      {
        index: 1,
        label: "Kitchen",
        indexBySize: { M: 1, S: 4, L: 5 },
      },
    ]);
  });
});
