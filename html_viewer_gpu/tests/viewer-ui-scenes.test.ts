import { describe, expect, it } from "vitest";

import type { ViewerSceneOption } from "../src/viewer-contracts.js";
import {
  groupScenesByDataset,
  sceneSizeTickFraction,
} from "../src/viewer-ui-scenes.js";
import { showcaseProgressFraction } from "../src/viewer-scene-selection.js";

const scene = (name: string): ViewerSceneOption => ({
  name,
  source: { kind: "embedded", manifest: {} } as never,
});

describe("page-native scene selector", () => {
  it("orders datasets by the paper and scenes alphabetically within them", () => {
    const groups = groupScenesByDataset([
      scene("SyntheticNeRF-Lego"),
      scene("MipNeRF360-Kitchen"),
      scene("TanksAndTemples-Truck"),
      scene("MipNeRF360-Bicycle"),
      scene("DeepBlending-Playroom"),
    ]);

    expect(groups.map((group) => group.label)).toEqual([
      "Tanks and Temples",
      "Mip-NeRF 360",
      "Deep Blending",
      "Synthetic NeRF",
    ]);
    expect(groups[1].scenes).toEqual([
      { index: 3, label: "Bicycle" },
      { index: 1, label: "Kitchen" },
    ]);
  });

  it("keeps legacy labels without a dataset prefix in one usable scene group", () => {
    const groups = groupScenesByDataset([
      scene("First scene"),
      scene("Second scene"),
    ]);

    expect(groups).toEqual([
      {
        datasetKey: "__ungrouped__",
        label: "Scenes",
        scenes: [
          { index: 0, label: "First scene" },
          { index: 1, label: "Second scene" },
        ],
      },
    ]);
  });

  it("keeps the progress value tied to the showcase deadline", () => {
    expect(showcaseProgressFraction(0, 0, 20_000)).toBe(0);
    expect(showcaseProgressFraction(5_000, 0, 20_000)).toBe(0.25);
    expect(showcaseProgressFraction(25_000, 0, 20_000)).toBe(1);
    expect(showcaseProgressFraction(10_000, 10_000, 10_000)).toBe(1);
  });

  it("maps size ticks to the slider thumb travel range", () => {
    expect(sceneSizeTickFraction(0, 1)).toBe(0);
    expect(sceneSizeTickFraction(0, 5)).toBe(0);
    expect(sceneSizeTickFraction(2, 5)).toBe(0.5);
    expect(sceneSizeTickFraction(4, 5)).toBe(1);
  });
});
