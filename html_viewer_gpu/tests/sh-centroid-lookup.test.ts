import { describe, expect, it } from "vitest";

import { shCentroidLookupCoordinates } from "../src/container-explorer-panel.js";

describe("SH centroid lookup", () => {
  it("maps an SH label to every tile in row-major mosaic order", () => {
    const geometry = { centroidSide: 3, tileRows: 2, tileCols: 3 } as const;
    const points = shCentroidLookupCoordinates(geometry, 2, 1);
    expect(points).toEqual([
      [2, 1],
      [5, 1],
      [8, 1],
      [2, 4],
      [5, 4],
      [8, 4],
    ]);
    expect(
      points.every(
        ([x, y]) =>
          x >= 0 &&
          x < geometry.centroidSide * geometry.tileCols &&
          y >= 0 &&
          y < geometry.centroidSide * geometry.tileRows,
      ),
    ).toBe(true);
  });
});
