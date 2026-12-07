import { describe, expect, it } from "vitest";
import { fitCameraToScene, quickselect } from "../src/camera-fit.js";

describe("quickselect", () => {
  const medianCases: number[][] = [
    [5],
    [1, 2, 3, 4, 5, 6, 7],
    [7, 6, 5, 4, 3, 2, 1],
    [4, 1, 4, 2, 4, 3, 4],
  ];

  it.each(medianCases.map((values) => [values] as [number[]]))(
    "selects the median from %j",
    (values) => {
      const selected = Float32Array.from(values);
      const medianIndex = Math.floor(values.length * 0.5);
      const expected = [...values].sort((left, right) => left - right)[
        medianIndex
      ];

      expect(quickselect(selected, medianIndex)).toBe(expected);
    },
  );
});

describe("fitCameraToScene", () => {
  it("fits a sphere to its center and radius", () => {
    const center = [2, -1, 3];
    const sphereRadius = 4;
    const positions = new Float32Array([
      center[0] + sphereRadius,
      center[1],
      center[2],
      center[0] - sphereRadius,
      center[1],
      center[2],
      center[0],
      center[1] + sphereRadius,
      center[2],
      center[0],
      center[1] - sphereRadius,
      center[2],
      center[0],
      center[1],
      center[2] + sphereRadius,
      center[0],
      center[1],
      center[2] - sphereRadius,
    ]);

    const orbit = fitCameraToScene(positions, 3, 6, 60);

    expect(orbit.target).toEqual(center);
    expect(orbit.radius).toBeCloseTo(
      (sphereRadius / Math.tan(Math.PI / 6)) * 1.1,
    );
  });

  it("reads strided positions like packed positions", () => {
    const packed = new Float32Array([-2, 0, 1, 2, 0, 1, 0, -3, 1, 0, 3, 1]);
    const strided = new Float32Array([
      -2, 0, 1, 99, 98, 2, 0, 1, 97, 96, 0, -3, 1, 95, 94, 0, 3, 1, 93, 92,
    ]);

    expect(fitCameraToScene(strided, 5, 4, 50)).toEqual(
      fitCameraToScene(packed, 3, 4, 50),
    );
  });

  it("uses a nonzero radius for a degenerate scene", () => {
    const orbit = fitCameraToScene(
      new Float32Array([1, 2, 3, 1, 2, 3, 1, 2, 3]),
      3,
      3,
      50,
    );

    expect(orbit.radius).toBeGreaterThan(0);
    expect(Number.isNaN(orbit.radius)).toBe(false);
  });
});
