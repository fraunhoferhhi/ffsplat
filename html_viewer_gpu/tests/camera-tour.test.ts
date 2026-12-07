import { describe, expect, it } from "vitest";

import { tourFromPreparedTrack } from "../src/camera-tour.js";
import {
  TOUR_SPEED_REFERENCE,
  tourTimeSeconds,
} from "../src/viewer-camera-controller.js";

describe("camera tour", () => {
  it("uses the reference speed for tour clock advancement", () => {
    expect(TOUR_SPEED_REFERENCE).toBe(0.35);
    expect(tourTimeSeconds(0, 1000, 1)).toBeCloseTo(0.35);
  });

  it("plays a prepared open path forward and backward with a smooth turnaround", () => {
    const tour = tourFromPreparedTrack({
      version: 1,
      playback: "ping-pong",
      duration: 4,
      legDuration: 2,
      turnaroundSeconds: 0.25,
      waypoints: {
        position: [
          [0, 0, 0],
          [1, 0, 0],
          [2, 0, 0],
        ],
        forward: [
          [0, 0, -1],
          [0, 0, -1],
          [0, 0, -1],
        ],
        fov: [50, 50, 50],
      },
    });

    expect(tour.sample(0).position).toEqual([0, 0, 0]);
    expect(tour.sample(2).position).toEqual([2, 0, 0]);
    expect(tour.sample(4).position).toEqual([0, 0, 0]);
    expect(tour.sample(3).position[0]).toBeGreaterThan(0.5);
    expect(tour.sample(3).position[0]).toBeLessThan(1.5);
    expect(
      Math.abs(tour.sample(1.99).position[0] - tour.sample(2.01).position[0]),
    ).toBeLessThan(0.01);
  });
});
