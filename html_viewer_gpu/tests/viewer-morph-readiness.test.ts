import { describe, expect, it } from "vitest";

import {
  MORPH_READY_STAGES,
  createMorphReadiness,
} from "../src/viewer-morph-readiness.js";
import { requiredStagesForAttributes } from "../src/viewer-stage-status.js";

describe("scene morph readiness", () => {
  it("waits for coloured, opaque, detailed, scaled primitives", async () => {
    expect([...MORPH_READY_STAGES]).toEqual([
      "positionDetail",
      "baseColor",
      "opacity",
      "scales",
    ]);
    const readiness = createMorphReadiness();
    let resolved = false;
    void readiness.promise.then(() => {
      resolved = true;
    });

    readiness.mark("positionDetail");
    readiness.mark("opacity");
    readiness.mark("scales");
    await Promise.resolve();
    expect(resolved).toBe(false);

    readiness.mark("baseColor");
    await readiness.promise;
    expect(resolved).toBe(true);
  });

  it("rejects when a required plane cannot become ready", async () => {
    const readiness = createMorphReadiness();
    const failedAttempt = readiness.promise;
    readiness.fail(new Error("base colour failed"));

    await expect(failedAttempt).rejects.toThrow("base colour failed");
  });

  it("derives enabled attribute stages and their dependencies", () => {
    const stages = requiredStagesForAttributes({
      positionDetail: false,
      shDc: false,
      shAc: true,
      scales: false,
      rotations: false,
      opacity: true,
    });

    expect([...stages].sort()).toEqual(["baseColor", "opacity", "sh"]);
    expect(
      requiredStagesForAttributes({
        positionDetail: false,
        shDc: false,
        shAc: true,
        scales: false,
        rotations: false,
        opacity: false,
      }),
    ).toEqual(new Set(["sh"]));
  });

  it("supports a per-load required stage set", async () => {
    const readiness = createMorphReadiness(new Set(["sh"]));
    readiness.mark("positionDetail");
    await Promise.resolve();
    let settled = false;
    void readiness.promise.then(() => {
      settled = true;
    });
    await Promise.resolve();
    expect(settled).toBe(false);

    readiness.mark("sh");
    await readiness.promise;
    expect(settled).toBe(true);
  });
});
