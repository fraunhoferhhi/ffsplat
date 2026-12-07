import { expect, test } from "./fixtures.js";
import { waitForLoaded } from "./helpers.js";

type RgbaFrame = {
  readonly width: number;
  readonly height: number;
  readonly rgba: Uint8Array;
};

type MorphViewer = {
  readonly transition: { readonly active: boolean };
  readonly scenes: {
    select(index: number): Promise<void>;
  };
  readonly debug: {
    readSceneRgba(): Promise<RgbaFrame>;
  };
};

test("scene morph has a smaller mid-flight footprint", async ({
  page,
}, testInfo) => {
  test.skip(testInfo.project.name !== "webgpu", "WebGPU-only transition.");
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await page.goto("/multi-scene/index.html");
  await waitForLoaded(page);

  const result = await page.evaluate(async () => {
    const footprint = (frame: RgbaFrame): number => {
      let count = 0;
      for (let index = 0; index < frame.rgba.length; index += 4) {
        if (frame.rgba[index] || frame.rgba[index + 1] || frame.rgba[index + 2])
          count += 1;
      }
      return count;
    };
    const difference = (left: RgbaFrame, right: RgbaFrame): number => {
      let changed = 0;
      for (let index = 0; index < left.rgba.length; index += 4) {
        const delta = Math.max(
          Math.abs(left.rgba[index] - right.rgba[index]),
          Math.abs(left.rgba[index + 1] - right.rgba[index + 1]),
          Math.abs(left.rgba[index + 2] - right.rgba[index + 2]),
        );
        if (delta > 4) changed += 1;
      }
      return changed / (left.width * left.height);
    };
    const viewer = (window as Window & { ffsplatViewers: MorphViewer[] })
      .ffsplatViewers[0];
    const read = () => viewer.debug.readSceneRgba();
    const start = await read();
    const selection = viewer.scenes.select(1);
    const samples: RgbaFrame[] = [];
    while (viewer.transition.active) {
      samples.push(await read());
      await new Promise((resolve) => setTimeout(resolve, 50));
    }
    await selection;
    const end = await read();
    const mid = samples.reduce((best, sample) =>
      footprint(sample) < footprint(best) ? sample : best,
    );
    return {
      samples: samples.length,
      startFootprint: footprint(start),
      midFootprint: footprint(mid),
      endFootprint: footprint(end),
      startDifference: difference(mid, start),
      endDifference: difference(mid, end),
    };
  });

  expect(result.samples).toBeGreaterThan(0);
  expect(result.startDifference).toBeGreaterThan(0.01);
  expect(result.endDifference).toBeGreaterThan(0.01);
  expect(result.midFootprint).toBeLessThan(
    Math.min(result.startFootprint, result.endFootprint),
  );
});
