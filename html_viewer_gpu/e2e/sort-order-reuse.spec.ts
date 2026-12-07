// Reusing a sort order is the renderer's core steady-state economy: the render
// loop only re-sorts once the camera has moved past its epsilons, and Stage 1's
// 1.15 guard band exists so that the frozen order stays valid in between. That
// contract had no test. This one renders the same camera path twice, once with
// every frame sorting and once at the default cadence, and holds the two images
// to a tolerance — the residue between them IS the staleness the guard band is
// there to absorb, so a regression that lets records or the order go genuinely
// stale shows up here as the tolerance being exceeded.
import type { Page } from "@playwright/test";

import { expect, test } from "./fixtures.js";
import { waitForLoaded } from "./helpers.js";

type RgbaFrame = {
  readonly width: number;
  readonly height: number;
  readonly rgba: readonly number[];
};

type TestViewer = {
  readonly camera: {
    getState(): { readonly yaw: number };
    setOrbit(orbit: { readonly yaw: number }): void;
  };
  readonly debug: {
    readSceneRgba(): Promise<{
      readonly width: number;
      readonly height: number;
      readonly rgba: Uint8Array;
    }>;
  };
  readonly sortStats: {
    readonly frames: number;
    readonly sorts: number;
  };
  waitForFrame(): Promise<number>;
};

type TestWindow = Window & {
  ffsplatViewers: readonly TestViewer[];
};

const yawPath = [0.004, 0.008, 0.012, 0.015, 0.018];
const channelDelta = 3;

const readFrame = (page: Page): Promise<RgbaFrame> =>
  page.evaluate(async () => {
    const viewer = (window as TestWindow).ffsplatViewers[0];
    const frame = await viewer.debug.readSceneRgba();
    return {
      width: frame.width,
      height: frame.height,
      rgba: Array.from(frame.rgba),
    };
  });

type PathResult = {
  readonly frame: RgbaFrame;
  readonly frames: number;
  readonly sorts: number;
};

const renderPath = async (page: Page, url: string): Promise<PathResult> => {
  await page.goto(url);
  await waitForLoaded(page);
  const initialYaw = await page.evaluate(
    () => (window as TestWindow).ffsplatViewers[0].camera.getState().yaw,
  );
  for (const offset of yawPath) {
    await page.evaluate(async (yaw) => {
      const viewer = (window as TestWindow).ffsplatViewers[0];
      viewer.camera.setOrbit({ yaw });
      await viewer.waitForFrame();
    }, initialYaw + offset);
  }
  const frame = await readFrame(page);
  const { frames, sorts } = await page.evaluate(
    () => (window as TestWindow).ffsplatViewers[0].sortStats,
  );
  return { frame, frames, sorts };
};

const nonBlackPixels = (frame: RgbaFrame): number => {
  let count = 0;
  for (let i = 0; i < frame.rgba.length; i += 4) {
    if (frame.rgba[i] || frame.rgba[i + 1] || frame.rgba[i + 2]) count += 1;
  }
  return count;
};

const pixelAgreement = (
  reference: RgbaFrame,
  candidate: RgbaFrame,
): { fraction: number; exactDifferences: number } => {
  let withinDelta = 0;
  let exactDifferences = 0;
  const pixels = reference.width * reference.height;
  for (let i = 0; i < reference.rgba.length; i += 4) {
    const different =
      reference.rgba[i] !== candidate.rgba[i] ||
      reference.rgba[i + 1] !== candidate.rgba[i + 1] ||
      reference.rgba[i + 2] !== candidate.rgba[i + 2] ||
      reference.rgba[i + 3] !== candidate.rgba[i + 3];
    if (different) exactDifferences += 1;
    const maxDelta = Math.max(
      Math.abs(reference.rgba[i] - candidate.rgba[i]),
      Math.abs(reference.rgba[i + 1] - candidate.rgba[i + 1]),
      Math.abs(reference.rgba[i + 2] - candidate.rgba[i + 2]),
    );
    if (maxDelta <= channelDelta) withinDelta += 1;
  }
  return { fraction: withinDelta / pixels, exactDifferences };
};

test("reusing the sort order renders what always sorting renders", async ({
  page,
}, testInfo) => {
  test.skip(testInfo.project.name !== "webgpu", "WebGPU-only regression.");
  // Renders the standalone scene twice to compare sort cadences: ~25 s on an RTX 4090.
  test.slow();

  // Negative epsilons put every frame past the re-sort threshold.
  const reference = await renderPath(
    page,
    "/standalone/index.html?sortPosEps=-1&sortAngEps=-1",
  );
  const cadence = await renderPath(page, "/standalone/index.html");

  const agreement = pixelAgreement(reference.frame, cadence.frame);
  console.log(
    "sort-order-reuse pixel agreement: " +
      (agreement.fraction * 100).toFixed(3) +
      "% (delta <= " +
      channelDelta +
      ", " +
      agreement.exactDifferences +
      " exact pixel differences)",
  );
  // Both halves of the comparison have to be what they claim: the reference
  // must have sorted every frame, and the candidate must have reused the order
  // on at least one, or the two runs are the same run and prove nothing.
  expect(reference.sorts).toBe(reference.frames);
  expect(cadence.sorts).toBeLessThan(cadence.frames);
  expect(nonBlackPixels(reference.frame)).toBeGreaterThan(1_000);
  expect(nonBlackPixels(cadence.frame)).toBeGreaterThan(1_000);
  // A reused order is a different blend order, so the images are close rather
  // than equal: this renderer agrees on 99.998% of pixels within the delta, a
  // couple of hundred pixels apart out of 921,600. The threshold sits far below
  // that so the ordering residue can move without turning into a flake, while
  // still catching a record or an order that has gone genuinely stale.
  expect(agreement.fraction).toBeGreaterThan(0.98);
});
