import type { Page } from "@playwright/test";

import { expect, test } from "./fixtures.js";
import { waitForLoaded } from "./helpers.js";

type RgbaFrame = {
  readonly width: number;
  readonly height: number;
  readonly rgba: readonly number[];
};

type TestViewer = {
  readonly presenter: { readonly sceneFormat: string } | null;
  readonly debug: {
    readSceneRgba(): Promise<{
      readonly width: number;
      readonly height: number;
      readonly rgba: Uint8Array;
    }>;
  };
};

type TestWindow = Window & {
  readonly ffsplatViewers: readonly TestViewer[];
};

const channelTolerance = 3;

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

const loadFrame = async (
  page: Page,
  pageName: string,
  accumulation: "float16" | "unorm8",
): Promise<RgbaFrame> => {
  await page.goto(`/${pageName}/index.html?accumulation=${accumulation}`);
  await waitForLoaded(page);
  await expect
    .poll(() =>
      page.evaluate(
        () => (window as TestWindow).ffsplatViewers[0].presenter?.sceneFormat,
      ),
    )
    .toBe(accumulation === "float16" ? "rgba16float" : "rgba8unorm");
  return readFrame(page);
};

const cornerWhiteFractions = (frame: RgbaFrame, size = 64): number[] => {
  const corners = [
    [0, 0],
    [frame.width - size, 0],
    [0, frame.height - size],
    [frame.width - size, frame.height - size],
  ];
  return corners.map(([left, top]) => {
    let white = 0;
    for (let y = 0; y < size; y += 1) {
      for (let x = 0; x < size; x += 1) {
        const offset = ((top + y) * frame.width + left + x) * 4;
        if (
          frame.rgba[offset] >= 250 &&
          frame.rgba[offset + 1] >= 250 &&
          frame.rgba[offset + 2] >= 250
        ) {
          white += 1;
        }
      }
    }
    return white / (size * size);
  });
};

const clearlyNonWhiteFraction = (frame: RgbaFrame): number => {
  let nonWhite = 0;
  for (let offset = 0; offset < frame.rgba.length; offset += 4) {
    if (
      frame.rgba[offset] < 235 ||
      frame.rgba[offset + 1] < 235 ||
      frame.rgba[offset + 2] < 235
    ) {
      nonWhite += 1;
    }
  }
  return nonWhite / (frame.width * frame.height);
};

const pixelAgreement = (reference: RgbaFrame, candidate: RgbaFrame): number => {
  expect(candidate.width).toBe(reference.width);
  expect(candidate.height).toBe(reference.height);
  let withinTolerance = 0;
  for (let offset = 0; offset < reference.rgba.length; offset += 4) {
    const maxDelta = Math.max(
      Math.abs(reference.rgba[offset] - candidate.rgba[offset]),
      Math.abs(reference.rgba[offset + 1] - candidate.rgba[offset + 1]),
      Math.abs(reference.rgba[offset + 2] - candidate.rgba[offset + 2]),
    );
    if (maxDelta <= channelTolerance) withinTolerance += 1;
  }
  return withinTolerance / (reference.width * reference.height);
};

test("non-black backgrounds agree across WebGPU accumulation formats", async ({
  page,
}, testInfo) => {
  test.skip(testInfo.project.name !== "webgpu", "WebGPU-only regression.");
  // Loads one full frame per background and accumulation format: ~40 s on an RTX 4090.
  test.slow();

  const whiteFloat16 = await loadFrame(page, "white-background", "float16");
  const whiteCorners = cornerWhiteFractions(whiteFloat16);
  const whiteNonWhiteFraction = clearlyNonWhiteFraction(whiteFloat16);
  console.log(
    `white-background float16: ${whiteCorners
      .map((fraction) => `${(fraction * 100).toFixed(2)}%`)
      .join(", ")} corner white, ${(whiteNonWhiteFraction * 100).toFixed(
      2,
    )}% clearly non-white`,
  );
  // Measured on the 1280x720 fixture: the four 64x64 corners are checked in
  // top-left, top-right, bottom-left, bottom-right order; the bottom-right
  // corner measured 97.51% white, and the frame was 60.43% clearly non-white
  // (RGB < 235).
  expect(whiteCorners[3]).toBeGreaterThan(0.9);
  expect(whiteNonWhiteFraction).toBeGreaterThan(0.05);

  const whiteUnorm8 = await loadFrame(page, "white-background", "unorm8");
  const precisionAgreement = pixelAgreement(whiteFloat16, whiteUnorm8);
  // A 3/255 per-channel tolerance covers 8-bit quantization and normal
  // accumulation-order rounding; the measured agreement was 97.10%, so 95%
  // leaves room for that expected renderer noise while catching a real drift.
  console.log(
    `white-background float16/unorm8 agreement: ${(
      precisionAgreement * 100
    ).toFixed(2)}% at ${channelTolerance}/255`,
  );
  expect(precisionAgreement).toBeGreaterThan(0.95);

  const oversizedFloat16 = await loadFrame(
    page,
    "oversized-background",
    "float16",
  );
  const clampAgreement = pixelAgreement(whiteFloat16, oversizedFloat16);
  // The oversized page is the captured bad input; clamping it must make its
  // float16 frame agree with the valid white-background frame at the same
  // 3/255 per-channel tolerance; the measured agreement was 99.99%.
  console.log(
    `white-background/oversized-background agreement: ${(
      clampAgreement * 100
    ).toFixed(2)}% at ${channelTolerance}/255`,
  );
  expect(clampAgreement).toBeGreaterThan(0.95);
});
