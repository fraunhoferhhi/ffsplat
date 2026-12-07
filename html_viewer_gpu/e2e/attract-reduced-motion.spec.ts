import type { Page } from "@playwright/test";

import { expect, test } from "./fixtures.js";
import { waitForLoaded } from "./helpers.js";

const withBackend = (path: string, projectName: string) =>
  `${path}${projectName === "webgl2" ? "?backend=webgl2" : ""}`;

const tourPlaying = (page: Page) =>
  page.evaluate(
    () =>
      (window as Window & { ffsplatViewers: { tour: { playing: boolean } }[] })
        .ffsplatViewers[0].tour.playing,
  );

const cameraPosition = (page: Page) =>
  page.evaluate(
    () =>
      (
        window as Window & {
          ffsplatViewers: { camera: { getState(): { position: number[] } } }[];
        }
      ).ffsplatViewers[0].camera.getState().position,
  );

test("a standalone page with a tour starts attract playback", async ({
  page,
}, testInfo) => {
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await page.goto(
    withBackend("/standalone-tour/index.html", testInfo.project.name),
  );
  await waitForLoaded(page);

  await expect.poll(() => tourPlaying(page)).toBe(true);
  const before = await cameraPosition(page);
  await expect
    .poll(async () => {
      const position = await cameraPosition(page);
      return position.some(
        (value, index) => Math.abs(value - before[index]) > 1e-4,
      );
    })
    .toBe(true);
});

test("reduced motion suppresses attract playback", async ({
  page,
}, testInfo) => {
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto(
    withBackend("/standalone-tour/index.html", testInfo.project.name),
  );
  await waitForLoaded(page);

  // Bound the wait by rendered frames rather than a fixed sleep: after the
  // fully loaded scene has presented further frames, attract must not run.
  await page.evaluate(async () => {
    const viewer = (
      window as Window & {
        ffsplatViewers: {
          requestRender(): void;
          waitForFrame(): Promise<number>;
        }[];
      }
    ).ffsplatViewers[0];
    for (let index = 0; index < 5; index += 1) {
      viewer.requestRender();
      await viewer.waitForFrame();
    }
  });
  expect(await tourPlaying(page)).toBe(false);
});
