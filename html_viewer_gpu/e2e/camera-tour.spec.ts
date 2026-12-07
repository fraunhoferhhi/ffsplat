import type { Page } from "@playwright/test";

import { expect, test } from "./fixtures.js";
import { waitForLoaded } from "./helpers.js";

type TourWindow = Window & {
  sse: {
    settings: {
      authoredTour: { waypoints: { position: number[][] } };
    };
  };
  ffsplatViewers: {
    camera: { getState(): { position: number[] } };
    tour: { playing: boolean; seekProgress(progress: number): void };
  }[];
};

const cameraPosition = (page: Page): Promise<number[]> =>
  page.evaluate(
    () =>
      (window as unknown as TourWindow).ffsplatViewers[0].camera.getState()
        .position,
  );

const distance = (a: readonly number[], b: readonly number[]): number =>
  Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

// Both exports inline the prepared track in the page; the bundled one is the
// single file that gets sent to people, the extracted one the default layout.
for (const fixture of ["standalone-tour", "bundled-tour"]) {
  test(`${fixture} plays its inline prepared tour from the Animate button`, async ({
    page,
  }, testInfo) => {
    // Without attract playback the button is the only thing that starts it.
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.goto(
      `/${fixture}/index.html${
        testInfo.project.name === "webgl2" ? "?backend=webgl2" : ""
      }`,
    );
    await waitForLoaded(page);
    const waypoints = await page.evaluate(
      () =>
        (window as unknown as TourWindow).sse.settings.authoredTour.waypoints
          .position,
    );
    const before = await cameraPosition(page);

    await page.getByRole("button", { name: "Animate camera" }).click();
    await expect(
      page.getByRole("button", { name: "Pause camera" }),
    ).toBeVisible();
    await expect
      .poll(async () => distance(await cameraPosition(page), before))
      .toBeGreaterThan(1e-3);

    // A ping-pong tour is at the far end of its path halfway through and back
    // at the start when it completes; both are exact prepared control points.
    const at = (progress: number): Promise<number[]> =>
      page.evaluate((value) => {
        const viewer = (window as unknown as TourWindow).ffsplatViewers[0];
        viewer.tour.seekProgress(value);
        return viewer.camera.getState().position;
      }, progress);
    expect(
      distance(await at(0.5), waypoints[waypoints.length - 1]),
    ).toBeLessThan(1e-3);
    expect(distance(await at(0), waypoints[0])).toBeLessThan(1e-3);
  });
}
