import type { Page } from "@playwright/test";

import type { Viewer } from "../src/viewer-contracts.js";
import { expect, test } from "./fixtures.js";
import { waitForLoaded } from "./helpers.js";

type ViewerWindow = Window & {
  readonly ffsplatViewers: readonly Viewer[];
  errorKinds?: (string | undefined)[];
};

const withBackend = (path: string, projectName: string) =>
  `${path}${projectName === "webgl2" ? "?backend=webgl2" : ""}`;

const framesAfterRequest = (page: Page) =>
  page.evaluate(async () => {
    const viewer = (window as ViewerWindow).ffsplatViewers[0];
    const before = viewer.getFrameCount();
    viewer.requestRender();
    for (let i = 0; i < 3; i += 1)
      await new Promise((resolve) => requestAnimationFrame(resolve));
    return viewer.getFrameCount() - before;
  });

test("a lost context stops rendering, reports it, and offers Reload", async ({
  page,
  errors,
}, testInfo) => {
  errors.allow("GPU rendering context lost");
  await page.goto(withBackend("/standalone/index.html", testInfo.project.name));
  await waitForLoaded(page);
  expect(await framesAfterRequest(page)).toBeGreaterThan(0);

  await page.evaluate(async () => {
    const host = window as ViewerWindow;
    host.errorKinds = [];
    host.ffsplatViewers[0].subscribe((snapshot) => {
      host.errorKinds!.push(snapshot.error?.kind);
    });
    await host.ffsplatViewers[0].debug.loseDevice();
  });

  await expect
    .poll(() => page.evaluate(() => (window as ViewerWindow).errorKinds))
    .toContain("context-lost");
  expect(
    await page.evaluate(
      () => (window as ViewerWindow).ffsplatViewers[0].state().error?.kind,
    ),
  ).toBe("context-lost");
  expect(await framesAfterRequest(page)).toBe(0);

  const reload = page.getByRole("button", { name: "Reload" });
  await expect(reload).toBeVisible();
  await reload.click();
  await waitForLoaded(page);
  expect(
    await page.evaluate(
      () => (window as ViewerWindow).ffsplatViewers[0].state().error,
    ),
  ).toBeNull();
});
