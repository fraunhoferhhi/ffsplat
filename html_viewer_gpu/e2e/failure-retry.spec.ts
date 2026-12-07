import type { Page } from "@playwright/test";

import type { SceneSelectOutcome, Viewer } from "../src/viewer-contracts.js";
import { expect, test } from "./fixtures.js";
import { readScenePixels, waitForLoaded } from "./helpers.js";

type ViewerWindow = Window & { readonly ffsplatViewers: readonly Viewer[] };

const withBackend = (path: string, projectName: string) =>
  `${path}${projectName === "webgl2" ? "?backend=webgl2" : ""}`;

const errorKind = (page: Page) =>
  page.evaluate(() => {
    try {
      return (window as ViewerWindow).ffsplatViewers[0].state().error?.kind;
    } catch {
      return "no runtime";
    }
  });

const allowLoadFailure = (errors: { allow(...patterns: RegExp[]): void }) =>
  errors.allow(
    /Failed to load resource/,
    /Failed to fetch/,
    /Scene load failed/,
  );

test("a failed bootstrap shows one message whose Retry loads the scene", async ({
  page,
  errors,
}, testInfo) => {
  allowLoadFailure(errors);
  let blocked = true;
  await page.route("**/scene.json", (route) =>
    blocked ? route.abort() : route.fallback(),
  );

  await page.goto(withBackend("/standalone/index.html", testInfo.project.name));
  const retry = page.getByRole("button", { name: "Retry" });
  await expect(retry).toBeVisible();
  await expect(page.getByRole("alert")).toHaveText(/Could not load scene/);

  blocked = false;
  await retry.click();
  await waitForLoaded(page);
  await expect(page.getByRole("alert")).toHaveCount(0);
  expect(await errorKind(page)).toBeUndefined();
  expect((await readScenePixels(page)).nonBlackPixels).toBeGreaterThan(1_000);
});

test("a failed plane fails the scene, and Retry loads it from the cache", async ({
  page,
  errors,
}, testInfo) => {
  allowLoadFailure(errors);
  let blocked = true;
  await page.route("**/scales.webp", (route) =>
    blocked ? route.abort() : route.fallback(),
  );
  const planeRequests = new Map<string, number>();
  page.on("request", (request) => {
    const pathname = new URL(request.url()).pathname;
    if (pathname.endsWith(".webp"))
      planeRequests.set(pathname, (planeRequests.get(pathname) ?? 0) + 1);
  });

  await page.goto(withBackend("/standalone/index.html", testInfo.project.name));
  const retry = page.getByRole("button", { name: "Retry" });
  await expect(retry).toBeVisible({ timeout: 20_000 });
  expect(await errorKind(page)).toBe("load");
  // The partial scene stays on screen behind the message.
  expect((await readScenePixels(page)).nonBlackPixels).toBeGreaterThan(1_000);

  const beforeRetry = new Map(planeRequests);
  blocked = false;
  await retry.click();
  await waitForLoaded(page);
  expect(await errorKind(page)).toBeUndefined();
  expect((await readScenePixels(page)).nonBlackPixels).toBeGreaterThan(1_000);
  // Only the planes that never arrived are fetched again.
  for (const [pathname, count] of planeRequests) {
    const again = count - (beforeRetry.get(pathname) ?? 0);
    expect(again, pathname).toBe(
      /\/(scales|quaternions|f_rest_\w+)\.webp$/.test(pathname) ? 1 : 0,
    );
  }
});

test("a failed switch keeps the previous scene and Retry repeats it", async ({
  page,
  errors,
}, testInfo) => {
  allowLoadFailure(errors);
  let blocked = true;
  await page.route(/Second%20scene\/scene\.json$/, (route) =>
    blocked ? route.abort() : route.fallback(),
  );
  await page.goto(
    withBackend("/multi-scene/index.html", testInfo.project.name),
  );
  await waitForLoaded(page);

  const outcome = await page.evaluate(
    (): Promise<SceneSelectOutcome> =>
      (window as ViewerWindow).ffsplatViewers[0].scenes!.select(1),
  );
  expect(outcome.status).toBe("failed");
  expect(
    await page.evaluate(
      () => (window as ViewerWindow).ffsplatViewers[0].scenes!.current,
    ),
  ).toBe(0);
  expect(await errorKind(page)).toBe("load");
  expect((await readScenePixels(page)).nonBlackPixels).toBeGreaterThan(1_000);
  const retry = page.getByRole("button", { name: "Retry" });
  await expect(retry).toBeVisible();

  blocked = false;
  await retry.click();
  await expect
    .poll(() =>
      page.evaluate(
        () => (window as ViewerWindow).ffsplatViewers[0].scenes!.current,
      ),
    )
    .toBe(1);
  await waitForLoaded(page);
  expect(await errorKind(page)).toBeUndefined();
  await expect(retry).toHaveCount(0);
});
