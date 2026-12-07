import { expect, test } from "./fixtures.js";
import {
  closePicker,
  openPicker,
  readScenePixels,
  waitForLoaded,
} from "./helpers.js";

test("switching multi-scene viewers loads the second scene", async ({
  page,
}, testInfo) => {
  await page.goto(
    `/multi-scene/index.html${
      testInfo.project.name === "webgl2" ? "?backend=webgl2" : ""
    }`,
  );
  await waitForLoaded(page);
  await expect(
    page.getByText(/^\d+(?:\.\d+)? bits \/ Gaussian$/),
  ).toBeVisible();
  await page.evaluate(async () => {
    const viewer = (
      window as Window & {
        ffsplatViewers: { scenes: { select(index: number): Promise<void> } }[];
      }
    ).ffsplatViewers[0];
    await viewer.scenes.select(1);
  });
  await waitForLoaded(page);
  expect((await readScenePixels(page)).nonBlackPixels).toBeGreaterThan(1_000);
});

test("size-prefixed multi-scene viewers show a middle-default size slider", async ({
  page,
}, testInfo) => {
  await page.route("**/multi-scene/index.html*", async (route) => {
    const response = await route.fetch();
    const body = await response.text();
    const marker = "          scenes: ";
    const start = body.indexOf(marker);
    const end = body.indexOf(",\n          source:", start);
    const baseScenes = JSON.parse(body.slice(start + marker.length, end)) as {
      readonly source: unknown;
      readonly settings?: unknown;
    }[];
    const sizes = ["XXS", "XS", "S", "M", "L", "XL", "XXL"];
    const scenes = sizes.flatMap((size) =>
      baseScenes.map((scene, index) => ({
        ...scene,
        name: `${size}/${
          index === 0 ? "TanksAndTemples-Truck" : "MipNeRF360-Bicycle"
        }`,
      })),
    );
    await route.fulfill({
      response,
      body: `${body.slice(0, start)}${marker}${JSON.stringify(
        scenes,
      )}${body.slice(end)}`,
    });
  });
  await page.goto(
    `/multi-scene/index.html${
      testInfo.project.name === "webgl2" ? "?backend=webgl2" : ""
    }`,
  );
  await waitForLoaded(page);
  const slider = page.locator(".ffsplat-size-slider");
  await expect(slider).toHaveCount(1);
  await expect(slider).toHaveAttribute("max", "6");
  await expect(slider).toHaveValue("3");

  const measurements = await page.evaluate(() => {
    const slider = document.querySelector<HTMLInputElement>(
      ".ffsplat-size-slider",
    )!;
    const ticks = [
      ...document.querySelectorAll<HTMLElement>(".ffsplat-size-tick"),
    ];
    const count = ticks.length;
    const thumbSize = Number.parseFloat(
      getComputedStyle(slider).getPropertyValue("--ffsplat-size-thumb"),
    );
    const sliderRect = slider.getBoundingClientRect();
    return ticks.map((tick, index) => {
      slider.value = String(index);
      const tickRect = tick.getBoundingClientRect();
      const fraction = count <= 1 ? 0 : index / (count - 1);
      const thumbCenter =
        sliderRect.left +
        thumbSize / 2 +
        (sliderRect.width - thumbSize) * fraction;
      const tickCenter = tickRect.left + tickRect.width / 2;
      return {
        index,
        thumbCenter,
        tickCenter,
        error: Math.abs(thumbCenter - tickCenter),
      };
    });
  });
  console.log("size slider tick alignment", measurements);
  expect(
    Math.max(...measurements.map(({ error }) => error)),
  ).toBeLessThanOrEqual(1);
});

test("moving the size slider preserves the camera pose", async ({
  page,
}, testInfo) => {
  await page.route("**/multi-scene/index.html*", async (route) => {
    const response = await route.fetch();
    const body = await response.text();
    const marker = "          scenes: ";
    const start = body.indexOf(marker);
    const end = body.indexOf(",\n          source:", start);
    const baseScenes = JSON.parse(body.slice(start + marker.length, end)) as {
      readonly source: unknown;
      readonly settings?: unknown;
    }[];
    const sizes = ["XXS", "XS", "S", "M", "L", "XL", "XXL"];
    const scenes = sizes.flatMap((size) =>
      baseScenes.map((scene, index) => ({
        ...scene,
        name: `${size}/${
          index === 0 ? "TanksAndTemples-Truck" : "MipNeRF360-Bicycle"
        }`,
      })),
    );
    await route.fulfill({
      response,
      body: `${body.slice(0, start)}${marker}${JSON.stringify(
        scenes,
      )}${body.slice(end)}`,
    });
  });
  await page.goto(
    `/multi-scene/index.html${
      testInfo.project.name === "webgl2" ? "?backend=webgl2" : ""
    }`,
  );
  await waitForLoaded(page);

  const before = await page.evaluate(() => {
    const viewer = (
      window as Window & {
        ffsplatViewers: {
          camera: { getState(): Record<string, unknown> };
          tour: { stop(): void };
        }[];
      }
    ).ffsplatViewers[0];
    viewer.tour.stop();
    return viewer.camera.getState();
  });
  await page.locator(".ffsplat-size-slider").fill("4");
  await waitForLoaded(page);
  const after = await page.evaluate(() => {
    const viewer = (
      window as Window & {
        ffsplatViewers: {
          camera: { getState(): Record<string, unknown> };
        }[];
      }
    ).ffsplatViewers[0];
    return viewer.camera.getState();
  });

  expect(after).toEqual(before);
});

test("switching scenes preserves the selected attribute state", async ({
  page,
}, testInfo) => {
  await page.goto(
    `/multi-scene/index.html${
      testInfo.project.name === "webgl2" ? "?backend=webgl2" : ""
    }`,
  );
  await waitForLoaded(page);

  const before = await page.evaluate(() => {
    const viewer = (
      window as Window & {
        ffsplatViewers: {
          attributes: {
            get(): Record<string, boolean>;
            set(
              value: Record<string, boolean>,
              options: { immediate: boolean },
            ): void;
          };
        }[];
      }
    ).ffsplatViewers[0];
    viewer.attributes.set({ shDc: false, scales: false }, { immediate: true });
    return viewer.attributes.get();
  });
  const beforeToggles = await page
    .locator('[role="switch"]')
    .evaluateAll((elements) =>
      elements.map((element) => element.getAttribute("aria-checked")),
    );

  await page.evaluate(async () => {
    const viewer = (
      window as Window & {
        ffsplatViewers: {
          scenes: { select(index: number): Promise<void> };
        }[];
      }
    ).ffsplatViewers[0];
    await viewer.scenes.select(1);
  });

  const after = await page.evaluate(() => {
    const viewer = (
      window as Window & {
        ffsplatViewers: {
          attributes: { get(): Record<string, boolean> };
        }[];
      }
    ).ffsplatViewers[0];
    return viewer.attributes.get();
  });
  const afterToggles = await page
    .locator('[role="switch"]')
    .evaluateAll((elements) =>
      elements.map((element) => element.getAttribute("aria-checked")),
    );

  expect(after).toEqual(before);
  expect(afterToggles).toEqual(beforeToggles);
});

test("scene switches hide download progress but failures still show retry", async ({
  page,
  errors,
}, testInfo) => {
  errors.allow(/Failed to load resource/, /Failed to fetch/);
  let releaseFailure!: () => void;
  const failureGate = new Promise<void>((resolve) => {
    releaseFailure = resolve;
  });
  let manifestRequested!: () => void;
  const manifest = new Promise<void>((resolve) => {
    manifestRequested = resolve;
  });
  await page.route(/Second%20scene\/scene\.json$/, async (route) => {
    manifestRequested();
    await failureGate;
    await route.abort();
  });
  await page.goto(
    `/multi-scene/index.html${
      testInfo.project.name === "webgl2" ? "?backend=webgl2" : ""
    }`,
  );
  await waitForLoaded(page);

  await openPicker(page, "scene");
  const secondScene = page.locator('button[data-scene-index="1"]');
  const selection = secondScene.click();
  await manifest;
  await expect(page.locator(".ffsplat-loading")).toHaveCount(0);

  releaseFailure();
  await expect(page.locator(".ffsplat-loading.is-error")).toBeVisible();
  await selection;
});

test("switching during initial reveal keeps default colour enabled", async ({
  page,
}, testInfo) => {
  let releaseColor!: () => void;
  const colorGate = new Promise<void>((resolve) => {
    releaseColor = resolve;
  });
  await page.route(/First%20scene\/sh0\.webp$/, async (route) => {
    await colorGate;
    await route.continue();
  });
  await page.goto(
    `/multi-scene/index.html${
      testInfo.project.name === "webgl2" ? "?backend=webgl2" : ""
    }`,
  );
  await expect
    .poll(() =>
      page.evaluate(() => {
        try {
          return (
            (
              window as Window & {
                ffsplatViewers?: { getFrameCount(): number }[];
              }
            ).ffsplatViewers?.[0]?.getFrameCount() ?? 0
          );
        } catch {
          return 0;
        }
      }),
    )
    .toBeGreaterThan(0);

  const secondManifest = page.waitForRequest(/Second%20scene\/scene\.json$/);
  const selection = page.evaluate(() => {
    const viewer = (
      window as Window & {
        ffsplatViewers: {
          scenes: { select(index: number): Promise<void> };
        }[];
      }
    ).ffsplatViewers[0];
    return viewer.scenes.select(1);
  });
  await secondManifest;
  releaseColor();
  await selection;

  const attributes = await page.evaluate(() => {
    const viewer = (
      window as Window & {
        ffsplatViewers: {
          attributes: { get(): Record<string, boolean> };
        }[];
      }
    ).ffsplatViewers[0];
    return viewer.attributes.get();
  });
  expect(attributes.shDc).toBe(true);
});

test("a scene can switch away from a partially failed initial scene", async ({
  page,
  errors,
}, testInfo) => {
  errors.allow(/Failed to load resource/, /Failed to fetch/);
  await page.route(/First%20scene\/scales\.webp$/, (route) => route.abort());
  await page.goto(
    `/multi-scene/index.html${
      testInfo.project.name === "webgl2" ? "?backend=webgl2" : ""
    }`,
  );
  const retry = page.getByRole("button", { name: "Retry" });
  await expect(retry).toBeVisible({ timeout: 20_000 });

  // The failed scene's own readiness never arrives; the switch must not wait
  // for it.
  const current = await page.evaluate(async () => {
    const viewer = (
      window as Window & {
        ffsplatViewers: {
          scenes: {
            select(index: number): Promise<void>;
            readonly current: number | null;
          };
        }[];
      }
    ).ffsplatViewers[0];
    await viewer.scenes.select(1);
    return viewer.scenes.current;
  });
  expect(current).toBe(1);
  await waitForLoaded(page);
  await expect(retry).toHaveCount(0);
});

test("a failed scene selection rolls back and retries through the UI", async ({
  page,
  errors,
}, testInfo) => {
  errors.allow(/Failed to load resource/, /Failed to fetch/);
  let blocked = true;
  await page.route(/Second%20scene\/scene\.json$/, (route) =>
    blocked ? route.abort() : route.fallback(),
  );
  await page.goto(
    `/multi-scene/index.html${
      testInfo.project.name === "webgl2" ? "?backend=webgl2" : ""
    }`,
  );
  await waitForLoaded(page);

  const firstScene = page.locator('button[data-scene-index="0"]');
  const secondScene = page.locator('button[data-scene-index="1"]');
  await openPicker(page, "scene");
  await secondScene.click();

  const retry = page.getByRole("button", { name: "Retry" });
  await expect(retry).toBeVisible();
  await openPicker(page, "scene");
  await expect(firstScene).toHaveClass(/is-active/);
  await expect(secondScene).not.toHaveClass(/is-active/);
  await closePicker(page, "scene");

  blocked = false;
  await retry.click();
  await waitForLoaded(page);
  await openPicker(page, "scene");
  await expect(secondScene).toHaveClass(/is-active/);
  await closePicker(page, "scene");
  expect((await readScenePixels(page)).nonBlackPixels).toBeGreaterThan(1_000);
});
