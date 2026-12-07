import type { Page } from "@playwright/test";

import { expect, test } from "./fixtures.js";
import { waitForLoaded } from "./helpers.js";

const pageUrl = (projectName: string) =>
  `/standalone/index.html${projectName === "webgl2" ? "?backend=webgl2" : ""}`;

type CameraState = {
  radius: number;
  yaw: number;
  pitch: number;
  position: number[];
};

const cameraState = (page: Page): Promise<CameraState> =>
  page.evaluate(() => {
    const viewer = (
      window as Window & {
        ffsplatViewers: { camera: { getState(): CameraState } }[];
      }
    ).ffsplatViewers[0];
    return viewer.camera.getState();
  });

test("wheel zooms the camera in", async ({ page }, testInfo) => {
  await page.goto(pageUrl(testInfo.project.name));
  await waitForLoaded(page);
  const before = await cameraState(page);

  const canvas = page.locator("canvas").first();
  await canvas.hover();
  await page.mouse.wheel(0, -400);

  await expect
    .poll(async () => (await cameraState(page)).radius)
    .toBeLessThan(before.radius);
});

test("pointer drag orbits the camera", async ({ page }, testInfo) => {
  await page.goto(pageUrl(testInfo.project.name));
  await waitForLoaded(page);
  const before = await cameraState(page);

  const canvas = page.locator("canvas").first();
  const box = (await canvas.boundingBox())!;
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(
    box.x + box.width / 2 + 120,
    box.y + box.height / 2 + 60,
    {
      steps: 8,
    },
  );
  await page.mouse.up();

  const after = await cameraState(page);
  expect(Math.abs(after.yaw - before.yaw)).toBeGreaterThan(0.01);
  expect(Math.abs(after.pitch - before.pitch)).toBeGreaterThan(0.01);
});

test("touch drag orbits and pinch zooms the camera", async ({
  browser,
  baseURL,
}, testInfo) => {
  const context = await browser.newContext({
    baseURL,
    hasTouch: true,
    viewport: { width: 1280, height: 720 },
  });
  const page = await context.newPage();
  if (testInfo.project.name === "webgpu") {
    await page.emulateMedia({ reducedMotion: "reduce" });
  }
  const cdp = await context.newCDPSession(page);
  const touch = (
    type: "touchStart" | "touchMove" | "touchEnd",
    touchPoints: {
      readonly id: number;
      readonly x: number;
      readonly y: number;
    }[],
  ) => cdp.send("Input.dispatchTouchEvent", { type, touchPoints });

  try {
    await page.goto(pageUrl(testInfo.project.name));
    await waitForLoaded(page);
    const canvas = page.locator("canvas").first();
    const box = (await canvas.boundingBox())!;
    const center = { x: box.x + box.width / 2, y: box.y + box.height / 2 };

    const beforeOrbit = await cameraState(page);
    await touch("touchStart", [{ id: 1, ...center }]);
    await touch("touchMove", [{ id: 1, x: center.x + 120, y: center.y + 60 }]);
    await touch("touchEnd", []);
    await expect
      .poll(async () =>
        Math.abs((await cameraState(page)).yaw - beforeOrbit.yaw),
      )
      .toBeGreaterThan(0.01);

    const beforePinch = await cameraState(page);
    const left = { id: 1, x: center.x - 50, y: center.y };
    const right = { id: 2, x: center.x + 50, y: center.y };
    await touch("touchStart", [left]);
    await touch("touchStart", [left, right]);
    await touch("touchMove", [left, right]);
    await touch("touchMove", [
      { ...left, x: left.x - 80 },
      { ...right, x: right.x + 80 },
    ]);
    await touch("touchEnd", []);
    await expect
      .poll(async () =>
        Math.abs((await cameraState(page)).radius - beforePinch.radius),
      )
      .toBeGreaterThan(0.01);
  } finally {
    await context.close();
  }
});

test("WASD flight requires canvas focus", async ({ page }, testInfo) => {
  await page.goto(pageUrl(testInfo.project.name));
  await waitForLoaded(page);
  const canvas = page.locator("canvas").first();

  await page.evaluate(() => (document.activeElement as HTMLElement)?.blur());
  const before = await cameraState(page);
  await page.keyboard.down("KeyW");
  await page.waitForTimeout(300);
  await page.keyboard.up("KeyW");
  const unfocused = await cameraState(page);
  expect(unfocused.position).toEqual(before.position);

  await canvas.focus();
  await page.keyboard.down("KeyW");
  await expect
    .poll(async () => {
      const state = await cameraState(page);
      return state.position.some(
        (value, index) => Math.abs(value - before.position[index]) > 1e-4,
      );
    })
    .toBe(true);
  await page.keyboard.up("KeyW");
});

test("a mobile viewport lays out without horizontal overflow", async ({
  page,
}, testInfo) => {
  await page.setViewportSize({ width: 390, height: 844 });
  await page.goto(pageUrl(testInfo.project.name));
  await waitForLoaded(page);

  const scrollWidth = await page.evaluate(
    () => document.documentElement.scrollWidth,
  );
  expect(scrollWidth).toBeLessThanOrEqual(390);
});

test("scene playback stays distinct from camera controls", async ({
  page,
}, testInfo) => {
  // Two adjacent buttons both labelled "Play ..." were the confusion; scene
  // playback now sits with the scene selector and the camera path keeps the
  // text button, so the two can never read as variants of one control.
  await page.goto(
    `/multi-scene/index.html${
      testInfo.project.name === "webgl2" ? "?backend=webgl2" : ""
    }`,
  );
  await waitForLoaded(page);

  const transport = page.getByRole("button", { name: "Play all scenes" });
  await expect(transport).toBeVisible();
  const controls = page.getByRole("button", { name: "Controls" });
  await controls.click();
  await expect(
    page.getByRole("button", { name: "Reset camera" }),
  ).toBeVisible();

  await transport.click();
  await expect(
    page.getByRole("button", { name: "Pause all scenes" }),
  ).toBeVisible();
});

test("hides and restores the multi-scene viewer chrome", async ({
  page,
}, testInfo) => {
  await page.goto(
    `/multi-scene/index.html${
      testInfo.project.name === "webgl2" ? "?backend=webgl2" : ""
    }`,
  );
  await waitForLoaded(page);

  const hideButton = page.getByRole("button", { name: "Hide interface" });
  const chrome = page.locator(".ffsplat-chrome");
  const chromeCards = chrome.locator(":scope > *");
  await expect(hideButton).toBeVisible();
  expect(await chromeCards.count()).toBeGreaterThan(1);

  const surfaceHeight = async (): Promise<number> =>
    (await page.locator("#ffsplat-render-surface").boundingBox())?.height ?? 0;
  const viewportHeight = page.viewportSize()?.height ?? 0;
  const pageGridRows = async (): Promise<string> =>
    page
      .locator("#ffsplat-page")
      .evaluate((element) => getComputedStyle(element).gridTemplateRows);
  expect(await surfaceHeight()).toBe(viewportHeight);
  expect(await pageGridRows()).toBe(`${viewportHeight}px`);

  await hideButton.click();
  await expect(chrome).toHaveClass(/is-ui-hidden/);
  const showButton = page.getByRole("button", { name: "Show interface" });
  await expect(showButton).toBeVisible();
  await expect(chromeCards.filter({ visible: true })).toHaveCount(1);
  // The floating strip never consumes a grid row, so hiding it must preserve
  // the same full-height render surface and single full-height grid row.
  await expect
    .poll(surfaceHeight, { message: "canvas fills the viewport when hidden" })
    .toBe(viewportHeight);
  await expect.poll(pageGridRows).toBe(`${viewportHeight}px`);

  // Left alone, the remaining buttons and the pointer fade out, even though
  // the hide click left focus on a button; moving the pointer brings both back.
  const actions = page.locator(".ffsplat-action-bar");
  const root = page.locator("html");
  await expect(actions).toHaveClass(/is-idle-faded/, { timeout: 5_000 });
  await expect(root).toHaveClass(/ffsplat-ui-idle/);
  await page.mouse.move(200, 200);
  await page.mouse.move(240, 220);
  await expect(actions).not.toHaveClass(/is-idle-faded/);
  await expect(root).not.toHaveClass(/ffsplat-ui-idle/);

  await showButton.click();
  await expect(chrome).not.toHaveClass(/is-ui-hidden/);
  expect(await chromeCards.filter({ visible: true }).count()).toBeGreaterThan(
    1,
  );
  await expect.poll(surfaceHeight).toBe(viewportHeight);
  await expect.poll(pageGridRows).toBe(`${viewportHeight}px`);
});
