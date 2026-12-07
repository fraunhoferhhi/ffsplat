import { readFile } from "node:fs/promises";

import { expect, test } from "./fixtures.js";
import { expectBackend, readScenePixels, waitForLoaded } from "./helpers.js";

const pageUrl = (projectName: string) =>
  `/standalone/index.html${projectName === "webgl2" ? "?backend=webgl2" : ""}`;

const advancedGroup = (
  page: import("@playwright/test").Page,
  heading: string,
) =>
  page.locator(".ffsplat-advanced-group", {
    has: page.locator(".ffsplat-advanced-group-heading", {
      hasText: heading,
    }),
  });

const formatDecimalBytes = (bytes: number): string => {
  if (bytes < 1_000) return `${bytes} Bytes`;
  if (bytes < 1_000_000) return `${(bytes / 1_000).toFixed(1)} kB`;
  return `${(bytes / 1_000_000).toFixed(1)} MB`;
};

test("container explorer is hidden until opened and steers from plane hover", async ({
  page,
}, testInfo) => {
  const baseUrl = pageUrl(testInfo.project.name);
  const disabledUrl = `${baseUrl}${
    baseUrl.includes("?") ? "&" : "?"
  }explorer=0`;
  await page.goto(disabledUrl);
  await expect(page.getByRole("button", { name: "Controls" })).toBeVisible();
  await expect(
    page.locator('button[aria-label="Container explorer"]'),
  ).toBeHidden();

  await page.goto(baseUrl);
  await waitForLoaded(page);

  const button = page.getByRole("button", { name: "Container explorer" });
  const dock = page.locator(".ffsplat-explorer-dock");
  await expect(button).toBeVisible();
  await expect(button).toHaveAttribute("aria-expanded", "false");
  await expect(dock).toBeHidden();

  await button.click();
  await expect(dock).toBeVisible();
  await expect(dock.locator(".ffsplat-explorer-plane")).toHaveCount(9, {
    timeout: 20_000,
  });

  const maskCard = dock.locator('[data-label="Active mask"]');
  const maskCanvas = maskCard.locator("canvas");
  const activePixel = await maskCanvas.evaluate((canvas) => {
    const context = canvas.getContext("2d");
    if (!context) throw new Error("Missing explorer mask context");
    const pixels = context.getImageData(0, 0, canvas.width, canvas.height).data;
    for (let y = 0; y < canvas.height; y += 1)
      for (let x = 0; x < canvas.width; x += 1)
        if (pixels[(y * canvas.width + x) * 4] > 0) return { x, y };
    throw new Error("Generated explorer fixture has no active mask pixel");
  });
  // The eighth card is far down a scrolling wall. This used to be unnecessary
  // only because a page-level `canvas { position: fixed; inset: 0 }` rule
  // leaked into the previews and made every one of them fill the viewport, so
  // a hover anywhere landed on one -- the same defect that made the explorer
  // show a single fullscreen plane. With the wall laid out properly the card
  // has to be brought into view before it can be pointed at.
  await maskCanvas.evaluate((canvas) =>
    canvas.scrollIntoView({ block: "start" }),
  );
  const box = await maskCanvas.boundingBox();
  if (!box) throw new Error("Missing explorer mask bounds");
  const before = await page.evaluate(() => {
    const viewer = (
      window as Window & {
        ffsplatViewers: {
          camera: { getState(): { target: number[]; radius: number } };
        }[];
      }
    ).ffsplatViewers[0];
    return viewer.camera.getState();
  });
  await page.mouse.move(
    box.x +
      ((activePixel.x + 0.5) / (await maskCanvas.evaluate((c) => c.width))) *
        box.width,
    box.y +
      ((activePixel.y + 0.5) / (await maskCanvas.evaluate((c) => c.height))) *
        box.height,
  );
  await expect.poll(() => maskCard.getAttribute("data-raw")).toMatch(/R=\d+/);
  await expect.poll(() => maskCard.getAttribute("data-decoded")).toBe("active");
  await expect
    .poll(() =>
      page.evaluate((initial) => {
        const state = (
          window as Window & {
            ffsplatViewers: {
              camera: { getState(): { target: number[]; radius: number } };
            }[];
          }
        ).ffsplatViewers[0].camera.getState();
        return (
          Math.hypot(
            ...state.target.map(
              (value, index) => value - initial.target[index],
            ),
          ) + Math.abs(state.radius - initial.radius)
        );
      }, before),
    )
    .toBeGreaterThan(0.001);

  // Keyboard navigation on a synchronized plane: the first arrow selects the
  // grid centre, Shift steps ten cells, Home/End jump, Escape clears. Moving
  // the mouse off first clears the hover selection through pointerleave.
  await page.mouse.move(0, 0);
  const opacity = dock.locator('[data-label="Opacity"] canvas');
  const crosshair = () =>
    opacity.evaluate((canvas) => [
      canvas.dataset.crosshairU,
      canvas.dataset.crosshairV,
    ]);
  await expect.poll(crosshair).toEqual(["", ""]);
  // Opacity is a synchronized plane: one canvas pixel per grid cell.
  const side = await opacity.evaluate((canvas) => canvas.width);
  const centre = Math.floor(side / 2);
  await opacity.focus();
  await page.keyboard.press("ArrowRight");
  expect(await crosshair()).toEqual([String(centre), String(centre)]);
  await page.keyboard.press("Shift+ArrowDown");
  expect(await crosshair()).toEqual([
    String(centre),
    String(Math.min(side - 1, centre + 10)),
  ]);
  await page.keyboard.press("Home");
  expect((await crosshair())[0]).toBe("0");
  await page.keyboard.press("End");
  expect((await crosshair())[0]).toBe(String(side - 1));
  // A touch lifting off the plane keeps its tap selected; only a mouse
  // leaving the plane clears it.
  await opacity.dispatchEvent("pointerleave", { pointerType: "touch" });
  expect((await crosshair())[0]).toBe(String(side - 1));
  await page.keyboard.press("Escape");
  expect(await crosshair()).toEqual(["", ""]);

  await button.click();
  await expect(button).toHaveAttribute("aria-expanded", "false");
  await expect(dock).toBeHidden();
  await expect(dock.locator(".ffsplat-explorer-plane")).toHaveCount(0);
});

test("the panel is expanded by default and only its button closes it", async ({
  page,
}, testInfo) => {
  await page.goto(pageUrl(testInfo.project.name));
  const panelButton = page.locator('button[aria-label="Splat attributes"]');
  const panel = page.locator(".ffsplat-attributes");

  await expect(panelButton).toHaveAttribute("aria-expanded", "true");
  await expect(panel).toBeVisible();

  const firstRow = panel.locator(".ffsplat-attribute-row").first();
  const progressTrack = firstRow.locator(".ffsplat-progress-track");
  const idleHeight = await firstRow.evaluate(
    (row) => row.getBoundingClientRect().height,
  );
  await progressTrack.evaluate((track) => track.classList.add("is-idle"));
  await expect
    .poll(() => firstRow.evaluate((row) => row.getBoundingClientRect().height))
    .toBe(idleHeight);

  const canvas = page.locator("#gpu-canvas");
  const box = await canvas.boundingBox();
  if (!box) throw new Error("Missing viewer canvas");
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width / 2 + 20, box.y + box.height / 2);
  await page.mouse.up();
  await expect(panel).toBeVisible();

  await panelButton.click();
  await expect(panelButton).toHaveAttribute("aria-expanded", "false");
  await expect(panel).toBeHidden();
  await waitForLoaded(page);
});

test("advanced rendering is collapsed with backend-aware quality defaults", async ({
  page,
}, testInfo) => {
  await page.goto(pageUrl(testInfo.project.name));
  await waitForLoaded(page);

  const button = page.getByRole("button", {
    name: "Controls",
  });
  const panel = page.locator(".ffsplat-advanced");
  await expect(button).toHaveAttribute("aria-expanded", "false");
  await expect(panel).toBeHidden();
  await button.click();
  await expect(panel).toBeVisible();
  const backendGroup = advancedGroup(page, "Backend");
  const qualityGroup = advancedGroup(page, "Live quality");
  await expect(
    backendGroup.getByRole("button", { name: "Apply & reload" }),
  ).toBeVisible();
  await expect(qualityGroup.getByRole("button", { name: /Apply/ })).toHaveCount(
    0,
  );
  await expect(qualityGroup.getByLabel("Small splat rendering")).toHaveValue(
    "0",
  );

  const accumulation = qualityGroup.getByLabel("Color accumulation precision");
  const float16 = accumulation.locator('option[value="float16"]');
  if (testInfo.project.name === "webgpu") {
    await expect(accumulation).toHaveValue("float16");
    await expect(float16).toBeEnabled();
    await expect(
      qualityGroup.getByLabel("Small splat rendering"),
    ).toBeEnabled();
  } else {
    await expect(accumulation).toHaveValue("unorm8");
    expect(await float16.evaluate((option) => option.disabled)).toBe(true);
    await expect(accumulation.locator("..")).toHaveAttribute(
      "title",
      /requires WebGPU/,
    );
    await expect(
      qualityGroup.getByLabel("Small splat rendering"),
    ).toBeDisabled();
  }
});

test("switching backend navigates and restores camera and hidden attributes", async ({
  page,
}, testInfo) => {
  test.skip(
    testInfo.project.name === "webgl2",
    "The WebGL2 project intentionally runs without a WebGPU adapter.",
  );
  await page.goto(pageUrl(testInfo.project.name));
  await waitForLoaded(page);
  const expected = {
    target: [0.2, -0.1, 0.3],
    radius: 1.7,
    yaw: 0.45,
    pitch: -0.25,
  };
  await page.evaluate((orbit) => {
    const viewer = (
      window as Window & {
        ffsplatViewers: {
          camera: { setOrbit(value: typeof orbit): void };
          attributes: {
            set(
              value: { shDc: boolean },
              options: { immediate: boolean },
            ): void;
          };
        }[];
      }
    ).ffsplatViewers[0];
    viewer.camera.setOrbit(orbit);
    viewer.attributes.set({ shDc: false }, { immediate: true });
  }, expected);
  await page.getByRole("button", { name: "Controls" }).click();
  const backendGroup = advancedGroup(page, "Backend");
  await backendGroup.getByLabel("Rendering backend").selectOption("webgl2");

  await Promise.all([
    page.waitForNavigation(),
    backendGroup.getByRole("button", { name: "Apply & reload" }).click(),
  ]);
  await expect(page).toHaveURL(/backend=webgl2/);
  await expect
    .poll(() => page.evaluate(() => location.pathname))
    .toBe("/standalone/index.html");
  await expect
    .poll(() => page.evaluate(() => location.search))
    .toContain("backend=webgl2");
  await expectBackend(page, "webgl2");
  await expect
    .poll(() =>
      page.evaluate(
        () =>
          (
            window as Window & {
              ffsplatViewers?: { getFrameCount(): number }[];
            }
          ).ffsplatViewers?.[0]?.getFrameCount() ?? 0,
      ),
    )
    .toBeGreaterThan(0);
  await expect
    .poll(() =>
      page.evaluate(() => {
        try {
          const viewer = (
            window as Window & {
              ffsplatViewers?: {
                getFrameCount(): number;
                attributes: { get(): { shDc: boolean } };
              }[];
            }
          ).ffsplatViewers?.[0];
          const optional = [
            ...document.querySelectorAll<HTMLButtonElement>(
              '.ffsplat-attributes button[role="switch"]:not(.is-fixed)',
            ),
          ];
          return Boolean(
            viewer &&
              viewer.backendKind === "webgl2" &&
              viewer.getFrameCount() > 0 &&
              !viewer.attributes.get().shDc &&
              optional.length === 6 &&
              optional.every((toggle) => !toggle.disabled),
          );
        } catch {
          return false;
        }
      }),
    )
    .toBe(true);
  const restored = await page.evaluate(() => {
    const viewer = (
      window as Window & {
        ffsplatViewers: {
          camera: { getState(): typeof expected };
          attributes: { get(): { shDc: boolean } };
        }[];
      }
    ).ffsplatViewers[0];
    return {
      camera: viewer.camera.getState(),
      shDc: viewer.attributes.get().shDc,
    };
  });
  expect(restored.camera.target).toEqual(expected.target);
  expect(restored.camera.radius).toBeCloseTo(expected.radius);
  expect(restored.camera.yaw).toBeCloseTo(expected.yaw);
  expect(restored.camera.pitch).toBeCloseTo(expected.pitch);
  expect(restored.shDc).toBe(false);
});

test("FPS reports active rendered cadence and returns to idle", async ({
  page,
}, testInfo) => {
  await page.goto(pageUrl(testInfo.project.name));
  await waitForLoaded(page);
  const fps = page.locator(".ffsplat-fps");
  await expect(fps).toHaveText("— fps");

  const canvas = page.locator("#gpu-canvas");
  const box = await canvas.boundingBox();
  if (!box) throw new Error("Missing viewer canvas");
  await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
  await page.mouse.down();
  await page.mouse.move(box.x + box.width / 2 + 120, box.y + box.height / 2, {
    steps: 12,
  });
  await page.mouse.up();
  await expect(fps).toHaveText(/\d+ fps/);
  await expect(fps).toHaveText("— fps", { timeout: 2_000 });
});

test("rows show exact decimal sizes from the manifest", async ({
  page,
}, testInfo) => {
  const manifest = JSON.parse(
    await readFile(
      new URL(
        ".generated/standalone/index.sog-xt.assets/scene.json",
        import.meta.url,
      ),
      "utf8",
    ),
  ) as { planes: Record<string, { bytes: number }> };

  await page.goto(pageUrl(testInfo.project.name));
  await waitForLoaded(page);

  const rendered = await page.evaluate(() =>
    [...document.querySelectorAll(".ffsplat-attributes label")].map(
      (label) => label.textContent ?? "",
    ),
  );
  const expected = new Map([
    ["Position (coarse)", manifest.planes.positionCoarse.bytes],
    ["Position detail", manifest.planes.positionDetail.bytes],
    ["Base color", manifest.planes.baseColor.bytes],
    ["Opacity", manifest.planes.opacity.bytes],
    ["Scales", manifest.planes.scales.bytes],
    ["Rotations", manifest.planes.rotations.bytes],
    [
      "View-dep color",
      manifest.planes.shCentroids.bytes + manifest.planes.shLabels.bytes,
    ],
  ]);
  for (const [label, bytes] of expected) {
    const row = rendered.find((text) => text.startsWith(label));
    expect(row, label).toContain(formatDecimalBytes(bytes));
  }
  const total = [...expected.values()].reduce((sum, bytes) => sum + bytes, 0);
  await expect(page.locator(".ffsplat-breakdown-total")).toHaveText(
    `Total${formatDecimalBytes(total)}`,
  );
});

test("attribute switches control rendering only, never fetching", async ({
  page,
}, testInfo) => {
  await page.goto(pageUrl(testInfo.project.name));
  await waitForLoaded(page);

  const requests: string[] = [];
  page.on("request", (request) => requests.push(request.url()));

  const coarse = page.locator(
    'button[role="switch"][data-label="Position (coarse)"]',
  );
  await expect(coarse).toBeDisabled();
  await expect(coarse).toHaveAttribute("aria-checked", "true");
  await expect(coarse).toHaveAttribute(
    "aria-label",
    "Position (coarse), always on",
  );

  const scales = page.locator('button[role="switch"][data-label="Scales"]');
  await scales.click();
  await expect(scales).toHaveAttribute("aria-checked", "false");
  await expect
    .poll(() =>
      page.evaluate(
        () =>
          (
            window as Window & {
              ffsplatViewers: { attributes: { get(): { scales: boolean } } }[];
            }
          ).ffsplatViewers[0].attributes.get().scales,
      ),
    )
    .toBe(false);
  await scales.click();
  await expect(scales).toHaveAttribute("aria-checked", "true");

  expect((await readScenePixels(page)).nonBlackPixels).toBeGreaterThan(1_000);
  expect(requests).toEqual([]);
});

test("the global attribute action follows backend reveal behavior", async ({
  page,
}, testInfo) => {
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await page.goto(pageUrl(testInfo.project.name));
  await waitForLoaded(page);

  const action = page.locator(".ffsplat-attributes-action");
  await expect(action).toHaveText("Hide attributes", { timeout: 30_000 });
  const optionalToggles = page.locator(
    '.ffsplat-attributes button[role="switch"]:not([data-label="Position (coarse)"])',
  );
  const allChecked = (checked: string) =>
    optionalToggles.evaluateAll(
      (toggles, expected) =>
        toggles.every(
          (toggle) => toggle.getAttribute("aria-checked") === expected,
        ),
      checked,
    );
  await action.click();
  await expect(action).toHaveText("Updating attributes...");
  await expect(action).toBeEnabled();
  await action.click();
  await expect(action).toHaveText("Reveal attributes", { timeout: 30_000 });
  await expect
    .poll(() =>
      optionalToggles.evaluateAll((toggles) =>
        toggles.map((toggle) => toggle.getAttribute("aria-checked")),
      ),
    )
    .toEqual(["true", "true", "true", "true", "true", "false"]);

  await action.click();
  await expect(action).toHaveText("Hide attributes", { timeout: 30_000 });
  await expect.poll(() => allChecked("true")).toBe(true);
});

test("cancelling the initial reveal leaves attribute switches interactive", async ({
  page,
}, testInfo) => {
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await page.route(
    /(means_bytes_0|f_dc|opacities|scales|quaternions|f_rest_).*\.webp$/,
    async (route) => {
      await new Promise((resolve) => setTimeout(resolve, 150));
      await route.fallback();
    },
  );
  await page.goto(pageUrl(testInfo.project.name));

  const action = page.locator(".ffsplat-attributes-action");
  await expect(action).toHaveText("Updating attributes...", {
    timeout: 30_000,
  });
  await action.click();
  await expect(action).toHaveText("Finishing current attribute...");
  await expect(action).toBeDisabled();
  await expect(action).not.toHaveText("Finishing current attribute...", {
    timeout: 5_000,
  });
  const switches = page.locator(
    '.ffsplat-attributes button[role="switch"]:not(.is-fixed)',
  );
  await expect
    .poll(() =>
      switches.evaluateAll((items) => items.every((item) => !item.disabled)),
    )
    .toBe(true);

  const baseColor = page.locator(
    'button[role="switch"][data-label="Base color"]',
  );
  const initialState = await baseColor.getAttribute("aria-checked");
  await baseColor.click();
  await expect(baseColor).toHaveAttribute(
    "aria-checked",
    initialState === "true" ? "false" : "true",
  );
});

test("pending rows are disabled until their stage arrives", async ({
  page,
}, testInfo) => {
  // Hold the base-color plane so later rows stay pending.
  let release = () => {};
  const held = new Promise<void>((resolve) => (release = resolve));
  await page.route("**/f_dc.webp", async (route) => {
    await held;
    await route.fallback();
  });

  await page.goto(pageUrl(testInfo.project.name));
  const scales = page.locator('button[role="switch"][data-label="Scales"]');
  await expect(scales).toBeDisabled();
  await expect(scales).toHaveAttribute("aria-checked", "false");

  release();
  await waitForLoaded(page);
  await expect(scales).toBeEnabled();
});
