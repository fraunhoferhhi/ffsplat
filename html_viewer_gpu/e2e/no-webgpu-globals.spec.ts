import { expect, test } from "./fixtures.js";
import { expectBackend, readScenePixels, waitForLoaded } from "./helpers.js";

// Firefox on macOS ships no WebGPU at all, so the `GPU*` interface objects do
// not exist as globals. Chrome exposes them even when no adapter can be
// acquired, which is why the `webgl2` project — a Chrome launched without
// --enable-unsafe-webgpu — cannot catch a module-scope reference to one:
// it removes the adapter, not the globals. Deleting the globals before any
// script runs reproduces the Firefox environment closely enough to gate the
// regression: a single top-level `GPUBufferUsage` in a WebGPU-only module
// throws while the bundle is still evaluating and takes the WebGL2 backend
// down with it, leaving a blank page.
test("boots on WebGL2 with the WebGPU globals absent", async ({
  page,
}, testInfo) => {
  test.skip(
    testInfo.project.name !== "webgl2",
    "The WebGPU project's flags destabilize WebGL2 contexts; one browser is enough.",
  );

  await page.addInitScript(() => {
    const globalObject = globalThis as unknown as Record<string, unknown>;
    // WebIDL interface objects are non-enumerable own properties of the global,
    // so Object.keys would not list a single one of them.
    for (const key of Object.getOwnPropertyNames(globalObject)) {
      if (key.startsWith("GPU")) delete globalObject[key];
    }
    Object.defineProperty(navigator, "gpu", {
      configurable: true,
      get: () => undefined,
    });
  });

  const loadErrors: string[] = [];
  page.on("pageerror", (error) => loadErrors.push(String(error)));

  // Deliberately no ?backend=webgl2: automatic selection is what a Firefox
  // user gets, so that is what has to work.
  await page.goto("/standalone/index.html");
  await expectBackend(page, "webgl2");
  await waitForLoaded(page);

  expect(await page.locator("#ffsplat-load-error").count()).toBe(0);
  expect(loadErrors).toEqual([]);
  expect((await readScenePixels(page)).nonBlackPixels).toBeGreaterThan(1_000);
});
