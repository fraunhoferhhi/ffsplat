import { expect, test } from "./fixtures.js";
import { expectBackend, readScenePixels, waitForLoaded } from "./helpers.js";

test("standalone extracted viewer completes with scene pixels", async ({
  page,
}, testInfo) => {
  await page.goto(
    `/standalone/index.html${
      testInfo.project.name === "webgl2" ? "?backend=webgl2" : ""
    }`,
  );
  await expectBackend(page, testInfo.project.name);
  await waitForLoaded(page);
  expect((await readScenePixels(page)).nonBlackPixels).toBeGreaterThan(1_000);
});

test("standalone bundled viewer completes with scene pixels", async ({
  page,
}, testInfo) => {
  test.skip(
    testInfo.project.name === "webgl2",
    "Bundled coverage runs on WebGPU.",
  );
  await page.goto("/bundled/index.html");
  await expectBackend(page, "webgpu");
  await waitForLoaded(page);
  expect((await readScenePixels(page)).nonBlackPixels).toBeGreaterThan(1_000);
});
