import { expect, test } from "./fixtures.js";
import { waitForLoaded } from "./helpers.js";

const pageUrl = (projectName: string) =>
  `/standalone/index.html${projectName === "webgl2" ? "?backend=webgl2" : ""}`;

test("destroying the viewer returns the shared caches to baseline", async ({
  page,
}, testInfo) => {
  await page.goto(pageUrl(testInfo.project.name));
  await waitForLoaded(page);

  const populated = await page.evaluate(() => {
    const cache = (
      window as Window & {
        __ffsplatViewerCache?: {
          webGpuScenes: ReadonlyMap<string, object>;
          contents: ReadonlyMap<string, object>;
          decodedRuntimeBytes: number;
        };
      }
    ).__ffsplatViewerCache!;
    return {
      scenes: cache.webGpuScenes.size,
      decodedRuntimeBytes: cache.decodedRuntimeBytes,
    };
  });
  if (testInfo.project.name === "webgpu") {
    expect(populated.scenes).toBeGreaterThan(0);
    expect(populated.decodedRuntimeBytes).toBeGreaterThan(0);
  }

  const after = await page.evaluate(() => {
    const runtime = window as Window & {
      ffsplatViewers: { destroy(): void }[];
      __ffsplatViewerCache?: {
        webGpuScenes: ReadonlyMap<string, object>;
        contents: ReadonlyMap<string, object>;
        decodedRuntimeBytes: number;
      };
    };
    for (const viewer of runtime.ffsplatViewers) viewer.destroy();
    const cache = runtime.__ffsplatViewerCache!;
    return {
      scenes: cache.webGpuScenes.size,
      contents: cache.contents.size,
      decodedRuntimeBytes: cache.decodedRuntimeBytes,
    };
  });

  expect(after.scenes).toBe(0);
  expect(after.contents).toBe(0);
  expect(after.decodedRuntimeBytes).toBe(0);

  // The page recovers by reloading: a fresh viewer must boot cleanly.
  await page.reload();
  await waitForLoaded(page);
});
