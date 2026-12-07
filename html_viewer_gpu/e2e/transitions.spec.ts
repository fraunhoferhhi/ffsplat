import { expect, test } from "./fixtures.js";
import { readScenePixels, waitForLoaded } from "./helpers.js";

const pageUrl = (projectName: string) =>
  `/multi-scene/index.html${projectName === "webgl2" ? "?backend=webgl2" : ""}`;

test("the outgoing scene stays visible throughout a switch", async ({
  page,
}, testInfo) => {
  await page.goto(pageUrl(testInfo.project.name));
  await waitForLoaded(page);

  const selection = page.evaluate(async () => {
    const viewer = (
      window as Window & {
        ffsplatViewers: { scenes: { select(index: number): Promise<void> } }[];
      }
    ).ffsplatViewers[0];
    await viewer.scenes.select(1);
  });
  // Sample pixels while the switch is in flight; a blank interval between
  // the outgoing and incoming scene would read back as zero.
  const samples: number[] = [];
  let settled = false;
  void selection.then(() => (settled = true));
  while (!settled) {
    samples.push((await readScenePixels(page)).nonBlackPixels);
  }
  await selection;
  samples.push((await readScenePixels(page)).nonBlackPixels);

  expect(samples.length).toBeGreaterThan(0);
  for (const sample of samples) expect(sample).toBeGreaterThan(1_000);
});

test("rapid scene changes settle on the last selection", async ({
  page,
}, testInfo) => {
  await page.goto(pageUrl(testInfo.project.name));
  await waitForLoaded(page);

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
    void viewer.scenes.select(1);
    await viewer.scenes.select(0);
    return viewer.scenes.current;
  });

  expect(current).toBe(0);
  await waitForLoaded(page);
  expect((await readScenePixels(page)).nonBlackPixels).toBeGreaterThan(1_000);
});

test("camera lands on the incoming reset pose without a completion jump", async ({
  page,
}, testInfo) => {
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await page.goto(pageUrl(testInfo.project.name));
  await waitForLoaded(page);

  const result = await page.evaluate(async () => {
    const viewer = (
      window as Window & {
        ffsplatViewers: {
          camera: {
            getState(): {
              position: number[];
              target: number[];
              fov: number;
            };
          };
          transition: { readonly active: boolean };
          scenes: {
            list: {
              settings?: {
                camera?: {
                  fov?: number;
                  position?: number[];
                  target?: number[];
                };
              };
            }[];
            select(index: number): Promise<void>;
          };
        }[];
      }
    ).ffsplatViewers[0];
    const expected = {
      position: [40, 40, 40],
      target: [1, 1, 1],
      fov: 33,
    };
    viewer.scenes.list[1].settings = { camera: expected };
    const distance = (left: number[], right: number[]): number =>
      Math.max(...left.map((value, index) => Math.abs(value - right[index])));
    const start = viewer.camera.getState();
    const selection = viewer.scenes.select(1);
    let previous = start;
    let lastDuring: typeof start = start;
    let samples = 0;
    while (viewer.transition.active) {
      lastDuring = previous;
      previous = viewer.camera.getState();
      samples += 1;
      await new Promise<void>((resolve) =>
        requestAnimationFrame(() => resolve()),
      );
    }
    await selection;
    const landed = viewer.camera.getState();
    await new Promise<void>((resolve) =>
      requestAnimationFrame(() => resolve()),
    );
    const after = viewer.camera.getState();
    return {
      samples,
      endError: Math.max(
        distance(landed.position, expected.position),
        distance(landed.target, expected.target),
        Math.abs(landed.fov - expected.fov),
      ),
      completionGap: Math.max(
        distance(lastDuring.position, landed.position),
        distance(lastDuring.target, landed.target),
        Math.abs(lastDuring.fov - landed.fov),
      ),
      postCompletionGap: Math.max(
        distance(landed.position, after.position),
        distance(landed.target, after.target),
        Math.abs(landed.fov - after.fov),
      ),
    };
  });

  expect(result.samples).toBeGreaterThan(0);
  expect(result.endError).toBeLessThan(1e-6);
  expect(result.completionGap).toBeLessThan(1);
  expect(result.postCompletionGap).toBeLessThan(1e-6);
});
