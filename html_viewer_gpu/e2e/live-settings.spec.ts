import type { Page } from "@playwright/test";

import { expect, test } from "./fixtures.js";
import { readScenePixels, waitForLoaded } from "./helpers.js";

type Orbit = {
  target: number[];
  radius: number;
  yaw: number;
  pitch: number;
};

type CameraState = Orbit & { position: number[] };

type ViewerProbe = {
  readonly backendKind: string;
  readonly decoded: object | null;
  readonly device: object | null;
  readonly presenter: { readonly sceneFormat: string } | null;
  readonly sceneFormat: string | null;
  readonly camera: Orbit;
  readonly attributes: Record<string, boolean>;
};

type ViewerBaseline = {
  readonly viewer: object;
  readonly decoded: object | null;
  readonly device: object | null;
  readonly presenter: { readonly sceneFormat: string } | null;
  readonly renderer: {
    readonly records: object;
    readonly keysA: object;
  } | null;
  readonly records: object | null;
  readonly keys: object | null;
};

type TestWindow = Window & {
  ffsplatViewers: Array<{
    backendKind: string;
    decoded: object | null;
    device: object | null;
    presenter: { readonly sceneFormat: string } | null;
    renderer: {
      readonly records: object;
      readonly keysA: object;
    } | null;
    camera: { getState(): CameraState; setOrbit(orbit: Orbit): void };
    attributes: {
      get(): Record<string, boolean>;
      set(next: Record<string, boolean>, options: { immediate: boolean }): void;
    };
    getFrameCount(): number;
    tour: { readonly playing: boolean };
  }>;
  __liveSettingsBaseline?: ViewerBaseline;
};

const pageUrl = (projectName: string) =>
  `/standalone/index.html${projectName === "webgl2" ? "?backend=webgl2" : ""}`;

const readProbe = (page: Page) =>
  page.evaluate((): ViewerProbe => {
    const viewer = (window as unknown as TestWindow).ffsplatViewers[0];
    return {
      backendKind: viewer.backendKind,
      decoded: viewer.decoded,
      device: viewer.device,
      presenter: viewer.presenter,
      sceneFormat: viewer.presenter?.sceneFormat ?? null,
      camera: viewer.camera.getState(),
      attributes: viewer.attributes.get(),
    };
  });

const applyLiveSetting = async (
  page: Page,
  qualityGroup: ReturnType<Page["locator"]>,
  label: string,
  value: string,
  parameter: string,
  expectedSceneFormat?: string,
) => {
  const frameBefore = await page.evaluate(() => {
    const viewer = (window as unknown as TestWindow).ffsplatViewers[0];
    return viewer.getFrameCount();
  });
  await qualityGroup.getByLabel(label).selectOption(value);
  await expect
    .poll(() => new URL(page.url()).searchParams.get(parameter))
    .toBe(value);
  await expect(qualityGroup.getByLabel(label)).toHaveValue(value);
  await expect
    .poll(() =>
      page.evaluate(() => {
        const viewer = (window as unknown as TestWindow).ffsplatViewers[0];
        return viewer.getFrameCount();
      }),
    )
    .toBeGreaterThan(frameBefore);
  if (expectedSceneFormat) {
    await expect
      .poll(() =>
        page.evaluate(() => {
          const viewer = (window as unknown as TestWindow).ffsplatViewers[0];
          return viewer.presenter?.sceneFormat ?? null;
        }),
      )
      .toBe(expectedSceneFormat);
  }
};

const advancedGroup = (page: Page, heading: string) =>
  page.locator(".ffsplat-advanced-group", {
    has: page.locator(".ffsplat-advanced-group-heading", {
      hasText: heading,
    }),
  });

const expectStableRuntime = async (page: Page) => {
  const identity = await page.evaluate(() => {
    const runtimeWindow = window as unknown as TestWindow;
    const viewer = runtimeWindow.ffsplatViewers[0];
    const baseline = runtimeWindow.__liveSettingsBaseline!;
    return {
      sameViewer: viewer === baseline.viewer,
      sameDecoded: viewer.decoded === baseline.decoded,
      sameDevice: viewer.device === baseline.device,
      samePresenter: viewer.presenter === baseline.presenter,
      sameRenderer: viewer.renderer === baseline.renderer,
      sameRecords: viewer.renderer?.records === baseline.records,
      sameKeys: viewer.renderer?.keysA === baseline.keys,
    };
  });
  expect(identity).toEqual({
    sameViewer: true,
    sameDecoded: true,
    sameDevice: true,
    samePresenter: true,
    sameRenderer: true,
    sameRecords: true,
    sameKeys: true,
  });
};

test("WebGPU advanced settings apply live and preserve scene state", async ({
  page,
}, testInfo) => {
  test.skip(
    testInfo.project.name !== "webgpu",
    "Live advanced settings are a WebGPU contract; WebGL2 keeps reload semantics.",
  );

  await page.goto(pageUrl(testInfo.project.name));
  await waitForLoaded(page);
  await page.getByRole("button", { name: "Controls" }).click();
  const backendGroup = advancedGroup(page, "Backend");
  const qualityGroup = advancedGroup(page, "Live quality");
  await expect(
    backendGroup.getByRole("button", { name: "Apply & reload" }),
  ).toBeVisible();
  await expect(qualityGroup.getByRole("button", { name: /Apply/ })).toHaveCount(
    0,
  );
  let loads = 0;
  page.on("load", () => loads++);

  const expectedCamera: Orbit = {
    target: [0.2, -0.1, 0.3],
    radius: 1.7,
    yaw: 0.45,
    pitch: -0.25,
  };
  await page.evaluate((orbit) => {
    const viewer = (window as unknown as TestWindow).ffsplatViewers[0];
    viewer.camera.setOrbit(orbit);
    viewer.attributes.set({ scales: false, shDc: false }, { immediate: true });
    const runtimeWindow = window as unknown as TestWindow;
    runtimeWindow.__liveSettingsBaseline = {
      viewer,
      decoded: viewer.decoded,
      device: viewer.device,
      presenter: viewer.presenter,
      renderer: viewer.renderer,
      records: viewer.renderer?.records ?? null,
      keys: viewer.renderer?.keysA ?? null,
    };
  }, expectedCamera);

  expect((await readProbe(page)).sceneFormat).toBe("rgba16float");

  const initialUrl = new URL(page.url());
  await applyLiveSetting(
    page,
    qualityGroup,
    "Small splat rendering",
    "1",
    "radiusClip",
  );
  await expectStableRuntime(page);
  await applyLiveSetting(
    page,
    qualityGroup,
    "Color accumulation precision",
    "unorm8",
    "accumulation",
    "rgba8unorm",
  );
  await expectStableRuntime(page);

  const finalUrl = new URL(page.url());
  expect(finalUrl.pathname).toBe(initialUrl.pathname);
  expect(finalUrl.searchParams.get("radiusClip")).toBe("1");
  expect(finalUrl.searchParams.get("accumulation")).toBe("unorm8");
  await expect(qualityGroup.getByLabel("Small splat rendering")).toHaveValue(
    "1",
  );
  await expect(
    qualityGroup.getByLabel("Color accumulation precision"),
  ).toHaveValue("unorm8");

  const finalProbe = await readProbe(page);
  expect(finalProbe.backendKind).toBe("webgpu");
  expect(finalProbe.camera.target).toEqual(expectedCamera.target);
  expect(finalProbe.camera.radius).toBeCloseTo(expectedCamera.radius);
  expect(finalProbe.camera.yaw).toBeCloseTo(expectedCamera.yaw);
  expect(finalProbe.camera.pitch).toBeCloseTo(expectedCamera.pitch);
  expect(finalProbe.attributes.scales).toBe(false);
  expect(finalProbe.attributes.shDc).toBe(false);

  expect(finalProbe.sceneFormat).toBe("rgba8unorm");
  expect(loads).toBe(0);
  expect((await readScenePixels(page)).nonBlackPixels).toBeGreaterThan(1_000);
});

test("WebGPU live settings keep an active camera path running", async ({
  page,
}, testInfo) => {
  test.skip(
    testInfo.project.name !== "webgpu",
    "Live advanced settings are a WebGPU contract; WebGL2 keeps reload semantics.",
  );
  await page.emulateMedia({ reducedMotion: "no-preference" });
  await page.goto("/standalone-tour/index.html");
  await waitForLoaded(page);
  await expect
    .poll(() =>
      page.evaluate(
        () => (window as unknown as TestWindow).ffsplatViewers[0].tour.playing,
      ),
    )
    .toBe(true);

  await page.getByRole("button", { name: "Controls" }).click();
  const qualityGroup = advancedGroup(page, "Live quality");
  await qualityGroup.getByLabel("Small splat rendering").selectOption("1");
  await expect
    .poll(() => new URL(page.url()).searchParams.get("radiusClip"))
    .toBe("1");

  const positionAfterApply = await page.evaluate(
    () =>
      (window as unknown as TestWindow).ffsplatViewers[0].camera.getState()
        .position,
  );
  await expect
    .poll(() =>
      page.evaluate((before) => {
        const position = (
          window as unknown as TestWindow
        ).ffsplatViewers[0].camera.getState().position;
        return position.some(
          (value, index) => Math.abs(value - before[index]) > 1e-4,
        );
      }, positionAfterApply),
    )
    .toBe(true);
  await expect(
    page.getByRole("button", { name: "Pause camera" }),
  ).toBeVisible();
});
