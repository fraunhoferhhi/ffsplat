import { readFile } from "node:fs/promises";

import { expect, test } from "./fixtures.js";
import { waitForLoaded } from "./helpers.js";

type Asset = { readonly url: string };
type Manifest = {
  readonly metadata: Asset;
  readonly planes: Record<string, Asset>;
};

const manifestPath = new URL(
  ".generated/standalone/index.sog-xt.assets/scene.json",
  import.meta.url,
);

const sceneAssets = async () => {
  const manifest = JSON.parse(await readFile(manifestPath, "utf8")) as Manifest;
  // Only pathnames are compared, so the origin here is an inert placeholder.
  const base = "http://placeholder.invalid/standalone/index.sog-xt.assets/";
  const pathname = (asset: Asset) => new URL(asset.url, base).pathname;
  return {
    manifest: "/standalone/index.sog-xt.assets/scene.json",
    metadata: pathname(manifest.metadata),
    mask: pathname(manifest.planes.mask),
    positionCoarse: pathname(manifest.planes.positionCoarse),
    positionDetail: pathname(manifest.planes.positionDetail),
    baseColor: pathname(manifest.planes.baseColor),
    opacity: pathname(manifest.planes.opacity),
    scales: pathname(manifest.planes.scales),
    rotations: pathname(manifest.planes.rotations),
    shCentroids: pathname(manifest.planes.shCentroids),
    shLabels: pathname(manifest.planes.shLabels),
  };
};

test("requests progressive assets in fixed stage order", async ({
  page,
}, testInfo) => {
  // The coarse-frame gate belongs to the progressive reveal, which reduced
  // motion turns off: the scene then loads as fast as it can.
  await page.emulateMedia({ reducedMotion: "no-preference" });
  const assets = await sceneAssets();
  let releaseFirstOptional!: () => void;
  const firstOptionalResponse = new Promise<void>((resolve) => {
    releaseFirstOptional = resolve;
  });
  await page.route("**/means_bytes_0.webp", async (route) => {
    await firstOptionalResponse;
    await route.fallback();
  });
  // Record the viewer's rendered-frame count at each request. Both backends
  // present a coarse frame before requesting optional planes.
  await page.addInitScript(() => {
    const scope = window as Window & {
      __e2eFetchFrames?: Record<string, number>;
      ffsplatViewers?: { getFrameCount(): number }[];
    };
    scope.__e2eFetchFrames = {};
    const originalFetch = window.fetch.bind(window);
    window.fetch = (input, init) => {
      const url =
        typeof input === "string"
          ? input
          : input instanceof URL
            ? input.href
            : input.url;
      let frames = -1;
      try {
        frames = scope.ffsplatViewers?.[0]?.getFrameCount() ?? -1;
      } catch {
        // The handle throws until initialization resolves; that is bootstrap.
      }
      scope.__e2eFetchFrames![new URL(url, location.href).pathname] = frames;
      return originalFetch(input, init);
    };
  });
  const requested: { pathname: string; startTime: number }[] = [];
  const expected = new Set(Object.values(assets));
  page.on("request", (request) => {
    const pathname = new URL(request.url()).pathname;
    if (expected.has(pathname)) {
      requested.push({ pathname, startTime: Date.now() });
    }
  });

  await page.goto(
    `/standalone/index.html${
      testInfo.project.name === "webgl2" ? "?backend=webgl2" : ""
    }`,
    { waitUntil: "commit" },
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
  releaseFirstOptional();
  const bootstrap = new Set([
    assets.manifest,
    assets.metadata,
    assets.mask,
    assets.positionCoarse,
  ]);
  expect(
    requested
      .slice(0, bootstrap.size)
      .every((request) => bootstrap.has(request.pathname)),
  ).toBe(true);

  await waitForLoaded(page);
  expect(requested).toHaveLength(expected.size);
  for (const pathname of expected) {
    expect(
      requested.filter((entry) => entry.pathname === pathname),
    ).toHaveLength(1);
  }

  const framesAtRequest = await page.evaluate(
    () =>
      (window as Window & { __e2eFetchFrames?: Record<string, number> })
        .__e2eFetchFrames ?? {},
  );
  for (const request of requested) {
    if (bootstrap.has(request.pathname)) continue;
    expect(
      framesAtRequest[request.pathname],
      `${request.pathname} was requested before the coarse frame`,
    ).toBeGreaterThanOrEqual(1);
  }

  const stage = new Map<string, number>([
    [assets.manifest, 0],
    [assets.metadata, 0],
    [assets.mask, 0],
    [assets.positionCoarse, 0],
    [assets.positionDetail, 1],
    [assets.baseColor, 2],
    [assets.opacity, 3],
    [assets.scales, 4],
    [assets.rotations, 5],
    [assets.shCentroids, 6],
    [assets.shLabels, 6],
  ]);
  for (const [previous, next] of requested
    .slice(1)
    .map((request, index) => [
      stage.get(requested[index].pathname)!,
      stage.get(request.pathname)!,
    ])) {
    expect(next).toBeGreaterThanOrEqual(previous);
  }
});
