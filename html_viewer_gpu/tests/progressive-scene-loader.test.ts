import { afterEach, describe, expect, it, vi } from "vitest";

import {
  loadProgressiveScene,
  type ProgressiveSceneProgress,
} from "../src/progressive-scene-loader.js";
import type { SceneManifestV1, ScenePlaneName } from "../src/scene-manifest.js";
import {
  CacheRetentionPool,
  progressiveAssetCache,
  progressiveManifestCache,
} from "../src/viewer-cache.js";

const planeNames = [
  "mask",
  "positionCoarse",
  "positionDetail",
  "baseColor",
  "opacity",
  "scales",
  "rotations",
  "shCentroids",
  "shLabels",
] as const satisfies readonly ScenePlaneName[];

const assetNames = ["metadata", ...planeNames] as const;
type AssetName = (typeof assetNames)[number];

const createFixture = () => {
  const manifestUrl = "https://example.test/truck/scene.json";
  const bytes = new Map<AssetName, Uint8Array>([
    ["metadata", new TextEncoder().encode("{}")],
    ...planeNames.map(
      (name, index) =>
        [name, new Uint8Array(index === 2 ? [1, 2, 3] : [index + 1])] as const,
    ),
  ]);
  const url = (name: AssetName) => `https://example.test/truck/${name}`;
  const manifest: SceneManifestV1 = {
    version: 1,
    metadata: {
      url: url("metadata"),
      bytes: bytes.get("metadata")!.byteLength,
    },
    planes: Object.fromEntries(
      planeNames.map((name) => [
        name,
        { url: url(name), bytes: bytes.get(name)!.byteLength },
      ]),
    ) as SceneManifestV1["planes"],
  };
  return { bytes, manifest, manifestUrl, url };
};

const streamResponse = (chunks: readonly Uint8Array[]) =>
  new Response(
    new ReadableStream<Uint8Array>({
      start(controller) {
        for (const chunk of chunks) controller.enqueue(chunk);
        controller.close();
      },
    }),
  );

const installFetch = (
  fixture: ReturnType<typeof createFixture>,
  chunks: Partial<Record<AssetName, readonly Uint8Array[]>> = {},
) => {
  const requested: string[] = [];
  const fetch = vi.fn((input: string) => {
    requested.push(input);
    if (input === fixture.manifestUrl) {
      return new Response(JSON.stringify(fixture.manifest));
    }
    const name = assetNames.find(
      (candidate) => input === fixture.url(candidate),
    )!;
    return streamResponse(chunks[name] ?? [fixture.bytes.get(name)!]);
  });
  vi.stubGlobal("fetch", fetch);
  return requested;
};

afterEach(() => vi.unstubAllGlobals());

describe("loadProgressiveScene", () => {
  it("waits for the bootstrap handoff before requesting later planes", async () => {
    const fixture = createFixture();
    const requested = installFetch(fixture);
    let releaseBootstrap!: () => void;
    const bootstrapGate = new Promise<void>((resolve) => {
      releaseBootstrap = resolve;
    });
    let bootstrapReady!: () => void;
    const bootstrapReached = new Promise<void>((resolve) => {
      bootstrapReady = resolve;
    });

    const loading = loadProgressiveScene(
      {
        kind: "plane",
        manifestUrl: fixture.manifestUrl,
        scene: { position: [0, 0, 0], rotation: [0, 0, 0, 1] },
      },
      {
        onBootstrapReady: (bootstrap) => {
          expect(bootstrap.planes.mask).toEqual(new Uint8Array([1]));
          expect(bootstrap.planes.positionCoarse).toEqual(new Uint8Array([2]));
          bootstrapReady();
          return bootstrapGate;
        },
      },
    );

    await bootstrapReached;
    expect(requested).toEqual([
      fixture.manifestUrl,
      fixture.url("metadata"),
      fixture.url("mask"),
      fixture.url("positionCoarse"),
    ]);

    releaseBootstrap();
    await loading;
  });

  it("loads later stages in order and pairs the SH assets", async () => {
    const fixture = createFixture();
    const requested = installFetch(fixture);
    const progress: ProgressiveSceneProgress[] = [];

    await loadProgressiveScene(
      {
        kind: "plane",
        manifestUrl: fixture.manifestUrl,
        scene: { position: [0, 0, 0], rotation: [0, 0, 0, 1] },
      },
      { onProgress: (state) => progress.push(state) },
    );

    expect(requested.slice(4)).toEqual([
      fixture.url("positionDetail"),
      fixture.url("baseColor"),
      fixture.url("opacity"),
      fixture.url("scales"),
      fixture.url("rotations"),
      fixture.url("shCentroids"),
      fixture.url("shLabels"),
    ]);
    const firstOfStage = progress.filter(
      (state, index) => progress[index - 1]?.stage !== state.stage,
    );
    expect(
      firstOfStage.map((state) => [state.stage, state.assetNames]),
    ).toEqual([
      ["bootstrap", ["metadata", "mask", "positionCoarse"]],
      ["positionDetail", ["positionDetail"]],
      ["baseColor", ["baseColor"]],
      ["opacity", ["opacity"]],
      ["scales", ["scales"]],
      ["rotations", ["rotations"]],
      ["sh", ["shCentroids", "shLabels"]],
    ]);
  });

  it("measures the scene once, so the fraction never goes backwards", async () => {
    const fixture = createFixture();
    installFetch(fixture, {
      // Two chunks, so a partial reading exists to be superseded.
      positionDetail: [new Uint8Array([1]), new Uint8Array([2, 3])],
    });
    const progress: ProgressiveSceneProgress[] = [];

    await loadProgressiveScene(
      {
        kind: "plane",
        manifestUrl: fixture.manifestUrl,
        scene: { position: [0, 0, 0], rotation: [0, 0, 0, 1] },
      },
      { onProgress: (state) => progress.push(state) },
    );

    // Seven stages used to mean seven ramps from zero, which is what made an
    // indicator drawn from this reset six times per scene.
    const fractions = progress.map((state) => state.fraction);
    expect(
      fractions.every(
        (fraction, index) => fraction >= (fractions[index - 1] ?? 0),
      ),
    ).toBe(true);
    expect(fractions.at(-1)).toBe(1);
    // The total is the manifest's, not the stage's, from the very first reading.
    const total = [...fixture.bytes.values()].reduce(
      (sum, bytes) => sum + bytes.byteLength,
      0,
    );
    expect(new Set(progress.map((state) => state.totalBytes))).toEqual(
      new Set([total]),
    );
    expect(progress.at(-1)!.receivedBytes).toBe(total);
  });

  it("passes cumulative planes so shared runtime buffers preserve earlier attributes", async () => {
    const fixture = createFixture();
    installFetch(fixture);
    const stagePlanes: Array<[string, string[]]> = [];

    await loadProgressiveScene(
      {
        kind: "plane",
        manifestUrl: fixture.manifestUrl,
        scene: { position: [0, 0, 0], rotation: [0, 0, 0, 1] },
      },
      {
        retention: {
          residentPlanes: [
            "mask",
            "positionCoarse",
            "positionDetail",
            "baseColor",
          ],
        },
        onStageReady: (stage, planes) => {
          stagePlanes.push([stage, Object.keys(planes).sort()]);
        },
      },
    );

    expect(stagePlanes.find(([stage]) => stage === "opacity")?.[1]).toEqual([
      "baseColor",
      "mask",
      "opacity",
      "positionCoarse",
      "positionDetail",
    ]);
    expect([...progressiveAssetCache.entries.keys()]).toEqual([]);
  });

  it("releases runtime planes after their upload handoff", async () => {
    const fixture = createFixture();
    installFetch(fixture);
    const stagePlanes: Array<[string, string[]]> = [];
    const cachedAssets: Array<[string, string[]]> = [];

    await loadProgressiveScene(
      {
        kind: "plane",
        manifestUrl: fixture.manifestUrl,
        scene: { position: [0, 0, 0], rotation: [0, 0, 0, 1] },
      },
      {
        retention: {
          residentPlanes: ["mask", "positionCoarse"],
          extraPlanesByStage: { opacity: ["baseColor"] },
        },
        onStageReady: (stage, planes) => {
          stagePlanes.push([stage, Object.keys(planes).sort()]);
          cachedAssets.push([
            stage,
            [...progressiveAssetCache.entries.keys()]
              .map(
                (url) => assetNames.find((name) => fixture.url(name) === url)!,
              )
              .sort(),
          ]);
        },
      },
    );

    expect(stagePlanes).toEqual([
      ["positionDetail", ["mask", "positionCoarse", "positionDetail"]],
      ["baseColor", ["baseColor", "mask", "positionCoarse"]],
      ["opacity", ["baseColor", "mask", "opacity", "positionCoarse"]],
      ["scales", ["mask", "positionCoarse", "scales"]],
      ["rotations", ["mask", "positionCoarse", "rotations"]],
      ["sh", ["mask", "positionCoarse", "shCentroids", "shLabels"]],
    ]);
    expect(cachedAssets).toEqual([
      ["positionDetail", ["mask", "positionCoarse", "positionDetail"]],
      ["baseColor", ["baseColor", "mask", "positionCoarse"]],
      ["opacity", ["baseColor", "mask", "opacity", "positionCoarse"]],
      ["scales", ["mask", "positionCoarse", "scales"]],
      ["rotations", ["mask", "positionCoarse", "rotations"]],
      ["sh", ["mask", "positionCoarse", "shCentroids", "shLabels"]],
    ]);
    expect(progressiveAssetCache.size).toBe(0);
  });

  it("retains manifest and asset bytes for a later scene load", async () => {
    const fixture = createFixture();
    const requested = installFetch(fixture);
    const retention = new CacheRetentionPool();
    const source = {
      kind: "plane" as const,
      manifestUrl: fixture.manifestUrl,
      scene: {
        position: [0, 0, 0],
        rotation: [0, 0, 0, 1],
      } as const,
    };

    await loadProgressiveScene(source, { cacheRetention: retention });
    const firstRequests = [...requested];
    await loadProgressiveScene(source, { cacheRetention: retention });

    expect(requested).toEqual(firstRequests);
    expect(progressiveManifestCache.size).toBe(1);
    expect(progressiveAssetCache.size).toBe(assetNames.length);

    retention.destroy();
    expect(progressiveManifestCache.size).toBe(0);
    expect(progressiveAssetCache.size).toBe(0);
  });

  it("fails the whole load on one plane and keeps the rest for the retry", async () => {
    const fixture = createFixture();
    const requested = installFetch(fixture);
    const reachable = globalThis.fetch;
    let blocked = true;
    vi.stubGlobal("fetch", (input: string) =>
      blocked && input === fixture.url("scales")
        ? Promise.reject(new Error("scales unavailable"))
        : reachable(input),
    );
    const retention = new CacheRetentionPool();
    const source = {
      kind: "plane" as const,
      manifestUrl: fixture.manifestUrl,
      scene: { position: [0, 0, 0] as const, rotation: [0, 0, 0, 1] as const },
    };
    const reached: string[] = [];

    await expect(
      loadProgressiveScene(source, {
        cacheRetention: retention,
        onStageReady: (stage) => void reached.push(stage),
      }),
    ).rejects.toThrow("scales unavailable");
    expect(reached).toEqual(["positionDetail", "baseColor", "opacity"]);

    blocked = false;
    const firstAttempt = requested.length;
    await loadProgressiveScene(source, { cacheRetention: retention });
    expect(requested.slice(firstAttempt).sort()).toEqual(
      (["scales", "rotations", "shCentroids", "shLabels"] as const)
        .map(fixture.url)
        .sort(),
    );

    retention.destroy();
    expect(progressiveManifestCache.size).toBe(0);
    expect(progressiveAssetCache.size).toBe(0);
  });

  it("reports exact integer bytes, per asset and in total", async () => {
    const fixture = createFixture();
    installFetch(fixture, {
      positionDetail: [new Uint8Array([1]), new Uint8Array([2, 3])],
    });
    const progress: ProgressiveSceneProgress[] = [];

    await loadProgressiveScene(
      {
        kind: "plane",
        manifestUrl: fixture.manifestUrl,
        scene: { position: [0, 0, 0], rotation: [0, 0, 0, 1] },
      },
      { onProgress: (state) => progress.push(state) },
    );

    // The stage's own numbers are still recoverable from the per-asset detail,
    // which is the field that kept its meaning when `fraction` grew to the scene.
    const detail = progress.filter((state) => state.stage === "positionDetail");
    expect(
      detail.map((state) => state.receivedBytesByAsset.positionDetail ?? 0),
    ).toEqual([0, 1, 3, 3]);
    expect(
      progress.every((state) => Number.isInteger(state.receivedBytes)),
    ).toBe(true);
    expect(progress.every((state) => Number.isInteger(state.totalBytes))).toBe(
      true,
    );
  });

  it("shares concurrent scene fetches and releases every asset afterward", async () => {
    const fixture = createFixture();
    const requested = installFetch(fixture);
    const source = {
      kind: "plane" as const,
      manifestUrl: fixture.manifestUrl,
      scene: { position: [0, 0, 0] as const, rotation: [0, 0, 0, 1] as const },
    };

    await Promise.all([
      loadProgressiveScene(source),
      loadProgressiveScene(source),
    ]);

    expect(requested).toEqual([
      fixture.manifestUrl,
      ...assetNames.map((name) => fixture.url(name)),
    ]);
    expect(progressiveManifestCache.size).toBe(0);
    expect(progressiveAssetCache.size).toBe(0);
  });
});
