import { readResponseBytes } from "./sog-xt-bundle.js";
import type { SogXtMeta } from "./sog-xt-bundle.js";
import { resolveSceneManifest, scenePlaneNames } from "./scene-manifest.js";
import type {
  SceneAsset,
  SceneManifestV1,
  ScenePlaneName,
} from "./scene-manifest.js";
import type { SceneInput } from "./scene-input.js";
import {
  progressiveAssetCache,
  progressiveManifestCache,
  type CacheLease,
  type CacheRetentionPool,
} from "./viewer-cache.js";

export type ProgressiveSceneStage =
  | "bootstrap"
  | "positionDetail"
  | "baseColor"
  | "opacity"
  | "scales"
  | "rotations"
  | "sh";

/** The stages after the bootstrap, each delivering one attribute. */
export type RequiredSceneStage = Exclude<ProgressiveSceneStage, "bootstrap">;

export interface ProgressiveSceneProgress {
  readonly phase: "download";
  readonly sourceKind: SceneInput["kind"];
  readonly stage: ProgressiveSceneStage;
  readonly assetNames: readonly ("metadata" | ScenePlaneName)[];
  readonly manifest: SceneManifestV1;
  readonly fraction: number;
  readonly receivedBytes: number;
  readonly receivedBytesByAsset: Readonly<Partial<Record<AssetName, number>>>;
  readonly totalBytes: number;
}

export interface ProgressiveSceneBootstrap {
  readonly manifest: SceneManifestV1;
  readonly meta: SogXtMeta;
  readonly planes: Readonly<
    Pick<Record<ScenePlaneName, Uint8Array>, "mask" | "positionCoarse">
  >;
}

type StageExtraPlanes = Partial<
  Record<RequiredSceneStage, readonly ScenePlaneName[]>
>;

export interface ProgressiveSceneRetention {
  readonly residentPlanes?: readonly ScenePlaneName[];
  readonly extraPlanesByStage?: StageExtraPlanes;
}

export interface ProgressiveSceneLoadOptions {
  readonly onBootstrapReady?: (
    bootstrap: ProgressiveSceneBootstrap,
  ) => void | Promise<void>;
  readonly onProgress?: (progress: ProgressiveSceneProgress) => void;
  readonly onStageReady?: (
    stage: RequiredSceneStage,
    planes: Readonly<Partial<Record<ScenePlaneName, Uint8Array>>>,
  ) => void | Promise<void>;
  readonly cacheRetention?: CacheRetentionPool;
  readonly retention?: ProgressiveSceneRetention;
  readonly signal?: AbortSignal;
}

type AssetName = "metadata" | ScenePlaneName;

interface LoadStage {
  readonly name: ProgressiveSceneStage;
  readonly assetNames: readonly AssetName[];
}

const loadStages: readonly LoadStage[] = [
  { name: "bootstrap", assetNames: ["metadata", "mask", "positionCoarse"] },
  { name: "positionDetail", assetNames: ["positionDetail"] },
  { name: "baseColor", assetNames: ["baseColor"] },
  { name: "opacity", assetNames: ["opacity"] },
  { name: "scales", assetNames: ["scales"] },
  { name: "rotations", assetNames: ["rotations"] },
  { name: "sh", assetNames: ["shCentroids", "shLabels"] },
];

const getAsset = (manifest: SceneManifestV1, name: AssetName): SceneAsset =>
  name === "metadata" ? manifest.metadata : manifest.planes[name];

const manifestCacheKey = (
  source: Extract<SceneInput, { readonly kind: "plane" }>,
): string =>
  new URL(source.manifestUrl, globalThis.location?.href ?? "http://localhost/")
    .href;

const loadManifest = async (
  source: SceneInput,
  signal?: AbortSignal,
): Promise<CacheLease<SceneManifestV1> | undefined> =>
  source.kind === "plane"
    ? progressiveManifestCache.acquire(
        manifestCacheKey(source),
        (_notify, fetchSignal) => resolveSceneManifest(source, fetchSignal),
        undefined,
        signal,
      )
    : undefined;

/**
 * One measurement of the whole scene, rather than one per stage.
 *
 * A stage-local fraction is arithmetically correct and useless to whoever draws
 * it: it runs zero to one seven times, so an indicator following it resets six
 * times on the way to a scene that arrives once. This tracker is created per
 * load, knows the manifest's own total, and keeps a high-water mark per asset:
 * a cache hit that reports its whole length at once must not undo a partial
 * reading of the same asset.
 *
 * `stage` and `assetNames` still say which group is in flight, and
 * `receivedBytesByAsset` still carries the detail, so a consumer that wants a
 * stage's own numbers can still add them up.
 */
const createSceneProgress = (
  manifest: SceneManifestV1,
  source: SceneInput,
  onProgress?: (progress: ProgressiveSceneProgress) => void,
) => {
  const received = new Map<AssetName, number>();
  const totalBytes = (["metadata", ...scenePlaneNames] as AssetName[]).reduce(
    (total, name) => total + getAsset(manifest, name).bytes,
    0,
  );
  let receivedBytes = 0;
  return {
    record: (name: AssetName, bytes: number): void => {
      const seen = received.get(name) ?? 0;
      if (bytes <= seen) return;
      received.set(name, bytes);
      receivedBytes += bytes - seen;
    },
    emit: (stage: LoadStage): void => {
      onProgress?.({
        phase: "download",
        sourceKind: source.kind,
        stage: stage.name,
        assetNames: stage.assetNames,
        manifest,
        fraction: totalBytes ? receivedBytes / totalBytes : 0,
        receivedBytes,
        receivedBytesByAsset: Object.fromEntries(received),
        totalBytes,
      });
    },
  };
};

type SceneProgress = ReturnType<typeof createSceneProgress>;

const loadStage = async (
  manifest: SceneManifestV1,
  source: SceneInput,
  stage: LoadStage,
  progress?: SceneProgress,
  signal?: AbortSignal,
): Promise<ReadonlyMap<AssetName, CacheLease<Uint8Array>>> => {
  const results = await Promise.allSettled(
    stage.assetNames.map(async (name) => {
      const asset = getAsset(manifest, name);
      const lease = await progressiveAssetCache.acquire(
        asset.url,
        async (notify, fetchSignal) =>
          new Uint8Array(
            await readResponseBytes(
              fetch(asset.url, { signal: fetchSignal }),
              notify,
            ),
          ),
        (received) => {
          progress?.record(name, received.receivedBytes ?? 0);
          progress?.emit(stage);
        },
        signal,
      );
      progress?.record(name, lease.value.byteLength);
      progress?.emit(stage);
      return [name, lease] as const;
    }),
  );
  const failure = results.find(
    (result): result is PromiseRejectedResult => result.status === "rejected",
  );
  if (failure) {
    for (const result of results) {
      if (result.status === "fulfilled") result.value[1].release();
    }
    throw failure.reason;
  }
  return new Map(
    results.map((result) => {
      if (result.status !== "fulfilled") throw new Error("Unreachable");
      return result.value;
    }),
  );
};

export const loadProgressiveScene = async (
  source: SceneInput,
  options: ProgressiveSceneLoadOptions = {},
): Promise<void> => {
  const heldPlanes = new Map<ScenePlaneName, CacheLease<Uint8Array>>();
  const manifestLease = await loadManifest(source, options.signal);
  const planes: Partial<Record<ScenePlaneName, Uint8Array>> = {};
  const completedStages = new Set<ProgressiveSceneStage>();
  let manifest: SceneManifestV1 | undefined;
  // Released bytes go to the retention pool, so the next load of this scene,
  // including the one that retries a failed load, takes them from the cache.
  const releaseAsset = (name: AssetName, lease: CacheLease<Uint8Array>) => {
    options.cacheRetention?.retain(
      progressiveAssetCache,
      getAsset(manifest!, name).url,
      lease.value.byteLength,
    );
    lease.release();
  };
  const extraPlanes = (stage: ProgressiveSceneStage) =>
    options.retention?.extraPlanesByStage?.[stage as RequiredSceneStage] ?? [];
  const shouldHold = (name: ScenePlaneName) =>
    options.retention?.residentPlanes?.includes(name) ||
    loadStages.some(
      (stage) =>
        !completedStages.has(stage.name) &&
        extraPlanes(stage.name).includes(name),
    );
  const hold = (leases: ReadonlyMap<AssetName, CacheLease<Uint8Array>>) => {
    for (const [name, lease] of leases) {
      if (name === "metadata") {
        releaseAsset(name, lease);
        continue;
      }
      planes[name] = lease.value;
      heldPlanes.set(name, lease);
    }
  };
  const releaseUnneeded = () => {
    for (const [name, lease] of heldPlanes) {
      if (shouldHold(name)) continue;
      delete planes[name];
      heldPlanes.delete(name);
      releaseAsset(name, lease);
    }
  };
  try {
    manifest = manifestLease?.value ?? (await resolveSceneManifest(source));
    const progress = createSceneProgress(manifest, source, options.onProgress);
    const bootstrap = await loadStage(
      manifest,
      source,
      loadStages[0],
      progress,
      options.signal,
    );
    const meta = JSON.parse(
      new TextDecoder().decode(bootstrap.get("metadata")!.value),
    ) as SogXtMeta;
    hold(bootstrap);
    await options.onBootstrapReady?.({
      manifest,
      meta,
      planes: { mask: planes.mask!, positionCoarse: planes.positionCoarse! },
    });
    completedStages.add("bootstrap");
    releaseUnneeded();
    // A stage's handler is handed every plane it reads: its own, the resident
    // ones, and the extra planes it declares, which earlier stages held for it.
    for (const stage of loadStages.slice(1)) {
      hold(await loadStage(manifest, source, stage, progress, options.signal));
      await options.onStageReady?.(stage.name as RequiredSceneStage, planes);
      completedStages.add(stage.name);
      releaseUnneeded();
    }
  } finally {
    if (manifestLease && source.kind === "plane") {
      options.cacheRetention?.retain(
        progressiveManifestCache,
        manifestCacheKey(source),
        new TextEncoder().encode(JSON.stringify(manifestLease.value))
          .byteLength,
      );
    }
    manifestLease?.release();
    for (const [name, lease] of heldPlanes) releaseAsset(name, lease);
    heldPlanes.clear();
    for (const name of Object.keys(planes) as ScenePlaneName[])
      delete planes[name];
  }
};

export const loadProgressiveScenePlanes = async (
  source: SceneInput,
  options: ProgressiveSceneLoadOptions = {},
) => {
  let scene!: ProgressiveSceneBootstrap & {
    readonly planes: Record<ScenePlaneName, Uint8Array>;
  };
  await loadProgressiveScene(source, {
    ...options,
    onBootstrapReady: async (next) => {
      scene = {
        ...next,
        planes: { ...next.planes } as Record<ScenePlaneName, Uint8Array>,
      };
      await options.onBootstrapReady?.(next);
    },
    onStageReady: async (stage, stagePlanes) => {
      Object.assign(scene.planes, stagePlanes);
      await options.onStageReady?.(stage, stagePlanes);
    },
  });
  return scene;
};
