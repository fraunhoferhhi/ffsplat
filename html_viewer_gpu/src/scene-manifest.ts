export interface SceneAsset {
  readonly url: string;
  readonly bytes: number;
}

export const scenePlaneNames = [
  "mask",
  "positionCoarse",
  "positionDetail",
  "baseColor",
  "opacity",
  "scales",
  "rotations",
  "shCentroids",
  "shLabels",
] as const;

export type ScenePlaneName = (typeof scenePlaneNames)[number];

export type ScenePlaneAssets = {
  readonly [Name in ScenePlaneName]: SceneAsset;
};

export interface SceneManifestV1 {
  readonly version: 1;
  readonly metadata: SceneAsset;
  readonly planes: ScenePlaneAssets;
}

const currentLocation = (): string =>
  globalThis.location?.href ?? "http://localhost/";

const resolveAsset = (asset: SceneAsset, baseUrl?: string): SceneAsset => ({
  ...asset,
  url: baseUrl ? new URL(asset.url, baseUrl).href : asset.url,
});

export const resolveSceneManifest = async (
  source:
    | { readonly kind: "plane"; readonly manifestUrl: string }
    | { readonly kind: "embedded"; readonly manifest: SceneManifestV1 },
  signal?: AbortSignal,
): Promise<SceneManifestV1> => {
  const manifestUrl =
    source.kind === "plane"
      ? new URL(source.manifestUrl, currentLocation()).href
      : undefined;
  const manifest =
    source.kind === "plane"
      ? ((await (
          await (signal ? fetch(manifestUrl!, { signal }) : fetch(manifestUrl!))
        ).json()) as SceneManifestV1)
      : source.manifest;
  return {
    ...manifest,
    metadata: resolveAsset(manifest.metadata, manifestUrl),
    planes: Object.fromEntries(
      scenePlaneNames.map((name) => [
        name,
        resolveAsset(manifest.planes[name], manifestUrl),
      ]),
    ) as ScenePlaneAssets,
  };
};
