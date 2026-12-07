import { afterEach, describe, expect, it, vi } from "vitest";

import {
  resolveSceneManifest,
  type SceneManifestV1,
} from "../src/scene-manifest.js";
import { currentDecoderPlaneNames } from "../src/scene-loader.js";
import { contentCacheKey } from "../src/viewer-cache.js";
import type { SceneSource } from "../src/backend-contracts.js";

const manifest: SceneManifestV1 = {
  version: 1,
  metadata: { url: "meta.json", bytes: 100 },
  planes: {
    mask: { url: "mask.webp", bytes: 1 },
    positionCoarse: { url: "position-coarse.webp", bytes: 2 },
    positionDetail: { url: "position-detail.webp", bytes: 3 },
    baseColor: { url: "base-color.webp", bytes: 4 },
    opacity: { url: "opacity.webp", bytes: 5 },
    scales: { url: "scales.webp", bytes: 6 },
    rotations: { url: "rotations.webp", bytes: 7 },
    shCentroids: { url: "sh-centroids.webp", bytes: 8 },
    shLabels: { url: "sh-labels.webp", bytes: 9 },
  },
};

const scene = { position: [0, 0, 0] as const, rotation: [0, 0, 0, 1] as const };

afterEach(() => vi.unstubAllGlobals());

describe("SceneManifestV1", () => {
  it("resolves plane assets relative to the manifest URL", async () => {
    const fetch = vi
      .fn()
      .mockResolvedValue(new Response(JSON.stringify(manifest)));
    vi.stubGlobal("fetch", fetch);

    const resolved = await resolveSceneManifest({
      kind: "plane",
      manifestUrl: "https://example.test/scenes/truck/scene.json",
    });

    expect(fetch).toHaveBeenCalledWith(
      "https://example.test/scenes/truck/scene.json",
    );
    expect(resolved.metadata.url).toBe(
      "https://example.test/scenes/truck/meta.json",
    );
    expect(resolved.planes.positionCoarse.url).toBe(
      "https://example.test/scenes/truck/position-coarse.webp",
    );
  });

  it("preserves embedded data URLs", async () => {
    const dataUrl = "data:image/webp;base64,AA==";
    const resolved = await resolveSceneManifest({
      kind: "embedded",
      manifest: {
        ...manifest,
        planes: { ...manifest.planes, mask: { url: dataUrl, bytes: 1 } },
      },
    });

    expect(resolved.planes.mask.url).toBe(dataUrl);
  });

  it("maps semantic planes to the current decoder planes", () => {
    expect(currentDecoderPlaneNames).toEqual({
      mask: "active_mask.webp",
      positionCoarse: "means_bytes_1.webp",
      positionDetail: "means_bytes_0.webp",
      baseColor: "f_dc.webp",
      opacity: "opacities.webp",
      scales: "scales.webp",
      rotations: "quaternions.webp",
      shCentroids: "f_rest_centroids.webp",
      shLabels: "f_rest_labels.webp",
    });
  });

  it("keeps plane and embedded cache identities distinct and stable", () => {
    const plane: SceneSource = {
      kind: "plane",
      manifestUrl: "scene.json",
      scene,
    };
    const embedded: SceneSource = { kind: "embedded", manifest, scene };

    expect(contentCacheKey(plane)).toBe(contentCacheKey(plane));
    expect(contentCacheKey(embedded)).toBe(contentCacheKey(embedded));
    expect(contentCacheKey(plane)).not.toBe(contentCacheKey(embedded));
  });
});
