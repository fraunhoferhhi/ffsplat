import { describe, expect, it } from "vitest";

import type { SceneSource } from "../src/backend-contracts.js";
import {
  CacheRetentionPool,
  contentCacheKey,
  decodeCacheKey,
  SharedCache,
} from "../src/viewer-cache.js";

const source: SceneSource = {
  kind: "plane",
  manifestUrl: "scene.json",
  scene: { position: [0, 0, 0], rotation: [0, 0, 0, 1] },
};

const acquire = async (
  cache: SharedCache<string, Uint8Array>,
  key: string,
  bytes: number,
) => {
  const lease = await cache.acquire(key, () =>
    Promise.resolve(new Uint8Array(bytes)),
  );
  return lease;
};

describe("cache retention", () => {
  it("evicts the least recently used entries past the byte budget", async () => {
    const cache = new SharedCache<string, Uint8Array>();
    const retention = new CacheRetentionPool({ budgetBytes: 6 });
    const first = await acquire(cache, "first", 3);
    retention.retain(cache, "first", 3);
    first.release();
    const second = await acquire(cache, "second", 3);
    retention.retain(cache, "second", 3);
    second.release();

    retention.retain(cache, "first", 3);
    const third = await acquire(cache, "third", 3);
    retention.retain(cache, "third", 3);
    third.release();

    expect([...cache.entries.keys()]).toEqual(["first", "third"]);
    retention.destroy();
    expect(cache.size).toBe(0);
  });

  it("keeps entries below the budget and releases them on destroy", async () => {
    const cache = new SharedCache<string, Uint8Array>();
    const retention = new CacheRetentionPool({
      budgetBytes: 100,
      maxEntries: 2,
    });
    for (const key of ["a", "b"] as const) {
      const lease = await acquire(cache, key, 4);
      retention.retain(cache, key, 4);
      lease.release();
    }

    expect(retention.size).toBe(2);
    expect(retention.bytes).toBe(8);
    expect(cache.referenceCount("a")).toBe(1);
    expect(cache.referenceCount("b")).toBe(1);

    retention.destroy();
    expect(retention.size).toBe(0);
    expect(retention.bytes).toBe(0);
    expect(cache.size).toBe(0);
  });
});

describe("shared cache ownership", () => {
  it("shares one load and evicts exactly after the final lease", async () => {
    const disposed: object[] = [];
    const value = {};
    const ownedCache = new SharedCache<string, object>((entry) =>
      disposed.push(entry),
    );
    let loads = 0;
    const factory = () => {
      loads += 1;
      return Promise.resolve(value);
    };

    const [first, second] = await Promise.all([
      ownedCache.acquire("scene", factory),
      ownedCache.acquire("scene", factory),
    ]);
    expect(loads).toBe(1);
    expect(ownedCache.size).toBe(1);
    expect(ownedCache.referenceCount("scene")).toBe(2);
    first.release();
    first.release();
    expect(ownedCache.size).toBe(1);
    expect(ownedCache.referenceCount("scene")).toBe(1);
    second.release();
    expect(ownedCache.size).toBe(0);
    expect(ownedCache.referenceCount("scene")).toBe(0);
    expect(disposed).toEqual([value]);
  });

  it("returns entries and references to baseline after repeated leases", async () => {
    const cache = new SharedCache<string, object>();
    const baseline = cache.size;

    for (let index = 0; index < 5; index += 1) {
      const [first, second] = await Promise.all([
        cache.acquire("scene", () => Promise.resolve({})),
        cache.acquire("scene", () => Promise.resolve({})),
      ]);
      expect(cache.size).toBe(baseline + 1);
      expect(cache.referenceCount("scene")).toBe(2);
      first.release();
      second.release();
      expect(cache.size).toBe(baseline);
      expect(cache.referenceCount("scene")).toBe(0);
    }
  });

  it("removes rejected entries so a later acquire retries", async () => {
    const cache = new SharedCache<string, number>();
    let attempts = 0;
    await expect(
      cache.acquire("scene", () => {
        attempts += 1;
        return Promise.reject(new Error("decode failed"));
      }),
    ).rejects.toThrow("decode failed");
    const lease = await cache.acquire("scene", () => {
      attempts += 1;
      return Promise.resolve(7);
    });
    expect(attempts).toBe(2);
    expect(lease.value).toBe(7);
    lease.release();
  });

  it("shares fetched content but isolates decoded transforms", () => {
    const translated: SceneSource = {
      ...source,
      scene: { position: [2, -1, 4], rotation: [0, 0, 0, 1] },
    };
    const rotated: SceneSource = {
      ...source,
      scene: { position: [0, 0, 0], rotation: [0, 1, 0, 0] },
    };

    expect(contentCacheKey(source)).toBe(contentCacheKey(translated));
    expect(decodeCacheKey(source)).not.toBe(decodeCacheKey(translated));
    expect(decodeCacheKey(source)).not.toBe(decodeCacheKey(rotated));
  });
});
