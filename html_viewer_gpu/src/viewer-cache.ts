import type { PreparedScene } from "./scene-loader.js";
import type { SceneManifestV1 } from "./scene-manifest.js";
import type { DecodedGpuScene } from "./webgpu/decode-scene.js";
import type { LoadProgress } from "./sog-xt-bundle.js";
import type { SceneInput } from "./scene-input.js";

export type CacheStat = "gpuDevices";

interface CacheEntry<T, P> {
  readonly promise: Promise<T>;
  readonly subscribers: Set<(progress: P) => void>;
  readonly controller: AbortController;
  references: number;
  value?: T;
  latestProgress?: P;
}

export interface CacheLease<T> {
  readonly value: T;
  release(): void;
}

export class SharedCache<K, T, P = never> {
  readonly entries = new Map<K, CacheEntry<T, P>>();

  constructor(private readonly dispose?: (value: T) => void) {}

  async acquire(
    key: K,
    factory: (notify: (progress: P) => void, signal: AbortSignal) => Promise<T>,
    onProgress?: (progress: P) => void,
    signal?: AbortSignal,
  ): Promise<CacheLease<T>> {
    let entry = this.entries.get(key);
    if (!entry) {
      const subscribers = new Set<(progress: P) => void>();
      const controller = new AbortController();
      const created: CacheEntry<T, P> = {
        references: 0,
        subscribers,
        controller,
        promise: Promise.resolve().then(() =>
          factory((progress) => {
            created.latestProgress = progress;
            for (const subscriber of subscribers) subscriber(progress);
          }, controller.signal),
        ),
      };
      created.promise.catch(() => {
        if (this.entries.get(key) === created) this.entries.delete(key);
      });
      void created.promise.then(
        (value) => {
          created.value = value;
          if (created.references === 0 && this.entries.get(key) !== created) {
            this.dispose?.(value);
          }
        },
        () => {},
      );
      this.entries.set(key, created);
      entry = created;
    }

    entry.references += 1;
    if (onProgress) {
      entry.subscribers.add(onProgress);
      if (entry.latestProgress !== undefined) onProgress(entry.latestProgress);
    }

    let released = false;
    const release = (value?: T) => {
      if (released) return;
      released = true;
      if (onProgress) entry.subscribers.delete(onProgress);
      this.releaseEntry(key, entry, value);
    };

    return new Promise<CacheLease<T>>((resolve, reject) => {
      const abort = () => {
        release();
        const reason = signal?.reason as unknown;
        reject(
          reason instanceof Error
            ? reason
            : new DOMException("Aborted", "AbortError"),
        );
      };
      const cleanup = () => signal?.removeEventListener("abort", abort);
      if (signal?.aborted) {
        abort();
        return;
      }
      signal?.addEventListener("abort", abort, { once: true });
      entry.promise.then(
        (value) => {
          cleanup();
          if (!released) {
            resolve({ value, release: () => release(value) });
          }
        },
        (error: unknown) => {
          cleanup();
          release();
          reject(error instanceof Error ? error : new Error(String(error)));
        },
      );
    });
  }

  retain(key: K): CacheLease<T> {
    const entry = this.entries.get(key)!;
    entry.references += 1;
    let released = false;
    return {
      value: entry.value!,
      release: () => {
        if (released) return;
        released = true;
        this.releaseEntry(key, entry, entry.value);
      },
    };
  }

  private releaseEntry(key: K, entry: CacheEntry<T, P>, value?: T): void {
    entry.references -= 1;
    if (entry.references === 0 && this.entries.get(key) === entry) {
      this.entries.delete(key);
      entry.controller.abort();
      if (value !== undefined) this.dispose?.(value);
    }
  }

  get size(): number {
    return this.entries.size;
  }

  referenceCount(key: K): number {
    return this.entries.get(key)?.references ?? 0;
  }
}

export const PROGRESSIVE_CACHE_RETENTION_BUDGET_BYTES = 256_000_000;
export const PROGRESSIVE_CACHE_RETENTION_MAX_ENTRIES = 64;

interface CacheRetentionPoolOptions {
  readonly budgetBytes?: number;
  readonly maxEntries?: number;
}

type AnySharedCache = SharedCache<unknown, unknown, unknown>;

interface RetainedCacheEntry {
  readonly cache: AnySharedCache;
  readonly key: unknown;
  readonly lease: CacheLease<unknown>;
  readonly bytes: number;
  lastUsed: number;
}

export class CacheRetentionPool {
  private readonly budgetBytes: number;
  private readonly maxEntries: number;
  private readonly byCache = new Map<
    AnySharedCache,
    Map<unknown, RetainedCacheEntry>
  >();
  private retainedBytes = 0;
  private clock = 0;
  private destroyed = false;

  constructor({
    budgetBytes = PROGRESSIVE_CACHE_RETENTION_BUDGET_BYTES,
    maxEntries = PROGRESSIVE_CACHE_RETENTION_MAX_ENTRIES,
  }: CacheRetentionPoolOptions = {}) {
    this.budgetBytes = budgetBytes;
    this.maxEntries = maxEntries;
  }

  retain<K, T, P>(cache: SharedCache<K, T, P>, key: K, bytes: number): void {
    if (this.destroyed) return;
    const untypedCache = cache as unknown as AnySharedCache;
    let cacheEntries = this.byCache.get(untypedCache);
    if (!cacheEntries) {
      cacheEntries = new Map();
      this.byCache.set(untypedCache, cacheEntries);
    }
    const existing = cacheEntries.get(key);
    if (existing) {
      existing.lastUsed = ++this.clock;
      return;
    }
    const lease = cache.retain(key) as CacheLease<unknown>;
    const entry: RetainedCacheEntry = {
      cache: untypedCache,
      key,
      lease,
      bytes,
      lastUsed: ++this.clock,
    };
    cacheEntries.set(key, entry);
    this.retainedBytes += bytes;
    this.evictIfNeeded();
  }

  get size(): number {
    let count = 0;
    for (const entries of this.byCache.values()) count += entries.size;
    return count;
  }

  get bytes(): number {
    return this.retainedBytes;
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    for (const entries of this.byCache.values())
      for (const entry of entries.values()) entry.lease.release();
    this.byCache.clear();
    this.retainedBytes = 0;
  }

  private evictIfNeeded(): void {
    while (
      this.retainedBytes > this.budgetBytes ||
      this.size > this.maxEntries
    ) {
      let oldest: RetainedCacheEntry | undefined;
      for (const entries of this.byCache.values()) {
        for (const entry of entries.values()) {
          if (!oldest || entry.lastUsed < oldest.lastUsed) oldest = entry;
        }
      }
      this.remove(oldest!);
    }
  }

  private remove(entry: RetainedCacheEntry): void {
    const entries = this.byCache.get(entry.cache)!;
    entries.delete(entry.key);
    if (entries.size === 0) this.byCache.delete(entry.cache);
    this.retainedBytes -= entry.bytes;
    entry.lease.release();
  }
}

const stats: Record<CacheStat, number> = {
  gpuDevices: 0,
};

export const webGpuSceneCache = new SharedCache<
  string,
  DecodedGpuScene,
  LoadProgress
>((scene) => scene.destroy());
export const contentCache = new SharedCache<
  string,
  PreparedScene,
  LoadProgress
>();
export const progressiveManifestCache = new SharedCache<
  string,
  SceneManifestV1
>();
export const progressiveAssetCache = new SharedCache<
  string,
  Uint8Array,
  LoadProgress
>();

const embeddedManifestKeys = new WeakMap<object, number>();
let nextEmbeddedManifestKey = 0;

const embeddedManifestKey = (
  source: Extract<SceneInput, { kind: "embedded" }>,
) => {
  let key = embeddedManifestKeys.get(source.manifest);
  if (key === undefined) {
    key = nextEmbeddedManifestKey++;
    embeddedManifestKeys.set(source.manifest, key);
  }
  return key;
};

export const contentCacheKey = (source: SceneInput): string =>
  source.kind === "plane"
    ? `plane:${source.manifestUrl}`
    : `embedded:${embeddedManifestKey(source)}`;

export const decodeCacheKey = (source: SceneInput): string => {
  const content = contentCacheKey(source);
  const { position, rotation } = source.scene;
  return `${content}|p:${position.join(",")}|r:${rotation.join(",")}`;
};

export const incrementCacheStat = (name: CacheStat): void => {
  stats[name] += 1;
};

export const viewerCacheDebug = {
  stats,
  resetStats(): void {
    for (const key of Object.keys(stats) as CacheStat[]) stats[key] = 0;
  },
  get webGpuScenes(): ReadonlyMap<string, object> {
    return webGpuSceneCache.entries;
  },
  get contents(): ReadonlyMap<string, object> {
    return contentCache.entries;
  },
  get decodedRuntimeBytes(): number {
    let total = 0;
    for (const entry of webGpuSceneCache.entries.values()) {
      if (!entry.value) continue;
      for (const bytes of Object.values(entry.value.runtimeBytes))
        total += bytes;
    }
    return total;
  },
};

const debugWindow = globalThis as typeof globalThis & {
  __ffsplatViewerCache?: typeof viewerCacheDebug;
};
debugWindow.__ffsplatViewerCache = viewerCacheDebug;
