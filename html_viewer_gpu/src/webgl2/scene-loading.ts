import {
  createProgressiveDecodedScenePayload,
  type DecodedScenePayload,
} from "../decoded-scene.js";
import type { ProgressiveDecodedPlane } from "../sog-xt-splats.js";
import {
  decodeTextureEntries,
  type BundleFile,
  type DecodedTexture,
  type SogXtMeta,
} from "../sog-xt-bundle.js";
import { currentDecoderFilenames } from "../scene-loader.js";
import {
  loadProgressiveScene,
  type RequiredSceneStage,
} from "../progressive-scene-loader.js";
import { scenePlaneNames, type ScenePlaneName } from "../scene-manifest.js";
import type { DecodedSplats } from "../sog-xt-splats.js";
import type { CacheRetentionPool } from "../viewer-cache.js";
import type { BackendLoadOptions, SceneSource } from "../backend-contracts.js";

export type DecodedSplatScene = DecodedScenePayload & {
  readonly splats: DecodedSplats;
};

export interface LoadedWebGl2Scene {
  decoded: DecodedSplatScene;
  readonly controller: AbortController;
  readonly coarseFrame: Promise<void>;
  readonly resolveCoarseFrame: () => void;
  readonly fullPositions: Float32Array<ArrayBuffer>;
  readonly positionDetailDelta: Float32Array<ArrayBuffer>;
}

export interface SceneLoadingOptions<ReadyValue> extends BackendLoadOptions {
  readonly cacheRetention?: CacheRetentionPool;
  readonly isDestroyed: () => boolean;
  readonly onSceneReady: (scene: LoadedWebGl2Scene) => ReadyValue;
  readonly onSceneStageReady?: (
    stage: RequiredSceneStage,
    scene: LoadedWebGl2Scene,
  ) => void | Promise<void>;
  readonly onError: (error: unknown) => void;
  readonly onStreamComplete?: () => void;
  readonly onStreamFailed?: (error: unknown) => void;
}

const decodeProgressiveTextures = async (
  meta: SogXtMeta,
  planes: Readonly<Partial<Record<ScenePlaneName, Uint8Array>>>,
  knownFilenames: ReadonlyMap<string, unknown> = new Map(),
): Promise<readonly DecodedTexture[]> => {
  const filenamesByPlane = currentDecoderFilenames(meta);
  const files = new Map<string, BundleFile>(
    scenePlaneNames.flatMap((name) => {
      const data = planes[name];
      if (!data) return [];
      const filename = filenamesByPlane[name];
      if (knownFilenames.has(filename)) return [];
      return [[filename, { filename, compression: "store", data }]];
    }),
  );
  return decodeTextureEntries(files, [...files.keys()]);
};

export const loadWebGl2Scene = <ReadyValue>(
  source: SceneSource,
  {
    signal,
    cacheRetention,
    progressiveReveal = true,
    onProgress,
    onStageReady,
    isDestroyed,
    onSceneReady,
    onSceneStageReady,
    onError,
    onStreamComplete,
    onStreamFailed,
  }: SceneLoadingOptions<ReadyValue>,
): Promise<ReadyValue> => {
  const controller = new AbortController();
  let resolveCoarseFrame!: () => void;
  const coarseFrame = new Promise<void>((resolve) => {
    resolveCoarseFrame = resolve;
  });
  return new Promise<ReadyValue>((resolve, reject) => {
    let state: LoadedWebGl2Scene | null = null;
    let settled = false;
    const removeAbortListener = () =>
      signal?.removeEventListener("abort", abort);
    const resolveLoad = (value: ReadyValue) => {
      if (settled) return;
      settled = true;
      removeAbortListener();
      resolve(value);
    };
    const rejectLoad = (error: unknown) => {
      if (settled) return;
      settled = true;
      removeAbortListener();
      reject(error instanceof Error ? error : new Error(String(error)));
    };
    const abort = () => {
      controller.abort();
      rejectLoad(new Error("Scene load aborted"));
    };
    if (signal?.aborted) {
      abort();
      return;
    }
    signal?.addEventListener("abort", abort, { once: true });
    let meta: SogXtMeta | null = null;
    const decodedTextures = new Map<string, DecodedTexture>();
    const appendDecodedTextures = (textures: readonly DecodedTexture[]) => {
      for (const texture of textures)
        decodedTextures.set(texture.filename, texture);
    };
    const createDecodedScene = (
      previous?: DecodedSplatScene,
      changedPlanes?: Iterable<ProgressiveDecodedPlane>,
    ): DecodedSplatScene => {
      const decoded = createProgressiveDecodedScenePayload({
        meta: meta!,
        textures: [...decodedTextures.values()],
        scene: source.scene,
        previous,
        changedPlanes,
      });
      if (!decoded.splats) {
        throw new Error("WebGL2 scene decode did not produce splats");
      }
      return decoded as DecodedSplatScene;
    };
    void loadProgressiveScene(source, {
      signal: controller.signal,
      cacheRetention,
      onProgress,
      // WebGL2 incrementally decodes accumulated plane bytes for each
      // refinement, so it retains every plane; WebGPU updates its resident
      // GPU scene directly.
      retention: { residentPlanes: scenePlaneNames },
      onBootstrapReady: async (bootstrap) => {
        meta = bootstrap.meta;
        appendDecodedTextures(
          await decodeProgressiveTextures(meta, bootstrap.planes),
        );
        const decoded = createDecodedScene();
        if (isDestroyed() || controller.signal.aborted) {
          throw new Error("Scene load aborted");
        }
        const splats = decoded.splats;
        state = {
          decoded,
          controller,
          coarseFrame,
          resolveCoarseFrame,
          fullPositions: Float32Array.from(splats.means),
          positionDetailDelta: Float32Array.from(
            splats.positionDetailDelta ?? new Float32Array(splats.means.length),
          ),
        };
        resolveLoad(onSceneReady(state));
        if (!progressiveReveal) resolveCoarseFrame();
        await coarseFrame;
      },
      onStageReady: async (stage, planes) => {
        if (!state || controller.signal.aborted || isDestroyed()) return;
        appendDecodedTextures(
          await decodeProgressiveTextures(meta!, planes, decodedTextures),
        );
        const decoded = createDecodedScene(state.decoded, [stage]);
        state.decoded = decoded;
        if (stage === "positionDetail") {
          state.fullPositions.set(decoded.splats.means);
          if (decoded.splats.positionDetailDelta) {
            state.positionDetailDelta.set(decoded.splats.positionDetailDelta);
          } else {
            state.positionDetailDelta.fill(0);
          }
        }
        await onSceneStageReady?.(stage, state);
        onStageReady?.(stage);
      },
    })
      .then(() => onStreamComplete?.())
      .catch((error: unknown) => {
        onStreamFailed?.(error);
        if (controller.signal.aborted) {
          rejectLoad(error);
          return;
        }
        if (state) onError(error);
        else rejectLoad(error);
      });
  });
};
