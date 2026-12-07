import { createGpuContext, WebGpuUnavailableError } from "./gpu-context.js";
import { createPresenter } from "./present.js";
import {
  loadProgressiveSceneToGpu,
  updateProgressiveGpuScene,
} from "../scene-loader.js";
import { createSceneRenderer } from "./scene-renderer.js";
import {
  CAMERA_FIT_MAX_SAMPLES,
  fitCameraToScene as fitCameraPositions,
} from "../camera-fit.js";
import type { DecodedGpuScene } from "./decode-scene.js";
import { POSITION_RECORD_F32 } from "./decode-shaders.js";
import { readbackBuffer } from "./readback.js";
import type { SogXtMeta } from "../sog-xt-bundle.js";
import { createFrameTimer, type FrameTimer } from "../timing-hud.js";
import {
  CacheRetentionPool,
  decodeCacheKey,
  webGpuSceneCache,
} from "../viewer-cache.js";
import type { CacheLease } from "../viewer-cache.js";
import { loadProgressiveScene } from "../progressive-scene-loader.js";
import type {
  BackendCamera,
  RenderOptions,
  RenderingSettings,
} from "../render-types.js";
import type {
  BackendOptions,
  BackendSceneEntry,
  BackendSceneHandle,
  RendererBackend,
} from "../backend-contracts.js";
import type { RequiredSceneStage } from "../progressive-scene-loader.js";
import {
  attributeFadeAt,
  attributeForStage,
  RENDER_ATTRIBUTE_KEYS,
  combinePositionDetailFade,
} from "../viewer-attributes.js";
import {
  MORPH_READY_STAGES,
  createMorphReadiness,
} from "../viewer-morph-readiness.js";
import { createRevealSchedule } from "../viewer-reveal.js";
import type { RevealSchedule } from "../viewer-reveal.js";

export { WebGpuUnavailableError };
export { createHud } from "../timing-hud.js";

const STAGES = ["stage1", "prep", "sort", "draw", "blit"] as const;

interface WebGpuSceneState {
  readonly decoded: DecodedGpuScene;
  readonly decodedLease: CacheLease<DecodedGpuScene>;
  readonly meta: SogXtMeta;
  readonly controller: AbortController;
  readonly coarseFrame: Promise<void>;
  resolveCoarseFrame(): void;
  positionDetailStartedAt: number | null;
  readonly attributeStartedAt: (number | null)[];
  /** Which stages have landed, and when their group's fade may begin. */
  readonly reveal: RevealSchedule;
}

/**
 * Hand a landed stage to the scene's reveal schedule and write back whatever it
 * says is now revealed.
 *
 * Nothing happens for a stage whose group is still incomplete — a stage with no
 * start time renders at fade 0, which is the honest picture of an attribute that
 * has not arrived. The whole group is written at once when the last of it lands.
 */
const applyReveal = (
  state: WebGpuSceneState,
  stage: RequiredSceneStage,
): void => {
  for (const revealed of state.reveal.settle(stage)) {
    if (revealed.stage === "positionDetail") {
      state.positionDetailStartedAt = revealed.startedAt;
      continue;
    }
    // `attributeStartedAt` is indexed like the renderer's attribute fades;
    // `positionDetail` has its own slot above because it fades the position
    // buffer rather than an attribute.
    const slot = RENDER_ATTRIBUTE_KEYS.indexOf(
      attributeForStage(revealed.stage),
    );
    state.attributeStartedAt[slot] = revealed.startedAt;
  }
};

const CAMERA_FIT_CHUNK_RECORDS = 256;

const readPositionSample = async (
  device: GPUDevice,
  decoded: DecodedGpuScene,
): Promise<Float32Array<ArrayBuffer>> => {
  const sampleCount = Math.min(decoded.activeCount, CAMERA_FIT_MAX_SAMPLES);
  const bytesPerRecord = POSITION_RECORD_F32 * 4;
  const byteLength = sampleCount * bytesPerRecord;
  return readbackBuffer(
    device,
    { size: byteLength },
    (staging, encoder) => {
      if (decoded.activeCount <= CAMERA_FIT_MAX_SAMPLES) {
        encoder.copyBufferToBuffer(
          decoded.positions,
          0,
          staging,
          0,
          byteLength,
        );
      } else {
        // Positions are spatially coherent, so spread chunks across the buffer instead of using a biased prefix.
        const chunkCount = Math.ceil(sampleCount / CAMERA_FIT_CHUNK_RECORDS);
        for (let chunkIndex = 0; chunkIndex < chunkCount; chunkIndex += 1) {
          const destinationRecord = chunkIndex * CAMERA_FIT_CHUNK_RECORDS;
          const recordCount = Math.min(
            CAMERA_FIT_CHUNK_RECORDS,
            sampleCount - destinationRecord,
          );
          const sourceRecord = Math.floor(
            (chunkIndex * decoded.activeCount) / chunkCount,
          );
          encoder.copyBufferToBuffer(
            decoded.positions,
            sourceRecord * bytesPerRecord,
            staging,
            destinationRecord * bytesPerRecord,
            recordCount * bytesPerRecord,
          );
        }
      }
    },
    (range) => new Float32Array(range.slice(0)),
  );
};

const fitCameraToDecodedScene = async (
  device: GPUDevice,
  decoded: DecodedGpuScene,
  fovDegrees: number,
) => {
  const positions = await readPositionSample(device, decoded);
  return fitCameraPositions(
    positions,
    POSITION_RECORD_F32,
    positions.length / POSITION_RECORD_F32,
    fovDegrees,
  );
};

export const createWebGpuBackend = async (
  canvas: HTMLCanvasElement,
  {
    timingEnabled = false,
    progressiveReveal = true,
    clearColor,
    rendering,
    onContextLost,
  }: BackendOptions = {},
): Promise<RendererBackend> => {
  const initialRendering: Required<RenderingSettings> = {
    radiusClip: rendering?.radiusClip ?? 0,
    accumulation: rendering?.accumulation ?? "float16",
  };
  let activeRendering = initialRendering;
  let sceneFormat: GPUTextureFormat =
    activeRendering.accumulation === "float16" ? "rgba16float" : "rgba8unorm";
  const errors: string[] = [];
  const cacheRetention = new CacheRetentionPool();
  const states = new Map<BackendSceneHandle, WebGpuSceneState>();
  // The viewer's own teardown unsubscribes before it destroys the shared
  // device, so every loss that reaches this listener is a real one.
  const context = await createGpuContext({
    onDeviceLost: (info) =>
      onContextLost?.(info.message || `GPU device lost (${info.reason})`),
  });
  const device = context.device;
  const frameTimer: FrameTimer | null = timingEnabled
    ? createFrameTimer(device, STAGES)
    : null;
  const hasTimestampQuery = context.hasTimestampQuery;
  const onUncapturedError = (event: GPUUncapturedErrorEvent): void => {
    errors.push(event.error.message);
  };
  device.addEventListener("uncapturederror", onUncapturedError);
  let presenter: ReturnType<typeof createPresenter> | null = createPresenter(
    device,
    canvas,
    { sceneFormat },
  );
  let renderer: ReturnType<typeof createSceneRenderer> | null = null;
  let activeScenes: BackendSceneEntry[] = [];
  let retiredRenderers: ReturnType<typeof createSceneRenderer>[] = [];
  let lastCamera: BackendCamera | null = null;
  let lastRenderOptions: RenderOptions | undefined;
  let progressiveFrame: number | null = null;
  // The cull inputs the current survivor list was built with; null while a new
  // renderer has none.
  let sortedCullInputs: readonly number[] | null = null;
  let renderingSettingsUpdate = Promise.resolve();
  let destroyed = false;

  const hasProgressiveFade = () =>
    [...states.values()].some(
      (state) =>
        (state.positionDetailStartedAt !== null &&
          attributeFadeAt(state.positionDetailStartedAt) < 1) ||
        state.attributeStartedAt.some(
          (startedAt) => startedAt !== null && attributeFadeAt(startedAt) < 1,
        ),
    );

  const requestProgressiveFrame = () => {
    if (!lastCamera || progressiveFrame !== null || !hasProgressiveFade())
      return;
    progressiveFrame = requestAnimationFrame(() => {
      progressiveFrame = null;
      if (!renderer) return;
      backend.renderFrame(lastCamera!, {
        ...lastRenderOptions,
        // renderFrame re-sorts when a fade changes which splats survive.
        sort: false,
      });
      requestProgressiveFrame();
    });
  };

  const cancelProgressiveFrame = () => {
    if (progressiveFrame === null) return;
    cancelAnimationFrame(progressiveFrame);
    progressiveFrame = null;
  };

  const applyRenderingSettings = async (
    settings: RenderingSettings,
  ): Promise<void> => {
    if (destroyed) return;
    const nextRendering: Required<RenderingSettings> = {
      ...activeRendering,
      ...settings,
    };
    const nextSceneFormat: GPUTextureFormat =
      nextRendering.accumulation === "float16" ? "rgba16float" : "rgba8unorm";
    if (
      nextRendering.radiusClip === activeRendering.radiusClip &&
      nextRendering.accumulation === activeRendering.accumulation
    )
      return;

    const targetRenderer = renderer;
    if (targetRenderer) {
      await targetRenderer.setRenderingSettings(nextRendering);
    } else if (presenter) {
      presenter.setSceneFormat(nextSceneFormat);
    } else {
      return;
    }
    if (targetRenderer !== renderer && renderer) {
      await renderer.setRenderingSettings(nextRendering);
    }
    if (destroyed) return;
    activeRendering = nextRendering;
    sceneFormat = nextSceneFormat;
  };

  const setRenderingSettings = (settings: RenderingSettings): Promise<void> => {
    const update = renderingSettingsUpdate.then(() =>
      applyRenderingSettings(settings),
    );
    renderingSettingsUpdate = update.catch(() => {});
    return update;
  };

  const prepareRenderingSettings = (
    settings?: readonly RenderingSettings[],
  ): Promise<void> => {
    const update = renderingSettingsUpdate.then(() => {
      if (destroyed) return;
      return renderer?.prepareRenderingSettings(settings);
    });
    renderingSettingsUpdate = update.catch(() => {});
    return update;
  };

  const backend: RendererBackend = {
    kind: "webgpu",
    errors,

    loadScene(
      source,
      {
        signal,
        progressiveReveal: loadProgressiveReveal = progressiveReveal,
        requiredStages,
        onProgress,
        onStageReady,
      } = {},
    ) {
      const morphReadyStages = new Set(requiredStages ?? MORPH_READY_STAGES);
      const morphReadiness = createMorphReadiness(morphReadyStages);
      const handle = { id: Symbol("webgpu-scene"), source };
      let resolveStream!: () => void;
      let rejectStream!: (error: unknown) => void;
      const streamComplete = new Promise<void>((resolve, reject) => {
        resolveStream = resolve;
        rejectStream = reject;
      });
      void streamComplete.catch(() => {});
      const controller = new AbortController();
      controller.signal.addEventListener(
        "abort",
        () => morphReadiness.fail(new Error("Scene load aborted")),
        { once: true },
      );
      const sceneHandle = {
        ...handle,
        get morphReady() {
          return morphReadiness.promise;
        },
        streamComplete,
      };
      let resolveCoarseFrame!: () => void;
      const coarseFrame = new Promise<void>((resolve) => {
        resolveCoarseFrame = resolve;
      });
      // Built here rather than with the scene state, so the clock it measures a
      // group's wait against starts when the load does and not when the
      // bootstrap has finished decoding.
      const reveal = createRevealSchedule({
        reveal: loadProgressiveReveal,
        now: () => performance.now(),
      });
      return new Promise<BackendSceneHandle>((resolve, reject) => {
        let state: WebGpuSceneState | null = null;
        let settled = false;
        const removeAbortListener = () =>
          signal?.removeEventListener("abort", abort);
        const resolveLoad = (scene: BackendSceneHandle) => {
          if (settled) return;
          settled = true;
          removeAbortListener();
          resolve(scene);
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
        void loadProgressiveScene(source, {
          signal: controller.signal,
          cacheRetention,
          onProgress,
          retention: {
            residentPlanes: ["mask", "positionCoarse"],
            extraPlanesByStage: { opacity: ["baseColor"] },
          },
          onBootstrapReady: async (bootstrap) => {
            const decodedLease = await webGpuSceneCache.acquire(
              decodeCacheKey(source),
              () =>
                loadProgressiveSceneToGpu(device, {
                  meta: bootstrap.meta,
                  planes: bootstrap.planes,
                  scene: source.scene,
                }),
              undefined,
              controller.signal,
            );
            if (controller.signal.aborted) {
              controller.abort();
              decodedLease.release();
              throw new Error("Scene load aborted");
            }
            state = {
              decoded: decodedLease.value,
              decodedLease,
              meta: bootstrap.meta,
              controller,
              coarseFrame,
              resolveCoarseFrame,
              positionDetailStartedAt: null,
              attributeStartedAt: [null, null, null, null, null],
              reveal,
            };
            states.set(sceneHandle, state);
            resolveLoad(sceneHandle);
            if (!loadProgressiveReveal) resolveCoarseFrame();
            await coarseFrame;
          },
          onStageReady: async (stage, planes) => {
            const current = state;
            if (!current || states.get(sceneHandle) !== current) return;
            await updateProgressiveGpuScene(device, current.decoded, {
              meta: current.meta,
              planes,
              scene: source.scene,
              isCurrent: () => states.get(sceneHandle) === current,
              coarseObserved:
                stage === "positionDetail"
                  ? current.decoded.observed
                  : undefined,
              buffers:
                stage === "positionDetail"
                  ? ["positions"]
                  : stage === "baseColor" || stage === "opacity"
                    ? ["sh0Opacity"]
                    : stage === "scales"
                      ? ["scales"]
                      : stage === "rotations"
                        ? ["quats"]
                        : ["shData"],
            });
            if (states.get(sceneHandle) !== current) return;
            applyReveal(current, stage);
            morphReadiness.mark(stage);
            onStageReady?.(stage);
            requestProgressiveFrame();
          },
        })
          .then(resolveStream)
          .catch((error: unknown) => {
            rejectStream(error);
            if (controller.signal.aborted) {
              morphReadiness.fail(error);
              rejectLoad(error);
              return;
            }
            morphReadiness.fail(error);
            if (state) errors.push(String(error));
            else rejectLoad(error);
          });
      });
    },

    setScenes(scenes) {
      if (renderer) retiredRenderers.push(renderer);
      sortedCullInputs = null;
      activeScenes = scenes.map((entry) => ({ ...entry }));
      renderer = createSceneRenderer(device, {
        presenter: presenter!,
        scenes: activeScenes.map(({ handle, fade }) => ({
          decoded: states.get(handle)!.decoded,
          fade,
        })),
        frameTimer: hasTimestampQuery ? frameTimer : null,
        sceneFormat,
        radiusClip: activeRendering.radiusClip,
        clearColor: clearColor as GPUColor | undefined,
      });
    },

    prepareRenderingSettings,
    setRenderingSettings,

    setFade(index, value) {
      activeScenes[index].fade = value;
      renderer!.setFade(index, value);
    },

    setMorph(index, morphT, scaleFade) {
      renderer!.setMorph(index, morphT, scaleFade);
    },

    setHighlight(index) {
      renderer?.setHighlight(index);
    },

    renderFrame(camera, options) {
      lastCamera = camera;
      lastRenderOptions = options;
      const state = activeScenes.length
        ? states.get(activeScenes[0].handle)
        : undefined;
      const attributeFades = (options?.attributeFades ?? [1, 1, 1, 1, 1]).map(
        (fade, index) =>
          fade * attributeFadeAt(state?.attributeStartedAt[index] ?? null),
      );
      const positionDetailFade = combinePositionDetailFade(
        options?.positionDetailFade ?? 1,
        attributeFadeAt(state?.positionDetailStartedAt ?? null),
      );
      // A frame that skips the sort draws the survivor list Stage 1 built at the
      // last sort. Which splats survive depends on position, scale, rotation and
      // opacity (not on colour), so a list built at other fades of those misses
      // the splats that have since come into view, even with a still camera: a
      // reduced-motion reveal jumps all of them from 0 to 1 in one frame.
      const cullInputs = [positionDetailFade, ...attributeFades.slice(2)];
      const sort =
        (options?.sort ?? true) ||
        !sortedCullInputs?.every((value, index) => value === cullInputs[index]);
      if (sort) sortedCullInputs = cullInputs;
      renderer!.renderFrame(camera, {
        ...options,
        sort,
        attributeFades,
        positionDetailFade,
      });
      state?.resolveCoarseFrame();
      requestProgressiveFrame();
    },

    resize(width, height) {
      presenter!.recreateOnResize(width, height);
    },

    readTiming(callback) {
      if (!frameTimer) return Promise.resolve(false);
      return frameTimer.readInto(callback).catch(() => false);
    },

    async whenIdle() {
      await device.queue.onSubmittedWorkDone();
      for (const retired of retiredRenderers) retired.destroy();
      retiredRenderers = [];
    },

    destroyScene(handle) {
      const state = states.get(handle);
      if (!state) return;
      states.delete(handle);
      state.controller.abort();
      state.decodedLease.release();
    },

    fitCameraToScene(handle, fovDegrees) {
      return fitCameraToDecodedScene(
        device,
        states.get(handle)!.decoded,
        fovDegrees,
      );
    },

    async loseContext() {
      device.destroy();
      await device.lost;
    },

    destroy() {
      if (destroyed) return;
      destroyed = true;
      cancelProgressiveFrame();
      renderer?.destroy();
      renderer = null;
      for (const retired of retiredRenderers) retired.destroy();
      retiredRenderers = [];
      presenter?.destroy();
      presenter = null;
      for (const handle of [...states.keys()]) backend.destroyScene(handle);
      cacheRetention.destroy();
      device.removeEventListener("uncapturederror", onUncapturedError);
      context.release();
    },

    internals: {
      kind: "webgpu",
      get device() {
        return device;
      },
      get presenter() {
        return presenter;
      },
      get renderer() {
        return renderer;
      },
      get decoded() {
        const handle = activeScenes[0]?.handle;
        return handle ? states.get(handle)?.decoded ?? null : null;
      },
      get frameTimer() {
        return frameTimer;
      },
      get handles() {
        return new Set(states.keys());
      },
      gl: null,
    },
  };
  return backend;
};
