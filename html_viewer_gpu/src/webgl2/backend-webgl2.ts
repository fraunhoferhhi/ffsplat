import { normalizeQuaternion } from "../math.js";
import {
  createGlResources,
  destroyGlResources,
  uploadSplatTextureAttributes,
  type GlResources,
} from "./scene-resources.js";
import { loadWebGl2Scene, type LoadedWebGl2Scene } from "./scene-loading.js";
import type { RequiredSceneStage } from "../progressive-scene-loader.js";
import { createProgram } from "./splat-program.js";
import type { SplatTextureName } from "./splat-textures.js";
import {
  createSorterTransport,
  type SorterTransport,
} from "./sorter-transport.js";
import type { BackendCamera } from "../render-types.js";
import type {
  BackendOptions,
  BackendSceneEntry,
  BackendSceneHandle,
  RendererBackend,
} from "../backend-contracts.js";
import {
  attributeFadeAt,
  combinePositionDetailFade,
} from "../viewer-attributes.js";
import {
  CAMERA_FIT_MAX_SAMPLES,
  fitCameraToScene as fitCameraPositions,
} from "../camera-fit.js";
import {
  MORPH_READY_STAGES,
  createMorphReadiness,
} from "../viewer-morph-readiness.js";
import { CacheRetentionPool } from "../viewer-cache.js";

export class WebGl2UnavailableError extends Error {
  constructor(message = "WebGL2 not available") {
    super(message);
    this.name = "WebGl2UnavailableError";
  }
}

interface WebGl2SceneState extends LoadedWebGl2Scene {
  // This state owns context-bound textures and a mutable sort worker, so it is
  // intentionally one per WebGL2 scene rather than shared through the cache.
  resources: GlResources | null;
  readonly textureAttributes: Set<SplatTextureName>;
  readonly sorter: SorterTransport;
  positionDetailStartedAt: number | null;
  positionDetailFade: number;
}

const initialTextureAttributes = [
  "meansOpacity",
  "positionDetail",
] as const satisfies readonly SplatTextureName[];

const textureAttributesByStage: Readonly<
  Record<RequiredSceneStage, readonly SplatTextureName[]>
> = {
  positionDetail: ["meansOpacity", "positionDetail"],
  baseColor: ["sh0"],
  opacity: ["meansOpacity"],
  scales: ["scales"],
  rotations: ["quats"],
  sh: ["shRest"],
};

const fitCameraToDecodedScene = (positions: Float32Array, fovDegrees: number) =>
  fitCameraPositions(positions, 3, CAMERA_FIT_MAX_SAMPLES, fovDegrees);

export const createWebGl2Backend = (
  canvas: HTMLCanvasElement,
  {
    clearColor,
    rendering,
    progressiveReveal = true,
    synchronizeFrames = false,
    onContextLost,
    onSortApplied,
  }: BackendOptions = {},
): Promise<RendererBackend> => {
  const errors: string[] = [];
  const cacheRetention = new CacheRetentionPool();
  const states = new Map<BackendSceneHandle, WebGl2SceneState>();
  let activeScenes: BackendSceneEntry[] = [];
  let destroyed = false;
  // The viewer clears every frame, and debug readback renders its own frame;
  // retaining the buffer would only add a per-present copy.
  const initialGl = canvas.getContext("webgl2", {
    alpha: false,
    antialias: false,
    depth: false,
    powerPreference: "high-performance",
  });
  if (!initialGl) {
    errors.push("WebGL2 context creation failed");
    throw new WebGl2UnavailableError();
  }
  const gl: WebGL2RenderingContext = initialGl;
  const program = createProgram(gl, errors, rendering?.radiusClip ?? 0);

  const releaseGlResources = (state: WebGl2SceneState): void => {
    if (!state.resources) return;
    destroyGlResources(gl, state.resources);
    state.resources = null;
  };

  const createSceneState = (loaded: LoadedWebGl2Scene): WebGl2SceneState => {
    const textureAttributes = new Set<SplatTextureName>(
      initialTextureAttributes,
    );
    let resources: WebGl2SceneState["resources"] = createGlResources(
      gl,
      loaded.decoded.splats,
      [...textureAttributes],
    );
    const sorter = createSorterTransport({
      fullPositions: loaded.fullPositions,
      positionDetailDelta: loaded.positionDetailDelta,
      count: loaded.decoded.splats.activeCount,
      canApplyOrder: () => !destroyed && resources !== null,
      applyOrder: (order) => {
        gl.bindBuffer(gl.ARRAY_BUFFER, resources!.orderBuffer);
        gl.bufferSubData(gl.ARRAY_BUFFER, 0, order);
      },
      onSortApplied,
    });
    return {
      ...loaded,
      get resources() {
        return resources;
      },
      set resources(value) {
        resources = value;
      },
      textureAttributes,
      sorter,
      positionDetailStartedAt: Number.NEGATIVE_INFINITY,
      positionDetailFade: 1,
    };
  };

  const handleContextLost = () => onContextLost?.("WebGL context lost");
  canvas.addEventListener("webglcontextlost", handleContextLost);

  let selectedIndex = -1;
  let lastSynchronizedFrameMs = 0;

  const drawScene = (
    entry: BackendSceneEntry,
    camera: BackendCamera,
    attributeFades: readonly number[],
    pointScale: number,
  ): void => {
    const { handle, fade } = entry;
    const state = states.get(handle)!;
    if (fade <= 0 || !state.resources) return;
    const { resources } = state;
    const rotation = normalizeQuaternion(state.decoded.view.scene.rotation);
    const inverse = [-rotation[0], -rotation[1], -rotation[2], rotation[3]];
    gl.useProgram(program.program);
    resources.textures.forEach((texture, index) => {
      gl.activeTexture(gl.TEXTURE0 + index);
      gl.bindTexture(gl.TEXTURE_2D, texture);
    });
    const { uniforms } = program;
    gl.uniform1i(uniforms.meansOpacity, 0);
    gl.uniform1i(uniforms.positionDetail, 5);
    gl.uniform1i(uniforms.quats, 1);
    gl.uniform1i(uniforms.scales, 2);
    gl.uniform1i(uniforms.sh0, 3);
    gl.uniform1i(uniforms.shRest, 4);
    gl.uniform2i(
      uniforms.splatTextureSize,
      resources.splatLayout.width,
      resources.splatLayout.height,
    );
    gl.uniform2i(
      uniforms.shTextureSize,
      resources.shLayout.width,
      resources.shLayout.height,
    );
    gl.uniformMatrix4fv(uniforms.view, false, camera.view);
    gl.uniformMatrix4fv(uniforms.projection, false, camera.proj);
    gl.uniform4f(
      uniforms.viewportSize,
      camera.width,
      camera.height,
      1 / camera.width,
      1 / camera.height,
    );
    gl.uniform3fv(uniforms.cameraPosition, camera.cameraPos);
    gl.uniform3fv(uniforms.scenePosition, state.decoded.view.scene.position);
    gl.uniform4fv(uniforms.sceneRotation, rotation);
    gl.uniform4fv(uniforms.sceneRotationInverse, inverse);
    gl.uniform1f(uniforms.fade, fade);
    gl.uniform4fv(uniforms.attributeFades, attributeFades.slice(0, 4));
    gl.uniform1f(uniforms.opacityFade, attributeFades[4]);
    gl.uniform1f(uniforms.pointScale, pointScale);
    gl.uniform1f(uniforms.positionDetailFade, state.positionDetailFade);
    gl.uniform1ui(uniforms.selectedIndex, selectedIndex >>> 0);
    gl.bindVertexArray(resources.vertexArray);
    gl.drawElementsInstanced(
      gl.TRIANGLES,
      6,
      gl.UNSIGNED_SHORT,
      0,
      state.decoded.splats.activeCount,
    );
  };

  const backend: RendererBackend = {
    kind: "webgl2",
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
      let currentState: WebGl2SceneState | null = null;
      let resolveStream!: () => void;
      let rejectStream!: (error: unknown) => void;
      const streamComplete = new Promise<void>((resolve, reject) => {
        resolveStream = resolve;
        rejectStream = reject;
      });
      // A bootstrap failure rejects loadScene before callers receive the
      // handle. Mark this sibling promise handled while preserving its rejected
      // state for callers that did receive the handle.
      void streamComplete.catch(() => {});
      const handle = {
        id: Symbol("webgl2-scene"),
        source,
        get morphReady() {
          return morphReadiness.promise;
        },
        streamComplete,
        get firstSortReady() {
          return currentState?.sorter.firstSortReady;
        },
      };
      signal?.addEventListener(
        "abort",
        () => morphReadiness.fail(new Error("Scene load aborted")),
        { once: true },
      );
      return loadWebGl2Scene(source, {
        signal,
        cacheRetention,
        progressiveReveal: loadProgressiveReveal,
        onProgress,
        onStageReady: (stage) => {
          morphReadiness.mark(stage);
          onStageReady?.(stage);
        },
        isDestroyed: () => destroyed,
        onSceneReady: (loaded) => {
          currentState = createSceneState(loaded);
          states.set(handle, currentState);
          return handle;
        },
        onSceneStageReady: (stage, loaded) => {
          const state = currentState;
          if (!state || states.get(handle) !== state) return;
          state.decoded = loaded.decoded;
          const attributes = textureAttributesByStage[stage];
          for (const attribute of attributes) {
            state.textureAttributes.add(attribute);
          }
          if (state.resources) {
            uploadSplatTextureAttributes(
              gl,
              state.resources,
              state.decoded.splats,
              attributes,
            );
          }
          if (stage === "positionDetail") state.sorter.updatePositions();
        },
        onError: (error) => errors.push(String(error)),
        onStreamComplete: resolveStream,
        onStreamFailed: (error) => {
          morphReadiness.fail(error);
          rejectStream(error);
        },
      });
    },

    setScenes(scenes) {
      activeScenes = scenes.map((scene) => ({ ...scene }));
    },

    prepareRenderingSettings() {
      return Promise.resolve();
    },

    setRenderingSettings() {
      // WebGL2 keeps its release-time program variant for now. The shared
      // backend contract still exposes an async switch so callers can use the
      // live WebGPU path without a backend-specific branch.
      return Promise.resolve();
    },

    setFade(index, value) {
      activeScenes[index].fade = value;
    },

    setMorph() {
      // Scene morphing is a WebGPU-only transition; WebGL2 keeps its fade.
    },

    setHighlight(index: number) {
      selectedIndex = index;
    },

    renderFrame(
      camera,
      {
        sort = false,
        attributeFades = [1, 1, 1, 1, 1],
        pointScale = 0.002,
        positionDetailFade = 1,
      } = {},
    ) {
      const synchronizedFrameStarted = synchronizeFrames
        ? performance.now()
        : 0;
      if (sort) {
        const viewDir = [-camera.view[2], -camera.view[6], -camera.view[10]];
        for (const { handle } of activeScenes) {
          const state = states.get(handle)!;
          const livePositionDetailFade = combinePositionDetailFade(
            positionDetailFade,
            attributeFadeAt(state.positionDetailStartedAt),
          );
          state.positionDetailFade = livePositionDetailFade;
          state.sorter.setPositions(livePositionDetailFade);
          state.sorter.requestSort(camera.cameraPos, viewDir);
        }
      }
      gl.viewport(0, 0, camera.width, camera.height);
      const background = clearColor ?? [0, 0, 0];
      gl.clearColor(background[0], background[1], background[2], 1);
      gl.clear(gl.COLOR_BUFFER_BIT);
      gl.disable(gl.DEPTH_TEST);
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      for (const entry of activeScenes) {
        const state = states.get(entry.handle)!;
        state.positionDetailFade = combinePositionDetailFade(
          positionDetailFade,
          attributeFadeAt(state.positionDetailStartedAt),
        );
        drawScene(entry, camera, attributeFades, pointScale);
        state.resolveCoarseFrame();
      }
      gl.bindVertexArray(null);
      const error = gl.getError();
      if (error !== gl.NO_ERROR && error !== gl.CONTEXT_LOST_WEBGL) {
        errors.push(`WebGL error 0x${error.toString(16)}`);
      }
      if (synchronizeFrames) {
        // Diagnostic only. Normal WebGL queues work asynchronously, so rAF
        // can keep reporting the display rate while completed canvases reach
        // the compositor unevenly. Finishing makes that hidden work visible.
        gl.finish();
        lastSynchronizedFrameMs = performance.now() - synchronizedFrameStarted;
      }
    },

    resize(width: number, height: number) {
      canvas.width = width;
      canvas.height = height;
      gl.viewport(0, 0, width, height);
    },

    readTiming(callback) {
      if (synchronizeFrames) {
        const timing = { webglComplete: lastSynchronizedFrameMs };
        callback({ current: timing, average: timing });
        return Promise.resolve(true);
      }
      // WebGL2 has no GPU-side frame timers; report the sort worker's last
      // measured sort so tooling sees the same { current.sort } shape as
      // WebGPU.
      const active = activeScenes
        .map((entry) => states.get(entry.handle))
        .find((state) => state && state.sorter.sortTimeMs > 0);
      if (!active) return Promise.resolve(false);
      const timing = { sort: active.sorter.sortTimeMs };
      callback({ current: timing, average: timing });
      return Promise.resolve(true);
    },

    whenIdle() {
      gl.finish();
      return Promise.resolve();
    },

    destroyScene(handle) {
      activeScenes = activeScenes.filter((entry) => entry.handle !== handle);
      const state = states.get(handle);
      if (!state) return;
      state.sorter.terminate();
      releaseGlResources(state);
      state.controller.abort();
      states.delete(handle);
    },

    fitCameraToScene(handle, fovDegrees) {
      return Promise.resolve(
        fitCameraToDecodedScene(states.get(handle)!.fullPositions, fovDegrees),
      );
    },

    async loseContext() {
      gl.getExtension("WEBGL_lose_context")?.loseContext();
      await new Promise((resolve) => setTimeout(resolve, 0));
    },

    destroy() {
      destroyed = true;
      canvas.removeEventListener("webglcontextlost", handleContextLost);
      for (const state of states.values()) {
        state.sorter.terminate();
        releaseGlResources(state);
        state.controller.abort();
      }
      states.clear();
      cacheRetention.destroy();
      gl.deleteProgram(program.program);
      activeScenes = [];
    },

    internals: {
      kind: "webgl2",
      device: null,
      presenter: null,
      renderer: null,
      get gl() {
        return gl;
      },
      get programs() {
        // WebGLProgram is structurally empty, so the compiler cannot catch the
        // uniform-cache wrapper being handed out (or deleted) in its place.
        return [program.program];
      },
      get scenes() {
        return activeScenes;
      },
      get handles() {
        return new Set(states.keys());
      },
      get decoded() {
        const handle = activeScenes[0]?.handle;
        return handle ? states.get(handle)?.decoded ?? null : null;
      },
    },
  };
  return Promise.resolve(backend);
};
