import type {
  BackendKind,
  Orbit,
  RendererBackend,
} from "./backend-contracts.js";
import type {
  Viewer,
  ViewerControls,
  ViewerSceneOption,
  ViewerStateSnapshot,
} from "./viewer-contracts.js";
import { SCENE_TRANSITION_DURATION_MS } from "./viewer-scene-selection.js";
import type { SceneManifestV1 } from "./scene-manifest.js";
import type { ViewerRuntime } from "./viewer-handle.js";
import type { ViewerCameraController } from "./viewer-camera-controller.js";
import { viewerCacheDebug } from "./viewer-cache.js";
import { readScenePixels, readSceneRgba } from "./viewer-debug.js";
import type { ViewerAttributes } from "./viewer-attributes.js";
import type { ViewerSceneSelection } from "./viewer-scene-selection.js";
import type { ViewerRenderLoop } from "./viewer-render-loop.js";
import type { ViewerTransitionController } from "./viewer-transition-controller.js";
import { attributeBytesFromManifest } from "./viewer-controls.js";
import type { ViewerChangeNotifier } from "./viewer-change-notifier.js";
import type { ViewerLoadingStateOwner } from "./viewer-loading-state.js";
import type { InputActivityNotifier } from "./viewer-input-activity.js";

export interface ViewerRuntimeFactoryOptions {
  readonly backendKind: BackendKind;
  readonly backend: RendererBackend;
  readonly camera: ViewerCameraController;
  readonly controls: ViewerControls;
  readonly ui: Viewer["ui"];
  readonly attributes: ViewerAttributes;
  readonly sceneSelection: ViewerSceneSelection;
  readonly renderLoop: ViewerRenderLoop;
  readonly transitions: ViewerTransitionController;
  readonly multiScenes: readonly ViewerSceneOption[] | null;
  readonly getManifest: () => SceneManifestV1 | null;
  readonly changes: ViewerChangeNotifier;
  readonly input: InputActivityNotifier;
  readonly loadingState?: ViewerLoadingStateOwner;
  readonly selectedSplatIndex: () => number;
  readonly setSelection: (index: number) => void;
  readonly clearSelection: (render?: boolean) => void;
  readonly destroy: () => void;
}

export const createViewerRuntime = ({
  backendKind,
  backend,
  camera,
  controls,
  attributes,
  sceneSelection,
  renderLoop,
  transitions,
  multiScenes,
  selectedSplatIndex,
  setSelection,
  clearSelection,
  destroy,
  getManifest,
  changes,
  input,
  loadingState,
  ui,
}: ViewerRuntimeFactoryOptions): ViewerRuntime => {
  const state = (): ViewerStateSnapshot => {
    const cameraState = camera.getState();
    return {
      sceneIndex: sceneSelection.current,
      sceneName: sceneSelection.currentName,
      sceneRef: sceneSelection.currentRef,
      sizeKey: sceneSelection.currentSize,
      attributes: attributes.get(),
      camera: {
        position: [...cameraState.position],
        target: [...cameraState.target],
        fov: cameraState.fov,
      },
      paused: renderLoop.paused,
      // The viewer has no off switch; a host that wants it off destroys it.
      enabled: true,
      tourPlaying: camera.playing,
      transitionActive: transitions.active,
      loading: loadingState?.loading ?? null,
      error: loadingState?.error ?? null,
      sceneStats: sceneSelection.stats(),
    };
  };
  changes.setSnapshot(state);
  void renderLoop.ready.then(() => changes.notify("ready"));

  return {
    ready: renderLoop.ready,
    backendKind,
    get device() {
      return backend.internals.device;
    },
    get presenter() {
      return backend.internals.presenter;
    },
    get renderer() {
      return backend.internals.renderer;
    },
    get decoded() {
      return backend.internals.decoded ?? null;
    },
    internals: backend.internals,
    gpuErrors: backend.errors,
    camera: {
      getState: () => camera.getState(),
      setOrbit: (next: Partial<Orbit>) => camera.setOrbit(next),
      setPose: (pose) => {
        camera.stopTour();
        camera.setPose(pose);
      },
      reset: (options) =>
        sceneSelection.resetCamera(
          options?.durationMs ?? SCENE_TRANSITION_DURATION_MS,
        ),
    },
    tour: {
      playAuthored: sceneSelection.playAuthored,
      start: sceneSelection.startTour,
      stop: sceneSelection.stopTour,
      seek: (seconds) => camera.seekTour(seconds),
      seekProgress: (progress) => camera.seekTourProgress(progress),
      state: () => camera.tourState(),
      get playing() {
        return camera.playing;
      },
      get speed() {
        return camera.speed;
      },
      set speed(value) {
        camera.speed = value;
      },
    },
    input: {
      subscribe: input.subscribe,
      get lastActivity() {
        return input.lastActivity;
      },
    },
    controls,
    ui,
    attributes: {
      get: () => attributes.get(),
      set: (next, attributeOptions) =>
        attributes.set(next, attributeOptions, "api"),
      sizes: () => {
        const manifest = getManifest();
        return manifest ? attributeBytesFromManifest(manifest) : null;
      },
      readiness: () => attributes.getReadiness(),
    },
    selection: {
      get: selectedSplatIndex,
      set: setSelection,
      clear: clearSelection,
      steerTo: (position, scale) => camera.steerTo(position, scale),
      stopSteering: () => camera.stopSteering(),
    },
    scenes: multiScenes
      ? {
          list: multiScenes,
          refs: sceneSelection.refs,
          get current() {
            return sceneSelection.current;
          },
          get currentRef() {
            return sceneSelection.currentRef;
          },
          get sizes() {
            return sceneSelection.sizes;
          },
          get currentSize() {
            return sceneSelection.currentSize;
          },
          select: (index, options) =>
            sceneSelection.selectScene(index, options, "api"),
          selectSize: (sizeKey) => sceneSelection.selectSize(sizeKey, "api"),
          selectByRef: (query, options) =>
            sceneSelection.selectByRef(query, options, "api"),
        }
      : null,
    state,
    subscribe: changes.subscribe,
    timing: {
      waitForLastFrame: () => renderLoop.waitForLastTiming(),
      getLastFrame: () => renderLoop.getLastFrameTiming(),
      getLastFrameSorted: () => renderLoop.getLastFrameTimingSorted(),
    },
    getFrameCount: () => renderLoop.getFrameCount(),
    sortStats: renderLoop.sortStats,
    waitForFrame: () => renderLoop.waitForFrame(),
    requestRender: () => renderLoop.requestRender(),
    renderOnce: renderLoop.renderOnce,
    transition: {
      to: (source, transitionOptions) => {
        clearSelection(false);
        return transitions.to(source, transitionOptions);
      },
      get active() {
        return transitions.active;
      },
    },
    debug: {
      loseDevice: () => backend.loseContext(),
      readVisibleCount: async () => {
        renderLoop.renderOnce({ forceSort: true });
        const renderer = backend.internals.renderer;
        return renderer ? await renderer.readVisibleCount() : null;
      },
      readScenePixels: () =>
        readScenePixels(backend.internals, () =>
          renderLoop.renderOnce({ forceSort: false }),
        ),
      readSceneRgba: () =>
        readSceneRgba(backend.internals, () =>
          renderLoop.renderOnce({ forceSort: false }),
        ),
      cache: viewerCacheDebug,
    },
    destroy,
  };
};
