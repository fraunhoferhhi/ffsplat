import {
  createHud,
  createWebGpuBackend,
  WebGpuUnavailableError,
} from "./webgpu/backend-webgpu.js";
import { createWebGl2Backend } from "./webgl2/backend-webgl2.js";
import type { SceneSettings } from "./decoded-scene.js";
import type {
  BackendOptions,
  Color4,
  ViewerLoadProgress,
} from "./backend-contracts.js";
import type { ViewerControls, ViewerOptions } from "./viewer-contracts.js";
import type { ViewerUiOwner } from "./viewer-ui.js";
import type { ViewerRuntime } from "./viewer-handle.js";
import { selectBackend } from "./backend-selection.js";
import {
  ViewerTransitionController,
  type CurrentScene,
} from "./viewer-transition-controller.js";
import {
  ViewerCameraController,
  orbitFromCamera,
} from "./viewer-camera-controller.js";
import { ATTRIBUTE_KEYS, ViewerAttributes } from "./viewer-attributes.js";
import { syncAttributeControls as syncAttributeControlsView } from "./viewer-controls.js";
import { ViewerRenderLoop } from "./viewer-render-loop.js";
import { ViewerSceneSelection } from "./viewer-scene-selection.js";
import { defaultSceneIndex } from "./viewer-scene-size.js";
import { ViewerStageStatus } from "./viewer-stage-status.js";
import {
  createViewerExplorerPanelHost,
  type ViewerExplorerPanelHost,
} from "./viewer-explorer-panel-host.js";
import { assembleViewerUi } from "./viewer-controller-ui.js";
import { createViewerRuntime } from "./viewer-controller-handle.js";
import { createViewerLayout } from "./viewer-controller-layout.js";
import { createViewerControllerSetup } from "./viewer-controller-setup.js";
import { toClearColor } from "./background-color.js";
import { createSceneLoading } from "./viewer-controller-scene-loading.js";
import { ViewerChangeNotifier } from "./viewer-change-notifier.js";
import { InputActivityNotifier } from "./viewer-input-activity.js";
import { ViewerLoadingStateOwner } from "./viewer-loading-state.js";
import { createPresentationGate } from "./viewer-presentation.js";
const FOV_DEGREES = 60;
const resolveMaybe = async <T>(value: T | PromiseLike<T>): Promise<T> =>
  await value;

export {
  resolveViewerFeatures,
  resolveViewerUi,
  type ViewerFeatureResolutionOptions,
} from "./viewer-flags.js";

// The controller is intentionally kept as one compact composition expression;
// mechanics live in the owners constructed below.
export const initializeViewer = async (
  element: HTMLElement,
  options: ViewerOptions,
  signal: AbortSignal,
): Promise<ViewerRuntime> => {
  const setup = createViewerControllerSetup(element, options);
  const {
    canvas,
    lifecycle,
    features,
    loadingOverlay,
    reloadState,
    flags,
    flyKeys,
  } = setup;
  const changes = new ViewerChangeNotifier(lifecycle);
  const inputActivity = new InputActivityNotifier();
  lifecycle.own(() => inputActivity.destroy());
  const loadingState = new ViewerLoadingStateOwner(lifecycle, () =>
    changes.notify("loading"),
  );
  let destroyed = false,
    bootComplete = false,
    selectedSplatIndex = -1;
  let renderLoop: ViewerRenderLoop | null = null;
  let controls: ViewerControls | null = null,
    sceneSelection: ViewerSceneSelection | null = null;
  let camera: ViewerCameraController | null = null;
  let ui: ViewerUiOwner | null = null;
  let explorerHost: ViewerExplorerPanelHost | null = null;
  function requestRender(): void {
    renderLoop?.requestRender();
  }
  // Every GPU resource is derived from immutable scene bytes, so a fresh
  // document is always a correct restart. Repairing in place is not worth its
  // machinery: the only thing a reload loses is the camera pose.
  const contextLost = (message: string): void => {
    if (destroyed) return;
    console.error("GPU rendering context lost:", message);
    renderLoop?.stop();
    loadingState.contextLost(message);
    // A host that draws its own chrome holds a handle into this document, and
    // reloading the document under it would leave that handle dead. It learns
    // of the loss through `state().error` and restarts the viewer itself.
    if (features.loadingIndicator)
      loadingOverlay.fail(
        "The 3D view stopped because the graphics device was reset.",
        "Reload",
        () => location.reload(),
      );
  };
  let latestProgress: ViewerLoadProgress | null = null;
  let updateProgressUi: (progress: ViewerLoadProgress) => void = () => {};
  const reportProgress = (progress: ViewerLoadProgress): void => {
    latestProgress = progress;
    updateProgressUi(progress);
  };
  const sortPosEps = flags.sortPosEps;
  const sortAngEps = flags.sortAngEps;
  const showcaseSeconds = flags.showcaseSeconds;
  const sseSettings: SceneSettings =
    (await resolveMaybe(options.settings ?? {})) ?? {};
  const multiScenes = options.scenes?.length ? options.scenes : null;
  const initialSettings =
    multiScenes?.[defaultSceneIndex(multiScenes)].settings ?? sseSettings;
  const sseCamera = initialSettings.camera;
  const clearColor: Color4 = toClearColor(
    initialSettings.background?.color ?? [0, 0, 0],
  );
  const initialFovDegrees =
    reloadState?.camera.fov ?? sseCamera?.fov ?? FOV_DEGREES;
  const prefersReducedMotion = window.matchMedia(
    "(prefers-reduced-motion: reduce)",
  ).matches;
  const timingEnabled = flags.timingEnabled;
  const hud = timingEnabled ? createHud() : null;
  // The presentation policy decides whether the visitor watches the scene
  // assemble itself or is shown a finished one. Holding the first frame also
  // means the progressive reveal must be off: both backends wait for the
  // coarse frame to render before loading a single further stage, so a held
  // frame would hold the download that is supposed to release it.
  const presentationGate = createPresentationGate({
    ...flags.presentation,
    lifecycle,
  });
  const presentComplete = presentationGate.held;
  const rendering = flags.rendering;
  const backendOptions: BackendOptions = {
    timingEnabled,
    synchronizeFrames: flags.webglFinish,
    progressiveReveal: !prefersReducedMotion && !presentComplete,
    clearColor,
    rendering,
    onContextLost: contextLost,
    onSortApplied: () => {
      // WebGL2 adopts worker sorts after the requesting frame was presented.
      // Bootstrap requests a frame unconditionally once the loop exists.
      if (bootComplete) requestRender();
    },
  };
  const { backend, kind: backendKind } = await selectBackend(
    flags.forcedBackend,
    {
      webgpu: async () => createWebGpuBackend(canvas, backendOptions),
      webgl2: async () => createWebGl2Backend(canvas, backendOptions),
      isWebGpuUnavailable: (error) => error instanceof WebGpuUnavailableError,
    },
  );
  const stageStatus = new ViewerStageStatus(
    lifecycle,
    prefersReducedMotion || presentComplete,
    reloadState?.attributes,
  );
  const attributes = new ViewerAttributes(
    requestRender,
    (state, readiness) => {
      if (controls)
        syncAttributeControlsView(controls, state, readiness, ATTRIBUTE_KEYS);
      stageStatus.syncAction();
    },
    (origin) => changes.notify("attributes", origin),
  );
  let initialLoading = loadingOverlay.begin();
  const initialScene = multiScenes
    ? multiScenes[defaultSceneIndex(multiScenes)].source
    : options.source!;
  // Only a progressive scene has stages to wait for. An embedded one decodes in
  // a single step and would otherwise hold a blank stage until the timeout.
  if (initialScene.kind !== "plane") presentationGate.release("immediate");
  let bootstrapCleaned = false;
  const cleanupBootstrap = (): void => {
    if (bootstrapCleaned) return;
    bootstrapCleaned = true;
    backend.destroy();
    lifecycle.destroy();
    ui?.destroy();
    loadingOverlay.destroy();
  };
  signal.addEventListener("abort", cleanupBootstrap, { once: true });
  const loadBootScene = async (): Promise<CurrentScene> => {
    try {
      const handle = await backend.loadScene(initialScene, {
        signal,
        onProgress: (progress) => {
          initialLoading.update(progress);
          reportProgress(progress);
        },
        onStageReady: (stage) => {
          stageStatus.markReady(stage);
          presentationGate.markReady(stage);
        },
      });
      if (signal.aborted) {
        backend.destroyScene(handle);
        throw signal.reason;
      }
      backend.setScenes([{ handle, fade: 1 }]);
      return { source: initialScene, handle };
    } catch (error) {
      if (signal.aborted) throw error;
      console.error("Scene load failed:", error);
      initialLoading.finish(false);
      // Shown even to a host that draws its own loading UI: before the first
      // frame there is no runtime it could ask about the failure.
      await new Promise<void>((retry) => {
        if (!loadingState.lost)
          loadingOverlay.fail("Could not load scene.", "Retry", retry);
        signal.addEventListener("abort", () => retry(), { once: true });
      });
      initialLoading = loadingOverlay.begin();
      return loadBootScene();
    }
  };
  let initialLoadedScene;
  try {
    initialLoadedScene = await loadBootScene();
  } catch (error) {
    signal.removeEventListener("abort", cleanupBootstrap);
    cleanupBootstrap();
    throw error;
  }
  signal.removeEventListener("abort", cleanupBootstrap);
  const assembly = assembleViewerUi({
    element,
    options,
    setup,
    backend,
    backendKind,
    attributes,
    stageStatus,
    getCamera: () => camera,
    getSceneSelection: () => sceneSelection,
    getExplorerHost: () => explorerHost,
    getRenderLoop: () => renderLoop,
  });
  ui = assembly.owner;
  controls = ui.controls;
  updateProgressUi = assembly.updateProgressUi;
  const orbit = reloadState
    ? {
        target: [...reloadState.camera.target],
        radius: reloadState.camera.radius,
        yaw: reloadState.camera.yaw,
        pitch: reloadState.camera.pitch,
      }
    : sseCamera
      ? orbitFromCamera({
          position: sseCamera.position ?? [2, 2, -2],
          target: sseCamera.target ?? [0, 0, 0],
        })
      : await backend.fitCameraToScene(
          initialLoadedScene.handle,
          initialFovDegrees,
        );
  let lastTourPlaying = false;
  const viewerCamera = new ViewerCameraController({
    canvas,
    lifecycle,
    orbit,
    fovDegrees: initialFovDegrees,
    flyKeys,
    requestRender,
    onInteraction: (activity) => {
      inputActivity.note(activity);
      changes.notify("interaction", "user");
    },
    onTourChanged: () => {
      sceneSelection?.updateControls();
      const playing = camera?.playing ?? false;
      if (playing === lastTourPlaying) return;
      lastTourPlaying = playing;
      changes.notify("tour");
    },
    prefersReducedMotion,
  });
  camera = viewerCamera;
  renderLoop = new ViewerRenderLoop({
    backend,
    camera: viewerCamera,
    attributes,
    lifecycle,
    orbit,
    hud,
    timingEnabled,
    sortPosEps,
    sortAngEps,
    finishInitialLoading: () => initialLoading.finish(),
    onFrame: (time) => ui?.markFrame(time),
    holdPresentation: presentationGate.held,
  });
  presentationGate.onRelease(() => renderLoop?.releasePresentation());
  const beginSceneLoading = createSceneLoading({
    loadingOverlay,
    reportProgress,
    stageStatus,
    observable: loadingState,
  });
  const transitions = new ViewerTransitionController(
    {
      backend,
      clearColor,
      beginLoading: beginSceneLoading,
      resetPresentation: () => renderLoop.resetSortPosition(),
      requestRender,
    },
    initialLoadedScene,
  );
  renderLoop.attachTransition(
    (now) => transitions.update(now),
    () => transitions.animating,
  );
  // A failed load leaves whatever was already on screen and offers one Retry.
  // A host that draws its own loading UI gets the failure through
  // `state().error` and the selection outcome instead, and retries itself.
  const showLoadFailure = (retry: () => void): void => {
    if (destroyed || loadingState.lost || !features.loadingIndicator) return;
    loadingOverlay.fail("Could not load scene.", "Retry", retry);
  };
  // Loading the shown scene again replaces it once the new copy is complete;
  // the planes that did arrive come from the cache.
  const reloadCurrentScene = (): void => {
    transitions
      .to(transitions.current().source, { duration: 0 })
      .catch(() => showLoadFailure(reloadCurrentScene));
  };
  // The initial scene is on screen before its later planes arrive, so one of
  // those failing is reported here rather than as a failed load.
  initialLoadedScene.handle.streamComplete?.catch((error: unknown) => {
    // A switch that replaced the scene aborts its stream; that is no failure.
    if (destroyed || transitions.current().handle !== initialLoadedScene.handle)
      return;
    console.error("Scene load failed:", error);
    loadingState.failed(error);
    showLoadFailure(reloadCurrentScene);
  });
  const clearSelection = (render = true): void => {
    selectedSplatIndex = -1;
    backend.setHighlight(-1);
    if (render) requestRender();
  };
  const setSelection = (index: number): void => {
    selectedSplatIndex = index;
    backend.setHighlight(index);
    requestRender();
  };
  sceneSelection = new ViewerSceneSelection({
    lifecycle,
    scenes: multiScenes,
    initialSettings,
    initialFovDegrees,
    camera: viewerCamera,
    attributes,
    backend,
    transitions,
    controlsEnabled: features.controls,
    showcaseEnabled: features.showcase,
    cameraTourEnabled: features.cameraTour,
    showcaseSeconds,
    latestProgress: () => latestProgress,
    clearSelection: () => clearSelection(false),
    onSceneChanged: (source, origin) => {
      explorerHost?.sceneChanged(source);
      changes.notify("scene", origin);
    },
    onSizeChanged: (origin) => changes.notify("size", origin),
    onStatsChanged: () => changes.notify("stats", "system"),
    onLoadFailed: showLoadFailure,
    destroyed: () => destroyed,
  });
  const layout = createViewerLayout({
    canvas,
    backend,
    renderLoop,
    renderScale: flags.renderScale,
  });
  const viewerControls = controls;
  sceneSelection.attachControls(viewerControls);
  explorerHost = features.explorer
    ? createViewerExplorerPanelHost({
        settingsPane: viewerControls.explorerDock,
        controls: viewerControls,
        lifecycle,
        source: initialScene,
        steerTo: (position, scale) => viewerCamera.steerTo(position, scale),
        select: setSelection,
        clearSelection: () => clearSelection(),
        stopSteering: () => viewerCamera.stopSteering(),
      })
    : null;
  if (flags.explorerOpen) explorerHost?.toggle();
  if (latestProgress) updateProgressUi(latestProgress);
  attributes.sync();
  void sceneSelection.updateSceneInfo(
    multiScenes ? multiScenes[sceneSelection.current!].source : options.source,
  );
  const destroyViewer = (): void => {
    if (destroyed) return;
    destroyed = true;
    sceneSelection?.destroy();
    explorerHost?.destroy();
    explorerHost = null;
    renderLoop.stop();
    transitions.destroy();
    ui.destroy();
    lifecycle.destroy();
    layout.destroy();
    backend.destroy();
    loadingOverlay.destroy();
  };
  const viewerApi: ViewerRuntime = createViewerRuntime({
    backendKind,
    backend,
    camera: viewerCamera,
    controls: viewerControls,
    attributes,
    sceneSelection,
    renderLoop,
    transitions,
    multiScenes,
    getManifest: () => {
      const progress = latestProgress;
      return progress && "manifest" in progress ? progress.manifest : null;
    },
    changes,
    input: inputActivity,
    loadingState,
    ui: ui.ui,
    selectedSplatIndex: () => selectedSplatIndex,
    setSelection,
    clearSelection,
    destroy: destroyViewer,
  });
  layout.resize();
  if (sceneSelection.hasTour && !prefersReducedMotion) {
    // Automatic playback is the same playback as the Play button, at the same
    // speed the paths were tuned at; it only differs in yielding to the first
    // interaction.
    sceneSelection.playTour({ cancelOnInteraction: true });
  }
  bootComplete = true;
  requestRender();
  return viewerApi;
};
