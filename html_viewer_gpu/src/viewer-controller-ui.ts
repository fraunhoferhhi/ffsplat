import type {
  BackendKind,
  RendererBackend,
  ViewerLoadProgress,
} from "./backend-contracts.js";
import type { ViewerOptions } from "./viewer-contracts.js";
import {
  canApplyRenderingLive,
  renderingSettingsUrl,
  type RenderingSelection,
} from "./viewer-rendering-settings.js";
import type { ViewerCameraController } from "./viewer-camera-controller.js";
import { saveViewerReloadState } from "./viewer-reload-state.js";
import { createViewerUi, type ViewerUiOwner } from "./viewer-ui.js";
import type { ViewerAttributes } from "./viewer-attributes.js";
import { syncProgressControls } from "./viewer-controls.js";
import type { ViewerStageStatus } from "./viewer-stage-status.js";
import type { ViewerSceneSelection } from "./viewer-scene-selection.js";
import type { ViewerRenderLoop } from "./viewer-render-loop.js";
import type { ViewerExplorerPanelHost } from "./viewer-explorer-panel-host.js";
import type { ViewerControllerSetup } from "./viewer-controller-setup.js";

export interface ViewerUiAssembly {
  readonly owner: ViewerUiOwner;
  readonly updateProgressUi: (progress: ViewerLoadProgress) => void;
}

export const assembleViewerUi = ({
  element,
  options,
  setup,
  backend,
  backendKind,
  attributes,
  stageStatus,
  getCamera,
  getSceneSelection,
  getExplorerHost,
  getRenderLoop,
}: {
  readonly element: HTMLElement;
  readonly options: ViewerOptions;
  readonly setup: ViewerControllerSetup;
  readonly backend: RendererBackend;
  readonly backendKind: BackendKind;
  readonly attributes: ViewerAttributes;
  readonly stageStatus: ViewerStageStatus;
  readonly getCamera: () => ViewerCameraController | null;
  readonly getSceneSelection: () => ViewerSceneSelection | null;
  readonly getExplorerHost: () => ViewerExplorerPanelHost | null;
  readonly getRenderLoop: () => ViewerRenderLoop | null;
}): ViewerUiAssembly => {
  const backendPreference = setup.flags.requestedBackend;
  const owner = createViewerUi({
    canvasElement: element,
    lifecycle: setup.lifecycle,
    features: setup.features,
    ui: setup.ui,
    backendKind,
    backendPreference,
    webGpuAvailable:
      backendKind === "webgpu" ||
      (setup.flags.forcedBackend === "webgl2" && "gpu" in navigator),
    rendering: {
      ...setup.flags.rendering,
      accumulation:
        backendKind === "webgpu"
          ? setup.flags.rendering.accumulation
          : "unorm8",
    },
    scenes: options.scenes?.length ? options.scenes : null,
    branding: options.branding,
    flyKeys: setup.flyKeys,
    onSelectScene: (index) =>
      void getSceneSelection()?.selectScene(index, {}, "user"),
    onSelectSize: (sizeKey) =>
      void getSceneSelection()?.selectSize(sizeKey, "user"),
    onToggleTour: () => getSceneSelection()?.toggleTour(),
    onToggleShowcase: () => getSceneSelection()?.toggleShowcase(),
    onResetCamera: () => void getSceneSelection()?.resetCamera(),
    onToggleExplorer: () => getExplorerHost()?.toggle(),
    onToggleAttribute: (key) => {
      attributes.set({ [key]: !attributes.get()[key] }, {}, "user");
    },
    onToggleAllAttributes: () => stageStatus.toggleAll(),
    onFullscreenChange: () => getSceneSelection()?.updateControls(),
    onApplyBackend: (next) => {
      const camera = getCamera();
      if (!camera) return;
      saveViewerReloadState(sessionStorage, {
        path: location.pathname,
        camera: camera.getState(),
        attributes: attributes.get(),
      });
      location.assign(renderingSettingsUrl(new URL(location.href), next));
    },
    onPrepareQuality: () => {
      const renderLoop = getRenderLoop();
      return renderLoop && canApplyRenderingLive(backendPreference, backendKind)
        ? backend.prepareRenderingSettings()
        : undefined;
    },
    onApplyQuality: async (next: RenderingSelection) => {
      const renderLoop = getRenderLoop();
      if (!renderLoop || !canApplyRenderingLive(next.backend, backendKind))
        return;
      await backend.setRenderingSettings({
        radiusClip: next.radiusClip,
        accumulation: next.accumulation,
      });
      history.replaceState(
        history.state,
        "",
        renderingSettingsUrl(new URL(location.href), next),
      );
      renderLoop.renderOnce({ forceSort: true });
    },
  });
  const createdControls = owner.controls;
  if (setup.features.attributeToggles || setup.reloadState)
    stageStatus.attach(attributes, createdControls);
  attributes.sync();
  return {
    owner,
    updateProgressUi: (progress) => {
      if ("stage" in progress) syncProgressControls(createdControls, progress);
    },
  };
};
