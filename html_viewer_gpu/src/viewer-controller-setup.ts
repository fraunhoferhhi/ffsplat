import type {
  ViewerFeatures,
  ViewerOptions,
  ViewerUiConfig,
} from "./viewer-contracts.js";
import { createLoadingOverlay } from "./loading-overlay.js";
import { ViewerLifecycle } from "./viewer-lifecycle.js";
import {
  takeViewerReloadState,
  type ViewerReloadState,
} from "./viewer-reload-state.js";
import {
  readViewerFlags,
  resolveViewerFeatures,
  resolveViewerUi,
  type ViewerFlags,
} from "./viewer-flags.js";

export interface ViewerControllerSetup {
  readonly canvas: HTMLCanvasElement;
  readonly lifecycle: ViewerLifecycle;
  readonly features: Required<ViewerFeatures>;
  readonly ui: ViewerUiConfig;
  readonly loadingOverlay: ReturnType<typeof createLoadingOverlay>;
  readonly reloadState: ViewerReloadState | null;
  readonly flags: ViewerFlags;
  readonly flyKeys: Set<string>;
}

export const createViewerControllerSetup = (
  element: HTMLElement,
  options: ViewerOptions,
): ViewerControllerSetup => {
  const canvas = element as HTMLCanvasElement;
  canvas.tabIndex = 0;
  const lifecycle = new ViewerLifecycle();
  const params = new URLSearchParams(location.search);
  const features = resolveViewerFeatures({
    features: options.features,
    params,
  });
  const ui = resolveViewerUi({ ui: options.ui });
  const loadingOverlay = createLoadingOverlay(
    canvas.parentElement ?? document.body,
    lifecycle,
    options.onProgress,
    features.loadingIndicator,
  );
  const reloadState = takeViewerReloadState(sessionStorage, location.pathname);
  const flags = readViewerFlags({ features, options, params });
  const flyKeys = new Set<string>();
  return {
    canvas,
    lifecycle,
    features,
    ui,
    loadingOverlay,
    reloadState,
    flags,
    flyKeys,
  };
};
