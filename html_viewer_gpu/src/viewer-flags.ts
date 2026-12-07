import type { BackendKind } from "./backend-contracts.js";
import type {
  ViewerFeatures,
  ViewerOptions,
  ViewerUiConfig,
} from "./viewer-contracts.js";
import {
  type BackendPreference,
  resolveRenderingSettings,
  type ResolvedRenderingSettings,
} from "./viewer-rendering-settings.js";
import { clamp } from "./math.js";
import { isViewerUiMode } from "./viewer-ui-regions.js";
import {
  resolvePresentation,
  type ResolvedPresentation,
} from "./viewer-presentation.js";

const DEFAULT_SORT_POS_EPS = 0.01;
const DEFAULT_SORT_ANG_EPS = (2 * Math.PI) / 180;

export interface ViewerFlags {
  readonly sortPosEps: number;
  readonly sortAngEps: number;
  readonly showcaseSeconds: number | undefined;
  readonly timingEnabled: boolean;
  /** Diagnostic only: block until each WebGL frame's GPU work completes. */
  readonly webglFinish: boolean;
  readonly forcedBackend: BackendKind | null;
  readonly requestedBackend: BackendPreference;
  readonly rendering: ResolvedRenderingSettings;
  readonly renderScale: number;
  readonly explorerOpen: boolean;
  readonly presentation: ResolvedPresentation;
}

export interface ViewerFeatureResolutionOptions {
  readonly features?: ViewerFeatures;
  readonly params: URLSearchParams;
}

export const resolveViewerFeatures = ({
  features: requested,
  params,
}: ViewerFeatureResolutionOptions): Required<ViewerFeatures> => {
  const controls = requested?.controls ?? true;
  const explorerOverride = params.get("explorer");
  return {
    controls,
    hud: requested?.hud ?? false,
    attributeToggles: requested?.attributeToggles ?? false,
    showcase: requested?.showcase ?? true,
    loadingIndicator: requested?.loadingIndicator ?? true,
    cameraTour: requested?.cameraTour ?? true,
    explorer:
      explorerOverride === "1" || explorerOverride === "open"
        ? true
        : explorerOverride === "0"
          ? false
          : requested?.explorer ?? controls,
  };
};

export const resolveViewerUi = ({
  ui,
}: {
  readonly ui?: ViewerUiConfig;
}): ViewerUiConfig => {
  if (ui?.regions !== undefined)
    return { mode: "custom", regions: [...ui.regions] };
  return {
    mode: isViewerUiMode(ui?.mode) ? ui.mode : "standalone",
  };
};

export const readViewerFlags = ({
  features,
  options,
  params,
}: {
  readonly features: Required<ViewerFeatures>;
  readonly options: ViewerOptions;
  readonly params: URLSearchParams;
}): ViewerFlags => {
  const backendPreference = options.backend ?? params.get("backend");
  const forcedBackend: BackendKind | null =
    backendPreference === "webgpu" || backendPreference === "webgl2"
      ? backendPreference
      : null;
  return {
    sortPosEps: Number(params.get("sortPosEps") ?? DEFAULT_SORT_POS_EPS),
    sortAngEps: Number(params.get("sortAngEps") ?? DEFAULT_SORT_ANG_EPS),
    showcaseSeconds: Number(params.get("sceneDwell") ?? 0) || undefined,
    timingEnabled:
      features.hud || params.get("hud") === "1" || params.get("timing") === "1",
    webglFinish: params.get("webglFinish") === "1",
    forcedBackend,
    requestedBackend: forcedBackend ?? "auto",
    rendering: resolveRenderingSettings(options.rendering, params),
    renderScale: clamp(Number(params.get("renderScale") || 1), 0.25, 1),
    explorerOpen: params.get("explorer") === "open",
    presentation: resolvePresentation({ options, params }),
  };
};
