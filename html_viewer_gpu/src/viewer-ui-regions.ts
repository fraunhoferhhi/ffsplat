import type {
  ViewerFeatures,
  ViewerUiConfig,
  ViewerUiMode,
  ViewerUiRegion,
  ViewerUiState,
} from "./viewer-contracts.js";

export const VIEWER_UI_REGIONS = [
  "identity",
  "scenes",
  "compression",
  "breakdown",
  "explorer",
  "settings",
  "stats",
  "playback",
  "viewport",
] as const satisfies readonly ViewerUiRegion[];

type ViewerUiPreset = Exclude<ViewerUiMode, "custom">;

const PRESET_REGIONS: Readonly<
  Record<ViewerUiPreset, readonly ViewerUiRegion[]>
> = {
  standalone: VIEWER_UI_REGIONS,
  "free-explore": [
    "identity",
    "scenes",
    "compression",
    "breakdown",
    "explorer",
    "settings",
  ],
  "tour-step": ["identity"],
};

const REGION_NAMES = new Set<string>(VIEWER_UI_REGIONS);
const MODE_NAMES = new Set<string>([
  "standalone",
  "free-explore",
  "tour-step",
  "custom",
]);

export interface ViewerUiAvailabilityOptions {
  readonly features: Required<ViewerFeatures>;
  readonly hasBranding: boolean;
  readonly sceneCount: number;
  readonly sizeCount: number;
}

/** Resolve the regions that are actually rendered by this viewer build. */
export const resolveViewerUiAvailability = ({
  features,
  hasBranding,
  sceneCount,
  sizeCount,
}: ViewerUiAvailabilityOptions): readonly ViewerUiRegion[] =>
  VIEWER_UI_REGIONS.filter((region) => {
    switch (region) {
      case "identity":
        return hasBranding;
      case "scenes":
        return features.controls && sceneCount >= 2;
      case "compression":
        return features.controls && sizeCount >= 2;
      case "breakdown":
        return features.attributeToggles;
      case "explorer":
        return features.explorer;
      case "settings":
      case "stats":
      case "playback":
      case "viewport":
        return features.controls;
    }
  });

export const isViewerUiRegion = (value: unknown): value is ViewerUiRegion =>
  typeof value === "string" && REGION_NAMES.has(value);

export const isViewerUiMode = (value: unknown): value is ViewerUiMode =>
  typeof value === "string" && MODE_NAMES.has(value);

interface ViewerUiElementState {
  intrinsicHidden: boolean;
  regionHidden: boolean;
}

const elementStates = new WeakMap<HTMLElement, ViewerUiElementState>();

/** Tag an existing DOM element and preserve its non-region hidden state. */
export const tagViewerUiElement = <T extends HTMLElement>(
  element: T,
  region: ViewerUiRegion,
): T => {
  element.setAttribute("data-ffsplat-region", region);
  elementStates.set(element, {
    intrinsicHidden: element.hidden,
    regionHidden: false,
  });
  return element;
};

/** Update a widget's own hidden state without overriding its region state. */
export const setViewerUiElementHidden = (
  element: HTMLElement,
  hidden: boolean,
): void => {
  const state = elementStates.get(element);
  if (!state) {
    element.hidden = hidden;
    return;
  }
  state.intrinsicHidden = hidden;
  element.hidden = hidden || state.regionHidden;
};

const setViewerUiRegionHidden = (
  element: HTMLElement,
  hidden: boolean,
): void => {
  const state = elementStates.get(element);
  if (!state) {
    element.hidden = hidden;
    return;
  }
  state.regionHidden = hidden;
  element.hidden = hidden || state.intrinsicHidden;
};

export type ViewerUiRegionElements = Partial<
  Record<ViewerUiRegion, readonly HTMLElement[]>
>;

export interface ViewerUiRegionController {
  readonly available: readonly ViewerUiRegion[];
  state(): ViewerUiState;
  setVisibleRegions(regions: Iterable<ViewerUiRegion>): ViewerUiState;
  setMode(mode: Exclude<ViewerUiMode, "custom">): ViewerUiState;
}

const sameRegions = (
  left: readonly ViewerUiRegion[],
  right: readonly ViewerUiRegion[],
): boolean =>
  left.length === right.length &&
  left.every((region, index) => region === right[index]);

/** Create the synchronous public region API and apply its initial state. */
export const createViewerUiRegions = ({
  available,
  elements,
  initial,
  onVisibilityChanged,
}: {
  readonly available: readonly ViewerUiRegion[];
  readonly elements: ViewerUiRegionElements;
  readonly initial?: ViewerUiConfig;
  readonly onVisibilityChanged?: (visible: readonly ViewerUiRegion[]) => void;
}): ViewerUiRegionController => {
  const stableAvailable = VIEWER_UI_REGIONS.filter((region) =>
    available.includes(region),
  );
  // `--ui-regions` writes a region list and no mode, because an explicit list
  // *is* the custom mode. Defaulting to "standalone" here would quietly ignore
  // the list and show everything.
  let mode: ViewerUiMode =
    initial?.mode ?? (initial?.regions ? "custom" : "standalone");
  if (!isViewerUiMode(mode)) mode = "standalone";
  let visible = stableAvailable.filter((region) =>
    (mode === "custom"
      ? initial?.regions ?? []
      : PRESET_REGIONS[mode]
    ).includes(region),
  );

  const apply = (): void => {
    const visibleSet = new Set(visible);
    for (const region of VIEWER_UI_REGIONS)
      for (const element of elements[region] ?? [])
        setViewerUiRegionHidden(element, !visibleSet.has(region));
    onVisibilityChanged?.(visible);
  };

  const snapshot = (): ViewerUiState => ({
    mode,
    available: stableAvailable,
    visible,
  });

  const setVisibleRegions = (
    regions: Iterable<ViewerUiRegion>,
  ): ViewerUiState => {
    const requested = new Set<ViewerUiRegion>();
    for (const region of regions)
      if (isViewerUiRegion(region)) requested.add(region);
    const nextVisible = stableAvailable.filter((region) =>
      requested.has(region),
    );
    if (mode !== "custom" || !sameRegions(visible, nextVisible)) {
      mode = "custom";
      visible = nextVisible;
      apply();
    }
    return snapshot();
  };

  const setMode = (
    nextMode: Exclude<ViewerUiMode, "custom">,
  ): ViewerUiState => {
    const candidate: unknown = nextMode;
    if (!isViewerUiMode(candidate) || candidate === "custom") return snapshot();
    const nextVisible = stableAvailable.filter((region) =>
      PRESET_REGIONS[candidate].includes(region),
    );
    if (mode !== candidate || !sameRegions(visible, nextVisible)) {
      mode = candidate;
      visible = nextVisible;
      apply();
    }
    return snapshot();
  };

  apply();
  return {
    available: stableAvailable,
    state: snapshot,
    setVisibleRegions,
    setMode,
  };
};
