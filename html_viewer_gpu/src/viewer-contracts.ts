// The viewer's public API: what a host page holds and calls.
import type { SceneSettings } from "./decoded-scene.js";
import type { CameraTour } from "./camera-tour.js";
import type {
  BackendInternals,
  BackendKind,
  Orbit,
  SceneSource,
  ViewerLoadProgress,
  WebGpuPresenter,
  WebGpuSceneRenderer,
} from "./backend-contracts.js";
import type { RequiredSceneStage } from "./progressive-scene-loader.js";
import type { RenderingSettings } from "./render-types.js";

export type AttributeKey =
  | "positionDetail"
  | "shDc"
  | "shAc"
  | "scales"
  | "rotations"
  | "opacity";
export type AttributePanelKey = "positionCoarse" | AttributeKey;
export type AttributeState = Record<AttributeKey, boolean>;
export type AttributeFades = Record<AttributeKey, number>;
export type AttributeReadiness = Record<AttributeKey, boolean>;
type NormalizeLoadProgress<Progress> = Progress extends ViewerLoadProgress
  ? Omit<Progress, "fraction"> & { readonly fraction: number }
  : never;
export type ViewerLoadingState = NormalizeLoadProgress<ViewerLoadProgress>;
/**
 * `load`: a scene could not be fetched or decoded as a whole. `context-lost`:
 * the GPU device or WebGL context is gone and rendering has stopped for good.
 */
export type ViewerErrorState = {
  readonly kind: "load" | "context-lost";
  readonly message: string;
};
export type ViewerChangeOrigin = "user" | "api" | "system";
export type ViewerChangeReason =
  | "ready"
  | "scene"
  | "size"
  | "attributes"
  | "tour"
  | "interaction"
  | "loading"
  | "stats";

export interface ViewerFeatures {
  readonly controls?: boolean;
  readonly hud?: boolean;
  readonly attributeToggles?: boolean;
  readonly showcase?: boolean;
  readonly cameraTour?: boolean;
  readonly explorer?: boolean;
  /**
   * Draw the scene-loading progress box. False leaves loading feedback to the
   * host, which is what a page that draws its own chrome wants; a load failure
   * still surfaces its retry.
   */
  readonly loadingIndicator?: boolean;
}

/**
 * Semantic surfaces in the viewer chrome. Features describe what a build has;
 * regions describe what the host wants shown right now.
 */
export type ViewerUiRegion =
  | "identity"
  | "scenes"
  | "compression"
  | "breakdown"
  | "explorer"
  | "settings"
  | "stats"
  | "playback"
  | "viewport";

/** Named visibility presets for the viewer chrome. */
export type ViewerUiMode =
  | "standalone"
  | "free-explore"
  | "tour-step"
  | "custom";

/** Initial chrome visibility supplied through the viewer configuration. */
export interface ViewerUiConfig {
  readonly mode?: ViewerUiMode;
  readonly regions?: readonly ViewerUiRegion[];
}

/** A snapshot of the available and currently visible semantic chrome regions. */
export interface ViewerUiState {
  readonly mode: ViewerUiMode;
  readonly available: readonly ViewerUiRegion[];
  readonly visible: readonly ViewerUiRegion[];
}

export interface ViewerSceneOption {
  readonly source: SceneSource;
  readonly settings?: SceneSettings;
  readonly name?: string;
  readonly label?: string;
}

export interface ViewerBranding {
  readonly mark?: string;
  readonly href?: string;
  readonly subtitle?: string;
}

/**
 * When the first frame is presented. By default a viewer shows the coarse
 * scene as soon as it exists and refines it in front of the visitor; a host
 * that would rather show a finished scene names the stages it wants to wait
 * for. Either way the stage is never left blank: a stage that fails, and a
 * hold that runs out of time, both present what has arrived.
 */
export interface ViewerPresentationConfig {
  readonly requiredStages?:
    | "bootstrap"
    | "complete"
    | readonly RequiredSceneStage[];
  /** Present regardless after this long. Defaults to 20 s. */
  readonly holdTimeoutMs?: number;
}

export interface ViewerOptions {
  readonly backend?: BackendKind;
  readonly source?: SceneSource;
  readonly scenes?: readonly ViewerSceneOption[];
  readonly features?: ViewerFeatures;
  readonly branding?: ViewerBranding;
  readonly ui?: ViewerUiConfig;
  readonly presentation?: ViewerPresentationConfig;
  readonly settings?: SceneSettings | PromiseLike<SceneSettings>;
  readonly rendering?: RenderingSettings;
  readonly onProgress?: (progress: ViewerLoadProgress) => void;
}

export interface CameraPose {
  readonly position: readonly number[];
  readonly target: readonly number[];
  readonly fov?: number;
}

export interface SceneRef {
  /** Stable, host-facing identity. Unique across the whole scene list. */
  readonly id: string;
  /** Scene name with any size-tier prefix removed. */
  readonly name: string;
  /** Size-tier key. Null when the export has no size axis. */
  readonly tier: string | null;
  /** Position in `scenes.list`. */
  readonly index: number;
}

export interface SceneStats {
  readonly scene: SceneRef;
  readonly splatCount: number;
  readonly containerBytes: number;
}

export interface SceneSelectOptions {
  /** Leave the camera exactly where it is (size-variant swaps). */
  readonly preserveCamera?: boolean;
  /** Swap with no crossfade. */
  readonly instant?: boolean;
}

export type SceneSelectRequest =
  | { readonly index: number }
  | { readonly name: string; readonly tier?: string };

export type SceneSelectOutcome =
  | { readonly status: "applied"; readonly scene: SceneRef }
  | { readonly status: "unchanged"; readonly scene: SceneRef }
  | { readonly status: "superseded"; readonly scene: SceneRef }
  | { readonly status: "unavailable"; readonly requested: SceneSelectRequest }
  | {
      readonly status: "failed";
      readonly scene: SceneRef;
      readonly error: string;
    };

export interface ViewerStateSnapshot {
  readonly sceneIndex: number | null;
  readonly sceneName: string | null;
  readonly sceneRef: SceneRef | null;
  readonly sizeKey: string | null;
  readonly attributes: AttributeState;
  readonly camera: {
    readonly position: readonly number[];
    readonly target: readonly number[];
    readonly fov: number;
  };
  readonly paused: boolean;
  readonly enabled: boolean;
  readonly tourPlaying: boolean;
  readonly transitionActive: boolean;
  readonly loading: ViewerLoadingState | null;
  readonly error: ViewerErrorState | null;
  readonly sceneStats: SceneStats | null;
}

/**
 * Controls rendered by this build. Element members are nullable only when a
 * build may omit them; collections remain empty and records remain partial.
 */
export interface ViewerControls {
  readonly datasetButtons: HTMLButtonElement[];
  readonly sceneButtons: HTMLButtonElement[];
  readonly sceneTriggerLabel: HTMLSpanElement | null;
  readonly datasetTriggerLabel: HTMLSpanElement | null;
  readonly sizeSlider: HTMLInputElement | null;
  readonly sizeTicks: readonly HTMLElement[];
  readonly setActiveSize: (sizeKey: string) => void;
  readonly playButton: HTMLButtonElement | null;
  readonly showcaseButton: HTMLButtonElement | null;
  readonly showcaseProgressTrack: HTMLDivElement | null;
  readonly showcaseProgressBar: HTMLDivElement | null;
  readonly resetButton: HTMLButtonElement | null;
  readonly fullscreenButton: HTMLButtonElement | null;
  readonly attributesButton: HTMLButtonElement | null;
  readonly attributesPanel: HTMLDivElement | null;
  readonly explorerButton: HTMLButtonElement | null;
  readonly advancedButton: HTMLButtonElement | null;
  readonly advancedPanel: HTMLFormElement | null;
  readonly attributesActionButton: HTMLButtonElement | null;
  readonly attributeToggles: Partial<Record<AttributeKey, HTMLButtonElement>>;
  readonly attributeSizes: Partial<Record<AttributePanelKey, HTMLSpanElement>>;
  readonly attributeProgressBars: Partial<
    Record<AttributePanelKey, HTMLDivElement>
  >;
  readonly attributeTotal: HTMLSpanElement | null;
  readonly splatCount: HTMLSpanElement | null;
  readonly containerSize: HTMLButtonElement | null;
  readonly bitsPerSplat: HTMLSpanElement | null;
  readonly fps: HTMLSpanElement | null;
  readonly backendChip: HTMLSpanElement | null;
  readonly flyKeys: Set<string>;
  /**
   * The card the container explorer mounts into. It is a grid slot of its own so
   * the inspector never lands in an arbitrary free cell of the chrome grid, and
   * it collapses while the explorer is closed like every other card.
   */
  readonly explorerDock: HTMLDivElement;
  readonly root: HTMLDivElement;
}

export interface TourStartOptions {
  /** Stop the tour on the visitor's first camera input, as attract mode wants. */
  readonly cancelOnInteraction?: boolean;
  /** Glide into the tour's first sample over this long instead of cutting. */
  readonly enterMs?: number;
  /**
   * Ease the tour's speed from standing to the user's `speed` over this long
   * (cubic in-out) instead of starting at full speed. Immediate under reduced
   * motion. Defaults to 0.
   */
  readonly rampMs?: number;
}

/** A visitor input that drove the camera. Hovering is not one. */
export type InputActivitySource = "pointer" | "touch" | "key" | "wheel";
export interface InputActivity {
  readonly source: InputActivitySource;
  /** `performance.now()` in the viewer's document at the event. */
  readonly at: number;
}

export interface TransitionOptions {
  readonly duration?: number;
  readonly background?: readonly number[] | null;
  readonly requiredStages?: ReadonlySet<RequiredSceneStage>;
  /** Fired once, immediately before the visible transition begins. */
  readonly onStart?: () => void;
}

export interface Viewer {
  readonly ready: Promise<Viewer>;
  readonly backendKind: BackendKind;
  readonly device: GPUDevice | null;
  readonly presenter: WebGpuPresenter | null;
  readonly renderer: WebGpuSceneRenderer | null;
  readonly decoded: BackendInternals["decoded"];
  readonly internals: BackendInternals;
  readonly gpuErrors: readonly string[];
  readonly camera: {
    getState(): Orbit & { readonly position: number[]; readonly fov: number };
    setOrbit(orbit: Partial<Orbit>): void;
    setPose(pose: CameraPose): void;
    reset(options?: { readonly durationMs?: number }): Promise<void>;
  };
  readonly tour: {
    playAuthored(options?: TourStartOptions): Promise<boolean>;
    start(tour: CameraTour, options?: TourStartOptions): void;
    /** Stops in this tick by default; `rampMs` eases the speed down first. */
    stop(options?: { readonly rampMs?: number }): void;
    seek(seconds: number): void;
    seekProgress(progress: number): void;
    state(): {
      readonly playing: boolean;
      readonly progress: number;
      readonly duration: number;
      /** The speed envelope right now, 0..1; 1 whenever no ramp is in progress. */
      readonly ramp: number;
    };
    readonly playing: boolean;
    speed: number;
  };
  readonly controls: ViewerControls;
  /**
   * Chrome visibility. Features describe what this build has; regions
   * describe what is shown right now, so changing regions never changes the
   * feature configuration or the raw controls returned above.
   */
  readonly ui: {
    /** Regions this build actually has. */
    readonly available: readonly ViewerUiRegion[];
    state(): ViewerUiState;
    /** Intersects with available; unknown or unavailable names are ignored. */
    setVisibleRegions(regions: Iterable<ViewerUiRegion>): ViewerUiState;
    setMode(mode: Exclude<ViewerUiMode, "custom">): ViewerUiState;
  };
  readonly attributes: {
    get(): AttributeState;
    set(
      next: Partial<AttributeState>,
      options?: { readonly immediate?: boolean },
    ): void;
    sizes(): Record<AttributePanelKey, number> | null;
    readiness(): AttributeReadiness;
  };
  readonly selection: {
    get(): number;
    set(index: number): void;
    clear(): void;
    steerTo(position: readonly number[], scale: number): void;
    stopSteering(): void;
  };
  readonly scenes: {
    readonly list: readonly ViewerSceneOption[];
    readonly refs: readonly SceneRef[];
    readonly current: number | null;
    readonly currentRef: SceneRef | null;
    readonly sizes: readonly string[];
    readonly currentSize: string | null;
    select(
      index: number,
      options?: SceneSelectOptions,
    ): Promise<SceneSelectOutcome>;
    selectSize(sizeKey: string): Promise<SceneSelectOutcome>;
    selectByRef(
      query: { readonly name: string; readonly tier?: string },
      options?: SceneSelectOptions,
    ): Promise<SceneSelectOutcome>;
  } | null;
  /**
   * Camera input activity: what the visitor has done to the camera, if
   * anything. Emits once per event that actually drives the camera.
   */
  readonly input: {
    subscribe(listener: (activity: InputActivity) => void): () => void;
    readonly lastActivity: InputActivity | null;
  };
  state(): ViewerStateSnapshot;
  subscribe(
    listener: (
      snapshot: ViewerStateSnapshot,
      reason: ViewerChangeReason,
      origin: ViewerChangeOrigin,
    ) => void,
  ): () => void;
  readonly timing: {
    waitForLastFrame(): Promise<boolean>;
    getLastFrame(): Readonly<Record<string, number>> | null;
    // Whether the frame getLastFrame() describes sorted, or null before any
    // timed frame. Distinct from sortStats.lastFrameSorted, which tracks the
    // most recently RENDERED frame and races ahead of the resolved timings.
    getLastFrameSorted(): boolean | null;
  };
  getFrameCount(): number;
  readonly sortStats: {
    frames: number;
    sorts: number;
    lastFrameSorted: boolean;
  };
  waitForFrame(): Promise<number>;
  requestRender(): void;
  renderOnce(): void;
  readonly transition: {
    to(source: SceneSource, options?: TransitionOptions): Promise<void>;
    readonly active: boolean;
  };
  readonly debug: {
    /** Lose the GPU device or WebGL context, as a driver reset would. */
    loseDevice(): Promise<void>;
    // Survivors of the last sort, i.e. how many splats the draw walks. Null on
    // WebGL2, which sorts on the CPU. Interpreting a Stage-1 or draw cost
    // without it is guesswork: both scale with this number, not with the scene.
    readVisibleCount(): Promise<number | null>;
    readScenePixels(): Promise<{
      readonly width: number;
      readonly height: number;
      readonly nonBlackPixels: number;
    }>;
    readSceneRgba(): Promise<{
      readonly width: number;
      readonly height: number;
      readonly rgba: Uint8Array;
    }>;
    readonly cache: object;
  };
  destroy(): void;
}
