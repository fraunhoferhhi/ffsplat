// The seam between the viewer and its two renderers. The public API in
// viewer-contracts builds on these types; nothing here depends on it.
import type { DecodedScenePayload } from "./decoded-scene.js";
import type { DecodedGpuScene } from "./webgpu/decode-scene.js";
import type { LoadProgress } from "./sog-xt-bundle.js";
import type {
  ProgressiveSceneProgress,
  RequiredSceneStage,
} from "./progressive-scene-loader.js";
import type { SceneInput } from "./scene-input.js";
import type { createPresenter } from "./webgpu/present.js";
import type { createSceneRenderer } from "./webgpu/scene-renderer.js";
import type { FrameTimer } from "./timing-hud.js";
import type {
  BackendCamera,
  RenderOptions,
  RenderingSettings,
} from "./render-types.js";

export type BackendKind = "webgpu" | "webgl2";
export type Color4 = [number, number, number, number];
export type SceneSource = SceneInput;
export type ViewerLoadProgress = LoadProgress | ProgressiveSceneProgress;

export interface Orbit {
  target: number[];
  radius: number;
  yaw: number;
  pitch: number;
}

export interface BackendSceneHandle {
  readonly id: symbol;
  readonly source: SceneSource;
  /** Resolves once the buffers needed for a scene morph contain real data. */
  readonly morphReady?: Promise<void>;
  /** Resolves once the manifest-wide progressive stream has settled. */
  readonly streamComplete?: Promise<void>;
  /** WebGL2: resolves after the first ordered (or already-ordered) result. */
  readonly firstSortReady?: Promise<void>;
}

export interface BackendSceneEntry {
  readonly handle: BackendSceneHandle;
  fade: number;
}

export interface FrameTiming {
  readonly current: Readonly<Record<string, number>>;
  readonly average: Readonly<Record<string, number>>;
}

export interface BackendOptions {
  readonly timingEnabled?: boolean;
  /** Diagnostic only. Prevents WebGL command queueing by finishing each frame. */
  readonly synchronizeFrames?: boolean;
  readonly progressiveReveal?: boolean;
  readonly clearColor?: Color4;
  readonly rendering?: RenderingSettings;
  /** The device or context is gone for good; the message says why. */
  readonly onContextLost?: (message: string) => void;
  readonly onSortApplied?: () => void;
}

export type WebGpuPresenter = ReturnType<typeof createPresenter>;
export type WebGpuSceneRenderer = ReturnType<typeof createSceneRenderer>;

export interface WebGpuBackendInternals {
  readonly kind: "webgpu";
  readonly device: GPUDevice | null;
  readonly presenter: WebGpuPresenter | null;
  readonly renderer: WebGpuSceneRenderer | null;
  readonly decoded: DecodedGpuScene | null;
  readonly frameTimer: FrameTimer | null;
  readonly handles: ReadonlySet<BackendSceneHandle>;
  readonly gl: null;
}

export interface WebGl2BackendInternals {
  readonly kind: "webgl2";
  readonly device: null;
  readonly presenter: null;
  readonly renderer: null;
  readonly decoded: DecodedScenePayload | null;
  readonly gl: WebGL2RenderingContext | null;
  readonly programs: readonly WebGLProgram[];
  readonly scenes: readonly BackendSceneEntry[];
  readonly handles: ReadonlySet<BackendSceneHandle>;
}

export type BackendInternals = WebGpuBackendInternals | WebGl2BackendInternals;

export interface BackendLoadOptions {
  readonly signal?: AbortSignal;
  readonly progressiveReveal?: boolean;
  readonly requiredStages?: ReadonlySet<RequiredSceneStage>;
  readonly onProgress?: (progress: ViewerLoadProgress) => void;
  readonly onStageReady?: (stage: RequiredSceneStage) => void;
}

export interface RendererBackend {
  readonly kind: BackendKind;
  readonly errors: string[];
  readonly internals: BackendInternals;
  loadScene(
    source: SceneSource,
    options?: BackendLoadOptions,
  ): Promise<BackendSceneHandle>;
  setScenes(scenes: readonly BackendSceneEntry[]): void;
  prepareRenderingSettings(
    settings?: readonly RenderingSettings[],
  ): Promise<void>;
  setRenderingSettings(settings: RenderingSettings): Promise<void>;
  setFade(index: number, value: number): void;
  setMorph(index: number, morphT: number, scaleFade: number): void;
  setHighlight(index: number): void;
  renderFrame(camera: BackendCamera, options?: RenderOptions): void;
  resize(width: number, height: number): void;
  readTiming(callback: (timing: FrameTiming) => void): Promise<boolean>;
  whenIdle(): Promise<void>;
  destroyScene(handle: BackendSceneHandle): void;
  fitCameraToScene(
    handle: BackendSceneHandle,
    fovDegrees: number,
  ): Promise<Orbit>;
  /** Debug: lose the device or context the way a driver reset would. */
  loseContext(): Promise<void>;
  destroy(): void;
}
