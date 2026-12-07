import {
  tourFromPreparedTrack,
  type CameraTour,
  type PreparedAnimationTrack,
} from "./camera-tour.js";
import type { SceneSettings } from "./decoded-scene.js";
import { resolveSceneManifest, scenePlaneNames } from "./scene-manifest.js";
import {
  formatDecimalBytes,
  syncPlaybackControls,
  syncSceneControls,
} from "./viewer-controls.js";
import type {
  RendererBackend,
  SceneSource,
  ViewerLoadProgress,
} from "./backend-contracts.js";
import type {
  CameraPose,
  SceneRef,
  SceneSelectOptions,
  SceneSelectOutcome,
  SceneStats,
  TransitionOptions,
  ViewerChangeOrigin,
  ViewerControls,
  ViewerSceneOption,
} from "./viewer-contracts.js";
import {
  type CameraGlide,
  type TourPlaybackOptions,
  type TourStopOptions,
  type ViewerCameraController,
} from "./viewer-camera-controller.js";
import type { ViewerAttributes } from "./viewer-attributes.js";
import type { ViewerTransitionController } from "./viewer-transition-controller.js";
import type { ViewerLifecycle } from "./viewer-lifecycle.js";
import { requiredStagesForAttributes } from "./viewer-stage-status.js";
import { splitSceneLabel } from "./viewer-ui-scenes.js";
import { setViewerUiElementHidden } from "./viewer-ui-regions.js";
import {
  defaultSceneIndex,
  detectSceneSizeAxis,
  nextSceneInSize,
  stripSizePrefix,
  type SceneSizeAxis,
} from "./viewer-scene-size.js";

/** Empty string for a scene with no active splats — never "Infinity bits". */
export const formatBitsPerSplat = (
  bytes: number,
  splatCount: number,
): string =>
  splatCount > 0
    ? `${Math.round((bytes * 8) / splatCount)} bits / Gaussian`
    : "";

export const SCENE_SHOWCASE_SECONDS = 20;
export const SCENE_TRANSITION_DURATION_MS = 1_500;
export const showcaseProgressFraction = (
  now: number,
  startedAt: number,
  deadline: number,
): number => {
  if (deadline <= startedAt) return 1;
  return Math.min(1, Math.max(0, (now - startedAt) / (deadline - startedAt)));
};
type AuthoredTourSetting = NonNullable<SceneSettings["authoredTour"]>;
type AuthoredTourKey = string | PreparedAnimationTrack;
/** Tiers of one scene share a sidecar URL, so they share one fetch. */
const authoredTourKey = (reference: AuthoredTourSetting): AuthoredTourKey =>
  "url" in reference ? reference.url : reference;
interface SceneSelectionOptions {
  readonly lifecycle: ViewerLifecycle;
  readonly scenes: readonly ViewerSceneOption[] | null;
  readonly initialSettings: SceneSettings;
  readonly initialFovDegrees: number;
  readonly camera: ViewerCameraController;
  readonly attributes?: Pick<ViewerAttributes, "get" | "clearIntent">;
  readonly backend: RendererBackend;
  readonly transitions: ViewerTransitionController;
  readonly controlsEnabled: boolean;
  readonly cameraTourEnabled?: boolean;
  readonly showcaseEnabled?: boolean;
  readonly showcaseSeconds?: number;
  readonly latestProgress: () => ViewerLoadProgress | null;
  readonly clearSelection: () => void;
  readonly onSceneChanged?: (
    source: ViewerSceneOption["source"],
    origin: ViewerChangeOrigin,
  ) => void;
  readonly onSizeChanged?: (origin: ViewerChangeOrigin) => void;
  readonly onStatsChanged?: () => void;
  /** A selection failed to load; `retry` asks for the same selection again. */
  readonly onLoadFailed?: (retry: () => void) => void;
  readonly destroyed: () => boolean;
  readonly measureScene?: (source: SceneSource) => Promise<number>;
  readonly fetchAuthoredTour?: (url: string) => Promise<PreparedAnimationTrack>;
}
type SceneInfo = Omit<SceneStats, "containerBytes"> & {
  readonly containerBytes: number | null;
};
export class ViewerSceneSelection {
  private readonly sizeAxis: SceneSizeAxis | null;
  private currentSceneIndex: number | null;
  private requestedSceneIndex: number | null;
  private selectionGeneration = 0;
  readonly refs: readonly SceneRef[];
  private authoredTourRef: SceneSettings["authoredTour"];
  private readonly authoredTourCache = new Map<
    AuthoredTourKey,
    Promise<CameraTour>
  >();
  private authoredPlayGeneration = 0;
  private authoredPlayPending = false;
  /** The scene's loaded authored tour, or one a host handed in. */
  private tourSource: CameraTour | null = null;
  private tourAvailable: boolean;
  private controls: ViewerControls | null = null;
  private showcaseTimer: number | null = null;
  private showcaseProgressFrame: number | null = null;
  private showcaseStartedAt: number | null = null;
  private showcaseDeadline: number | null = null;
  private showcasePlaying = false;
  private infoGeneration = 0;
  private sceneInfo: SceneInfo | null = null;
  private resetPose: CameraPose;
  constructor(private readonly options: SceneSelectionOptions) {
    this.sizeAxis = options.scenes ? detectSceneSizeAxis(options.scenes) : null;
    this.currentSceneIndex = options.scenes
      ? defaultSceneIndex(options.scenes)
      : null;
    this.requestedSceneIndex = this.currentSceneIndex;
    this.refs = (options.scenes ?? []).map((scene, index) => {
      const label = scene.name ?? scene.label ?? `Scene ${index + 1}`;
      const tier = this.sizeAxis?.keyByIndex[index] ?? null;
      const name = tier === null ? label : stripSizePrefix(label);
      return { id: tier ? `${tier}/${name}` : name, name, tier, index };
    });
    this.authoredTourRef = this.authoredTourFor(options.initialSettings);
    this.tourAvailable = Boolean(this.authoredTourRef);
    this.resetPose = {
      position: options.camera.eye(),
      target: [...options.camera.orbit.target],
      fov: options.camera.fov,
    };
  }
  get current(): number | null {
    return this.currentSceneIndex;
  }
  get currentName(): string | null {
    if (this.currentSceneIndex === null || !this.options.scenes) return null;
    const scene = this.options.scenes[this.currentSceneIndex];
    return scene.name ?? scene.label ?? `Scene ${this.currentSceneIndex + 1}`;
  }
  get currentRef(): SceneRef | null {
    return this.currentSceneIndex === null
      ? null
      : this.refs[this.currentSceneIndex];
  }
  get sizes(): readonly string[] {
    return this.sizeAxis?.keys ?? [];
  }
  get currentSize(): string | null {
    if (this.currentSceneIndex === null) return null;
    return this.sizeAxis?.keyByIndex[this.currentSceneIndex] ?? null;
  }
  stats(): SceneStats | null {
    const info = this.sceneInfo;
    return info && info.containerBytes !== null
      ? { ...info, containerBytes: info.containerBytes }
      : null;
  }
  get hasTour(): boolean {
    return this.tourAvailable;
  }
  private loadAuthoredTour(
    reference: AuthoredTourSetting,
  ): Promise<CameraTour> {
    const key = authoredTourKey(reference);
    const cached = this.authoredTourCache.get(key);
    if (cached) return cached;
    const fetchTrack =
      this.options.fetchAuthoredTour ??
      (async (url: string) => {
        const response = await fetch(url);
        if (!response.ok)
          throw new Error(
            `Could not load authored camera tour (${response.status}).`,
          );
        return (await response.json()) as PreparedAnimationTrack;
      });
    const track =
      "url" in reference
        ? fetchTrack(reference.url)
        : Promise.resolve(reference);
    const loaded = track.then(tourFromPreparedTrack);
    this.authoredTourCache.set(key, loaded);
    loaded.catch(() => this.authoredTourCache.delete(key));
    return loaded;
  }
  private authoredTourFor(
    settings: SceneSettings = {},
  ): SceneSettings["authoredTour"] {
    return this.options.cameraTourEnabled === false
      ? undefined
      : settings.authoredTour;
  }
  attachControls(controls: ViewerControls): void {
    this.controls = controls;
    this.updateSceneControls();
    this.updateControls();
  }
  private authoredResetPose(settings: SceneSettings = {}): CameraPose | null {
    const sceneCamera = settings.camera;
    if (!sceneCamera?.position || !sceneCamera.target) return null;
    return {
      position: [...sceneCamera.position],
      target: [...sceneCamera.target],
      fov: sceneCamera.fov ?? this.options.initialFovDegrees,
    };
  }
  private resolveResetPose(settings: SceneSettings = {}): CameraPose {
    return this.authoredResetPose(settings) ?? this.resetPose;
  }
  selectScene = async (
    index: number,
    { preserveCamera = false, instant = false }: SceneSelectOptions = {},
    origin: ViewerChangeOrigin = "system",
  ): Promise<SceneSelectOutcome> => {
    const { scenes } = this.options;
    const sceneRef = this.refs[index];
    if (!scenes || !sceneRef) return this.unavailable({ index });
    const generation = ++this.selectionGeneration;
    if (this.options.destroyed())
      return { status: "superseded", scene: sceneRef };
    if (index === this.currentSceneIndex) {
      this.cancelPendingSelection();
      return { status: "unchanged", scene: sceneRef };
    }
    this.options.clearSelection();
    const scene = scenes[index];
    this.requestedSceneIndex = index;
    let glide: CameraGlide | null = null;
    const currentGlide = (): CameraGlide | null => glide;
    const transitionBase = {
      duration: instant ? 0 : SCENE_TRANSITION_DURATION_MS / 1_000,
      background: scene.settings?.background?.color ?? [0, 0, 0],
    };
    const transition: TransitionOptions = preserveCamera
      ? {
          ...transitionBase,
          ...(this.options.attributes
            ? {
                requiredStages: requiredStagesForAttributes(
                  this.options.attributes.get(),
                ),
              }
            : {}),
        }
      : {
          ...transitionBase,
          onStart: () => {
            if (!this.ownsRequest(index, generation)) return;
            glide = this.options.camera.glideToPose(
              this.resolveResetPose(scene.settings),
              SCENE_TRANSITION_DURATION_MS,
            );
          },
        };
    try {
      await this.options.transitions.to(scene.source, transition);
    } catch (error) {
      currentGlide()?.cancel();
      if (!this.ownsRequest(index, generation))
        return { status: "superseded", scene: sceneRef };
      this.requestedSceneIndex = this.currentSceneIndex;
      this.updateSceneControls();
      this.options.onLoadFailed?.(
        () => void this.selectScene(index, { preserveCamera, instant }, origin),
      );
      return { status: "failed", scene: sceneRef, error: String(error) };
    }
    if (!this.ownsRequest(index, generation)) {
      currentGlide()?.cancel();
      return { status: "superseded", scene: sceneRef };
    }
    const landedGlide = preserveCamera ? null : currentGlide();
    const landed = preserveCamera
      ? true
      : landedGlide
        ? this.options.camera.finishGlide(landedGlide)
        : false;
    this.currentSceneIndex = index;
    this.options.attributes?.clearIntent();
    this.applySceneSettings(scene.settings, { preserveCamera });
    // A scene's authored reset pose is its anchored first test frame. Land on
    // it before restarting showcase playback so manual and automatic scene
    // transitions share the same incoming camera target, even if no glide ran.
    if (
      !preserveCamera &&
      !landed &&
      (landedGlide === null || landedGlide.status === "active")
    )
      void this.resetCamera();
    this.options.onSceneChanged?.(scene.source, origin);
    if (this.showcasePlaying && !preserveCamera) {
      this.ensureShowcaseTour();
      this.restartShowcaseSchedule();
    }
    this.updateSceneControls();
    void this.updateSceneInfo(scene.source);
    return this.currentSceneIndex === index
      ? { status: "applied", scene: sceneRef }
      : { status: "failed", scene: sceneRef, error: "Scene did not land" };
  };
  private ownsRequest(index: number, generation: number): boolean {
    return (
      !this.options.destroyed() &&
      this.requestedSceneIndex === index &&
      this.selectionGeneration === generation
    );
  }
  private cancelPendingSelection(): void {
    this.requestedSceneIndex = this.currentSceneIndex;
    this.options.transitions.cancel();
  }
  private unavailable(
    requested:
      | { readonly index: number }
      | {
          readonly name: string;
          readonly tier?: string;
        },
  ): SceneSelectOutcome {
    // Nothing was asked of the backend, so nothing is cancelled: an impossible
    // request must not tear down an in-flight selection that can still land.
    return { status: "unavailable", requested };
  }
  private sceneLabelAt(
    scenes: readonly ViewerSceneOption[],
    index: number,
  ): { readonly datasetKey: string; readonly sceneLabel: string } {
    const scene = scenes[index];
    return splitSceneLabel(scene.name ?? scene.label ?? `Scene ${index + 1}`);
  }
  /**
   * Swap the size variant while staying on the same scene. The counterpart is
   * matched by (dataset, scene) rather than by position. If the requested size
   * has no counterpart, the current scene stays selected and the request is
   * reported as unavailable.
   */
  selectSize(
    sizeKey: string,
    origin: ViewerChangeOrigin = "system",
  ): Promise<SceneSelectOutcome> {
    const { scenes } = this.options;
    const axis = this.sizeAxis;
    if (!axis || !scenes || !axis.keys.includes(sizeKey))
      return Promise.resolve(
        this.unavailable({ name: this.currentRef?.name ?? "", tier: sizeKey }),
      );
    const currentIndex = this.currentSceneIndex ?? defaultSceneIndex(scenes);
    const currentKey = axis.keyByIndex[currentIndex];
    if (currentKey === sizeKey)
      return this.selectScene(
        currentIndex,
        {
          preserveCamera: true,
          instant: true,
        },
        origin,
      );
    const wanted = this.sceneLabelAt(scenes, currentIndex);
    const inSize = (index: number): boolean =>
      axis.keyByIndex[index] === sizeKey;
    const counterpart = scenes.findIndex((_, index) => {
      if (!inSize(index)) return false;
      const label = this.sceneLabelAt(scenes, index);
      return (
        label.datasetKey === wanted.datasetKey &&
        label.sceneLabel === wanted.sceneLabel
      );
    });
    if (counterpart < 0) {
      // Ragged grid: put the slider back rather than leaving it pointing at a
      // size that was never applied.
      this.controls?.setActiveSize(currentKey);
      return Promise.resolve(
        this.unavailable({ name: wanted.sceneLabel, tier: sizeKey }),
      );
    }
    this.controls?.setActiveSize(sizeKey);
    return this.selectScene(
      counterpart,
      {
        preserveCamera: true,
        instant: true,
      },
      origin,
    ).then((outcome) => {
      if (outcome.status === "applied" && this.currentSize === sizeKey)
        this.options.onSizeChanged?.(origin);
      return outcome;
    });
  }
  selectByRef = (
    query: { readonly name: string; readonly tier?: string },
    options?: SceneSelectOptions,
    origin: ViewerChangeOrigin = "system",
  ): Promise<SceneSelectOutcome> => {
    const tier = query.tier ?? this.currentSize ?? undefined;
    const ref = this.refs.find(
      (candidate) =>
        candidate.name === query.name && candidate.tier === (tier ?? null),
    );
    return ref
      ? this.selectScene(ref.index, options, origin)
      : Promise.resolve(
          this.unavailable({ ...query, ...(tier ? { tier } : {}) }),
        );
  };
  applySceneSettings(
    settings: SceneSettings = {},
    { preserveCamera = false }: SceneSelectOptions = {},
  ): void {
    this.authoredPlayGeneration += 1;
    if (!preserveCamera) this.options.camera.stopTour();
    this.authoredTourRef = this.authoredTourFor(settings);
    this.tourSource = null;
    this.tourAvailable = Boolean(this.authoredTourRef);
    const authoredResetPose = this.authoredResetPose(settings);
    if (!preserveCamera && authoredResetPose)
      this.resetPose = authoredResetPose;
    this.updateControls();
  }
  /** Play whatever the current tour source is; automatic and explicit
   * playback differ only in the options they pass. */
  playTour(options: TourPlaybackOptions = {}): void {
    const tour = this.tourSource;
    if (!tour) {
      if (this.authoredTourRef) void this.playAuthored(options);
      return;
    }
    this.tourAvailable = true;
    this.options.camera.startTour(tour, options);
  }
  /** Adopt a tour from outside the viewer and play it. */
  startTour = (tour: CameraTour, options: TourPlaybackOptions = {}): void => {
    this.authoredPlayGeneration += 1;
    this.tourSource = tour;
    this.playTour(options);
  };
  /** Fetch and play the current scene's finalized authored path. Shared URLs
   * reuse one promise across tier changes and replay. */
  playAuthored = async (
    options: TourPlaybackOptions = {},
  ): Promise<boolean> => {
    const reference = this.authoredTourRef;
    if (!reference) return false;
    const generation = ++this.authoredPlayGeneration;
    this.authoredPlayPending = true;
    try {
      const tour = await this.loadAuthoredTour(reference);
      if (
        generation !== this.authoredPlayGeneration ||
        !this.authoredTourRef ||
        authoredTourKey(this.authoredTourRef) !== authoredTourKey(reference) ||
        this.options.destroyed()
      )
        return false;
      this.tourSource = tour;
      this.tourAvailable = true;
      this.options.camera.startTour(tour, options);
      this.updateControls();
      return true;
    } catch (error) {
      console.error("Failed to load authored camera tour:", error);
      return false;
    } finally {
      if (generation === this.authoredPlayGeneration)
        this.authoredPlayPending = false;
    }
  };
  stopTour = (options: TourStopOptions = {}): void => {
    this.authoredPlayGeneration += 1;
    this.authoredPlayPending = false;
    this.options.camera.stopTour(options);
  };
  toggleTour(): void {
    if (this.options.camera.playing || this.authoredPlayPending)
      this.stopTour();
    else this.playTour();
  }
  toggleShowcase(): void {
    if (this.options.showcaseEnabled === false) return;
    if (this.showcasePlaying) {
      this.stopShowcase();
      return;
    }
    const { scenes } = this.options;
    if (!scenes || scenes.length < 2 || !this.tourAvailable) return;
    this.showcasePlaying = true;
    this.ensureShowcaseTour();
    this.scheduleShowcase();
    this.updateControls();
  }
  destroy(): void {
    this.stopShowcase();
  }
  /**
   * Reset lands on the first frame of the tour last played, so that reset and
   * "Animate camera" agree on where the tour begins. Before a tour is loaded
   * the scene's still camera stands in; the exporter anchors prepared tours
   * to exactly that pose.
   */
  resetCamera(durationMs = 0): Promise<void> {
    this.authoredPlayGeneration += 1;
    this.authoredPlayPending = false;
    const tour = this.tourSource;
    this.options.camera.resetTour(tour);
    const pose = tour ? tour.sample(0) : this.resetPose;
    if (durationMs <= 0) {
      this.options.camera.setPose(pose);
      return Promise.resolve();
    }
    return this.options.camera.glideToPose(pose, durationMs).settled;
  }
  updateControls = (): void => {
    if (!this.controls) return;
    syncPlaybackControls(this.controls, {
      enabled: this.options.controlsEnabled,
      tourAvailable: this.tourAvailable,
      tourPlaying: this.options.camera.playing,
      showcaseAvailable: Boolean(
        this.options.showcaseEnabled !== false &&
          this.options.scenes &&
          this.options.scenes.length > 1,
      ),
      showcasePlaying: this.showcasePlaying,
    });
  };
  updateSceneInfo = async (source?: SceneSource): Promise<void> => {
    const generation = ++this.infoGeneration;
    this.sceneInfo = null;
    if (this.controls) {
      if (this.controls.splatCount) this.controls.splatCount.textContent = "";
      if (this.controls.bitsPerSplat)
        this.controls.bitsPerSplat.textContent = "";
      if (this.controls.containerSize)
        setViewerUiElementHidden(this.controls.containerSize, true);
    }
    this.options.onStatsChanged?.();
    // WebGPU decode exposes activeCount directly; the WebGL2 CPU decode
    // nests it under .splats.
    const decoded = this.options.backend.internals?.decoded;
    if (!decoded) return;
    const activeCount =
      "activeCount" in decoded
        ? decoded.activeCount
        : decoded.splats!.activeCount;
    const scene = this.currentRef;
    if (!scene) return;
    this.sceneInfo = { scene, splatCount: activeCount, containerBytes: null };
    if (this.controls) {
      if (this.controls.splatCount)
        this.controls.splatCount.textContent = `${this.sceneInfo.splatCount.toLocaleString(
          "en-US",
        )} Gaussians`;
      if (this.controls.bitsPerSplat)
        this.controls.bitsPerSplat.textContent = "";
      if (this.controls.containerSize) {
        setViewerUiElementHidden(this.controls.containerSize, true);
        this.controls.containerSize.classList.remove("is-tooltip-open");
      }
    }
    this.options.onStatsChanged?.();
    let bytes;
    try {
      bytes = source ? await this.measureScene(source) : null;
    } catch {
      return;
    }
    if (generation !== this.infoGeneration || bytes === null) return;
    this.sceneInfo = { scene, splatCount: activeCount, containerBytes: bytes };
    if (this.controls?.containerSize) {
      this.controls.containerSize.textContent = formatDecimalBytes(bytes, "MB");
      this.controls.containerSize.removeAttribute("title");
      this.controls.containerSize.removeAttribute("data-tooltip");
      setViewerUiElementHidden(this.controls.containerSize, false);
    }
    if (this.controls?.bitsPerSplat)
      this.controls.bitsPerSplat.textContent = formatBitsPerSplat(
        bytes,
        activeCount,
      );
    this.options.onStatsChanged?.();
  };
  private updateSceneControls(): void {
    if (!this.controls || !this.options.scenes) return;
    const sizeKey =
      this.currentSceneIndex === null
        ? undefined
        : this.sizeAxis?.keyByIndex[this.currentSceneIndex];
    // Order matters: setActiveSize rewrites each pill's data-scene-index for
    // the active size, and syncSceneControls then matches selection on it.
    if (sizeKey !== undefined) this.controls.setActiveSize(sizeKey);
    syncSceneControls(this.controls, this.currentSceneIndex);
  }
  /**
   * Make sure the showcase has a camera path running, without disturbing one
   * that already is. `startTour` rewinds to t=0, so restarting a playing tour
   * snaps the camera back to the path's first frame; a scene switch is the only
   * moment that should happen, and there the tour has already been stopped.
   */
  private ensureShowcaseTour(): void {
    if (!this.showcasePlaying) return;
    if (!this.tourAvailable) {
      this.stopShowcase();
      return;
    }
    if (this.options.camera.playing) return;
    this.playTour();
    this.updateControls();
  }
  private scheduleShowcase(): void {
    if (
      this.showcaseTimer !== null ||
      !this.showcasePlaying ||
      !this.options.scenes ||
      this.options.scenes.length < 2
    )
      return;
    const duration =
      (this.options.showcaseSeconds ?? SCENE_SHOWCASE_SECONDS) * 1_000;
    this.showcaseStartedAt = this.options.lifecycle.now();
    this.showcaseDeadline = this.showcaseStartedAt + duration;
    this.updateShowcaseProgress(this.showcaseStartedAt);
    this.scheduleShowcaseProgressFrame();
    // The lifecycle owns this timer so teardown cannot leave a showcase loop
    // running after its viewer has been destroyed. The progress bar reads the
    // same deadline, so it cannot drift into a second transition schedule.
    this.showcaseTimer = this.options.lifecycle.setTimeout(() => {
      this.showcaseTimer = null;
      this.updateShowcaseProgress(
        this.showcaseDeadline ?? this.options.lifecycle.now(),
      );
      void this.advanceShowcase();
    }, duration);
  }

  private scheduleShowcaseProgressFrame(): void {
    if (
      this.showcaseProgressFrame !== null ||
      !this.showcasePlaying ||
      this.showcaseDeadline === null ||
      !this.controls
    )
      return;
    this.showcaseProgressFrame = this.options.lifecycle.requestFrame((now) => {
      this.showcaseProgressFrame = null;
      if (!this.showcasePlaying || this.showcaseDeadline === null) return;
      this.updateShowcaseProgress(now);
      if (now < this.showcaseDeadline) this.scheduleShowcaseProgressFrame();
    });
  }

  private updateShowcaseProgress(now: number): void {
    if (
      !this.controls?.showcaseProgressBar ||
      !this.controls.showcaseProgressTrack ||
      !this.showcasePlaying ||
      this.showcaseStartedAt === null ||
      this.showcaseDeadline === null
    )
      return;
    const fraction = showcaseProgressFraction(
      now,
      this.showcaseStartedAt,
      this.showcaseDeadline,
    );
    this.controls.showcaseProgressBar.style.width = `${fraction * 100}%`;
    this.controls.showcaseProgressTrack.setAttribute(
      "aria-valuenow",
      String(Math.round(fraction * 100)),
    );
  }

  private restartShowcaseSchedule(): void {
    if (!this.showcasePlaying) return;
    if (this.showcaseTimer !== null)
      this.options.lifecycle.clearTimeout(this.showcaseTimer);
    if (this.showcaseProgressFrame !== null)
      this.options.lifecycle.cancelFrame(this.showcaseProgressFrame);
    this.showcaseTimer = null;
    this.showcaseProgressFrame = null;
    this.scheduleShowcase();
  }
  private async advanceShowcase(): Promise<void> {
    const { scenes } = this.options;
    if (!this.showcasePlaying || !scenes || scenes.length < 2) return;
    this.resetShowcaseProgress();
    if (this.showcaseProgressFrame !== null)
      this.options.lifecycle.cancelFrame(this.showcaseProgressFrame);
    this.showcaseProgressFrame = null;
    const current = this.currentSceneIndex ?? 0;
    const next = nextSceneInSize(this.sizeAxis, scenes.length, current);
    await this.selectScene(next);
    if (!this.showcasePlaying) return;
    if (this.currentSceneIndex !== next) {
      this.stopShowcase();
      return;
    }
    this.ensureShowcaseTour();
    this.scheduleShowcase();
  }
  private stopShowcase(): void {
    this.showcasePlaying = false;
    if (this.showcaseTimer !== null)
      this.options.lifecycle.clearTimeout(this.showcaseTimer);
    if (this.showcaseProgressFrame !== null)
      this.options.lifecycle.cancelFrame(this.showcaseProgressFrame);
    this.showcaseTimer = null;
    this.showcaseProgressFrame = null;
    this.showcaseStartedAt = null;
    this.showcaseDeadline = null;
    this.resetShowcaseProgress();
    this.options.camera.stopTour();
    this.updateControls();
  }
  private resetShowcaseProgress(): void {
    if (
      !this.controls?.showcaseProgressBar ||
      !this.controls.showcaseProgressTrack
    )
      return;
    this.controls.showcaseProgressBar.style.width = "0%";
    this.controls.showcaseProgressTrack.setAttribute("aria-valuenow", "0");
  }
  private async measureScene(source: SceneSource): Promise<number> {
    if (this.options.measureScene) return this.options.measureScene(source);
    // Progressive loads already carried the manifest through progress
    // events; only the non-progressive path has to fetch it here.
    const progress = this.options.latestProgress();
    const manifest =
      progress && "manifest" in progress
        ? progress.manifest
        : await resolveSceneManifest(source);
    return (
      manifest.metadata.bytes +
      scenePlaneNames.reduce(
        (total, name) => total + manifest.planes[name].bytes,
        0,
      )
    );
  }
}
