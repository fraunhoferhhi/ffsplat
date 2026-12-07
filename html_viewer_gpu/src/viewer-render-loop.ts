import type { createHud } from "./webgpu/backend-webgpu.js";
import type { Orbit, RendererBackend } from "./backend-contracts.js";
import type { ViewerAttributes } from "./viewer-attributes.js";
import { RENDER_ATTRIBUTE_KEYS } from "./viewer-attributes.js";
import type { ViewerCameraController } from "./viewer-camera-controller.js";
import type { ViewerLifecycle } from "./viewer-lifecycle.js";
const POINT_SCALE = 0.002;
const clamp = (v: number, lo: number, hi: number) =>
  Math.min(hi, Math.max(lo, v));
interface RenderLoopOptions {
  readonly backend: RendererBackend;
  readonly camera: ViewerCameraController;
  readonly attributes: ViewerAttributes;
  readonly lifecycle: ViewerLifecycle;
  readonly orbit: Orbit;
  readonly hud: ReturnType<typeof createHud> | null;
  readonly timingEnabled: boolean;
  readonly sortPosEps: number;
  readonly sortAngEps: number;
  readonly finishInitialLoading: () => void;
  readonly onFrame?: (time: number) => void;
  /**
   * Start with the first frame withheld. The host releases it once its
   * presentation policy is satisfied, so a scene can be shown complete rather
   * than assembling itself in front of the visitor.
   */
  readonly holdPresentation?: boolean;
}
export class ViewerRenderLoop {
  // `null`, not 0: a browser animation-frame handle is a counter and zero is
  // not a sound "no frame pending" sentinel.
  private rafId: number | null = null;
  private dirty = false;
  private frameCount = 0;
  private visible = true;
  private needsRestSort = false;
  private lastSortCamPos: number[] | null = null;
  private lastSortViewDir: number[] | null = null;
  private readonly sortHistory: { time: number; sorted: boolean }[] = [];
  private lastFrameTiming: Readonly<Record<string, number>> | null = null;
  // Whether the frame `lastFrameTiming` describes sorted. Stored beside the
  // stage times, in the same callback, rather than derived from sortStats: a
  // frame's timings resolve asynchronously, so by the time they arrive
  // sortStats already describes a later frame. Anything measuring the two kinds
  // of frame apart needs the pair to agree.
  private lastFrameTimingSorted: boolean | null = null;
  private lastTimingPromise: Promise<boolean> = Promise.resolve(false);
  private firstFrameResolve: (() => void) | null = null;
  private frameWaiters: ((value: number) => void)[] = [];
  private updateTransition: (now: number) => boolean = () => false;
  private transitionAnimating = () => false;
  private stopped = false;
  private presentationHeld: boolean;
  readonly sortStats = { frames: 0, sorts: 0, lastFrameSorted: false };
  readonly ready = new Promise<void>((resolve) => {
    this.firstFrameResolve = resolve;
  });
  constructor(private readonly options: RenderLoopOptions) {
    this.presentationHeld = options.holdPresentation ?? false;
  }

  /** The canvas is offscreen or the tab hidden; the public snapshot reports this. */
  get paused(): boolean {
    return !this.visible;
  }

  /**
   * Nothing may be drawn. Distinct from `paused`: a first frame still held
   * back by the presentation policy is not a paused renderer.
   */
  private get blocked(): boolean {
    return this.paused || this.presentationHeld;
  }

  /** True until the presentation policy lets the first frame through. */
  get holdingPresentation(): boolean {
    return this.presentationHeld;
  }

  /** Let the first frame through. Idempotent; safe before anything is loaded. */
  releasePresentation(): void {
    if (!this.presentationHeld) return;
    this.presentationHeld = false;
    this.requestRender();
  }

  /**
   * The tour clock belongs to the camera but is owned by this loop: a tour that
   * kept counting through a pause or a hidden tab would resume that much
   * further along the path.
   */
  private syncTourClock(): void {
    this.options.camera.setTourClockRunning(!this.blocked && !this.stopped);
  }

  attachTransition(
    update: (now: number) => boolean,
    animating: () => boolean,
  ): void {
    this.updateTransition = update;
    this.transitionAnimating = animating;
  }
  /**
   * The single owner of "a frame is pending". Both scheduling sites go through
   * it, because `rafId` is the only record of a pending callback: `tick` used
   * to clear it on entry and *assign* it again at the tail, so a
   * `requestRender()` running synchronously inside the tick had its callback
   * silently orphaned and the loop forked. `ViewerTransitionController.finish`
   * does exactly that, so every completed scene transition permanently added
   * one more whole render per displayed frame.
   */
  private scheduleFrame(): void {
    if (this.rafId !== null || this.stopped || this.blocked) return;
    this.rafId = this.options.lifecycle.requestFrame(this.tick);
  }
  requestRender = (): void => {
    this.syncTourClock();
    if (this.stopped || this.blocked) return;
    this.dirty = true;
    this.scheduleFrame();
  };
  renderOnce = ({
    forceSort = true,
  }: { readonly forceSort?: boolean } = {}): void => {
    if (this.stopped || this.blocked) return;
    if (this.rafId !== null) {
      this.options.lifecycle.cancelFrame(this.rafId);
      this.rafId = null;
      this.dirty = false;
    }
    void this.renderNow({ forceSort });
    // A one-off settings render cancels the pending RAF; keep live animation
    // drivers running after the replacement frame.
    if (
      this.options.camera.playing ||
      this.options.camera.gliding ||
      this.transitionAnimating() ||
      this.options.attributes.animating
    )
      this.requestRender();
  };
  waitForFrame(): Promise<number> {
    return new Promise((resolve) => this.frameWaiters.push(resolve));
  }
  setVisible(visible: boolean): void {
    this.visible = visible;
    this.syncTourClock();
    if (visible) this.requestRender();
    else this.cancelPendingFrame();
  }
  stop(): void {
    this.stopped = true;
    this.syncTourClock();
    this.cancelPendingFrame();
  }
  resetSortPosition(): void {
    this.lastSortCamPos = null;
    this.lastSortViewDir = null;
  }
  getFrameCount(): number {
    return this.frameCount;
  }
  waitForLastTiming(): Promise<boolean> {
    return this.lastTimingPromise;
  }
  getLastFrameTiming(): Readonly<Record<string, number>> | null {
    return this.lastFrameTiming;
  }
  getLastFrameTimingSorted(): boolean | null {
    return this.lastFrameTimingSorted;
  }
  private readonly tick = (time: number): void => {
    this.rafId = null;
    if (this.stopped || this.blocked) return;
    // Every animation advanced by this frame follows the browser's shared
    // presentation timeline. Callback delivery time can jitter even when the
    // display cadence does not; sampling `performance.now()` here turns that
    // scheduler jitter into unequal visible camera and fade steps.
    const attributeFadeState = this.options.attributes.update(time);
    if (attributeFadeState.changed) this.dirty = true;
    if (this.options.camera.updateTour(time)) this.dirty = true;
    if (this.options.camera.updateGlide(time)) this.dirty = true;
    if (this.updateTransition(time)) this.dirty = true;
    if (!this.dirty) {
      // Input came to rest with a stale order on screen: settle on one
      // forced-sort frame, then go idle. (Recomputing the cadence deltas
      // here would skip the sort again — they haven't changed since the
      // stale frame.)
      if (this.needsRestSort)
        void this.renderNow({ forceSort: true, frameTime: time });
      return;
    }
    this.dirty = false;
    void this.renderNow({ frameTime: time });
    if (
      this.options.camera.playing ||
      this.options.camera.gliding ||
      this.transitionAnimating() ||
      attributeFadeState.animating ||
      this.needsRestSort
    ) {
      this.scheduleFrame();
    }
  };
  private renderNow({
    forceSort = false,
    frameTime,
  }: {
    readonly forceSort?: boolean;
    readonly frameTime?: number;
  } = {}): Promise<boolean> {
    const { backend, camera } = this.options;
    const backendCamera = camera.buildCamera();
    const viewDir = camera.viewDirection();
    // Normalize by the camera's scene-scale working distance, not by the
    // bounds (which include log-encoded background kilometers). During an
    // authored path the target is merely a unit forward vector, so the camera
    // preserves the distance from which that path was entered.
    const sortDistance = camera.sortDistance();
    const positionDelta = this.lastSortCamPos
      ? Math.hypot(
          backendCamera.cameraPos[0] - this.lastSortCamPos[0],
          backendCamera.cameraPos[1] - this.lastSortCamPos[1],
          backendCamera.cameraPos[2] - this.lastSortCamPos[2],
        ) / sortDistance
      : Infinity;
    const viewAngle = this.lastSortViewDir
      ? Math.acos(
          clamp(
            viewDir[0] * this.lastSortViewDir[0] +
              viewDir[1] * this.lastSortViewDir[1] +
              viewDir[2] * this.lastSortViewDir[2],
            -1,
            1,
          ),
        )
      : Infinity;
    const sorted =
      forceSort ||
      (this.transitionAnimating() && backend.kind === "webgpu") ||
      !this.lastSortCamPos ||
      positionDelta > this.options.sortPosEps ||
      viewAngle > this.options.sortAngEps;
    this.options.hud?.markFrame();
    backend.renderFrame(backendCamera, {
      sort: sorted,
      attributeFades: RENDER_ATTRIBUTE_KEYS.map(
        (key) => this.options.attributes.fades[key],
      ),
      positionDetailFade: this.options.attributes.fades.positionDetail,
      pointScale: POINT_SCALE,
    });
    this.frameCount += 1;
    this.sortStats.frames += 1;
    this.sortStats.lastFrameSorted = sorted;
    this.needsRestSort = !sorted;
    if (sorted) {
      this.sortStats.sorts += 1;
      this.lastSortCamPos = [...backendCamera.cameraPos];
      this.lastSortViewDir = [...viewDir];
    }
    const now = performance.now();
    this.sortHistory.push({ time: now, sorted });
    // Pruned here, not in the reader. The one-second window is a bound on the
    // collection, and hanging it off `recentSortWindow()` — reached only from
    // the timing callback — let the array grow for the life of the page
    // whenever the HUD was off or the backend never delivered timings.
    const cutoff = now - 1000;
    while (this.sortHistory.length && this.sortHistory[0].time < cutoff)
      this.sortHistory.shift();
    // Prefer the animation-frame timestamp: every callback in one browser
    // frame shares it, so duplicate renders inside a frame cannot inflate the
    // rate the way they did when each render contributed its own wall clock.
    this.options.onFrame?.(frameTime ?? now);
    if (this.options.timingEnabled) {
      // Captured now, for the same reason lastFrameTimingSorted is: the
      // timings resolve asynchronously, by which point the window describes a
      // later frame than the one being reported.
      const sortWindow = this.recentSortWindow();
      this.lastTimingPromise = backend.readTiming(({ current, average }) => {
        this.lastFrameTiming = current;
        this.lastFrameTimingSorted = sorted;
        this.options.hud?.update(average, sortWindow);
      });
    } else {
      this.lastTimingPromise = Promise.resolve(false);
    }
    if (this.firstFrameResolve) {
      this.firstFrameResolve();
      this.firstFrameResolve = null;
      this.options.finishInitialLoading();
    }
    const waiters = this.frameWaiters;
    this.frameWaiters = [];
    for (const resolve of waiters) resolve(this.frameCount);
    return this.lastTimingPromise;
  }
  private recentSortWindow(): { frames: number; sorts: number } {
    return {
      frames: this.sortHistory.length,
      sorts: this.sortHistory.reduce(
        (sum, item) => sum + (item.sorted ? 1 : 0),
        0,
      ),
    };
  }

  private cancelPendingFrame(): void {
    if (this.rafId !== null) this.options.lifecycle.cancelFrame(this.rafId);
    this.rafId = null;
    this.dirty = false;
  }
}
