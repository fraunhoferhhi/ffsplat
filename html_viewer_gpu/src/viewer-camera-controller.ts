import {
  addScaled,
  clamp,
  createLookAtMatrix,
  createPerspectiveMatrix,
  cross,
  normalize,
  sub,
} from "./math.js";
import type { CameraTour } from "./camera-tour.js";
import type { BackendCamera } from "./render-types.js";
import type { Orbit } from "./backend-contracts.js";
import type { CameraPose } from "./viewer-contracts.js";
import { ViewerLifecycle } from "./viewer-lifecycle.js";
import { CameraInputInstaller } from "./viewer-camera-input.js";
import { orbitFromCamera, tourTimeSeconds, UP } from "./viewer-camera-math.js";
import { smoothstep } from "./viewer-transition-timeline.js";
import type { InputActivity } from "./viewer-input-activity.js";
export {
  orbitFromCamera,
  tourTimeSeconds,
  TOUR_SPEED_REFERENCE,
} from "./viewer-camera-math.js";
const STEERING_TIME_CONSTANT_MS = 250;
const STEERING_EPSILON = 1e-4;
const TOUR_ENTRY_POSE_EPSILON = 1e-6;
export const MIN_TOUR_SPEED = 0.25;
export const MAX_TOUR_SPEED = 4;

export interface TourPlaybackOptions {
  /** Stop the tour on the visitor's first interaction, as attract mode wants. */
  readonly cancelOnInteraction?: boolean;
  /**
   * Glide from wherever the camera is into the tour's saved sample over this
   * many milliseconds instead of cutting to it. Zero keeps the cut, which is
   * right when the camera is already on the path.
   */
  readonly enterMs?: number;
  /**
   * Ease the tour's speed from standing to the user's setting over this many
   * milliseconds (cubic in-out) instead of starting at full speed. Zero, the
   * default, keeps the cut. Ignored under reduced motion.
   */
  readonly rampMs?: number;
}

export interface TourStopOptions {
  /**
   * Ease the tour's speed down to standing over this many milliseconds, then
   * stop as an immediate stop would. Zero, the default, stops in this tick.
   * A tour whose clock is not running, or a visitor preferring reduced
   * motion, stops at once regardless.
   */
  readonly rampMs?: number;
}

/**
 * The speed envelope a ramp applies on top of the user's `speed`. Its integral
 * has a closed form, so the tour clock stays exact between frames: what a
 * frame draws and what `tourState()` reports at the same instant agree.
 */
interface TourRamp {
  readonly startMs: number;
  readonly durationMs: number;
  readonly from: number;
  readonly to: number;
  /** A ramp-out completes with the stop; a ramp-in simply ends. */
  readonly stopAfter: boolean;
}

const easeInOutCubic = (u: number): number =>
  u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;

/** ∫₀ᵘ easeInOutCubic, for u in [0, 1]; equals ½ at u = 1. */
const easeInOutCubicIntegral = (u: number): number =>
  u < 0.5 ? Math.pow(u, 4) : u - 0.5 + Math.pow(2 - 2 * u, 4) / 16;

export type CameraGlideStatus =
  | "active"
  | "landed"
  | "cancelled"
  | "superseded";

export interface CameraGlide {
  readonly status: CameraGlideStatus;
  cancel(): void;
  readonly settled: Promise<void>;
}

export interface ViewerCameraOptions {
  readonly canvas: HTMLCanvasElement;
  readonly lifecycle: ViewerLifecycle;
  readonly orbit: Orbit;
  readonly fovDegrees: number;
  readonly flyKeys?: Set<string>;
  readonly requestRender: () => void;
  /** Input has driven the camera; fired once per event with its source. */
  readonly onInteraction: (activity: InputActivity) => void;
  readonly onTourChanged: () => void;
  readonly prefersReducedMotion?: boolean;
}

const samePose = (left: CameraPose, right: CameraPose): boolean =>
  Math.hypot(
    ...left.position.map((value, index) => value - right.position[index]),
    ...left.target.map((value, index) => value - right.target[index]),
    (left.fov ?? right.fov ?? 0) - (right.fov ?? left.fov ?? 0),
  ) <= TOUR_ENTRY_POSE_EPSILON;

interface ActiveCameraGlide {
  readonly handle: CameraGlide & { status: CameraGlideStatus };
  readonly settle: () => void;
  readonly from: CameraPose;
  readonly to: CameraPose;
  readonly durationMs: number;
  readonly startMs: number;
}

export class ViewerCameraController {
  readonly flyKeys: Set<string>;
  private readonly minRadius: number;
  private readonly maxRadius: number;
  private readonly minPitch = (-89 * Math.PI) / 180;
  private readonly maxPitch = (89 * Math.PI) / 180;
  private fovDegrees: number;
  private activeTour: CameraTour | null = null;
  private tourPlaying = false;
  // Automatic playback yields to the first interaction; a tour the visitor
  // asked for does not. This flag is the whole of what "attract mode" means to
  // the camera - there is no second speed or mode channel.
  private cancelTourOnInteraction = false;
  private tourSpeed = 1;
  // The tour advances on wall clock, so anything that stops drawing has to
  // stop the clock too: a hidden tab or a paused renderer would otherwise
  // resume seconds further along the path than it left off. Two owners, kept
  // apart: the render loop permits the clock, the tour arms it. Either one
  // false freezes the path where it stands.
  private tourClockPermitted = true;
  private tourClockArmed = false;
  private tourStartMs = 0;
  private tourOffsetSeconds = 0;
  private tourOrbitOffset = { yaw: 0, pitch: 0, radiusFactor: 1 };
  private tourRamp: TourRamp | null = null;
  // A camera pose needs only a position and a direction, so authored dataset
  // tracks encode their target one unit in front of the eye. That unit is not
  // the scene's working distance and must not become the scale for depth-sort
  // cadence. Capture the distance the visitor entered the path from instead.
  private tourSortDistance: number;
  private steeringRaf = 0;
  private steeringLastTime = 0;
  private steeringGoal: {
    readonly position: number[];
    readonly radius: number;
  } | null = null;
  private activeGlide: ActiveCameraGlide | null = null;
  private entryGlide: CameraGlide | null = null;

  constructor(private readonly options: ViewerCameraOptions) {
    this.flyKeys = options.flyKeys ?? new Set<string>();
    this.fovDegrees = options.fovDegrees;
    this.minRadius = options.orbit.radius * 0.01;
    this.maxRadius = options.orbit.radius * 100;
    this.tourSortDistance = options.orbit.radius;
    this.installInput();
    options.lifecycle.own(() => this.cancelActiveGlide("cancelled"));
  }

  get orbit(): Orbit {
    return this.options.orbit;
  }

  get fov(): number {
    return this.fovDegrees;
  }

  get playing(): boolean {
    return this.tourPlaying;
  }

  /** Scene-scale distance used to normalize translation between depth sorts. */
  sortDistance(): number {
    return Math.max(
      this.tourPlaying
        ? this.tourSortDistance * this.tourOrbitOffset.radiusFactor
        : this.orbit.radius,
      1e-6,
    );
  }

  get gliding(): boolean {
    return this.activeGlide !== null;
  }

  get speed(): number {
    return this.tourSpeed;
  }

  set speed(value: number) {
    // Rebase before the change so the elapsed part of the tour keeps the speed
    // it was actually travelled at.
    this.tourOffsetSeconds = this.currentTourTime();
    this.tourStartMs = performance.now();
    this.tourSpeed = clamp(value, MIN_TOUR_SPEED, MAX_TOUR_SPEED);
    if (this.tourPlaying) this.applyTourSample(this.tourOffsetSeconds);
    this.options.onTourChanged();
  }

  eye(): [number, number, number] {
    const orbit = this.orbit;
    const cp = Math.cos(orbit.pitch);
    return [
      orbit.target[0] + orbit.radius * cp * Math.sin(orbit.yaw),
      orbit.target[1] + orbit.radius * Math.sin(orbit.pitch),
      orbit.target[2] + orbit.radius * cp * Math.cos(orbit.yaw),
    ];
  }

  viewDirection(): number[] {
    return normalize(sub(this.orbit.target, this.eye()));
  }

  buildCamera(): BackendCamera {
    const eye = this.eye();
    return {
      view: createLookAtMatrix(
        eye,
        [this.orbit.target[0], this.orbit.target[1], this.orbit.target[2]],
        UP,
      ),
      proj: createPerspectiveMatrix(
        this.fovDegrees,
        this.options.canvas.width / this.options.canvas.height,
        this.orbit.radius / 1000,
        this.orbit.radius * 100,
      ),
      width: this.options.canvas.width,
      height: this.options.canvas.height,
      cameraPos: eye,
    };
  }

  getState(): Orbit & { readonly position: number[]; readonly fov: number } {
    return {
      ...this.orbit,
      target: [...this.orbit.target],
      position: this.eye(),
      fov: this.fovDegrees,
    };
  }

  setOrbit(next: Partial<Orbit>): void {
    this.cancelActiveGlide("cancelled");
    this.stopTour();
    if (next.yaw !== undefined) this.orbit.yaw = next.yaw;
    if (next.pitch !== undefined)
      this.orbit.pitch = clamp(next.pitch, this.minPitch, this.maxPitch);
    if (next.radius !== undefined)
      this.orbit.radius = clamp(next.radius, this.minRadius, this.maxRadius);
    if (next.target !== undefined) this.orbit.target = [...next.target];
    this.options.requestRender();
  }

  setPose({ position, target, fov }: CameraPose, request = true): void {
    this.cancelActiveGlide("cancelled");
    this.applyPose({ position, target, fov });
    if (request) this.options.requestRender();
  }

  /** Glide to a scene reset pose; the render loop advances the shared clock. */
  glideToPose(pose: CameraPose, durationMs = 1_500): CameraGlide {
    this.cancelActiveGlide("superseded");
    this.stopTour();
    return this.beginGlide(pose, durationMs);
  }

  /**
   * The glide itself, without deciding what it means for the tour. Entering a
   * tour glides *into* one, so it cannot go through `glideToPose`, which stops
   * whatever is playing first.
   */
  private beginGlide(pose: CameraPose, durationMs: number): CameraGlide {
    this.stopSteering();
    const from = this.getState();
    const to: CameraPose = {
      position: [...pose.position],
      target: [...pose.target],
      fov: pose.fov ?? this.fovDegrees,
    };
    let settle!: () => void;
    const settled = new Promise<void>((resolve) => {
      settle = resolve;
    });
    const handle: CameraGlide & { status: CameraGlideStatus } = {
      status: "active",
      cancel: () => {
        if (this.activeGlide?.handle !== handle) return;
        this.cancelActiveGlide("cancelled");
        this.options.requestRender();
      },
      settled,
    };
    if (this.options.prefersReducedMotion || durationMs <= 0) {
      this.applyPose(to);
      handle.status = "landed";
      settle();
      this.options.requestRender();
      return handle;
    }
    this.activeGlide = {
      handle,
      settle,
      from,
      to,
      durationMs,
      startMs: performance.now(),
    };
    this.options.requestRender();
    return handle;
  }

  /** Advance a scene glide using the same smoothstep as the scene morph. */
  updateGlide(now: number): boolean {
    const glide = this.activeGlide;
    if (!glide) return false;
    const amount = Math.min(
      1,
      Math.max(0, (now - glide.startMs) / glide.durationMs),
    );
    const smooth = smoothstep(amount);
    this.applyPose({
      position: glide.from.position.map(
        (value, index) => value + (glide.to.position[index] - value) * smooth,
      ),
      target: glide.from.target.map(
        (value, index) => value + (glide.to.target[index] - value) * smooth,
      ),
      fov:
        (glide.from.fov ?? this.fovDegrees) +
        ((glide.to.fov ?? this.fovDegrees) -
          (glide.from.fov ?? this.fovDegrees)) *
          smooth,
    });
    if (amount === 1) {
      // The interpolated value is deliberately followed by the authored
      // pose itself: the first waypoint is exact by construction, and a
      // smoothstep multiplication must not leave a final epsilon behind.
      this.applyPose(glide.to);
      glide.handle.status = "landed";
      glide.settle();
      this.activeGlide = null;
    }
    return true;
  }

  /** Ensure a transition that ended between animation frames lands exactly. */
  finishGlide(glide: CameraGlide): boolean {
    if (glide.status === "landed") return true;
    const active = this.activeGlide;
    if (!active || active.handle !== glide) return false;
    this.applyPose(active.to);
    active.handle.status = "landed";
    active.settle();
    this.activeGlide = null;
    this.options.requestRender();
    return true;
  }

  private applyPose({ position, target, fov }: CameraPose): void {
    Object.assign(this.orbit, orbitFromCamera({ position, target }));
    if (fov !== undefined) this.fovDegrees = fov;
  }

  startTour(
    tour: CameraTour,
    {
      cancelOnInteraction = false,
      enterMs = 0,
      rampMs = 0,
    }: TourPlaybackOptions = {},
  ): void {
    const sameTour = this.activeTour === tour;
    const resumeSeconds = sameTour ? this.currentTourTime() : 0;
    // Resuming during a ramp-out picks the envelope up where it stands rather
    // than dropping to zero first; a fresh start ramps from standing.
    const rampFrom = this.tourPlaying ? this.rampValue() : 0;
    this.tourRamp = null;
    if (!sameTour) this.tourSortDistance = this.orbit.radius;
    this.cancelActiveGlide("cancelled");
    this.entryGlide = null;
    this.activeTour = tour;
    this.tourPlaying = true;
    this.cancelTourOnInteraction = cancelOnInteraction;
    // The tour object identifies the path. Re-entering the same one is Resume,
    // including after visitor input moved the camera away; changing source is
    // the only implicit rewind. Reset has its own explicit cursor operation.
    this.tourClockArmed = false;
    this.tourOffsetSeconds = resumeSeconds;
    if (resumeSeconds === 0)
      this.tourOrbitOffset = { yaw: 0, pitch: 0, radiusFactor: 1 };
    const entryPose = tour.sample(resumeSeconds);
    if (
      enterMs > 0 &&
      !this.options.prefersReducedMotion &&
      !samePose(this.getState(), entryPose)
    ) {
      // The clock stays disarmed until the entry glide lands, or the tour
      // would already be seconds old by the time the camera arrives on it.
      const entry = this.beginGlide(entryPose, enterMs);
      this.entryGlide = entry;
      void entry.settled.then(() => {
        if (this.entryGlide !== entry) return;
        this.entryGlide = null;
        // An interaction cancels the entry, and the visitor keeps the view
        // they interrupted it from rather than being dragged onto the path.
        if (entry.status !== "landed") {
          if (this.tourPlaying) this.stopTour();
          return;
        }
        this.updateClock({ armed: true });
        this.beginRamp(rampFrom, 1, rampMs, false);
      });
    } else {
      this.updateClock({ armed: true });
      this.beginRamp(rampFrom, 1, rampMs, false);
      this.applyTourSample(resumeSeconds);
    }
    this.options.requestRender();
    this.options.onTourChanged();
  }

  stopTour({ rampMs = 0 }: TourStopOptions = {}): void {
    if (this.tourPlaying && this.tourClockRunning && rampMs > 0) {
      if (this.options.prefersReducedMotion) rampMs = 0;
      else if (!this.tourRamp?.stopAfter) {
        // Slow down first; updateTour performs the stop when the envelope
        // reaches zero. A ramp-out already under way is left to finish.
        this.beginRamp(this.rampValue(), 0, rampMs, true);
        return;
      } else return;
    }
    const entry = this.entryGlide;
    if (entry) {
      this.entryGlide = null;
      entry.cancel();
    }
    // An armed clock means the tour actually took the camera somewhere, so it
    // keeps the pose it reached. A tour abandoned during its entry glide never
    // did, and must not drag the visitor onto the path on its way out.
    if (this.tourPlaying && this.tourClockArmed) {
      // Captured with the ramp still in force: the slowed stretch was
      // travelled at the envelope's speed, not the user's.
      this.tourOffsetSeconds = this.currentTourTime();
      this.applyTourSample(this.tourOffsetSeconds);
    }
    this.tourRamp = null;
    this.tourPlaying = false;
    this.tourClockArmed = false;
    this.cancelTourOnInteraction = false;
    this.options.requestRender();
    this.options.onTourChanged();
  }

  /** Reset is the sole operation that discards the persistent path cursor. */
  resetTour(tour: CameraTour | null): void {
    this.stopTour();
    this.activeTour = tour;
    this.tourOffsetSeconds = 0;
    this.tourOrbitOffset = { yaw: 0, pitch: 0, radiusFactor: 1 };
  }

  tourState(): {
    playing: boolean;
    progress: number;
    duration: number;
    ramp: number;
  } {
    const tour = this.activeTour;
    const ramp = this.rampValue();
    if (!tour || !(tour.duration > 0))
      return { playing: this.tourPlaying, progress: 0, duration: 0, ramp };
    const seconds = this.currentTourTime();
    const progress =
      tour.loop !== false && seconds > tour.duration
        ? (((seconds % tour.duration) + tour.duration) % tour.duration) /
          tour.duration
        : clamp(seconds / tour.duration, 0, 1);
    return {
      playing: this.tourPlaying,
      progress,
      duration: tour.duration,
      ramp,
    };
  }

  seekTour(seconds: number): void {
    const duration = this.activeTour?.duration;
    this.tourOffsetSeconds = duration
      ? clamp(seconds, 0, duration)
      : Math.max(0, seconds);
    this.tourStartMs = performance.now();
    if (this.activeTour) {
      this.applyTourSample(this.tourOffsetSeconds);
      this.options.requestRender();
    }
  }

  seekTourProgress(progress: number): void {
    const duration = this.activeTour?.duration;
    if (!duration) return;
    this.seekTour(clamp(progress, 0, 1) * duration);
    this.options.onTourChanged();
  }

  updateTour(now = performance.now()): boolean {
    if (!this.tourPlaying || !this.tourClockRunning) return false;
    const tour = this.activeTour;
    if (!tour) return false;
    const time = this.currentTourTime(now);
    // Only a tour that says it is finite ends here. `loop: undefined` keeps
    // playing, because a tour can wrap its own time without declaring the
    // flag - an orbit built by the host page does exactly that.
    if (tour.loop === false && time >= tour.duration) {
      this.applyTourSample(tour.duration);
      this.endTour(tour.duration);
      return true;
    }
    this.applyTourSample(time);
    const ramp = this.tourRamp;
    if (ramp && now >= ramp.startMs + ramp.durationMs) {
      if (ramp.stopAfter) {
        // The envelope has reached zero: the camera stands, so this is
        // today's stop, performed once.
        this.stopTour();
        return true;
      }
      // A finished ramp-in is folded into the clock so the steady state is
      // exactly what it was before ramps existed.
      this.tourOffsetSeconds = time;
      this.tourStartMs = now;
      this.tourRamp = null;
    }
    return true;
  }

  /**
   * Freeze or resume the tour clock without ending the tour. The render loop
   * owns this: a hidden or stopped renderer draws nothing,
   * and a tour that kept counting through it would jump forward on return.
   */
  setTourClockRunning(running: boolean): void {
    this.updateClock({ permitted: running });
  }

  get tourClockRunning(): boolean {
    return this.tourClockPermitted && this.tourClockArmed;
  }

  /** A finite tour reached its end: hold the last pose, stop scheduling. */
  private endTour(atSeconds: number): void {
    this.tourRamp = null;
    this.tourOffsetSeconds = atSeconds;
    this.tourPlaying = false;
    this.tourClockArmed = false;
    this.cancelTourOnInteraction = false;
    this.activeTour = null;
    this.options.onTourChanged();
  }

  /**
   * Change one owner's half of the clock, rebasing across the transition so no
   * frozen wall time is ever charged to the tour.
   */
  private updateClock({
    permitted,
    armed,
  }: {
    readonly permitted?: boolean;
    readonly armed?: boolean;
  }): void {
    const wasRunning = this.tourClockRunning;
    const time = this.currentTourTime();
    if (permitted !== undefined) this.tourClockPermitted = permitted;
    if (armed !== undefined) this.tourClockArmed = armed;
    if (this.tourClockRunning === wasRunning) return;
    this.tourOffsetSeconds = time;
    this.tourStartMs = performance.now();
  }

  steerTo(position: readonly number[], scale = 0.02): void {
    this.cancelActiveGlide("cancelled");
    if (this.tourPlaying) this.stopTour();
    this.steeringGoal = {
      position: [...position],
      radius: Math.max(0.25, scale * 14),
    };
    if (this.steeringRaf) return;
    this.steeringLastTime = performance.now();
    this.steeringRaf = this.options.lifecycle.requestFrame((now) =>
      this.stepSteering(now),
    );
  }

  private stepSteering(now: number): void {
    this.steeringRaf = 0;
    const goal = this.steeringGoal;
    if (!goal) return;
    const elapsed = Math.max(0, now - this.steeringLastTime);
    this.steeringLastTime = now;
    const alpha = 1 - Math.exp(-elapsed / STEERING_TIME_CONSTANT_MS);
    this.orbit.target = this.orbit.target.map(
      (value, index) => value + (goal.position[index] - value) * alpha,
    );
    this.orbit.radius += (goal.radius - this.orbit.radius) * alpha;
    this.options.requestRender();
    const targetDistance = Math.hypot(
      this.orbit.target[0] - goal.position[0],
      this.orbit.target[1] - goal.position[1],
      this.orbit.target[2] - goal.position[2],
    );
    if (
      targetDistance <= STEERING_EPSILON &&
      Math.abs(this.orbit.radius - goal.radius) <= STEERING_EPSILON
    ) {
      this.orbit.target = [...goal.position];
      this.orbit.radius = goal.radius;
      this.steeringGoal = null;
      return;
    }
    this.steeringRaf = this.options.lifecycle.requestFrame((frameTime) =>
      this.stepSteering(frameTime),
    );
  }

  stopSteering(): void {
    this.steeringGoal = null;
    if (!this.steeringRaf) return;
    this.options.lifecycle.cancelFrame(this.steeringRaf);
    this.steeringRaf = 0;
  }

  private cancelActiveGlide(status: "cancelled" | "superseded"): void {
    if (!this.activeGlide) return;
    const active = this.activeGlide;
    active.handle.status = status;
    active.settle();
    this.activeGlide = null;
  }

  private currentTourTime(now = performance.now()): number {
    return this.tourClockRunning
      ? tourTimeSeconds(
          this.tourOffsetSeconds,
          this.rampedElapsedMs(this.tourStartMs, now),
          this.tourSpeed,
        )
      : this.tourOffsetSeconds;
  }

  private beginRamp(
    from: number,
    to: number,
    durationMs: number,
    stopAfter: boolean,
  ): void {
    if (
      !(durationMs > 0) ||
      this.options.prefersReducedMotion ||
      (from === to && !stopAfter)
    ) {
      this.tourRamp = null;
      return;
    }
    this.tourRamp = {
      startMs: performance.now(),
      durationMs,
      from,
      to,
      stopAfter,
    };
  }

  /** The speed envelope right now: 1 whenever no ramp is in progress. */
  private rampValue(now = performance.now()): number {
    const ramp = this.tourRamp;
    if (!ramp) return 1;
    const u = clamp((now - ramp.startMs) / ramp.durationMs, 0, 1);
    return ramp.from + (ramp.to - ramp.from) * easeInOutCubic(u);
  }

  /**
   * Wall time between two instants, weighted by the ramp envelope, so the
   * tour clock is the exact integral of its speed and every rebase the other
   * clock owners perform stays consistent with what the frames drew.
   */
  private rampedElapsedMs(fromMs: number, toMs: number): number {
    const ramp = this.tourRamp;
    if (!ramp) return toMs - fromMs;
    // Antiderivative of the envelope, anchored at the ramp's start.
    const area = (t: number): number => {
      const offset = t - ramp.startMs;
      if (offset <= 0) return ramp.from * offset;
      if (offset >= ramp.durationMs)
        return (
          (ramp.durationMs * (ramp.from + ramp.to)) / 2 +
          ramp.to * (offset - ramp.durationMs)
        );
      const u = offset / ramp.durationMs;
      return (
        ramp.durationMs *
        (ramp.from * u + (ramp.to - ramp.from) * easeInOutCubicIntegral(u))
      );
    };
    return area(toMs) - area(fromMs);
  }

  private applyTourSample(timeSeconds: number): void {
    if (!this.activeTour) return;
    const sampled = orbitFromCamera(this.activeTour.sample(timeSeconds));
    this.orbit.target = sampled.target;
    this.orbit.yaw = sampled.yaw + this.tourOrbitOffset.yaw;
    this.orbit.pitch = clamp(
      sampled.pitch + this.tourOrbitOffset.pitch,
      this.minPitch,
      this.maxPitch,
    );
    this.orbit.radius = clamp(
      sampled.radius * this.tourOrbitOffset.radiusFactor,
      this.minRadius,
      this.maxRadius,
    );
  }

  private axes(): { readonly right: number[]; readonly cameraUp: number[] } {
    const forward = normalize(sub(this.eye(), this.orbit.target));
    const right = normalize(cross(UP, forward));
    return { right, cameraUp: cross(forward, right) };
  }

  private pan(dx: number, dy: number): void {
    const { right, cameraUp } = this.axes();
    const scale =
      (2 * this.orbit.radius * Math.tan((this.fovDegrees * Math.PI) / 360)) /
      this.options.canvas.height;
    this.orbit.target = addScaled(this.orbit.target, right, -dx * scale);
    this.orbit.target = addScaled(this.orbit.target, cameraUp, dy * scale);
  }

  private noteInteraction(source: InputActivity["source"]): void {
    this.cancelActiveGlide("cancelled");
    this.stopSteering();
    this.options.onInteraction({ source, at: performance.now() });
    // An immediate stop: a ramp-out in progress ends here, not at its end.
    if (this.cancelTourOnInteraction) this.stopTour();
  }

  private installInput(): void {
    new CameraInputInstaller({
      canvas: this.options.canvas,
      lifecycle: this.options.lifecycle,
      orbit: this.orbit,
      flyKeys: this.flyKeys,
      minRadius: this.minRadius,
      maxRadius: this.maxRadius,
      minPitch: this.minPitch,
      maxPitch: this.maxPitch,
      isTourPlaying: () => this.tourPlaying,
      getTourRadius: () =>
        this.activeTour
          ? orbitFromCamera(this.activeTour.sample(this.currentTourTime()))
              .radius
          : null,
      getTourRadiusFactor: () => this.tourOrbitOffset.radiusFactor,
      setTourRadiusFactor: (factor) => {
        this.tourOrbitOffset.radiusFactor = factor;
      },
      stopTour: () => this.stopTour(),
      updateTourOrbit: (dx, dy) => {
        this.tourOrbitOffset.yaw -= dx * 0.003;
        this.tourOrbitOffset.pitch = clamp(
          this.tourOrbitOffset.pitch + dy * 0.003,
          this.minPitch - this.orbit.pitch,
          this.maxPitch - this.orbit.pitch,
        );
      },
      pan: (dx, dy) => this.pan(dx, dy),
      axes: () => this.axes(),
      viewDirection: () => this.viewDirection(),
      noteInteraction: (source) => this.noteInteraction(source),
      requestRender: () => this.options.requestRender(),
    }).install();
  }
}
