import type { Orbit } from "./backend-contracts.js";
import { ViewerLifecycle } from "./viewer-lifecycle.js";
import { addScaled, clamp } from "./math.js";
import { UP } from "./viewer-camera-math.js";
import type { InputActivitySource } from "./viewer-input-activity.js";

interface PointerState {
  readonly x: number;
  readonly y: number;
  readonly button: number;
}

interface PinchState {
  readonly dist: number;
  readonly center: { readonly x: number; readonly y: number };
}

interface CameraAxes {
  readonly right: number[];
  readonly cameraUp: number[];
}

export interface CameraInputTarget {
  readonly canvas: HTMLCanvasElement;
  readonly lifecycle: ViewerLifecycle;
  readonly orbit: Orbit;
  readonly flyKeys: Set<string>;
  readonly minRadius: number;
  readonly maxRadius: number;
  readonly minPitch: number;
  readonly maxPitch: number;
  readonly isTourPlaying: () => boolean;
  readonly getTourRadius: () => number | null;
  readonly getTourRadiusFactor: () => number;
  readonly setTourRadiusFactor: (factor: number) => void;
  readonly stopTour: () => void;
  readonly updateTourOrbit: (dx: number, dy: number) => void;
  readonly pan: (dx: number, dy: number) => void;
  readonly axes: () => CameraAxes;
  readonly viewDirection: () => number[];
  /** Fired once per event that actually drives the camera, naming its source. */
  readonly noteInteraction: (source: InputActivitySource) => void;
  readonly requestRender: () => void;
}

export class CameraInputInstaller {
  private readonly pointers = new Map<number, PointerState>();
  private lastPinch: PinchState | null = null;
  private flyRafId = 0;
  private flyLastTime = 0;
  private flyShiftHeld = false;
  private readonly flyShiftKeys = new Set<string>();

  constructor(private readonly target: CameraInputTarget) {}

  install(): void {
    this.installPointerInput();
    this.installWheelInput();
    this.installKeyboardInput();
  }

  private installPointerInput(): void {
    const { canvas, lifecycle } = this.target;
    lifecycle.listen(canvas, "contextmenu", (event: MouseEvent) =>
      event.preventDefault(),
    );
    lifecycle.listen(
      canvas,
      "pointerdown",
      (event: PointerEvent) => {
        event.preventDefault();
        canvas.focus();
        this.target.noteInteraction(
          event.pointerType === "touch" ? "touch" : "pointer",
        );
        if (event.isTrusted) canvas.setPointerCapture(event.pointerId);
        this.pointers.set(event.pointerId, {
          x: event.clientX,
          y: event.clientY,
          button: event.button,
        });
      },
      { passive: false },
    );
    lifecycle.listen(
      canvas,
      "pointermove",
      (event: PointerEvent) => this.handlePointerMove(event),
      { passive: false },
    );
    lifecycle.listen(canvas, "pointerup", this.clearPointer, {
      passive: false,
    });
    lifecycle.listen(canvas, "pointercancel", this.clearPointer, {
      passive: false,
    });
    for (const type of ["gesturestart", "gesturechange", "gestureend"])
      lifecycle.listen(canvas, type, (event: Event) => event.preventDefault(), {
        passive: false,
      });
  }

  private handlePointerMove(event: PointerEvent): void {
    const previous = this.pointers.get(event.pointerId);
    if (!previous) return;
    event.preventDefault();
    this.pointers.set(event.pointerId, {
      x: event.clientX,
      y: event.clientY,
      button: previous.button,
    });
    if (this.pointers.size >= 2) {
      if (this.target.isTourPlaying()) this.target.stopTour();
      this.handlePinchMove();
      return;
    }
    this.lastPinch = null;
    this.handleSinglePointerMove(event, previous);
  }

  private handlePinchMove(): void {
    const points = [...this.pointers.values()].slice(0, 2);
    const dx = points[0].x - points[1].x;
    const dy = points[0].y - points[1].y;
    const distance = Math.hypot(dx, dy);
    const center = {
      x: (points[0].x + points[1].x) * 0.5,
      y: (points[0].y + points[1].y) * 0.5,
    };
    if (this.lastPinch) {
      this.target.orbit.radius = clamp(
        this.target.orbit.radius * (this.lastPinch.dist / distance),
        this.target.minRadius,
        this.target.maxRadius,
      );
      this.target.pan(
        center.x - this.lastPinch.center.x,
        center.y - this.lastPinch.center.y,
      );
      this.target.requestRender();
    }
    this.lastPinch = { dist: distance, center };
  }

  private handleSinglePointerMove(
    event: PointerEvent,
    previous: PointerState,
  ): void {
    const dx = event.clientX - previous.x;
    const dy = event.clientY - previous.y;
    if (previous.button === 2 || (previous.button === 0 && event.ctrlKey)) {
      if (this.target.isTourPlaying()) this.target.stopTour();
      this.target.pan(dx, dy);
    } else if (this.target.isTourPlaying()) {
      this.target.updateTourOrbit(dx, dy);
    } else {
      this.target.orbit.yaw -= dx * 0.003;
      this.target.orbit.pitch = clamp(
        this.target.orbit.pitch + dy * 0.003,
        this.target.minPitch,
        this.target.maxPitch,
      );
    }
    this.target.requestRender();
  }

  private readonly clearPointer = (event: PointerEvent): void => {
    event.preventDefault();
    this.pointers.delete(event.pointerId);
    this.lastPinch = null;
  };

  private installWheelInput(): void {
    const { canvas, lifecycle } = this.target;
    lifecycle.listen(
      canvas,
      "wheel",
      (event: WheelEvent) => {
        this.target.noteInteraction("wheel");
        event.preventDefault();
        const sampledRadius = this.target.getTourRadius();
        if (this.target.isTourPlaying() && sampledRadius !== null) {
          this.target.setTourRadiusFactor(
            clamp(
              this.target.getTourRadiusFactor() *
                Math.exp(event.deltaY * 0.001),
              this.target.minRadius / sampledRadius,
              this.target.maxRadius / sampledRadius,
            ),
          );
        } else {
          this.target.orbit.radius = clamp(
            this.target.orbit.radius * Math.exp(event.deltaY * 0.001),
            this.target.minRadius,
            this.target.maxRadius,
          );
        }
        this.target.requestRender();
      },
      { passive: false },
    );
  }

  private installKeyboardInput(): void {
    const { lifecycle } = this.target;
    const movementKeys = new Set([
      "KeyW",
      "KeyA",
      "KeyS",
      "KeyD",
      "KeyQ",
      "KeyE",
    ]);
    const ignored = (): boolean =>
      document.activeElement !== this.target.canvas;
    const stopFlyLoop = (): void => {
      if (!this.flyRafId) return;
      lifecycle.cancelFrame(this.flyRafId);
      this.flyRafId = 0;
    };
    const clearFlyInput = (): void => {
      this.target.flyKeys.clear();
      this.flyShiftKeys.clear();
      this.flyShiftHeld = false;
      stopFlyLoop();
    };
    const flyTick = (time: number): void => {
      this.flyRafId = 0;
      if (!this.target.flyKeys.size) return;
      const elapsed = (time - this.flyLastTime) / 1000;
      this.flyLastTime = time;
      let direction = [0, 0, 0];
      const right = this.target.axes().right;
      const view = this.target.viewDirection();
      if (this.target.flyKeys.has("KeyW"))
        direction = addScaled(direction, view, 1);
      if (this.target.flyKeys.has("KeyS"))
        direction = addScaled(direction, view, -1);
      if (this.target.flyKeys.has("KeyA"))
        direction = addScaled(direction, right, -1);
      if (this.target.flyKeys.has("KeyD"))
        direction = addScaled(direction, right, 1);
      if (this.target.flyKeys.has("KeyQ"))
        direction = addScaled(direction, UP, -1);
      if (this.target.flyKeys.has("KeyE"))
        direction = addScaled(direction, UP, 1);
      const length = Math.hypot(...direction);
      if (length) {
        const speed =
          0.6 * this.target.orbit.radius * (this.flyShiftHeld ? 4 : 1);
        this.target.orbit.target = addScaled(
          this.target.orbit.target,
          direction,
          (speed * elapsed) / length,
        );
        this.target.requestRender();
      }
      this.flyRafId = lifecycle.requestFrame(flyTick);
    };
    lifecycle.listen(window, "keydown", (event: KeyboardEvent) => {
      if (event.code === "ShiftLeft" || event.code === "ShiftRight") {
        if (!ignored() && !event.ctrlKey && !event.metaKey && !event.altKey) {
          this.flyShiftKeys.add(event.code);
          this.flyShiftHeld = true;
        }
        return;
      }
      if (
        !movementKeys.has(event.code) ||
        ignored() ||
        event.ctrlKey ||
        event.metaKey ||
        event.altKey
      )
        return;
      this.target.noteInteraction("key");
      this.flyShiftHeld = event.shiftKey || this.flyShiftKeys.size > 0;
      if (!this.target.flyKeys.has(event.code)) {
        if (!this.target.flyKeys.size) this.target.stopTour();
        this.target.flyKeys.add(event.code);
        if (!this.flyRafId) {
          this.flyLastTime = performance.now();
          this.flyRafId = lifecycle.requestFrame(flyTick);
        }
      }
      event.preventDefault();
    });
    lifecycle.listen(window, "keyup", (event: KeyboardEvent) => {
      if (event.code === "ShiftLeft" || event.code === "ShiftRight") {
        this.flyShiftKeys.delete(event.code);
        this.flyShiftHeld = this.flyShiftKeys.size > 0;
        return;
      }
      if (!movementKeys.has(event.code)) return;
      this.target.flyKeys.delete(event.code);
      if (!event.shiftKey && !this.flyShiftKeys.size) this.flyShiftHeld = false;
      if (!this.target.flyKeys.size) stopFlyLoop();
    });
    lifecycle.listen(window, "blur", clearFlyInput);
    lifecycle.listen(document, "visibilitychange", () => {
      if (document.hidden) clearFlyInput();
    });
  }
}
