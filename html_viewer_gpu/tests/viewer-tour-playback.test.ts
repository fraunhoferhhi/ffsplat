import { afterEach, describe, expect, it, vi } from "vitest";

import type { CameraTour } from "../src/camera-tour.js";
import { ViewerCameraController } from "../src/viewer-camera-controller.js";
import type { Orbit } from "../src/backend-contracts.js";
import {
  ViewerLifecycle,
  type LifecycleClock,
} from "../src/viewer-lifecycle.js";

class FakeClock implements LifecycleClock {
  requestAnimationFrame(): number {
    return 1;
  }

  cancelAnimationFrame(): void {}

  setTimeout(): number {
    return 1;
  }

  clearTimeout(): void {}
}

class FakeDocument extends EventTarget {
  activeElement: EventTarget | null = null;
  hidden = false;
}

class FakeCanvas extends EventTarget {
  width = 200;
  height = 100;

  constructor(private readonly document: FakeDocument) {
    super();
  }

  focus(): void {
    this.document.activeElement = this;
  }

  setPointerCapture(): void {}
}

const pointerEvent = (
  type: string,
  init: {
    readonly pointerId: number;
    readonly clientX: number;
    readonly clientY: number;
  },
): PointerEvent =>
  Object.assign(new Event(type, { cancelable: true }), {
    button: 0,
    ctrlKey: false,
    ...init,
  }) as PointerEvent;

const createCamera = () => {
  const document = new FakeDocument();
  const window = new EventTarget();
  const canvas = new FakeCanvas(document);
  const lifecycle = new ViewerLifecycle(new FakeClock());
  vi.stubGlobal("document", document);
  vi.stubGlobal("window", window);
  const tourChanges: boolean[] = [];
  const camera = new ViewerCameraController({
    canvas: canvas as unknown as HTMLCanvasElement,
    lifecycle,
    orbit: {
      target: [0, 0, 0],
      radius: 10,
      yaw: 0,
      pitch: 0,
    } satisfies Orbit,
    fovDegrees: 60,
    requestRender: () => {},
    onInteraction: () => {},
    onTourChanged: () => void tourChanges.push(camera.playing),
    prefersReducedMotion: false,
  });
  return { camera, canvas, lifecycle, tourChanges };
};

/**
 * A tour whose sampled x coordinate IS its time in seconds, so an assertion on
 * the camera can be read directly as "the tour clock says this".
 */
const clockTour = (
  overrides: { readonly loop?: boolean; readonly duration?: number } = {},
): CameraTour => ({
  duration: overrides.duration ?? 100,
  ...(overrides.loop === undefined ? {} : { loop: overrides.loop }),
  sample: (seconds: number) => ({
    position: [Math.min(seconds, overrides.duration ?? 100), 0, 10],
    target: [0, 0, 0],
  }),
});

/** The tour clock advances at TOUR_SPEED_REFERENCE, not at wall-clock speed. */
const tourSeconds = (elapsedMs: number) => (elapsedMs / 1000) * 0.35;

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("camera tour clock", () => {
  it("samples a frame from its presentation timestamp", () => {
    const now = vi.spyOn(performance, "now").mockReturnValue(1_000);
    const { camera, lifecycle } = createCamera();
    camera.startTour(clockTour());

    // Callback delivery is late, but the browser says this frame belongs to
    // the 2 s presentation point. Camera motion must follow the latter or
    // scheduler jitter becomes a visible unequal step on a steady display.
    now.mockReturnValue(9_000);
    camera.updateTour(2_000);

    expect(camera.getState().position[0]).toBeCloseTo(tourSeconds(1_000), 6);
    lifecycle.destroy();
  });

  it("does not advance while the clock is stopped", () => {
    const now = vi.spyOn(performance, "now").mockReturnValue(1_000);
    const { camera, lifecycle } = createCamera();
    camera.startTour(clockTour());

    now.mockReturnValue(2_000);
    camera.updateTour();
    expect(camera.getState().position[0]).toBeCloseTo(tourSeconds(1_000), 6);

    // The tab goes away for ten seconds, or the visitor pauses the renderer.
    camera.setTourClockRunning(false);
    now.mockReturnValue(12_000);
    camera.setTourClockRunning(true);

    now.mockReturnValue(13_000);
    camera.updateTour();
    // One more running second, not eleven: the paused stretch is not travelled.
    expect(camera.getState().position[0]).toBeCloseTo(tourSeconds(2_000), 6);
    lifecycle.destroy();
  });

  it("holds the tour still while stopped and keeps playing", () => {
    const now = vi.spyOn(performance, "now").mockReturnValue(1_000);
    const { camera, lifecycle } = createCamera();
    camera.startTour(clockTour());
    camera.setTourClockRunning(false);

    now.mockReturnValue(5_000);
    // A stopped clock has nothing to advance, so the loop is told the frame is
    // not dirty on the tour's account.
    expect(camera.updateTour()).toBe(false);
    expect(camera.getState().position[0]).toBeCloseTo(0, 6);
    expect(camera.playing).toBe(true);
    lifecycle.destroy();
  });

  it("keeps one cursor across pause, resume, manual departure, and scrubbing", async () => {
    const now = vi.spyOn(performance, "now").mockReturnValue(1_000);
    const { camera, lifecycle } = createCamera();
    const tour = clockTour();
    camera.startTour(tour);

    now.mockReturnValue(3_000);
    camera.updateTour();
    const pausedAt = tourSeconds(2_000);
    camera.stopTour();
    expect(camera.tourState()).toMatchObject({ playing: false, duration: 100 });
    expect(camera.tourState().progress).toBeCloseTo(pausedAt / 100, 6);

    camera.startTour(tour, { enterMs: 1_000 });
    expect(camera.gliding).toBe(false);
    expect(camera.tourState().progress).toBeCloseTo(pausedAt / 100, 6);
    camera.stopTour();

    // Scrubbing owns the same cursor even while motion is paused.
    camera.seekTourProgress(0.5);
    expect(camera.getState().position[0]).toBeCloseTo(50, 6);
    expect(camera.tourState().progress).toBeCloseTo(0.5, 6);

    // A manual view may move away from the paused path. Resuming glides back
    // to the saved point, not to sample zero, and only then advances again.
    camera.setPose({ position: [0, 0, 20], target: [0, 0, 0] });
    camera.startTour(tour, { enterMs: 1_000 });
    expect(camera.getState().position[0]).toBeCloseTo(0, 6);
    camera.updateGlide(4_000);
    await Promise.resolve();
    expect(camera.getState().position[0]).toBeCloseTo(50, 6);
    expect(camera.tourState().progress).toBeCloseTo(0.5, 6);
    lifecycle.destroy();
  });
});

describe("finite camera tours", () => {
  it("stops at the end instead of playing forever", () => {
    const now = vi.spyOn(performance, "now").mockReturnValue(1_000);
    const { camera, lifecycle, tourChanges } = createCamera();
    camera.startTour(clockTour({ loop: false, duration: 1 }));
    expect(camera.playing).toBe(true);

    // 1 s of tour time needs 1/0.35 s of wall clock; overshoot it.
    now.mockReturnValue(6_000);
    expect(camera.updateTour()).toBe(true);
    // The last frame lands exactly on the end of the path, not past it.
    expect(camera.getState().position[0]).toBeCloseTo(1, 6);
    expect(camera.playing).toBe(false);
    // And the render loop, which schedules while `playing`, is told to stop.
    expect(camera.updateTour()).toBe(false);
    expect(tourChanges).toEqual([true, false]);
    lifecycle.destroy();
  });

  it("keeps a looping tour running past its duration", () => {
    const now = vi.spyOn(performance, "now").mockReturnValue(1_000);
    const { camera, lifecycle } = createCamera();
    camera.startTour(clockTour({ loop: true, duration: 1 }));

    now.mockReturnValue(6_000);
    expect(camera.updateTour()).toBe(true);
    expect(camera.playing).toBe(true);
    lifecycle.destroy();
  });
});

describe("entering a tour", () => {
  const entryTour: CameraTour = {
    duration: 10,
    loop: true,
    sample: () => ({ position: [0, 0, 40], target: [0, 0, 0] }),
  };

  it("glides into the first sample instead of cutting to it", async () => {
    const now = vi.spyOn(performance, "now").mockReturnValue(1_000);
    const { camera, lifecycle } = createCamera();

    camera.startTour(entryTour, { enterMs: 1_000 });
    // The visitor's own view is still on screen; the tour has not snapped it
    // to sample zero.
    expect(camera.getState().position[2]).toBeCloseTo(10, 6);
    expect(camera.playing).toBe(true);

    camera.updateGlide(1_500);
    const midway = camera.getState().position[2];
    expect(midway).toBeGreaterThan(10);
    expect(midway).toBeLessThan(40);

    camera.updateGlide(2_000);
    await Promise.resolve();
    expect(camera.getState().position[2]).toBeCloseTo(40, 6);
    expect(camera.playing).toBe(true);

    // The clock only starts once the entry glide has landed, so the tour is
    // not already seconds old when it becomes visible.
    now.mockReturnValue(3_000);
    camera.updateTour();
    expect(camera.playing).toBe(true);
    lifecycle.destroy();
  });

  it("abandons the tour when the visitor interacts during the entry", async () => {
    vi.spyOn(performance, "now").mockReturnValue(1_000);
    const { camera, canvas, lifecycle } = createCamera();

    camera.startTour(entryTour, { enterMs: 1_000, cancelOnInteraction: true });
    canvas.dispatchEvent(
      pointerEvent("pointerdown", { pointerId: 1, clientX: 5, clientY: 5 }),
    );
    await Promise.resolve();

    expect(camera.playing).toBe(false);
    expect(camera.gliding).toBe(false);
    // The visitor keeps the view they interrupted it from.
    expect(camera.getState().position[2]).toBeCloseTo(10, 6);
    lifecycle.destroy();
  });

  it("still cuts to sample zero when no entry is asked for", () => {
    vi.spyOn(performance, "now").mockReturnValue(1_000);
    const { camera, lifecycle } = createCamera();

    camera.startTour(entryTour);

    expect(camera.getState().position[2]).toBeCloseTo(40, 6);
    expect(camera.gliding).toBe(false);
    lifecycle.destroy();
  });

  it("keeps the entry pose's working distance while a unit-aim tour plays", () => {
    vi.spyOn(performance, "now").mockReturnValue(1_000);
    const { camera, lifecycle } = createCamera();
    const directionalTour: CameraTour = {
      duration: 10,
      loop: true,
      sample: () => ({ position: [0, 0, 1], target: [0, 0, 0] }),
    };

    camera.startTour(directionalTour);

    expect(camera.getState().radius).toBe(1);
    expect(camera.sortDistance()).toBe(10);
    lifecycle.destroy();
  });
});
