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

const pointerDown = (): PointerEvent =>
  Object.assign(new Event("pointerdown", { cancelable: true }), {
    pointerId: 1,
    pointerType: "mouse",
    clientX: 10,
    clientY: 10,
    button: 0,
    ctrlKey: false,
  }) as PointerEvent;

const createCamera = ({ prefersReducedMotion = false } = {}) => {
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
    prefersReducedMotion,
  });
  return { camera, canvas, lifecycle, tourChanges };
};

/** A tour whose sampled x coordinate IS its time in seconds. */
const clockTour = (): CameraTour => ({
  duration: 100,
  sample: (seconds: number) => ({
    position: [Math.min(seconds, 100), 0, 10],
    target: [0, 0, 0],
  }),
});

/** The tour clock advances at TOUR_SPEED_REFERENCE, not at wall-clock speed. */
const tourSeconds = (elapsedMs: number) => (elapsedMs / 1000) * 0.35;

/** Cubic in-out and its integral over [0, u], the envelope the ruling names. */
const easeInOut = (u: number) =>
  u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
const easeIntegral = (u: number) =>
  u < 0.5 ? Math.pow(u, 4) : u - 0.5 + Math.pow(2 - 2 * u, 4) / 16;

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

describe("tour speed ramps (V3-BB)", () => {
  it("is steady at 1 by default, so nothing changes without a ramp", () => {
    vi.spyOn(performance, "now").mockReturnValue(1_000);
    const { camera, lifecycle } = createCamera();
    camera.startTour(clockTour());
    expect(camera.tourState().ramp).toBe(1);
    camera.stopTour();
    expect(camera.playing).toBe(false);
    lifecycle.destroy();
  });

  it("ramps in with a cubic in-out envelope and charges only the travelled part", () => {
    const now = vi.spyOn(performance, "now").mockReturnValue(1_000);
    const { camera, lifecycle } = createCamera();
    camera.startTour(clockTour(), { rampMs: 1_000 });
    expect(camera.tourState().ramp).toBeCloseTo(0, 9);

    now.mockReturnValue(1_250);
    expect(camera.tourState().ramp).toBeCloseTo(easeInOut(0.25), 9);
    now.mockReturnValue(1_500);
    expect(camera.tourState().ramp).toBeCloseTo(0.5, 9);
    now.mockReturnValue(1_750);
    expect(camera.tourState().ramp).toBeCloseTo(easeInOut(0.75), 9);

    // Half-way through the ramp the tour has travelled ∫₀^½ ease = 1/16 of it.
    camera.updateTour(1_500);
    expect(camera.getState().position[0]).toBeCloseTo(
      tourSeconds(1_000 * easeIntegral(0.5)),
      9,
    );
    // At the end a symmetric ease has cost exactly half the ramp.
    now.mockReturnValue(2_000);
    camera.updateTour(2_000);
    expect(camera.tourState().ramp).toBe(1);
    expect(camera.getState().position[0]).toBeCloseTo(tourSeconds(500), 9);
    // And afterwards the clock runs at the user's speed, as if the ramp had
    // never been there.
    now.mockReturnValue(3_000);
    camera.updateTour(3_000);
    expect(camera.getState().position[0]).toBeCloseTo(tourSeconds(1_500), 9);
    lifecycle.destroy();
  });

  it("ramps out, then performs today's stop exactly once", () => {
    const now = vi.spyOn(performance, "now").mockReturnValue(1_000);
    const { camera, lifecycle, tourChanges } = createCamera();
    camera.startTour(clockTour());
    now.mockReturnValue(2_000);
    camera.updateTour(2_000);
    tourChanges.length = 0;

    camera.stopTour({ rampMs: 1_000 });
    // Still playing: the camera is slowing, not stopped.
    expect(camera.playing).toBe(true);
    expect(tourChanges).toEqual([]);
    expect(camera.tourState().ramp).toBeCloseTo(1, 9);
    now.mockReturnValue(2_500);
    expect(camera.tourState().ramp).toBeCloseTo(0.5, 9);
    // A second ramped stop during the ramp-out neither restarts nor shortens it.
    camera.stopTour({ rampMs: 1_000 });
    expect(camera.tourState().ramp).toBeCloseTo(0.5, 9);
    camera.updateTour(2_500);
    expect(camera.playing).toBe(true);
    expect(camera.getState().position[0]).toBeCloseTo(
      tourSeconds(1_000 + 1_000 * (0.5 - easeIntegral(0.5))),
      9,
    );

    now.mockReturnValue(3_000);
    expect(camera.tourState().ramp).toBeCloseTo(0, 9);
    expect(camera.updateTour(3_000)).toBe(true);
    expect(camera.playing).toBe(false);
    expect(camera.getState().position[0]).toBeCloseTo(tourSeconds(1_500), 9);
    expect(tourChanges).toEqual([false]);
    expect(camera.tourState().ramp).toBe(1);

    // Nothing moves or notifies after the stop has completed.
    now.mockReturnValue(4_000);
    expect(camera.updateTour(4_000)).toBe(false);
    camera.stopTour({ rampMs: 1_000 });
    expect(camera.getState().position[0]).toBeCloseTo(tourSeconds(1_500), 9);
    expect(tourChanges).toEqual([false, false]);
    expect(camera.playing).toBe(false);
    lifecycle.destroy();
  });

  it("stops at once when the visitor interacts during a ramp-out under cancelOnInteraction", () => {
    const now = vi.spyOn(performance, "now").mockReturnValue(1_000);
    const { camera, canvas, lifecycle, tourChanges } = createCamera();
    camera.startTour(clockTour(), { cancelOnInteraction: true });
    now.mockReturnValue(2_000);
    camera.updateTour(2_000);
    camera.stopTour({ rampMs: 1_000 });
    tourChanges.length = 0;

    now.mockReturnValue(2_200);
    canvas.dispatchEvent(pointerDown());
    expect(camera.playing).toBe(false);
    expect(tourChanges).toEqual([false]);
    expect(camera.getState().position[0]).toBeCloseTo(
      tourSeconds(1_000 + 1_000 * (0.2 - easeIntegral(0.2))),
      9,
    );
    now.mockReturnValue(3_000);
    expect(camera.updateTour(3_000)).toBe(false);
    expect(tourChanges).toEqual([false]);
    lifecycle.destroy();
  });

  it("resumes from the paused sample and ramps back in from where the envelope stands", () => {
    const now = vi.spyOn(performance, "now").mockReturnValue(1_000);
    const { camera, lifecycle } = createCamera();
    const tour = clockTour();
    camera.startTour(tour);
    now.mockReturnValue(2_000);
    camera.stopTour({ rampMs: 1_000 });
    now.mockReturnValue(2_500);
    camera.updateTour(2_500);
    const pausedAt = camera.getState().position[0];

    camera.startTour(tour, { rampMs: 1_000 });
    expect(camera.playing).toBe(true);
    expect(camera.getState().position[0]).toBeCloseTo(pausedAt, 9);
    expect(camera.tourState().ramp).toBeCloseTo(0.5, 9);
    now.mockReturnValue(3_000);
    expect(camera.tourState().ramp).toBeCloseTo(0.75, 9);
    now.mockReturnValue(3_500);
    camera.updateTour(3_500);
    expect(camera.tourState().ramp).toBe(1);
    // From 0.5 to 1 over 1 s: 0.5 s at the floor plus half of the remaining half.
    expect(camera.getState().position[0]).toBeCloseTo(
      pausedAt + tourSeconds(1_000 * (0.5 + 0.5 * 0.5)),
      9,
    );
    // The ramp-out's pending stop died with the resume.
    now.mockReturnValue(5_000);
    camera.updateTour(5_000);
    expect(camera.playing).toBe(true);
    lifecycle.destroy();
  });

  it("is immediate under reduced motion", () => {
    const now = vi.spyOn(performance, "now").mockReturnValue(1_000);
    const { camera, lifecycle } = createCamera({ prefersReducedMotion: true });
    camera.startTour(clockTour(), { rampMs: 1_000 });
    expect(camera.tourState().ramp).toBe(1);
    now.mockReturnValue(2_000);
    camera.updateTour(2_000);
    expect(camera.getState().position[0]).toBeCloseTo(tourSeconds(1_000), 9);
    camera.stopTour({ rampMs: 1_000 });
    expect(camera.playing).toBe(false);
    lifecycle.destroy();
  });

  it("does not ramp a tour whose clock is not running", () => {
    vi.spyOn(performance, "now").mockReturnValue(1_000);
    const { camera, lifecycle } = createCamera();
    camera.startTour(clockTour());
    camera.setTourClockRunning(false);
    // Nothing is moving, so there is nothing to slow down.
    camera.stopTour({ rampMs: 1_000 });
    expect(camera.playing).toBe(false);
    lifecycle.destroy();
  });
});
