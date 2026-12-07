import { describe, expect, it, vi } from "vitest";

import { ViewerAttributes } from "../src/viewer-attributes.js";
import type { ViewerCameraController } from "../src/viewer-camera-controller.js";
import type { BackendCamera } from "../src/render-types.js";
import type { Orbit, RendererBackend } from "../src/backend-contracts.js";
import type { ViewerOptions } from "../src/viewer-contracts.js";
import {
  ViewerLifecycle,
  type LifecycleClock,
} from "../src/viewer-lifecycle.js";
import {
  createPresentationGate,
  DEFAULT_PRESENTATION_HOLD_MS,
  PRESENTATION_STAGES,
  resolvePresentation,
} from "../src/viewer-presentation.js";
import { ViewerRenderLoop } from "../src/viewer-render-loop.js";

class FakeClock implements LifecycleClock {
  private nextId = 1;
  readonly frames = new Map<number, FrameRequestCallback>();
  readonly timeouts = new Map<number, () => void>();

  requestAnimationFrame(callback: FrameRequestCallback): number {
    const id = this.nextId++;
    this.frames.set(id, callback);
    return id;
  }

  cancelAnimationFrame(id: number): void {
    this.frames.delete(id);
  }

  setTimeout(handler: () => void): number {
    const id = this.nextId++;
    this.timeouts.set(id, handler);
    return id;
  }

  clearTimeout(id: number): void {
    this.timeouts.delete(id);
  }

  /** Fire every pending timer, as a clock that has run out would. */
  runTimeouts(): void {
    const pending = [...this.timeouts.entries()];
    for (const [id] of pending) this.timeouts.delete(id);
    for (const [, handler] of pending) handler();
  }
}

const gateFor = (
  options: ViewerOptions,
  search = "",
): {
  readonly gate: ReturnType<typeof createPresentationGate>;
  readonly clock: FakeClock;
  readonly lifecycle: ViewerLifecycle;
} => {
  const clock = new FakeClock();
  const lifecycle = new ViewerLifecycle(clock);
  const gate = createPresentationGate({
    ...resolvePresentation({
      options,
      params: new URLSearchParams(search),
    }),
    lifecycle,
  });
  return { gate, clock, lifecycle };
};

describe("presentation policy resolution", () => {
  it("presents at bootstrap unless something asks otherwise", () => {
    const resolved = resolvePresentation({
      options: {},
      params: new URLSearchParams(),
    });
    expect(resolved.requiredStages.size).toBe(0);
    expect(resolved.holdTimeoutMs).toBe(DEFAULT_PRESENTATION_HOLD_MS);
  });

  it("reads a complete scene from the configuration or the URL", () => {
    expect(
      resolvePresentation({
        options: { presentation: { requiredStages: "complete" } },
        params: new URLSearchParams(),
      }).requiredStages.size,
    ).toBe(PRESENTATION_STAGES.length);
    expect(
      resolvePresentation({
        options: {},
        params: new URLSearchParams("present=complete"),
      }).requiredStages.size,
    ).toBe(PRESENTATION_STAGES.length);
  });

  it("lets the URL override the embedder, and ignores nonsense stages", () => {
    const resolved = resolvePresentation({
      options: { presentation: { requiredStages: "complete" } },
      params: new URLSearchParams("present=opacity,not-a-stage"),
    });
    expect([...resolved.requiredStages]).toEqual(["opacity"]);
  });
});

describe("presentation gate", () => {
  it("is open from the start when nothing is required", () => {
    const { gate, clock } = gateFor({});
    expect(gate.held).toBe(false);
    expect(gate.releasedBy).toBe("immediate");
    // Nothing to wait for means nothing to time out either.
    expect(clock.timeouts.size).toBe(0);
  });

  it("opens once every required stage has arrived", () => {
    const { gate } = gateFor({ presentation: { requiredStages: "complete" } });
    const released = vi.fn();
    gate.onRelease(released);

    for (const stage of PRESENTATION_STAGES.slice(0, -1)) gate.markReady(stage);
    expect(gate.held).toBe(true);
    expect(released).not.toHaveBeenCalled();

    gate.markReady(PRESENTATION_STAGES[PRESENTATION_STAGES.length - 1]);
    expect(gate.releasedBy).toBe("stages");
    expect(released).toHaveBeenCalledOnce();
  });

  it("gives up after the hold timeout and presents what arrived", () => {
    const { gate, clock } = gateFor({
      presentation: { requiredStages: "complete", holdTimeoutMs: 5_000 },
    });
    const released = vi.fn();
    gate.onRelease(released);
    gate.markReady("positionDetail");
    expect(gate.held).toBe(true);

    clock.runTimeouts();
    expect(gate.releasedBy).toBe("timeout");
    expect(released).toHaveBeenCalledOnce();
  });

  it("runs a listener registered after it opened, and opens only once", () => {
    const { gate } = gateFor({ presentation: { requiredStages: "complete" } });
    gate.release("stages");
    gate.release("timeout");
    expect(gate.releasedBy).toBe("stages");
    const late = vi.fn();
    gate.onRelease(late);
    expect(late).toHaveBeenCalledOnce();
  });
});

const orbit: Orbit = { target: [0, 0, 0], radius: 1, yaw: 0, pitch: 0 };
const cameraFrame: BackendCamera = {
  view: new Float32Array(16),
  proj: new Float32Array(16),
  width: 100,
  height: 100,
  cameraPos: [0, 0, 1],
};

const createHeldLoop = () => {
  const clock = new FakeClock();
  const lifecycle = new ViewerLifecycle(clock);
  const renderFrame = vi.fn();
  const clockRunning: boolean[] = [];
  const backend = {
    renderFrame,
    readTiming: () => Promise.resolve(false),
  } as unknown as RendererBackend;
  const camera = {
    playing: false,
    updateTour: () => false,
    buildCamera: () => cameraFrame,
    viewDirection: () => [0, 0, -1],
    setTourClockRunning: (running: boolean) => void clockRunning.push(running),
  } as unknown as ViewerCameraController;
  const loop = new ViewerRenderLoop({
    backend,
    camera,
    attributes: new ViewerAttributes(
      () => {},
      () => {},
    ),
    lifecycle,
    orbit,
    hud: null,
    timingEnabled: false,
    sortPosEps: 0.01,
    sortAngEps: 0.01,
    finishInitialLoading: () => {},
    holdPresentation: true,
  });
  return { clock, lifecycle, loop, renderFrame, clockRunning };
};

describe("render loop presentation hold", () => {
  it("draws nothing until the hold is released, then draws", () => {
    const { clock, lifecycle, loop, renderFrame } = createHeldLoop();

    loop.requestRender();
    loop.renderOnce();
    expect(renderFrame).not.toHaveBeenCalled();
    expect(clock.frames.size).toBe(0);
    expect(loop.holdingPresentation).toBe(true);
    // A withheld first frame is not a paused renderer, and the public snapshot
    // must not say it is.
    expect(loop.paused).toBe(false);

    loop.releasePresentation();
    expect(loop.holdingPresentation).toBe(false);
    expect(clock.frames.size).toBe(1);
    lifecycle.destroy();
  });

  it("keeps the tour clock stopped while it holds", () => {
    const { lifecycle, loop, clockRunning } = createHeldLoop();

    loop.requestRender();
    expect(clockRunning.at(-1)).toBe(false);

    loop.releasePresentation();
    expect(clockRunning.at(-1)).toBe(true);
    lifecycle.destroy();
  });
});

describe("render loop tour clock ownership", () => {
  it("stops the clock while hidden and starts it again when visible", () => {
    const { lifecycle, loop, clockRunning } = createHeldLoop();
    loop.releasePresentation();

    loop.setVisible(false);
    expect(clockRunning.at(-1)).toBe(false);
    loop.setVisible(true);
    expect(clockRunning.at(-1)).toBe(true);
    lifecycle.destroy();
  });
});
