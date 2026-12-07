import { describe, expect, it, vi } from "vitest";

import type { RendererBackend } from "../src/backend-contracts.js";
import type { ViewerSceneOption } from "../src/viewer-contracts.js";
import type { ViewerCameraController } from "../src/viewer-camera-controller.js";
import { ViewerLifecycle } from "../src/viewer-lifecycle.js";
import { ViewerSceneSelection } from "../src/viewer-scene-selection.js";
import type { ViewerTransitionController } from "../src/viewer-transition-controller.js";

// The project page shows these numbers per scene; a slow measurement of the
// previous scene must never land on the next one.

const scene = (name: string): ViewerSceneOption => ({
  name,
  source: { kind: "embedded", manifest: { name } } as never,
});

const createSelection = (
  measureScene: (source: ViewerSceneOption["source"]) => Promise<number>,
  transition: (index: number) => Promise<void> = () => Promise.resolve(),
) => {
  const scenes = [scene("M/A"), scene("M/B"), scene("M/C")];
  let transitionIndex = 0;
  const statsChanged = vi.fn();
  const backend = {
    internals: { decoded: { activeCount: 123 } },
  } as unknown as RendererBackend;
  const camera = {
    playing: false,
    speed: 1,
    fov: 60,
    orbit: { target: [0, 0, 0], radius: 1, yaw: 0, pitch: 0 },
    eye: () => [0, 0, 1],
    stopTour: vi.fn(),
    glideToPose: vi.fn(() => ({
      status: "landed",
      cancel: vi.fn(),
      settled: Promise.resolve(),
    })),
    finishGlide: () => true,
  } as unknown as ViewerCameraController;
  const selection = new ViewerSceneSelection({
    lifecycle: new ViewerLifecycle({
      requestAnimationFrame: () => 0,
      cancelAnimationFrame: () => undefined,
      setTimeout: () => 0,
      clearTimeout: () => undefined,
    }),
    scenes,
    initialSettings: {},
    initialFovDegrees: 60,
    camera,
    backend,
    transitions: {
      to: (_source: unknown, options: { onStart?: () => void }) => {
        transitionIndex += 1;
        options.onStart?.();
        return transition(transitionIndex);
      },
    } as unknown as ViewerTransitionController,
    controlsEnabled: false,
    latestProgress: () => null,
    clearSelection: () => undefined,
    onSceneChanged: () => undefined,
    onStatsChanged: statsChanged,
    destroyed: () => false,
    measureScene,
  });
  return { selection, statsChanged };
};

describe("scene statistics", () => {
  it("owns count and bytes with the scene identity", async () => {
    const { selection, statsChanged } = createSelection(() =>
      Promise.resolve(456),
    );
    await selection.selectScene(1, {}, "api");
    await vi.waitFor(() => expect(selection.stats()).not.toBeNull());

    expect(selection.stats()).toEqual({
      scene: selection.refs[1],
      splatCount: 123,
      containerBytes: 456,
    });
    expect(statsChanged).toHaveBeenCalled();
  });

  it("does not let a slow old measurement overwrite a newer scene", async () => {
    let finishA!: (bytes: number) => void;
    const measurements = [
      new Promise<number>((resolve) => {
        finishA = resolve;
      }),
      Promise.resolve(222),
    ];
    const { selection } = createSelection(() => measurements.shift()!);

    await selection.selectScene(1, {}, "api");
    await selection.selectScene(2, {}, "api");
    await vi.waitFor(() => expect(selection.stats()?.containerBytes).toBe(222));
    finishA(111);
    await Promise.resolve();

    expect(selection.stats()?.scene).toBe(selection.refs[2]);
    expect(selection.stats()?.containerBytes).toBe(222);
  });
});
