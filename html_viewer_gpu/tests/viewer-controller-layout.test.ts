import { afterEach, describe, expect, it, vi } from "vitest";

import { createViewerLayout } from "../src/viewer-controller-layout.js";
import type { RendererBackend } from "../src/backend-contracts.js";
import type { ViewerRenderLoop } from "../src/viewer-render-loop.js";

class FakeObserver {
  observe(): void {}
  disconnect(): void {}
}

const setup = ({ clientWidth = 800, clientHeight = 600 } = {}) => {
  vi.stubGlobal("ResizeObserver", FakeObserver);
  vi.stubGlobal("IntersectionObserver", FakeObserver);
  vi.stubGlobal("innerWidth", 1280);
  vi.stubGlobal("innerHeight", 720);
  vi.stubGlobal("window", { devicePixelRatio: 1 });

  const canvas = {
    clientWidth,
    clientHeight,
    width: 0,
    height: 0,
    getBoundingClientRect: () => ({
      top: 0,
      left: 0,
      right: clientWidth,
      bottom: clientHeight,
    }),
  };
  const resizes: [number, number][] = [];
  const backend = {
    resize: (width: number, height: number) => resizes.push([width, height]),
  } as unknown as RendererBackend;
  const renderLoop = {
    renderOnce: vi.fn(),
    setVisible: vi.fn(),
  } as unknown as ViewerRenderLoop;

  const layout = createViewerLayout({
    canvas: canvas as unknown as HTMLCanvasElement,
    backend,
    renderLoop,
    renderScale: 1,
  });
  return { canvas, layout, renderLoop, resizes };
};

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("viewer layout resize", () => {
  it("repaints synchronously instead of scheduling a frame", () => {
    const { layout, renderLoop, resizes } = setup();

    layout.resize();

    expect(resizes).toEqual([[800, 600]]);
    // ResizeObserver callbacks run after this frame's rAF callbacks, so a
    // scheduled render lands a frame late and the browser composites the
    // freshly wiped drawing buffer in between — the black flash.
    expect(renderLoop.renderOnce).toHaveBeenCalledTimes(1);
  });

  it("does nothing when the pixel size has not changed", () => {
    const { canvas, layout, renderLoop, resizes } = setup();

    layout.resize();
    layout.resize();

    // Assigning canvas.width wipes the buffer to transparent black even when
    // the value is identical, so a no-op layout change must not reach it.
    // Leaving fullscreen produces a burst of such observations.
    expect(resizes).toHaveLength(1);
    expect(renderLoop.renderOnce).toHaveBeenCalledTimes(1);
    expect(canvas.width).toBe(800);
    expect(canvas.height).toBe(600);
  });

  it("picks up a real size change after a no-op one", () => {
    const { canvas, layout, resizes } = setup();

    layout.resize();
    canvas.clientWidth = 1024;
    layout.resize();

    expect(resizes).toEqual([
      [800, 600],
      [1024, 600],
    ]);
  });
});
