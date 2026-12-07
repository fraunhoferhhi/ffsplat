import type { RendererBackend } from "./backend-contracts.js";
import type { ViewerRenderLoop } from "./viewer-render-loop.js";

export interface ViewerLayout {
  resize(): void;
  destroy(): void;
}

export const createViewerLayout = ({
  canvas,
  backend,
  renderLoop,
  renderScale,
}: {
  readonly canvas: HTMLCanvasElement;
  readonly backend: RendererBackend;
  readonly renderLoop: ViewerRenderLoop;
  readonly renderScale: number;
}): ViewerLayout => {
  const resize = (): void => {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const width = Math.max(
      1,
      Math.floor(canvas.clientWidth * dpr * renderScale),
    );
    const height = Math.max(
      1,
      Math.floor(canvas.clientHeight * dpr * renderScale),
    );
    // Assigning canvas.width/height wipes the drawing buffer to transparent
    // black even when the value is unchanged, so a layout change that does not
    // move a pixel would still blank the canvas. Leaving fullscreen fires
    // several such observations in a row.
    if (width === canvas.width && height === canvas.height) return;
    canvas.width = width;
    canvas.height = height;
    backend.resize(width, height);
    // Repaint in this same turn rather than scheduling one. ResizeObserver
    // callbacks are delivered *after* this frame's requestAnimationFrame
    // callbacks, so a scheduled render cannot run until the next frame and the
    // browser composites the freshly wiped buffer in between — a guaranteed
    // one-frame black flash on every resize.
    // While the loop is paused (offscreen, stopped) this is a no-op, but so
    // is requestRender — they share the same guard — and setVisible(true)
    // repaints on the way back in.
    renderLoop.renderOnce();
  };
  const resizeObserver = new ResizeObserver(resize);
  resizeObserver.observe(canvas);
  const initialRect = canvas.getBoundingClientRect();
  if (
    !(
      initialRect.bottom > 0 &&
      initialRect.right > 0 &&
      initialRect.top < innerHeight &&
      initialRect.left < innerWidth
    )
  )
    renderLoop.setVisible(false);
  const intersectionObserver = new IntersectionObserver(([entry]) =>
    renderLoop.setVisible(entry.isIntersecting),
  );
  intersectionObserver.observe(canvas);
  return {
    resize,
    destroy(): void {
      resizeObserver.disconnect();
      intersectionObserver.disconnect();
    },
  };
};
