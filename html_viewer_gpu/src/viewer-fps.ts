import type { ViewerLifecycle } from "./viewer-lifecycle.js";

export interface RenderedFpsCounter {
  markFrame(time: number): void;
  destroy(): void;
}

/**
 * Reports *render cadence* — animation frames in which the viewer drew —
 * not swapchain presentation, which this architecture cannot observe: there is
 * no presentation-completion callback, and `queue.submit()` returns before the
 * GPU has finished, let alone scanned out. It is deduplicated per animation
 * frame, so extra renders inside one frame can no longer make the number rise
 * while the picture gets slower; heavy frames show up as a drop instead.
 */

export const createRenderedFpsCounter = (
  output: HTMLElement,
  lifecycle: ViewerLifecycle,
): RenderedFpsCounter => {
  let lastFrameTime: number | null = null;
  let frameEmaMs = 0;
  let lastUpdate = 0;
  let idleTimer = 0;

  return {
    markFrame(time: number): void {
      if (lastFrameTime !== null) {
        const elapsed = time - lastFrameTime;
        // Callers pass the animation-frame timestamp, which every callback in
        // one browser frame shares. Two renders in the same frame are one
        // frame of animation, and folding a zero into the EMA would scale it
        // by 0.9 and report a rate the display never showed.
        if (elapsed <= 0) return;
        frameEmaMs =
          elapsed > 250
            ? 0
            : frameEmaMs
              ? frameEmaMs * 0.9 + elapsed * 0.1
              : elapsed;
      }
      lastFrameTime = time;
      if (!frameEmaMs || (lastUpdate && time - lastUpdate < 250)) return;

      output.textContent = `${Math.round(1_000 / frameEmaMs)} fps`;
      lastUpdate = time;
      if (idleTimer) lifecycle.clearTimeout(idleTimer);
      idleTimer = lifecycle.setTimeout(() => {
        output.textContent = "— fps";
        idleTimer = 0;
      }, 750);
    },
    destroy(): void {
      if (idleTimer) lifecycle.clearTimeout(idleTimer);
    },
  };
};
