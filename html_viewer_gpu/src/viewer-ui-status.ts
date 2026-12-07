import { ViewerLifecycle } from "./viewer-lifecycle.js";
import { createRenderedFpsCounter } from "./viewer-fps.js";

export interface StatusControls {
  readonly container: HTMLDivElement;
  readonly splatCount: HTMLSpanElement;
  readonly containerSize: HTMLButtonElement;
  readonly bitsPerSplat: HTMLSpanElement;
  readonly fps: HTMLSpanElement;
  readonly backendChip: HTMLSpanElement;
  readonly fpsCounter: ReturnType<typeof createRenderedFpsCounter>;
}

export const createStatusControls = ({
  enabled,
  lifecycle,
  backendKind,
}: {
  readonly enabled: boolean;
  readonly lifecycle: ViewerLifecycle;
  readonly backendKind: "webgpu" | "webgl2";
}): StatusControls => {
  const container = document.createElement("div");
  container.className = "ffsplat-info";
  const splatCount = document.createElement("span");
  splatCount.className = "ffsplat-splat-count";
  const containerSize = document.createElement("button");
  containerSize.type = "button";
  containerSize.className = "container-size";
  containerSize.hidden = true;
  const eyebrow = document.createElement("span");
  eyebrow.className = "ffsplat-stat-eyebrow";
  eyebrow.textContent = "Scene";
  const bitsPerSplat = document.createElement("span");
  bitsPerSplat.className = "ffsplat-bits-per-splat";
  lifecycle.listen(containerSize, "click", () => {
    if (containerSize.dataset.tooltip)
      containerSize.classList.toggle("is-tooltip-open");
  });
  const fps = document.createElement("span");
  fps.className = "ffsplat-fps";
  fps.textContent = "— fps";
  fps.title =
    "Rendered frame rate while the viewer is active; the viewer stops rendering when idle.";
  const fpsCounter = createRenderedFpsCounter(fps, lifecycle);
  const divider = document.createElement("hr");
  const chips = document.createElement("div");
  chips.className = "ffsplat-stat-chips";
  const backendChip = document.createElement("span");
  backendChip.className = "ffsplat-backend-chip";
  backendChip.textContent = `● ${
    backendKind === "webgpu" ? "WebGPU" : "WebGL2"
  }`;
  chips.append(fps, backendChip);
  container.append(
    eyebrow,
    containerSize,
    splatCount,
    bitsPerSplat,
    divider,
    chips,
  );
  container.hidden = !enabled;
  return {
    container,
    splatCount,
    containerSize,
    bitsPerSplat,
    fps,
    backendChip,
    fpsCounter,
  };
};
