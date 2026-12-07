import type { ViewerLoadProgress } from "./backend-contracts.js";
import type { ViewerLifecycle } from "./viewer-lifecycle.js";
import { formatDecimalBytes } from "./viewer-controls.js";

export interface LoadingIndicator {
  update(progress: ViewerLoadProgress): void;
  finish(success?: boolean): void;
}

const loadingStyles = `
  .ffsplat-loading{position:absolute;top:50%;left:50%;z-index:4;width:180px;padding:10px 12px;color:#fff;background:rgba(15,18,24,.68);border:1px solid rgba(255,255,255,.24);border-radius:10px;box-shadow:0 8px 30px rgba(0,0,0,.28);-webkit-backdrop-filter:blur(10px);backdrop-filter:blur(10px);font:500 12px/1.3 ui-monospace,SFMono-Regular,Menlo,monospace;pointer-events:none;opacity:1;transform:translate(-50%,-50%);transition:opacity 200ms ease}
  .ffsplat-loading.is-dismissing{opacity:0}
  .ffsplat-loading.is-error{width:240px;pointer-events:auto}
  .ffsplat-loading.is-error .ffsplat-loading-label{white-space:normal}
  .ffsplat-loading-label{display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .ffsplat-loading-track{height:3px;margin-top:7px;overflow:hidden;background:rgba(255,255,255,.18);border-radius:999px}
  .ffsplat-loading-bar{width:var(--progress,0%);height:100%;background:#b9e4ff;border-radius:inherit;transition:width 120ms linear}
  .ffsplat-loading-action{margin-top:9px;padding:4px 8px;color:#071019;background:#b9e4ff;border:0;border-radius:5px;font:inherit;cursor:pointer}
  .ffsplat-loading.is-indeterminate .ffsplat-loading-bar{width:45%;animation:ffsplat-loading-shimmer 1.1s ease-in-out infinite}
  @keyframes ffsplat-loading-shimmer{from{transform:translateX(-120%)}to{transform:translateX(340%)}}
  @media(prefers-reduced-motion:reduce){.ffsplat-loading,.ffsplat-loading-bar{transition:none}.ffsplat-loading.is-indeterminate .ffsplat-loading-bar{animation:none;transform:none}}
`;

/**
 * @param showProgress Draw the progress box. A host that owns its own chrome
 * sets this false and reports progress itself.
 */
export const createLoadingOverlay = (
  host: HTMLElement,
  lifecycle: ViewerLifecycle,
  onProgress?: (progress: ViewerLoadProgress) => void,
  showProgress = true,
) => {
  const style = document.createElement("style");
  style.textContent = loadingStyles;
  document.head.appendChild(style);
  const indicators = new Set<HTMLDivElement>();

  let failure: HTMLDivElement | null = null;

  const clearFailure = (): void => {
    failure?.remove();
    failure = null;
  };

  /** The one failure message: what went wrong and the single way back. */
  const fail = (
    message: string,
    action: string,
    onAction: () => void,
  ): void => {
    clearFailure();
    const box = document.createElement("div");
    box.className = "ffsplat-loading is-error";
    box.setAttribute("role", "alert");
    const label = document.createElement("span");
    label.className = "ffsplat-loading-label";
    label.textContent = message;
    const button = document.createElement("button");
    button.className = "ffsplat-loading-action";
    button.type = "button";
    button.textContent = action;
    button.addEventListener("click", () => {
      clearFailure();
      onAction();
    });
    box.append(label, button);
    host.appendChild(box);
    failure = box;
  };

  const begin = (display = showProgress): LoadingIndicator => {
    let indicator: HTMLDivElement | null = null;
    let latest: ViewerLoadProgress | null = null;
    let timer = 0;
    let finished = false;

    const show = (): void => {
      timer = 0;
      if (finished || indicator) return;
      indicator = document.createElement("div");
      indicator.className = "ffsplat-loading";
      indicator.innerHTML =
        '<span class="ffsplat-loading-label"></span><div class="ffsplat-loading-track"><div class="ffsplat-loading-bar"></div></div>';
      indicators.add(indicator);
      host.appendChild(indicator);
      render();
    };

    const render = (): void => {
      if (!indicator || !latest) return;
      const { phase, fraction, receivedBytes = 0, totalBytes } = latest;
      const percentage =
        fraction === null ? "" : ` ${Math.round(fraction * 100)}%`;
      const transfer =
        totalBytes === undefined || totalBytes === null
          ? receivedBytes
            ? ` - ${formatDecimalBytes(receivedBytes)}`
            : ""
          : ` - ${formatDecimalBytes(receivedBytes)} / ${formatDecimalBytes(
              totalBytes,
            )}`;
      indicator.querySelector<HTMLElement>(
        ".ffsplat-loading-label",
      )!.textContent =
        phase === "download"
          ? `${
              "sourceKind" in latest && latest.sourceKind === "embedded"
                ? "Preparing"
                : "Downloading"
            }...${percentage}${transfer}`
          : phase === "decode"
            ? "Preparing splats..."
            : "Finishing...";
      indicator.classList.toggle("is-indeterminate", fraction === null);
      indicator.style.setProperty(
        "--progress",
        `${Math.round((fraction ?? 0) * 100)}%`,
      );
    };

    return {
      update(progress): void {
        onProgress?.(progress);
        latest = progress;
        if (indicator) render();
        else if (!timer && display) timer = lifecycle.setTimeout(show, 150);
      },
      finish(success = true): void {
        if (finished) return;
        finished = true;
        if (success && latest) onProgress?.({ phase: "finish", fraction: 1 });
        if (timer) lifecycle.clearTimeout(timer);
        if (!indicator) return;
        indicator.classList.add("is-dismissing");
        lifecycle.setTimeout(() => {
          indicator?.remove();
          if (indicator) indicators.delete(indicator);
        }, 200);
      },
    };
  };

  return {
    begin,
    fail,
    clearFailure,
    destroy(): void {
      for (const indicator of indicators) indicator.remove();
      indicators.clear();
      clearFailure();
      style.remove();
    },
  };
};
