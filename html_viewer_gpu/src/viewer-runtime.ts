import { WebGpuUnavailableError } from "./webgpu/backend-webgpu.js";
import type { SceneSettings } from "./decoded-scene.js";
import { WebGl2UnavailableError } from "./webgl2/backend-webgl2.js";
import type { Viewer, ViewerOptions } from "./viewer-contracts.js";
import { initializeViewer } from "./viewer-controller.js";
import { createViewerHandle } from "./viewer-handle.js";
import { parseViewerBranding } from "./viewer-branding.js";

const resolveMaybe = async <T>(value: T | PromiseLike<T>): Promise<T> =>
  await value;

const createOverlay = (
  id: string,
  text: string | null,
  style: string,
): HTMLDivElement => {
  document.getElementById(id)?.remove();
  const overlay = document.createElement("div");
  overlay.id = id;
  overlay.style.cssText = style;
  overlay.textContent = text;
  document.body.appendChild(overlay);
  return overlay;
};

export const createViewer = (
  element: HTMLElement,
  options: ViewerOptions = {},
): Viewer => createViewerHandle(initializeViewer, element, options);

const classicCanvas = document.getElementById("gpu-canvas");
if (classicCanvas)
  try {
    // Keyboard flight is gated on canvas focus; the full-page viewer should
    // respond to WASD without requiring a click first.
    classicCanvas.tabIndex = 0;
    classicCanvas.style.outline = "none";
    classicCanvas.focus();
    const runtimeWindow = window as Window & {
      readonly sse?: {
        readonly config?: ViewerOptions | PromiseLike<ViewerOptions>;
        readonly settings?: SceneSettings | PromiseLike<SceneSettings>;
      };
      __gpuViewer?: Viewer;
      ffsplatViewers?: Viewer[];
    };
    const sse = runtimeWindow.sse;
    const config = (await resolveMaybe(sse?.config ?? {})) ?? {};
    runtimeWindow.__gpuViewer = createViewer(classicCanvas, {
      backend: config.backend,
      source: config.source,
      scenes: config.scenes,
      features: config.features,
      ui: config.ui,
      branding: parseViewerBranding(config.branding),
      rendering: config.rendering,
      settings: await resolveMaybe(sse?.settings ?? {}),
    });
    runtimeWindow.ffsplatViewers = [runtimeWindow.__gpuViewer];
    await runtimeWindow.__gpuViewer.ready;
  } catch (error) {
    console.error("Failed to initialize GPU viewer:", error);
    if (
      error instanceof WebGpuUnavailableError ||
      error instanceof WebGl2UnavailableError
    ) {
      createOverlay(
        "gpu-unavailable",
        "This page needs WebGPU or WebGL2. Open it in a current browser with hardware acceleration enabled.",
        "position:fixed;inset:0;display:grid;place-items:center;background:#11151b;color:#f4f6f8;padding:32px;text-align:center;font:600 18px/1.5 system-ui,sans-serif;z-index:10000;",
      );
      throw error;
    }
    const canvas = document.getElementById("gpu-canvas");
    if (canvas) {
      canvas.style.background = "#f00";
    }
    const msg = document.createElement("div");
    msg.style.cssText =
      "position:fixed;top:50%;left:50%;transform:translate(-50%,-50%);background:#000;color:#fff;padding:20px;border-radius:8px;font-family:monospace;max-width:80%;";
    msg.textContent = `Error: ${
      error instanceof Error ? error.message : String(error)
    }`;
    document.body.appendChild(msg);
    throw error;
  }
