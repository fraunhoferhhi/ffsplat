import {
  contentCache,
  contentCacheKey,
  type CacheLease,
} from "./viewer-cache.js";
import {
  currentDecoderFilenames,
  decodeSceneImage,
  prepareScene,
  type PreparedScene,
} from "./scene-loader.js";
import { createDecodedSceneSplats } from "./sog-xt-splats.js";
import type { DecodedTexture } from "./sog-xt-bundle.js";
import type { SceneSource } from "./backend-contracts.js";
import type { ViewerControls } from "./viewer-contracts.js";
import {
  createExplorerPanel,
  type ExplorerPanel,
  type ExplorerPanelData,
} from "./container-explorer-panel.js";
import { CONTAINER_EXPLORER_STYLE } from "./container-explorer-style.js";
import {
  syncExplorerControl,
  type ExplorerControlState,
} from "./viewer-controls.js";
import { ViewerLifecycle } from "./viewer-lifecycle.js";

type ExplorerImage = HTMLImageElement;

interface DecodedExplorerScene {
  readonly lease: CacheLease<PreparedScene>;
  readonly data: ExplorerPanelData;
}

export interface ViewerExplorerPanelHostOptions {
  readonly settingsPane: HTMLElement;
  readonly controls: Pick<ViewerControls, "explorerButton">;
  readonly lifecycle: ViewerLifecycle;
  readonly source: SceneSource;
  readonly steerTo: (position: readonly number[], scale: number) => void;
  readonly select: (compactedIndex: number) => void;
  readonly clearSelection: () => void;
  readonly stopSteering: () => void;
}

export interface ViewerExplorerPanelHost {
  readonly toggle: () => void;
  readonly sceneChanged: (source: SceneSource) => void;
  readonly destroy: () => void;
}

const imagePixels = (
  image: ExplorerImage,
  filename: string,
): DecodedTexture => {
  const width = image.naturalWidth;
  const height = image.naturalHeight;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d", { willReadFrequently: true })!;
  context.drawImage(image, 0, 0);
  return {
    filename,
    width,
    height,
    data: context.getImageData(0, 0, width, height).data,
  };
};

const decodeScene = async (
  source: SceneSource,
): Promise<DecodedExplorerScene> => {
  const lease = await contentCache.acquire(
    contentCacheKey(source),
    async (notify) => prepareScene(source, { onProgress: notify }),
  );
  try {
    const prepared = lease.value;
    const filenamesByPlane = currentDecoderFilenames(prepared.meta);
    const textures = new Map<string, DecodedTexture>(
      await Promise.all(
        Object.entries(filenamesByPlane).map(
          async ([name, filename]) =>
            [
              filename,
              imagePixels(
                await decodeSceneImage(
                  prepared.planes[name as keyof typeof prepared.planes],
                ),
                filename,
              ),
            ] as const,
        ),
      ),
    );
    const splats = createDecodedSceneSplats(prepared.meta, textures, {
      scene: source.scene,
    });
    if (!splats)
      throw new Error("Container explorer requires SOG-XT splat textures");
    const compactedByGrid = new Int32Array(
      prepared.meta.gridSide * prepared.meta.gridSide,
    ).fill(-1);
    splats.activeIndices.forEach((gridIndex, compactedIndex) => {
      compactedByGrid[gridIndex] = compactedIndex;
    });
    return {
      lease,
      data: {
        meta: prepared.meta,
        textures,
        splats,
        gridSide: prepared.meta.gridSide,
        compactedByGrid,
      },
    };
  } catch (error) {
    lease.release();
    throw error;
  }
};

const errorMessage = (error: unknown): string =>
  error instanceof Error ? error.message : String(error);

export const createViewerExplorerPanelHost = (
  options: ViewerExplorerPanelHostOptions,
): ViewerExplorerPanelHost => {
  const { lifecycle } = options;
  const style = document.createElement("style");
  style.textContent = CONTAINER_EXPLORER_STYLE;
  document.head.append(style);

  const shell = document.createElement("div");
  shell.className = "ffsplat-explorer ffsplat-explorer-hosted";
  shell.hidden = true;
  options.settingsPane.classList.add("ffsplat-chrome--explorer");
  options.settingsPane.append(shell);

  let destroyed = false;
  let expanded = false;
  // Bumped whenever the scene changes, so a decode of the previous scene that
  // finishes late is released instead of mounted.
  let generation = 0;
  let decoding = false;
  let source = options.source;
  let decoded: DecodedExplorerScene | null = null;
  let panel: ExplorerPanel | null = null;
  let panelLifecycle: ViewerLifecycle | null = null;
  let error: string | null = null;

  const sync = (state: Omit<ExplorerControlState, "enabled">): void => {
    syncExplorerControl(options.controls, { enabled: true, ...state });
  };
  const setStatus = (message: string, isError = false): void => {
    shell.replaceChildren();
    const status = document.createElement("div");
    status.className = `ffsplat-explorer-status${isError ? " is-error" : ""}`;
    status.textContent = message;
    shell.append(status);
  };
  const destroyPanel = (): void => {
    panel?.destroy();
    panel = null;
    panelLifecycle = null;
    shell.replaceChildren();
  };
  const releaseDecoded = (): void => {
    decoded?.lease.release();
    decoded = null;
  };
  const mountPanel = (): void => {
    if (!expanded || !decoded || panel || destroyed) return;
    panelLifecycle = new ViewerLifecycle();
    lifecycle.own(() => panelLifecycle?.destroy());
    panel = createExplorerPanel(
      decoded.data,
      {
        steerTo: options.steerTo,
        select: options.select,
        clearSelection: options.clearSelection,
      },
      panelLifecycle,
    );
    shell.replaceChildren(panel.root);
  };
  const fail = (reason: unknown): void => {
    error = errorMessage(reason);
    sync({ expanded, error: true });
    if (expanded) setStatus(`Container explorer unavailable: ${error}`, true);
  };
  const startDecode = (): void => {
    if (decoding || decoded || destroyed) return;
    const decodeGeneration = generation;
    decoding = true;
    setStatus("Decoding container explorer data…");
    sync({ expanded, busy: true });
    void decodeScene(source).then(
      (result) => {
        if (destroyed || decodeGeneration !== generation) {
          result.lease.release();
          return;
        }
        decoding = false;
        decoded = result;
        error = null;
        try {
          mountPanel();
        } catch (reason: unknown) {
          releaseDecoded();
          fail(reason);
          return;
        }
        sync({ expanded });
      },
      (reason: unknown) => {
        if (decodeGeneration !== generation) return;
        decoding = false;
        fail(reason);
      },
    );
  };
  const open = (): void => {
    expanded = true;
    shell.hidden = false;
    error = null;
    if (decoded) {
      mountPanel();
      sync({ expanded });
      return;
    }
    startDecode();
    sync({ expanded, busy: decoding });
  };
  const close = (): void => {
    expanded = false;
    destroyPanel();
    shell.hidden = true;
    options.stopSteering();
    options.clearSelection();
    sync({ expanded, busy: decoding, error: Boolean(error) });
  };
  const destroy = (): void => {
    if (destroyed) return;
    destroyed = true;
    generation += 1;
    destroyPanel();
    options.stopSteering();
    options.clearSelection();
    releaseDecoded();
    shell.remove();
    style.remove();
    options.settingsPane.classList.remove("ffsplat-chrome--explorer");
  };

  sync({ expanded });
  lifecycle.own(destroy);

  return {
    toggle: () => {
      if (destroyed) return;
      if (expanded) close();
      else open();
    },
    sceneChanged: (nextSource) => {
      if (destroyed) return;
      generation += 1;
      source = nextSource;
      error = null;
      destroyPanel();
      options.stopSteering();
      options.clearSelection();
      releaseDecoded();
      decoding = false;
      sync({ expanded, busy: false });
      if (expanded) {
        setStatus("Preparing container explorer…");
        startDecode();
      }
    },
    destroy,
  };
};
