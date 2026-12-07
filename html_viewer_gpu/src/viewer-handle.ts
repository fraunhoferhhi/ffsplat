import type { BackendKind } from "./backend-contracts.js";
import type {
  Viewer,
  ViewerOptions,
  ViewerStateSnapshot,
} from "./viewer-contracts.js";

type ViewerSubscriber = Parameters<Viewer["subscribe"]>[0];
interface PendingSubscription {
  readonly listener: ViewerSubscriber;
  active: boolean;
  unsubscribe: (() => void) | null;
}

export type ViewerRuntime = Omit<Viewer, "ready"> & {
  readonly ready: Promise<void>;
};
export type ViewerInitializer = (
  element: HTMLElement,
  options: ViewerOptions,
  signal: AbortSignal,
) => Promise<ViewerRuntime>;

class ViewerHandle implements Viewer {
  readonly ready: Promise<Viewer>;
  private readonly controller = new AbortController();
  private readonly pendingSubscriptions = new Set<PendingSubscription>();
  private runtime: ViewerRuntime | null = null;
  private destroyRequested = false;

  constructor(
    initialize: ViewerInitializer,
    element: HTMLElement,
    options: ViewerOptions,
  ) {
    this.ready = initialize(element, options, this.controller.signal)
      .then(async (runtime) => {
        this.runtime = runtime;
        for (const pending of this.pendingSubscriptions) {
          if (!pending.active) continue;
          pending.unsubscribe = runtime.subscribe(pending.listener);
        }
        this.pendingSubscriptions.clear();
        await runtime.ready;
        if (this.destroyRequested) {
          runtime.destroy();
          this.runtime = null;
        }
        return this;
      })
      .catch((error: unknown) => {
        if (this.destroyRequested) return this;
        throw error;
      });
  }

  private get current(): ViewerRuntime {
    if (!this.runtime) throw new Error("Viewer is not ready");
    return this.runtime;
  }

  get backendKind(): BackendKind {
    return this.current.backendKind;
  }
  get device(): Viewer["device"] {
    return this.current.device;
  }
  get presenter(): Viewer["presenter"] {
    return this.current.presenter;
  }
  get renderer(): Viewer["renderer"] {
    return this.current.renderer;
  }
  get decoded(): Viewer["decoded"] {
    return this.current.decoded;
  }
  get internals(): Viewer["internals"] {
    return this.current.internals;
  }
  get gpuErrors(): Viewer["gpuErrors"] {
    return this.current.gpuErrors;
  }
  get camera(): Viewer["camera"] {
    return this.current.camera;
  }
  get tour(): Viewer["tour"] {
    return this.current.tour;
  }
  get input(): Viewer["input"] {
    return this.current.input;
  }
  get controls(): Viewer["controls"] {
    return this.current.controls;
  }
  get ui(): Viewer["ui"] {
    return this.current.ui;
  }
  get attributes(): Viewer["attributes"] {
    return this.current.attributes;
  }
  get selection(): Viewer["selection"] {
    return this.current.selection;
  }
  get scenes(): Viewer["scenes"] {
    return this.current.scenes;
  }
  get timing(): Viewer["timing"] {
    return this.current.timing;
  }
  get sortStats(): Viewer["sortStats"] {
    return this.current.sortStats;
  }
  get transition(): Viewer["transition"] {
    return this.current.transition;
  }
  get debug(): Viewer["debug"] {
    return this.current.debug;
  }

  state(): ViewerStateSnapshot {
    return this.current.state();
  }

  subscribe(listener: ViewerSubscriber): () => void {
    if (this.runtime) return this.runtime.subscribe(listener);
    const pending: PendingSubscription = {
      listener,
      active: true,
      unsubscribe: null,
    };
    this.pendingSubscriptions.add(pending);
    return () => {
      if (!pending.active) return;
      pending.active = false;
      this.pendingSubscriptions.delete(pending);
      pending.unsubscribe?.();
    };
  }

  getFrameCount(): number {
    return this.current.getFrameCount();
  }
  waitForFrame(): Promise<number> {
    return this.current.waitForFrame();
  }
  requestRender(): void {
    this.current.requestRender();
  }
  renderOnce(): void {
    this.current.renderOnce();
  }

  destroy(): void {
    this.destroyRequested = true;
    this.controller.abort();
    for (const pending of this.pendingSubscriptions) {
      pending.active = false;
      pending.unsubscribe?.();
    }
    this.pendingSubscriptions.clear();
    const runtime = this.runtime;
    this.runtime = null;
    runtime?.destroy();
  }
}

export const createViewerHandle = (
  initialize: ViewerInitializer,
  element: HTMLElement,
  options: ViewerOptions,
): Viewer => new ViewerHandle(initialize, element, options);
