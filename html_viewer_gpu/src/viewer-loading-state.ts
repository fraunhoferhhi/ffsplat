import type { ViewerLoadProgress } from "./backend-contracts.js";
import type {
  ViewerErrorState,
  ViewerLoadingState,
} from "./viewer-contracts.js";
import type { ViewerLifecycle } from "./viewer-lifecycle.js";

export class ViewerLoadingStateOwner {
  loading: ViewerLoadingState | null = null;
  error: ViewerErrorState | null = null;
  private notificationFrame = 0;

  constructor(
    private readonly lifecycle: ViewerLifecycle,
    private readonly notify: () => void,
  ) {}

  /** Nothing renders after a context loss, so no later load may report over it. */
  get lost(): boolean {
    return this.error?.kind === "context-lost";
  }

  update = (progress: ViewerLoadProgress): void => {
    if (this.lost) return;
    this.loading = {
      ...progress,
      fraction: Math.min(1, Math.max(0, progress.fraction ?? 0)),
    };
    if (this.notificationFrame) return;
    this.notificationFrame = this.lifecycle.requestFrame(() => {
      this.notificationFrame = 0;
      this.notify();
    });
  };

  failed = (error: unknown): void => {
    if (this.lost) return;
    this.loading = null;
    this.error = { kind: "load", message: String(error) };
    this.notifyNow();
  };

  contextLost = (message: string): void => {
    this.loading = null;
    this.error = { kind: "context-lost", message };
    this.notifyNow();
  };

  finish = (success = true): void => {
    if (this.lost) return;
    const wasLoading = this.loading !== null;
    this.loading = null;
    if (success) this.error = null;
    if (!success && !wasLoading) return;
    this.notifyNow();
  };

  private notifyNow(): void {
    if (this.notificationFrame) {
      this.lifecycle.cancelFrame(this.notificationFrame);
      this.notificationFrame = 0;
    }
    this.notify();
  }
}
