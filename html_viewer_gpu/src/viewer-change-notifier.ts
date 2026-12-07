import type {
  ViewerChangeOrigin,
  ViewerChangeReason,
  ViewerStateSnapshot,
} from "./viewer-contracts.js";
import type { ViewerLifecycle } from "./viewer-lifecycle.js";

export type ViewerChangeListener = (
  snapshot: ViewerStateSnapshot,
  reason: ViewerChangeReason,
  origin: ViewerChangeOrigin,
) => void;

export class ViewerChangeNotifier {
  private readonly listeners = new Set<ViewerChangeListener>();
  private getSnapshot: (() => ViewerStateSnapshot) | null = null;
  private readySnapshot: ViewerStateSnapshot | null = null;

  constructor(lifecycle: ViewerLifecycle) {
    lifecycle.own(() => this.listeners.clear());
  }

  setSnapshot(getSnapshot: () => ViewerStateSnapshot): void {
    this.getSnapshot = getSnapshot;
  }

  subscribe = (listener: ViewerChangeListener): (() => void) => {
    this.listeners.add(listener);
    let subscribed = true;
    if (this.readySnapshot) {
      try {
        listener(this.readySnapshot, "ready", "system");
      } catch {
        // A subscriber is isolated even when readiness is delivered inline.
      }
    }
    return () => {
      if (!subscribed) return;
      subscribed = false;
      this.listeners.delete(listener);
    };
  };

  notify(
    reason: ViewerChangeReason,
    origin: ViewerChangeOrigin = "system",
  ): void {
    const getSnapshot = this.getSnapshot;
    if (!getSnapshot) return;
    const snapshot = getSnapshot();
    if (reason === "ready") this.readySnapshot = snapshot;
    for (const listener of [...this.listeners]) {
      try {
        listener(snapshot, reason, origin);
      } catch {
        continue;
      }
    }
  }
}
