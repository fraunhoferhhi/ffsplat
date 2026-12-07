/**
 * Camera input activity, published for anything outside the viewer that wants
 * to know whether the visitor has ever touched the camera - an embedding page
 * deciding when to show a "drag to look around" hint, for example.
 *
 * An activity is recorded only when input actually drives the camera: a drag
 * start, a wheel step, a fly key. Hovering over the canvas is not activity.
 * The sources are the ones the camera installer distinguishes, nothing more.
 */
import type { InputActivity, InputActivitySource } from "./viewer-contracts.js";

export type { InputActivity, InputActivitySource };

export type InputActivityListener = (activity: InputActivity) => void;

export class InputActivityNotifier {
  private readonly listeners = new Set<InputActivityListener>();
  private last: InputActivity | null = null;

  get lastActivity(): InputActivity | null {
    return this.last;
  }

  subscribe = (listener: InputActivityListener): (() => void) => {
    this.listeners.add(listener);
    let subscribed = true;
    return () => {
      if (!subscribed) return;
      subscribed = false;
      this.listeners.delete(listener);
    };
  };

  note(activity: InputActivity): void {
    this.last = activity;
    for (const listener of [...this.listeners]) {
      try {
        listener(activity);
      } catch {
        // One subscriber's bug must not silence the others.
        continue;
      }
    }
  }

  destroy(): void {
    this.listeners.clear();
  }
}
