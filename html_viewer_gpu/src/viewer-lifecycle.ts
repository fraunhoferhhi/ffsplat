export interface LifecycleClock {
  requestAnimationFrame(callback: FrameRequestCallback): number;
  cancelAnimationFrame(id: number): void;
  setTimeout(callback: () => void, delay: number): number;
  clearTimeout(id: number): void;
  readonly now?: () => number;
}

const browserClock: LifecycleClock = {
  requestAnimationFrame: (callback) => requestAnimationFrame(callback),
  cancelAnimationFrame: (id) => cancelAnimationFrame(id),
  setTimeout: (callback, delay) => window.setTimeout(callback, delay),
  clearTimeout: (id) => window.clearTimeout(id),
  now: () => performance.now(),
};

export class ViewerLifecycle {
  private readonly abortController = new AbortController();
  private readonly frameIds = new Set<number>();
  private readonly timeoutIds = new Set<number>();
  private readonly cleanups: (() => void)[] = [];
  private destroyed = false;

  constructor(private readonly clock: LifecycleClock = browserClock) {}

  listen<E extends Event>(
    target: EventTarget,
    type: string,
    listener: (event: E) => void,
    options: AddEventListenerOptions | boolean = {},
  ): void {
    target.addEventListener(type, (event) => listener(event as E), {
      ...(typeof options === "boolean" ? { capture: options } : options),
      signal: this.abortController.signal,
    });
  }

  requestFrame(callback: FrameRequestCallback): number {
    const id = this.clock.requestAnimationFrame((time) => {
      this.frameIds.delete(id);
      if (!this.destroyed) callback(time);
    });
    this.frameIds.add(id);
    return id;
  }

  cancelFrame(id: number): void {
    if (!this.frameIds.delete(id)) return;
    this.clock.cancelAnimationFrame(id);
  }

  setTimeout(callback: () => void, delay: number): number {
    const id = this.clock.setTimeout(() => {
      this.timeoutIds.delete(id);
      if (!this.destroyed) callback();
    }, delay);
    this.timeoutIds.add(id);
    return id;
  }

  clearTimeout(id: number): void {
    if (!this.timeoutIds.delete(id)) return;
    this.clock.clearTimeout(id);
  }

  own(cleanup: () => void): void {
    this.cleanups.push(cleanup);
  }

  now(): number {
    return this.clock.now?.() ?? performance.now();
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.abortController.abort();
    for (const id of this.frameIds) this.clock.cancelAnimationFrame(id);
    for (const id of this.timeoutIds) this.clock.clearTimeout(id);
    this.frameIds.clear();
    this.timeoutIds.clear();
    for (const cleanup of this.cleanups.reverse()) cleanup();
    this.cleanups.length = 0;
  }
}
