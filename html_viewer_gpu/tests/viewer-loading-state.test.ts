import { describe, expect, it, vi } from "vitest";

import {
  ViewerLifecycle,
  type LifecycleClock,
} from "../src/viewer-lifecycle.js";
import { ViewerLoadingStateOwner } from "../src/viewer-loading-state.js";

class FrameClock implements LifecycleClock {
  private callback: FrameRequestCallback | null = null;
  requestAnimationFrame(callback: FrameRequestCallback): number {
    this.callback = callback;
    return 1;
  }
  cancelAnimationFrame(): void {
    this.callback = null;
  }
  setTimeout(): number {
    return 1;
  }
  clearTimeout(): void {}
  frame(): void {
    const callback = this.callback;
    this.callback = null;
    callback?.(16);
  }
}

describe("viewer loading state", () => {
  it("publishes normalized progress, coalesces bursts, and clears on success", () => {
    const clock = new FrameClock();
    const notify = vi.fn();
    const owner = new ViewerLoadingStateOwner(
      new ViewerLifecycle(clock),
      notify,
    );

    for (let receivedBytes = 1; receivedBytes <= 100; receivedBytes += 1)
      owner.update({
        phase: "download",
        fraction: receivedBytes / 100,
        receivedBytes,
        totalBytes: 100,
      });

    expect(notify).not.toHaveBeenCalled();
    expect(owner.loading).toMatchObject({
      phase: "download",
      fraction: 1,
      receivedBytes: 100,
      totalBytes: 100,
    });
    clock.frame();
    expect(notify).toHaveBeenCalledOnce();

    owner.finish();
    expect(owner.loading).toBeNull();
    expect(owner.error).toBeNull();
    expect(notify).toHaveBeenCalledTimes(2);
  });

  it("retains a typed failure until a later load succeeds", () => {
    const owner = new ViewerLoadingStateOwner(
      new ViewerLifecycle(new FrameClock()),
      vi.fn(),
    );

    owner.failed(new Error("network down"));
    expect(owner.error).toEqual({
      kind: "load",
      message: "Error: network down",
    });

    owner.update({ phase: "decode", fraction: null });
    owner.finish();
    expect(owner.error).toBeNull();
  });

  it("keeps a context loss through any later load", () => {
    const notify = vi.fn();
    const owner = new ViewerLoadingStateOwner(
      new ViewerLifecycle(new FrameClock()),
      notify,
    );

    owner.contextLost("device lost");
    owner.update({ phase: "decode", fraction: null });
    owner.failed(new Error("network down"));
    owner.finish();

    expect(owner.error).toEqual({
      kind: "context-lost",
      message: "device lost",
    });
    expect(owner.loading).toBeNull();
    expect(notify).toHaveBeenCalledOnce();
  });
});
