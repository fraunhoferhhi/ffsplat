import { describe, expect, it } from "vitest";

import {
  canApplyRenderingLive,
  renderingSettingsUrl,
  resolveRenderingSettings,
  usesActiveBackend,
} from "../src/viewer-rendering-settings.js";
import {
  saveViewerReloadState,
  takeViewerReloadState,
} from "../src/viewer-reload-state.js";

class MemoryStorage implements Storage {
  private readonly values = new Map<string, string>();
  get length(): number {
    return this.values.size;
  }
  clear(): void {
    this.values.clear();
  }
  getItem(key: string): string | null {
    return this.values.get(key) ?? null;
  }
  key(index: number): string | null {
    return [...this.values.keys()][index] ?? null;
  }
  removeItem(key: string): void {
    this.values.delete(key);
  }
  setItem(key: string, value: string): void {
    this.values.set(key, value);
  }
}

describe("viewer rendering settings", () => {
  it("treats auto as the active backend preference", () => {
    expect(usesActiveBackend("auto", "webgpu")).toBe(true);
    expect(usesActiveBackend("auto", "webgl2")).toBe(true);
    expect(usesActiveBackend("webgpu", "webgpu")).toBe(true);
    expect(usesActiveBackend("webgl2", "webgpu")).toBe(false);
  });

  it("only enables live rendering updates for WebGPU", () => {
    expect(canApplyRenderingLive("auto", "webgpu")).toBe(true);
    expect(canApplyRenderingLive("webgpu", "webgpu")).toBe(true);
    expect(canApplyRenderingLive("auto", "webgl2")).toBe(false);
    expect(canApplyRenderingLive("webgl2", "webgl2")).toBe(false);
  });

  it("defaults to maximum quality", () => {
    expect(resolveRenderingSettings()).toEqual({
      radiusClip: 0,
      accumulation: "float16",
    });
  });

  it("accepts both quality and performance URL modes", () => {
    const params = new URLSearchParams("radiusClip=1&accumulation=unorm8");
    expect(resolveRenderingSettings({}, params)).toEqual({
      radiusClip: 1,
      accumulation: "unorm8",
    });
  });

  it("preserves unrelated URL state when applying settings", () => {
    const url = renderingSettingsUrl(
      new URL("https://example.test/viewer?scene=truck&backend=webgl2"),
      {
        backend: "auto",
        radiusClip: 0,
        accumulation: "float16",
      },
    );
    expect(url.searchParams.get("scene")).toBe("truck");
    expect(url.searchParams.has("backend")).toBe(false);
    expect(url.searchParams.get("radiusClip")).toBe("0");
  });

  it("hands camera and attribute state to exactly one same-page reload", () => {
    const storage = new MemoryStorage();
    const state = {
      path: "/viewer",
      camera: {
        target: [1, 2, 3],
        radius: 4,
        yaw: 0.5,
        pitch: -0.2,
        fov: 55,
      },
      attributes: {
        positionDetail: true,
        shDc: false,
        shAc: true,
        scales: true,
        rotations: false,
        opacity: true,
      },
    };
    saveViewerReloadState(storage, state);

    expect(takeViewerReloadState(storage, "/viewer")).toEqual(state);
    expect(takeViewerReloadState(storage, "/viewer")).toBeNull();
  });
});
