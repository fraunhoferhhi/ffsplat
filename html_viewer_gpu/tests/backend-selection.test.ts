import { describe, expect, it, vi } from "vitest";

import { selectBackend } from "../src/backend-selection.js";
import {
  createGpuContext,
  WebGpuUnavailableError,
  type GpuAdapterProvider,
} from "../src/webgpu/gpu-context.js";
import type { RendererBackend } from "../src/backend-contracts.js";

describe("backend selection", () => {
  it("prefers WebGPU and falls back only for WebGPU unavailability", async () => {
    const webgl = {} as RendererBackend;
    const unavailable = new Error("WebGPU unavailable");
    const selected = await selectBackend(null, {
      webgpu: () => Promise.reject(unavailable),
      webgl2: () => Promise.resolve(webgl),
      isWebGpuUnavailable: (error) => error === unavailable,
    });
    expect(selected).toEqual({ kind: "webgl2", backend: webgl });

    await expect(
      selectBackend(null, {
        webgpu: () => Promise.reject(new Error("shader failed")),
        webgl2: () => Promise.resolve(webgl),
        isWebGpuUnavailable: (error) => error === unavailable,
      }),
    ).rejects.toThrow("shader failed");
  });

  it("normalizes a null adapter and drives the production fallback path", async () => {
    const gpu: GpuAdapterProvider = {
      requestAdapter: () => Promise.resolve(null),
    };
    await expect(createGpuContext({ gpu })).rejects.toBeInstanceOf(
      WebGpuUnavailableError,
    );

    const webgl = {} as RendererBackend;
    const selected = await selectBackend(null, {
      webgpu: () => createGpuContext({ gpu }).then(() => webgl),
      webgl2: () => Promise.resolve(webgl),
      isWebGpuUnavailable: (error) => error instanceof WebGpuUnavailableError,
    });
    expect(selected).toEqual({ kind: "webgl2", backend: webgl });
  });

  it("does not request unused optional WebGPU features", async () => {
    const destroy = vi.fn();
    const requestDevice = vi.fn(() =>
      Promise.resolve({
        features: new Set<GPUFeatureName>(["timestamp-query"]),
        lost: new Promise<GPUDeviceLostInfo>(() => undefined),
        destroy,
      } as unknown as GPUDevice),
    );
    const adapter = {
      info: {},
      features: new Set<GPUFeatureName>(["timestamp-query", "subgroups"]),
      limits: {
        maxStorageBufferBindingSize: 256_000_000,
        maxBufferSize: 512_000_000,
      },
      requestDevice,
    } as unknown as GPUAdapter;
    const gpu: GpuAdapterProvider = {
      requestAdapter: () => Promise.resolve(adapter),
    };

    const context = await createGpuContext({ gpu });
    expect(requestDevice).toHaveBeenCalledWith({
      requiredFeatures: ["timestamp-query"],
      requiredLimits: {
        maxStorageBufferBindingSize: 256_000_000,
        maxBufferSize: 512_000_000,
      },
    });
    context.release();
    expect(destroy).toHaveBeenCalledOnce();
  });
});
