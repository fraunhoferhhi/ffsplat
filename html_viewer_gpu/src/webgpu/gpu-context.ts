import { incrementCacheStat } from "../viewer-cache.js";

export class WebGpuUnavailableError extends Error {
  readonly code = "WEBGPU_UNAVAILABLE";

  constructor() {
    super("WebGPU not available");
    this.name = "WebGpuUnavailableError";
  }
}

export interface GpuContext {
  readonly adapter: GPUAdapter;
  readonly device: GPUDevice;
  readonly adapterInfo: GPUAdapterInfo;
  readonly hasTimestampQuery: boolean;
  readonly release: () => void;
}

type DeviceLostListener = (info: GPUDeviceLostInfo) => void;
export type GpuAdapterProvider = Pick<GPU, "requestAdapter">;
type SharedGpuContext = Omit<GpuContext, "release">;

interface SharedContextRecord {
  promise?: Promise<SharedGpuContext>;
  readonly ownership: SharedGpuDeviceOwnership;
  readonly lossListeners: Set<DeviceLostListener>;
}

export class SharedGpuDeviceOwnership {
  private references = 0;

  acquire(onLastRelease: () => void): () => void {
    this.references += 1;
    let released = false;
    return () => {
      if (released) return;
      released = true;
      this.references -= 1;
      if (this.references === 0) onLastRelease();
    };
  }

  get size(): number {
    return this.references;
  }
}

let sharedRecord: SharedContextRecord | null = null;

export const requestGpuAdapter = async (
  gpu: GpuAdapterProvider,
): Promise<GPUAdapter> => {
  const preferred = await gpu.requestAdapter({
    powerPreference: "high-performance",
  });
  const adapter = preferred ?? (await gpu.requestAdapter());
  if (!adapter) throw new WebGpuUnavailableError();
  return adapter;
};

const createSharedContext = async (
  gpu: GpuAdapterProvider,
  record: SharedContextRecord,
): Promise<SharedGpuContext> => {
  const adapter = await requestGpuAdapter(gpu);
  const adapterInfo = adapter.info;
  const requiredFeatures: GPUFeatureName[] = [];
  if (adapter.features.has("timestamp-query"))
    requiredFeatures.push("timestamp-query");

  // Large scenes need storage buffers past the 128 MiB default binding
  // limit (a 2.5M-splat record buffer is ~163 MB). The adapter's own
  // reported limits are always valid to request.
  const requiredLimits = {
    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
    maxBufferSize: adapter.limits.maxBufferSize,
  };
  const device = await adapter.requestDevice({
    requiredFeatures,
    requiredLimits,
  });
  incrementCacheStat("gpuDevices");

  void device.lost.then((info) => {
    if (sharedRecord === record) sharedRecord = null;
    for (const listener of [...record.lossListeners]) listener(info);
    record.lossListeners.clear();
  });

  return {
    adapter,
    device,
    adapterInfo,
    hasTimestampQuery: device.features.has("timestamp-query"),
  };
};

export const createGpuContext = async ({
  onDeviceLost,
  gpu: suppliedGpu,
}: {
  readonly onDeviceLost?: DeviceLostListener;
  readonly gpu?: GpuAdapterProvider;
} = {}): Promise<GpuContext> => {
  const gpu =
    suppliedGpu ??
    (typeof navigator === "undefined" ? undefined : navigator.gpu);
  if (!gpu) throw new WebGpuUnavailableError();

  let record = sharedRecord;
  if (!record) {
    record = {
      ownership: new SharedGpuDeviceOwnership(),
      lossListeners: new Set<DeviceLostListener>(),
    };
    record.promise = createSharedContext(gpu, record);
    sharedRecord = record;
  }
  if (onDeviceLost) record.lossListeners.add(onDeviceLost);
  const pendingContext = record.promise;
  if (!pendingContext)
    throw new Error("Shared WebGPU context was not initialized");

  try {
    const context = await pendingContext;
    const releaseOwnership = record.ownership.acquire(() => {
      if (sharedRecord !== record) return;
      sharedRecord = null;
      context.device.destroy();
    });
    let released = false;
    return {
      ...context,
      release: () => {
        if (released) return;
        released = true;
        if (onDeviceLost) record.lossListeners.delete(onDeviceLost);
        releaseOwnership();
      },
    };
  } catch (error) {
    if (onDeviceLost) record.lossListeners.delete(onDeviceLost);
    if (sharedRecord === record) sharedRecord = null;
    throw error;
  }
};
