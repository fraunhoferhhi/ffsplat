import type { BackendKind, RendererBackend } from "./backend-contracts.js";

export interface BackendFactories {
  readonly webgpu: () => Promise<RendererBackend>;
  readonly webgl2: () => Promise<RendererBackend>;
  readonly isWebGpuUnavailable: (error: unknown) => boolean;
}

export const selectBackend = async (
  forced: BackendKind | null,
  factories: BackendFactories,
): Promise<{
  readonly kind: BackendKind;
  readonly backend: RendererBackend;
}> => {
  if (forced === "webgl2")
    return { kind: "webgl2", backend: await factories.webgl2() };
  if (forced === "webgpu")
    return { kind: "webgpu", backend: await factories.webgpu() };
  try {
    return { kind: "webgpu", backend: await factories.webgpu() };
  } catch (error) {
    if (!factories.isWebGpuUnavailable(error)) throw error;
    return { kind: "webgl2", backend: await factories.webgl2() };
  }
};
