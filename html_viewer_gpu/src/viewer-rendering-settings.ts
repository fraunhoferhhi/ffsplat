import type { RenderingSettings } from "./render-types.js";
import type { BackendKind } from "./backend-contracts.js";

export type BackendPreference = "auto" | BackendKind;

export interface ResolvedRenderingSettings {
  readonly radiusClip: number;
  readonly accumulation: "unorm8" | "float16";
}

export interface RenderingSelection extends ResolvedRenderingSettings {
  readonly backend: BackendPreference;
}

export const usesActiveBackend = (
  preference: BackendPreference,
  active: BackendKind,
): boolean => preference === "auto" || preference === active;

export const canApplyRenderingLive = (
  preference: BackendPreference,
  active: BackendKind,
): boolean => active === "webgpu" && usesActiveBackend(preference, active);

export const MAX_QUALITY_RENDERING: ResolvedRenderingSettings = {
  radiusClip: 0,
  accumulation: "float16",
};

export const resolveRenderingSettings = (
  configured: RenderingSettings = {},
  params = new URLSearchParams(),
): ResolvedRenderingSettings => ({
  radiusClip:
    params.get("radiusClip") !== null
      ? Number(params.get("radiusClip"))
      : configured.radiusClip ?? MAX_QUALITY_RENDERING.radiusClip,
  accumulation:
    params.get("accumulation") === "unorm8" ||
    params.get("accumulation") === "float16"
      ? (params.get("accumulation") as "unorm8" | "float16")
      : configured.accumulation ?? MAX_QUALITY_RENDERING.accumulation,
});

export const renderingSettingsUrl = (
  current: URL,
  settings: RenderingSelection,
): URL => {
  const url = new URL(current);
  if (settings.backend === "auto") url.searchParams.delete("backend");
  else url.searchParams.set("backend", settings.backend);
  url.searchParams.set("radiusClip", String(settings.radiusClip));
  url.searchParams.set("accumulation", settings.accumulation);
  return url;
};
