import type { BackendKind } from "./backend-contracts.js";
import {
  canApplyRenderingLive,
  type BackendPreference,
  type RenderingSelection,
  type ResolvedRenderingSettings,
} from "./viewer-rendering-settings.js";
import { ViewerLifecycle } from "./viewer-lifecycle.js";
import { createIconButton } from "./viewer-ui-icons.js";
import { setViewerUiElementHidden } from "./viewer-ui-regions.js";

export interface RenderingSettingsControls {
  readonly advancedButton: HTMLButtonElement;
  readonly advancedPanel: HTMLFormElement;
  toggle(): void;
}

export const createRenderingSettingsControls = ({
  backendKind,
  backendPreference,
  enabled,
  lifecycle,
  onApplyBackend,
  onApplyQuality,
  onPrepareQuality,
  rendering,
  webGpuAvailable,
}: {
  readonly backendKind: BackendKind;
  readonly backendPreference: BackendPreference;
  readonly enabled: boolean;
  readonly lifecycle: ViewerLifecycle;
  readonly onApplyBackend: (
    settings: RenderingSelection,
  ) => void | Promise<void>;
  readonly onApplyQuality: (
    settings: RenderingSelection,
  ) => void | Promise<void>;
  readonly onPrepareQuality: () => void | Promise<void>;
  readonly rendering: ResolvedRenderingSettings;
  readonly webGpuAvailable: boolean;
}): RenderingSettingsControls => {
  const advancedButton = createIconButton(
    "Controls",
    "Controls",
    '<svg viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.7 1.7 0 0 0 .34 1.88l.06.06-2.83 2.83-.06-.06A1.7 1.7 0 0 0 15 19.4a1.7 1.7 0 0 0-1 .6 1.7 1.7 0 0 0-.4 1.1V21h-4v-.09A1.7 1.7 0 0 0 8.6 19.4a1.7 1.7 0 0 0-1.88.34l-.06.06-2.83-2.83.06-.06A1.7 1.7 0 0 0 4.6 15a1.7 1.7 0 0 0-.6-1 1.7 1.7 0 0 0-1.1-.4H3v-4h.09A1.7 1.7 0 0 0 4.6 8.6a1.7 1.7 0 0 0-.34-1.88l-.06-.06 2.83-2.83.06.06A1.7 1.7 0 0 0 9 4.6a1.7 1.7 0 0 0 1-.6 1.7 1.7 0 0 0 .4-1.1V3h4v.09A1.7 1.7 0 0 0 15.4 4.6a1.7 1.7 0 0 0 1.88-.34l.06-.06 2.83 2.83-.06.06A1.7 1.7 0 0 0 19.4 9c.1.4.3.7.6 1 .3.2.7.4 1.1.4h.09v4h-.09c-.4 0-.8.1-1.1.4-.3.2-.5.6-.6 1Z"/></svg>',
  );
  const controlsLabel = document.createElement("span");
  controlsLabel.textContent = "Controls";
  advancedButton.appendChild(controlsLabel);
  advancedButton.hidden = !enabled;
  advancedButton.setAttribute("aria-expanded", "false");
  const advancedPanel = document.createElement("form");
  advancedPanel.className = "ffsplat-advanced";
  advancedPanel.hidden = true;
  const heading = document.createElement("div");
  heading.className = "ffsplat-advanced-heading";
  heading.append("Advanced rendering");
  advancedPanel.append(heading);
  const group = (
    label: string,
    note: string,
  ): { readonly container: HTMLDivElement; readonly note: HTMLElement } => {
    const container = document.createElement("div");
    container.className = "ffsplat-advanced-group";
    const groupHeading = document.createElement("div");
    groupHeading.className = "ffsplat-advanced-group-heading";
    groupHeading.append(label);
    const groupNote = document.createElement("small");
    groupNote.textContent = note;
    groupHeading.append(groupNote);
    container.append(groupHeading);
    advancedPanel.append(container);
    return { container, note: groupNote };
  };
  const setting = (
    label: string,
    description: string,
    ariaLabel: string,
    parent: HTMLElement = advancedPanel,
  ): { readonly row: HTMLLabelElement; readonly select: HTMLSelectElement } => {
    const row = document.createElement("label");
    row.className = "ffsplat-setting";
    const copy = document.createElement("span");
    copy.className = "ffsplat-setting-copy";
    copy.append(label);
    const detail = document.createElement("small");
    detail.textContent = description;
    copy.append(detail);
    const select = document.createElement("select");
    select.setAttribute("aria-label", ariaLabel);
    row.append(copy, select);
    parent.append(row);
    return { row, select };
  };
  const choice = (
    select: HTMLSelectElement,
    value: string,
    label: string,
    disabled = false,
  ): HTMLOptionElement => {
    const option = document.createElement("option");
    option.value = value;
    option.textContent = label;
    option.disabled = disabled;
    select.append(option);
    return option;
  };
  const backendGroup = group("Backend", "reloads viewer").container;
  const backendSetting = setting(
    "Backend",
    `Currently ${backendKind === "webgpu" ? "WebGPU" : "WebGL2"}`,
    "Rendering backend",
    backendGroup,
  );
  choice(
    backendSetting.select,
    "auto",
    `Auto (${backendKind === "webgpu" ? "WebGPU" : "WebGL2"})`,
  );
  const webGpuOption = choice(
    backendSetting.select,
    "webgpu",
    "WebGPU",
    !webGpuAvailable,
  );
  choice(backendSetting.select, "webgl2", "WebGL2");
  backendSetting.select.value = backendPreference;
  if (!webGpuAvailable) {
    const unavailable = "WebGPU is not available in this browser or device.";
    backendSetting.row.classList.add("is-unavailable");
    backendSetting.row.title = unavailable;
    webGpuOption.title = unavailable;
  }
  const backendApply = document.createElement("button");
  backendApply.type = "submit";
  backendApply.className = "ffsplat-advanced-apply";
  backendApply.textContent = "Apply & reload";
  backendGroup.append(backendApply);
  const qualityGroupState = group("Live quality", "");
  const qualityGroup = qualityGroupState.container;
  const qualityGroupNote = qualityGroupState.note;
  const qualityLive = canApplyRenderingLive(
    backendKind === "webgpu" ? backendPreference : "webgl2",
    backendKind,
  );
  const radiusSetting = setting(
    "Small splats",
    "Preserve detail or cull subpixels",
    "Small splat rendering",
    qualityGroup,
  );
  choice(radiusSetting.select, "0", "Keep all");
  choice(radiusSetting.select, "1", "Cull < 1 px");
  radiusSetting.select.value = String(rendering.radiusClip);
  const accumulationSetting = setting(
    "Accumulation",
    "Higher precision reduces blend error",
    "Color accumulation precision",
    qualityGroup,
  );
  choice(accumulationSetting.select, "float16", "16-bit float");
  choice(accumulationSetting.select, "unorm8", "8-bit (faster)");
  accumulationSetting.select.value = rendering.accumulation;
  const applyStatus = document.createElement("output");
  applyStatus.className = "ffsplat-advanced-status";
  applyStatus.setAttribute("aria-live", "polite");
  applyStatus.setAttribute("aria-atomic", "true");
  advancedPanel.append(applyStatus);
  const selectedRendering = (): RenderingSelection => ({
    backend: backendSetting.select.value as BackendPreference,
    radiusClip: Number(radiusSetting.select.value),
    accumulation: accumulationSetting.select.value as "unorm8" | "float16",
  });
  let appliedRendering: RenderingSelection = {
    backend: backendPreference,
    ...rendering,
  };
  let requestedRendering = appliedRendering;
  let applyingBackend = false;
  let statusVersion = 0;
  let qualityWarmStarted = false;
  const setStatus = (text: string, error = false): void => {
    applyStatus.classList.toggle("is-error", error);
    applyStatus.textContent = text;
  };
  const restoreAppliedQuality = (): void => {
    radiusSetting.select.value = String(appliedRendering.radiusClip);
    accumulationSetting.select.value = appliedRendering.accumulation;
    requestedRendering = appliedRendering;
    syncRenderingForm();
  };
  const selectedQuality = (): RenderingSelection => ({
    ...selectedRendering(),
  });
  const syncRenderingForm = (): void => {
    const live = canApplyRenderingLive(
      backendSetting.select.value as BackendPreference,
      backendKind,
    );
    const targetSupportsFloat =
      webGpuAvailable && backendSetting.select.value !== "webgl2";
    const floatOption = accumulationSetting.select
      .children[0] as HTMLOptionElement;
    floatOption.disabled = !targetSupportsFloat;
    const unavailable =
      "16-bit float accumulation requires WebGPU. WebGL2 uses the browser's 8-bit framebuffer.";
    accumulationSetting.row.classList.toggle(
      "is-unavailable",
      !targetSupportsFloat,
    );
    accumulationSetting.row.title = targetSupportsFloat ? "" : unavailable;
    floatOption.title = targetSupportsFloat ? "" : unavailable;
    if (!targetSupportsFloat && accumulationSetting.select.value === "float16")
      accumulationSetting.select.value = "unorm8";
    for (const select of [radiusSetting.select, accumulationSetting.select])
      select.disabled = !live;
    qualityGroupNote.textContent = live
      ? "WebGPU · applies immediately"
      : "Requires a WebGPU renderer";
    backendApply.disabled =
      applyingBackend ||
      backendSetting.select.value === appliedRendering.backend;
  };
  lifecycle.listen(backendSetting.select, "change", () => {
    statusVersion += 1;
    syncRenderingForm();
  });
  for (const select of [radiusSetting.select, accumulationSetting.select])
    lifecycle.listen(select, "change", () => {
      syncRenderingForm();
      if (
        canApplyRenderingLive(
          backendSetting.select.value as BackendPreference,
          backendKind,
        )
      ) {
        const next = selectedQuality();
        if (JSON.stringify(next) === JSON.stringify(requestedRendering)) return;
        requestedRendering = next;
        const version = ++statusVersion;
        setStatus("Applying quality settings…");
        let result: void | Promise<void>;
        try {
          result = onApplyQuality(next);
        } catch {
          if (version === statusVersion) {
            restoreAppliedQuality();
            setStatus("Could not apply quality settings", true);
          }
          return;
        }
        void Promise.resolve(result).then(
          () => {
            appliedRendering = next;
            if (version !== statusVersion) return;
            setStatus("Quality settings applied");
          },
          () => {
            if (version !== statusVersion) return;
            restoreAppliedQuality();
            setStatus("Could not apply quality settings", true);
          },
        );
      }
    });
  setStatus(
    qualityLive
      ? "Quality changes apply immediately"
      : "Quality changes require a WebGPU renderer",
  );
  syncRenderingForm();
  lifecycle.listen(advancedPanel, "submit", (event) => {
    event.preventDefault();
    if (applyingBackend) return;
    const next = selectedRendering();
    if (next.backend === appliedRendering.backend) return;
    const version = ++statusVersion;
    applyingBackend = true;
    backendApply.disabled = true;
    setStatus("Reloading viewer…");
    let result: void | Promise<void>;
    try {
      result = onApplyBackend(next);
    } catch {
      if (version === statusVersion) {
        applyingBackend = false;
        syncRenderingForm();
        setStatus("Could not reload viewer", true);
      }
      return;
    }
    void Promise.resolve(result).then(
      () => {
        if (version !== statusVersion) return;
        appliedRendering = next;
        applyingBackend = false;
        syncRenderingForm();
        setStatus("Viewer reload requested");
      },
      () => {
        if (version !== statusVersion) return;
        applyingBackend = false;
        syncRenderingForm();
        setStatus("Could not reload viewer", true);
      },
    );
  });
  return {
    advancedButton,
    advancedPanel,
    toggle(): void {
      setViewerUiElementHidden(advancedPanel, !advancedPanel.hidden);
      advancedButton.setAttribute(
        "aria-expanded",
        String(!advancedPanel.hidden),
      );
      if (!advancedPanel.hidden && qualityLive && !qualityWarmStarted) {
        qualityWarmStarted = true;
        let result: void | Promise<void>;
        try {
          result = onPrepareQuality();
        } catch {
          if (statusVersion === 0)
            setStatus(
              "Live quality preview unavailable; changes still apply",
              true,
            );
          return;
        }
        void Promise.resolve(result).catch(() => {
          if (statusVersion === 0)
            setStatus(
              "Live quality preview unavailable; changes still apply",
              true,
            );
        });
      }
    },
  };
};
