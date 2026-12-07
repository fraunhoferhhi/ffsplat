import type { BackendKind } from "./backend-contracts.js";
import type {
  AttributeKey,
  ViewerBranding,
  ViewerControls,
  ViewerFeatures,
  ViewerSceneOption,
  ViewerUiConfig,
} from "./viewer-contracts.js";
import {
  type BackendPreference,
  type RenderingSelection,
  type ResolvedRenderingSettings,
} from "./viewer-rendering-settings.js";
import { ViewerLifecycle } from "./viewer-lifecycle.js";
import { createAttributeControls } from "./viewer-ui-attributes.js";
import {
  createExplorerButton,
  createIconButton,
  HIDE_UI_ICON,
  SHOW_UI_ICON,
} from "./viewer-ui-icons.js";
import { createPlaybackControls } from "./viewer-ui-playback.js";
import { createBrandingElement } from "./viewer-branding.js";
import { createRenderingSettingsControls } from "./viewer-ui-settings.js";
import { createSceneControls } from "./viewer-ui-scenes.js";
import { VIEWER_UI_STYLE } from "./viewer-ui-style.js";
import { createStatusControls } from "./viewer-ui-status.js";
import {
  createChromeVisibility,
  type ChromeVisibility,
} from "./viewer-chrome-visibility.js";
import {
  createViewerUiRegions,
  resolveViewerUiAvailability,
  setViewerUiElementHidden,
  tagViewerUiElement,
  type ViewerUiRegionController,
  type ViewerUiRegionElements,
} from "./viewer-ui-regions.js";

export interface ViewerUiOptions {
  readonly canvasElement: HTMLElement;
  readonly lifecycle: ViewerLifecycle;
  readonly features: Required<ViewerFeatures>;
  readonly backendKind: BackendKind;
  readonly backendPreference: BackendPreference;
  readonly webGpuAvailable: boolean;
  readonly rendering: ResolvedRenderingSettings;
  readonly scenes: readonly ViewerSceneOption[] | null;
  readonly branding?: ViewerBranding;
  readonly ui?: ViewerUiConfig;
  readonly flyKeys: Set<string>;
  readonly onSelectScene: (index: number) => void;
  readonly onSelectSize?: (sizeKey: string) => void;
  readonly onToggleTour: () => void;
  readonly onToggleShowcase: () => void;
  readonly onResetCamera: () => void;
  readonly onToggleExplorer: () => void;
  readonly onToggleAttribute: (key: AttributeKey) => void;
  readonly onToggleAllAttributes: () => void;
  readonly onFullscreenChange: () => void;
  readonly onApplyBackend: (
    settings: RenderingSelection,
  ) => void | Promise<void>;
  readonly onPrepareQuality: () => void | Promise<void>;
  readonly onApplyQuality: (
    settings: RenderingSelection,
  ) => void | Promise<void>;
}

export interface ViewerUiOwner {
  readonly controls: ViewerControls;
  readonly ui: ViewerUiRegionController;
  markFrame(time: number): void;
  destroy(): void;
}

export const createViewerUi = (options: ViewerUiOptions): ViewerUiOwner => {
  const { lifecycle, features, scenes } = options;
  const brandingElement = createBrandingElement(options.branding);
  const root =
    (document.getElementById(
      "ffsplat-scene-chrome",
    ) as HTMLDivElement | null) ?? document.createElement("div");
  if (!root.isConnected) {
    const parent = options.canvasElement.parentElement ?? document.body;
    parent.insertBefore(root, options.canvasElement);
  }
  root.className = "ffsplat-chrome";
  root.hidden = false;
  const style = document.createElement("style");
  style.textContent = VIEWER_UI_STYLE;
  const overlayEnabled =
    features.controls ||
    features.attributeToggles ||
    features.explorer ||
    brandingElement !== null;
  if (overlayEnabled) document.head.appendChild(style);

  const scene = createSceneControls({
    lifecycle,
    scenes,
    onSelectScene: options.onSelectScene,
    onSelectSize: options.onSelectSize,
  });
  const playback = createPlaybackControls({
    showcaseEnabled: features.showcase,
  });
  let sceneChromeVisibility: ChromeVisibility | null = null;
  let hideUiButton: HTMLButtonElement | null = null;
  const fullscreenButton = document.createElement("button");
  fullscreenButton.type = "button";
  fullscreenButton.className = "icon-button";
  if (features.controls) {
    const createdHideUiButton = createIconButton(
      "Hide interface",
      "Hide interface",
      HIDE_UI_ICON,
    );
    hideUiButton = createdHideUiButton;
    createdHideUiButton.setAttribute("aria-pressed", "false");
    const syncHideUiButton = (hidden: boolean): void => {
      const label = hidden ? "Show interface" : "Hide interface";
      createdHideUiButton.setAttribute("aria-label", label);
      createdHideUiButton.title = label;
      createdHideUiButton.setAttribute("aria-pressed", String(hidden));
      createdHideUiButton.innerHTML = `${
        hidden ? SHOW_UI_ICON : HIDE_UI_ICON
      }<span class="ffsplat-action-label">${
        hidden ? "Show UI" : "Hide UI"
      }</span>`;
    };
    // The factory paints a bare icon; the caption only ever arrived through
    // `onHiddenChange`, so the resting button shipped without one.
    syncHideUiButton(false);
    sceneChromeVisibility = createChromeVisibility({
      lifecycle,
      chromeRoot: root,
      actionBar: scene.actions,
      onHiddenChange: syncHideUiButton,
    });
    lifecycle.listen(
      createdHideUiButton,
      "click",
      () => sceneChromeVisibility?.toggle(),
    );
  }
  const attributes = createAttributeControls({
    enabled: features.attributeToggles,
    lifecycle,
    onToggleAttribute: options.onToggleAttribute,
    onToggleAllAttributes: options.onToggleAllAttributes,
  });
  const explorerButton = createExplorerButton(!features.explorer);
  const settings = createRenderingSettingsControls({
    backendKind: options.backendKind,
    backendPreference: options.backendPreference,
    enabled: features.controls,
    lifecycle,
    onApplyBackend: options.onApplyBackend,
    onApplyQuality: options.onApplyQuality,
    onPrepareQuality: options.onPrepareQuality,
    rendering: options.rendering,
    webGpuAvailable: options.webGpuAvailable,
  });
  const status = createStatusControls({
    enabled: features.controls,
    lifecycle,
    backendKind: options.backendKind,
  });

  const identityBar = document.createElement("div");
  identityBar.className = "ffsplat-identity-bar";
  const identitySeparator = document.createElement("span");
  identitySeparator.className = "ffsplat-identity-separator";
  identitySeparator.setAttribute("aria-hidden", "true");
  identitySeparator.textContent = "│";
  if (brandingElement) identityBar.append(brandingElement, identitySeparator);
  identityBar.appendChild(scene.container);

  const actionBar = scene.actions;
  actionBar.className = "ffsplat-action-bar";
  playback.showcaseButton.innerHTML +=
    '<span class="ffsplat-action-label">Play all</span>';
  explorerButton.innerHTML +=
    '<span class="ffsplat-action-label">Explore</span>';
  fullscreenButton.innerHTML =
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 4H4v5M15 4h5v5M9 20H4v-5M15 20h5v-5"/></svg><span class="ffsplat-action-label">Fullscreen</span>';
  actionBar.append(
    playback.showcaseButton,
    playback.showcaseProgressTrack,
    playback.playButton,
    explorerButton,
    ...(hideUiButton ? [hideUiButton] : []),
    fullscreenButton,
  );

  const statCard = document.createElement("div");
  statCard.className = "ffsplat-stat-card";
  statCard.appendChild(status.container);
  if (options.backendKind === "webgl2" && features.controls) {
    const note = document.createElement("div");
    note.className = "ffsplat-backend-note";
    note.textContent =
      "Rendering with WebGL2 — use a browser with WebGPU for a better experience.";
    statCard.appendChild(note);
  }

  const breakdownCard = document.createElement("div");
  breakdownCard.className = "ffsplat-breakdown-card";
  const breakdownHead = document.createElement("div");
  breakdownHead.className = "ffsplat-breakdown-head";
  breakdownHead.append("Attribute breakdown", attributes.attributesButton);
  breakdownCard.append(breakdownHead, attributes.attributesPanel);

  const compressionCard = document.createElement("div");
  compressionCard.className = "ffsplat-compression-card";
  if (scene.sizeRow) {
    scene.sizeRow.querySelector(".ffsplat-size-label")!.textContent =
      "Compression level";
    scene.sizeRow.setAttribute("aria-label", "Compression level");
    compressionCard.appendChild(scene.sizeRow);
  }

  const explorerDock = document.createElement("div");
  explorerDock.className = "ffsplat-explorer-dock";

  const controlsDock = document.createElement("div");
  controlsDock.className = "ffsplat-controls-dock";
  const cameraGroup = document.createElement("div");
  cameraGroup.className = "ffsplat-advanced-group ffsplat-camera-group";
  const cameraHeading = document.createElement("div");
  cameraHeading.className = "ffsplat-advanced-group-heading";
  cameraHeading.textContent = "Camera";
  cameraGroup.append(cameraHeading, playback.resetButton);
  settings.advancedPanel.append(cameraGroup);
  controlsDock.append(settings.advancedPanel, settings.advancedButton);

  const controls: ViewerControls = {
    datasetButtons: scene.datasetButtons,
    sceneButtons: scene.sceneButtons,
    sceneTriggerLabel: scenes ? scene.sceneTriggerLabel : null,
    datasetTriggerLabel: scenes ? scene.datasetTriggerLabel : null,
    sizeSlider: scene.sizeSlider,
    sizeTicks: scene.sizeTicks,
    setActiveSize: scene.setActiveSize,
    playButton: features.controls ? playback.playButton : null,
    showcaseButton:
      features.controls && features.showcase ? playback.showcaseButton : null,
    showcaseProgressTrack:
      features.controls && features.showcase
        ? playback.showcaseProgressTrack
        : null,
    showcaseProgressBar:
      features.controls && features.showcase
        ? playback.showcaseProgressBar
        : null,
    resetButton: features.controls ? playback.resetButton : null,
    fullscreenButton: features.controls ? fullscreenButton : null,
    attributesButton: features.attributeToggles
      ? attributes.attributesButton
      : null,
    attributesPanel: features.attributeToggles
      ? attributes.attributesPanel
      : null,
    explorerButton: features.explorer ? explorerButton : null,
    advancedButton: features.controls ? settings.advancedButton : null,
    advancedPanel: features.controls ? settings.advancedPanel : null,
    attributesActionButton: features.attributeToggles
      ? attributes.attributesActionButton
      : null,
    attributeToggles: attributes.attributeToggles,
    attributeSizes: attributes.attributeSizes,
    attributeProgressBars: attributes.attributeProgressBars,
    attributeTotal: features.attributeToggles
      ? attributes.attributeTotal
      : null,
    splatCount: features.controls ? status.splatCount : null,
    containerSize: features.controls ? status.containerSize : null,
    bitsPerSplat: features.controls ? status.bitsPerSplat : null,
    fps: features.controls ? status.fps : null,
    backendChip: features.controls ? status.backendChip : null,
    flyKeys: options.flyKeys,
    explorerDock,
    root,
  };

  lifecycle.listen(playback.playButton, "click", options.onToggleTour);
  lifecycle.listen(playback.showcaseButton, "click", options.onToggleShowcase);
  lifecycle.listen(playback.resetButton, "click", options.onResetCamera);
  lifecycle.listen(fullscreenButton, "click", () => {
    if (document.fullscreenElement) void document.exitFullscreen();
    else void document.documentElement.requestFullscreen();
  });
  lifecycle.listen(attributes.attributesButton, "click", () => {
    const expanded = attributes.toggle();
    setViewerUiElementHidden(attributes.attributesPanel, !expanded);
    attributes.attributesButton.setAttribute("aria-expanded", String(expanded));
  });
  lifecycle.listen(explorerButton, "click", options.onToggleExplorer);
  lifecycle.listen(settings.advancedButton, "click", () => settings.toggle());
  lifecycle.listen(document, "fullscreenchange", options.onFullscreenChange);
  const regionElements: ViewerUiRegionElements = {
    identity: brandingElement
      ? [
          tagViewerUiElement(brandingElement, "identity"),
          tagViewerUiElement(identitySeparator, "identity"),
        ]
      : [],
    scenes: [
      tagViewerUiElement(scene.container, "scenes"),
      tagViewerUiElement(scene.sceneRows, "scenes"),
      tagViewerUiElement(scene.sceneMenu, "scenes"),
      tagViewerUiElement(scene.datasetMenu, "scenes"),
      tagViewerUiElement(scene.sceneTriggerLabel, "scenes"),
      tagViewerUiElement(scene.datasetTriggerLabel, "scenes"),
      ...scene.datasetButtons.map((button) =>
        tagViewerUiElement(button, "scenes"),
      ),
      ...scene.sceneButtons.map((button) =>
        tagViewerUiElement(button, "scenes"),
      ),
    ],
    compression: scene.sizeRow
      ? [
          tagViewerUiElement(scene.sizeRow, "compression"),
          ...(scene.sizeSlider
            ? [tagViewerUiElement(scene.sizeSlider, "compression")]
            : []),
          ...scene.sizeTicks.map((tick) =>
            tagViewerUiElement(tick, "compression"),
          ),
        ]
      : [],
    breakdown: [
      tagViewerUiElement(breakdownHead, "breakdown"),
      tagViewerUiElement(attributes.attributesButton, "breakdown"),
      tagViewerUiElement(attributes.attributesPanel, "breakdown"),
      tagViewerUiElement(attributes.attributeTotal, "breakdown"),
    ],
    explorer: [
      tagViewerUiElement(explorerButton, "explorer"),
      tagViewerUiElement(explorerDock, "explorer"),
    ],
    settings: [
      tagViewerUiElement(settings.advancedButton, "settings"),
      tagViewerUiElement(settings.advancedPanel, "settings"),
      tagViewerUiElement(playback.resetButton, "settings"),
    ],
    stats: [
      tagViewerUiElement(status.container, "stats"),
      tagViewerUiElement(status.splatCount, "stats"),
      tagViewerUiElement(status.containerSize, "stats"),
      tagViewerUiElement(status.bitsPerSplat, "stats"),
      tagViewerUiElement(status.fps, "stats"),
      tagViewerUiElement(status.backendChip, "stats"),
      ...[...statCard.children]
        .filter((element) => element.classList.contains("ffsplat-backend-note"))
        .map((element) => tagViewerUiElement(element as HTMLElement, "stats")),
    ],
    playback: [
      tagViewerUiElement(playback.playButton, "playback"),
      tagViewerUiElement(playback.showcaseButton, "playback"),
      tagViewerUiElement(playback.showcaseProgressTrack, "playback"),
    ],
    viewport: [
      tagViewerUiElement(fullscreenButton, "viewport"),
      ...(hideUiButton ? [tagViewerUiElement(hideUiButton, "viewport")] : []),
    ],
  };
  setViewerUiElementHidden(playback.playButton, !features.controls);
  setViewerUiElementHidden(
    playback.showcaseButton,
    !features.showcase || !features.controls || !scenes || scenes.length < 2,
  );
  setViewerUiElementHidden(
    playback.showcaseProgressTrack,
    !features.showcase || !features.controls || !scenes || scenes.length < 2,
  );
  setViewerUiElementHidden(playback.resetButton, !features.controls);
  setViewerUiElementHidden(fullscreenButton, !features.controls);
  for (const sceneButton of [...scene.datasetButtons, ...scene.sceneButtons])
    setViewerUiElementHidden(sceneButton, !features.controls);
  const ui = createViewerUiRegions({
    available: resolveViewerUiAvailability({
      features,
      hasBranding: brandingElement !== null,
      sceneCount: scenes?.length ?? 0,
      sizeCount: scene.sizeTicks.length,
    }),
    elements: regionElements,
    initial: options.ui,
  });
  root.append(
    identityBar,
    actionBar,
    statCard,
    explorerDock,
    breakdownCard,
    compressionCard,
    controlsDock,
  );

  return {
    controls,
    ui,
    markFrame: (time) => status.fpsCounter.markFrame(time),
    destroy(): void {
      status.fpsCounter.destroy();
      sceneChromeVisibility?.destroy();
      root.remove();
      style.remove();
    },
  };
};
