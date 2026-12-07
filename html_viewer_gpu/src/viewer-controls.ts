import type {
  AttributeKey,
  AttributePanelKey,
  AttributeReadiness,
  AttributeState,
  ViewerControls,
} from "./viewer-contracts.js";
import type { ProgressiveSceneProgress } from "./progressive-scene-loader.js";
import type { SceneManifestV1 } from "./scene-manifest.js";
import { PAUSE_ICON, PLAY_ICON } from "./viewer-ui-icons.js";
import { ATTRIBUTE_ROWS } from "./viewer-attributes.js";
import { syncSceneButtonElements } from "./viewer-ui-scenes.js";
import { setViewerUiElementHidden } from "./viewer-ui-regions.js";

export const createAttributePanelState = () => {
  let expanded = true;
  return {
    get expanded(): boolean {
      return expanded;
    },
    toggle(): boolean {
      expanded = !expanded;
      return expanded;
    },
  };
};

export const syncSceneControls = (
  controls: ViewerControls,
  currentSceneIndex: number | null,
): void => {
  syncSceneButtonElements(
    controls.datasetButtons,
    controls.sceneButtons,
    currentSceneIndex,
    controls.sceneTriggerLabel,
    controls.datasetTriggerLabel,
  );
};

export const syncPlaybackControls = (
  controls: ViewerControls,
  {
    enabled,
    tourAvailable,
    tourPlaying,
    showcaseAvailable,
    showcasePlaying,
  }: {
    readonly enabled: boolean;
    readonly tourAvailable: boolean;
    readonly tourPlaying: boolean;
    readonly showcaseAvailable: boolean;
    readonly showcasePlaying: boolean;
  },
): void => {
  if (controls.playButton) {
    setViewerUiElementHidden(controls.playButton, !enabled || !tourAvailable);
    const playLabel = tourPlaying ? "Pause camera" : "Animate camera";
    controls.playButton.setAttribute("aria-label", playLabel);
    controls.playButton.title = playLabel;
    controls.playButton.innerHTML = `${
      tourPlaying ? PAUSE_ICON : PLAY_ICON
    }<span class="ffsplat-action-label">${
      tourPlaying ? "Pause" : "Animate"
    }</span>`;
    controls.playButton.setAttribute("aria-pressed", String(tourPlaying));
  }
  // A transport icon on the scene selector, so it cannot be confused with the
  // camera-path button the way two adjacent "Play …" labels were.
  const showcaseLabel = showcasePlaying
    ? "Pause all scenes"
    : "Play all scenes";
  if (controls.showcaseButton) {
    setViewerUiElementHidden(
      controls.showcaseButton,
      !enabled || !showcaseAvailable,
    );
    controls.showcaseButton.setAttribute("aria-label", showcaseLabel);
    controls.showcaseButton.title = showcaseLabel;
    controls.showcaseButton.innerHTML = `${
      showcasePlaying ? PAUSE_ICON : PLAY_ICON
    }<span class="ffsplat-action-label">Play all</span>`;
    controls.showcaseButton.setAttribute(
      "aria-pressed",
      String(showcasePlaying),
    );
  }
  if (controls.showcaseProgressTrack)
    setViewerUiElementHidden(
      controls.showcaseProgressTrack,
      !enabled || !showcaseAvailable || !showcasePlaying,
    );
  const fullscreen = Boolean(document.fullscreenElement);
  if (controls.fullscreenButton) {
    controls.fullscreenButton.setAttribute(
      "aria-label",
      fullscreen ? "Exit fullscreen" : "Fullscreen",
    );
    controls.fullscreenButton.title = fullscreen
      ? "Exit fullscreen"
      : "Fullscreen";
    controls.fullscreenButton.innerHTML = fullscreen
      ? '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 4v5H4M15 4v5h5M9 20v-5H4M15 20v-5h5"/></svg>'
      : '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M9 4H4v5M15 4h5v5M9 20H4v-5M15 20h5v-5"/></svg>';
    const fullscreenLabel = document.createElement("span");
    fullscreenLabel.className = "ffsplat-action-label";
    fullscreenLabel.textContent = fullscreen ? "Exit" : "Fullscreen";
    controls.fullscreenButton.appendChild(fullscreenLabel);
  }
};

export interface ExplorerControlState {
  readonly enabled: boolean;
  readonly expanded: boolean;
  readonly busy?: boolean;
  readonly error?: boolean;
}

export const syncExplorerControl = (
  controls: Pick<ViewerControls, "explorerButton">,
  { enabled, expanded, busy = false, error = false }: ExplorerControlState,
): void => {
  const button = controls.explorerButton;
  if (!button) return;
  setViewerUiElementHidden(button, !enabled);
  button.setAttribute("aria-expanded", String(expanded));
  button.classList.toggle("is-active", expanded);
  button.classList.toggle("is-loading", busy);
  button.classList.toggle("is-error", error);
  if (busy) {
    button.setAttribute("aria-busy", "true");
    button.title = "Loading container explorer";
  } else {
    button.removeAttribute("aria-busy");
    button.title = error ? "Retry container explorer" : "Container explorer";
  }
};

export const syncAttributeControls = (
  controls: ViewerControls,
  state: AttributeState,
  readiness: AttributeReadiness,
  keys: readonly AttributeKey[],
): void => {
  for (const key of keys) {
    const toggle = controls.attributeToggles[key];
    if (!toggle) continue;
    toggle.setAttribute("aria-checked", String(state[key]));
    toggle.classList.toggle("is-active", state[key]);
    toggle.disabled = !readiness[key];
  }
};

export const formatDecimalBytes = (
  bytes: number,
  minimumUnit: "auto" | "MB" = "auto",
): string => {
  if (minimumUnit === "MB") return `${(bytes / 1_000_000).toFixed(1)} MB`;
  if (bytes < 1_000) return `${bytes} Bytes`;
  if (bytes < 1_000_000) return `${(bytes / 1_000).toFixed(1)} kB`;
  return `${(bytes / 1_000_000).toFixed(1)} MB`;
};

export const attributeBytesFromManifest = (
  manifest: SceneManifestV1,
): Record<AttributePanelKey, number> =>
  Object.fromEntries(
    ATTRIBUTE_ROWS.map(({ key, planes }) => [
      key,
      planes.reduce((total, plane) => total + manifest.planes[plane].bytes, 0),
    ]),
  ) as Record<AttributePanelKey, number>;

export const syncProgressControls = (
  controls: ViewerControls,
  progress: ProgressiveSceneProgress,
): void => {
  if (progress.stage === "bootstrap")
    for (const bar of Object.values(controls.attributeProgressBars))
      delete bar.dataset.receivedBytes;
  const bytesByKey = attributeBytesFromManifest(progress.manifest);
  if (controls.attributeTotal)
    controls.attributeTotal.textContent = formatDecimalBytes(
      Object.values(bytesByKey).reduce((total, bytes) => total + bytes, 0),
    );
  const largestBytes = Math.max(...Object.values(bytesByKey));
  const stageIndex = ATTRIBUTE_ROWS.findIndex(
    (row) => row.stage === progress.stage,
  );
  for (const [index, { key, planes }] of ATTRIBUTE_ROWS.entries()) {
    const size = controls.attributeSizes[key];
    if (!size) continue;
    const bytes = bytesByKey[key];
    const currentReceived = planes.reduce(
      (total, name) => total + (progress.receivedBytesByAsset[name] ?? 0),
      0,
    );
    const active = planes.some((name) => progress.assetNames.includes(name));
    const bar = controls.attributeProgressBars[key];
    if (!bar) continue;
    const previousReceived = Number(bar.dataset.receivedBytes ?? 0);
    const received = Math.max(
      previousReceived,
      active ? currentReceived : index < stageIndex ? bytes : 0,
    );
    bar.dataset.receivedBytes = String(received);
    const complete = received >= bytes;
    size.textContent =
      active && !complete
        ? `${formatDecimalBytes(received)} / ${formatDecimalBytes(bytes)}`
        : formatDecimalBytes(bytes);
    const track = bar.parentElement!;
    track.classList.remove("is-idle");
    track.style.width = `${(bytes / largestBytes) * 100}%`;
    bar.style.width = `${Math.round((received / bytes) * 100)}%`;
  }
};
