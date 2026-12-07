import type { ViewerSceneOption } from "./viewer-contracts.js";
import { ViewerLifecycle } from "./viewer-lifecycle.js";
import {
  defaultSceneIndex,
  defaultSizeIndex,
  detectSceneSizeAxis,
  stripSizePrefix,
  type SceneSizeAxis,
} from "./viewer-scene-size.js";
import { setViewerUiElementHidden } from "./viewer-ui-regions.js";

export const PAPER_DATASET_ORDER = [
  "TanksAndTemples",
  "MipNeRF360",
  "DeepBlending",
  "SyntheticNeRF",
] as const;

export const DATASET_LABELS: Readonly<Record<string, string>> = {
  TanksAndTemples: "Tanks and Temples",
  MipNeRF360: "Mip-NeRF 360",
  DeepBlending: "Deep Blending",
  SyntheticNeRF: "Synthetic NeRF",
  __ungrouped__: "Scenes",
};

export interface GroupedSceneOption {
  readonly index: number;
  readonly label: string;
  readonly indexBySize?: Readonly<Record<string, number>>;
}

export interface SceneGroup {
  readonly datasetKey: string;
  readonly label: string;
  readonly scenes: readonly GroupedSceneOption[];
}

export interface SceneControls {
  readonly container: HTMLDivElement;
  readonly sceneRows: HTMLDivElement;
  readonly sceneMenu: HTMLDetailsElement;
  readonly datasetMenu: HTMLDetailsElement;
  readonly sceneTriggerLabel: HTMLSpanElement;
  readonly datasetTriggerLabel: HTMLSpanElement;
  readonly sizeRow: HTMLDivElement | null;
  readonly datasetButtons: HTMLButtonElement[];
  readonly sceneButtons: HTMLButtonElement[];
  readonly actions: HTMLDivElement;
  readonly sizeSlider: HTMLInputElement | null;
  readonly sizeTicks: readonly HTMLElement[];
  readonly setActiveSize: (sizeKey: string) => void;
}

const sceneOptionLabel = (scene: ViewerSceneOption, index: number): string =>
  scene.name ?? scene.label ?? `Scene ${index + 1}`;

const basename = (label: string): string =>
  label.slice(Math.max(label.lastIndexOf("/"), label.lastIndexOf("\\")) + 1);

export const splitSceneLabel = (
  label: string,
): { readonly datasetKey: string; readonly sceneLabel: string } => {
  const name = basename(stripSizePrefix(label));
  const separator = name.indexOf("-");
  if (separator <= 0 || separator === name.length - 1)
    return { datasetKey: "__ungrouped__", sceneLabel: name };
  return {
    datasetKey: name.slice(0, separator),
    sceneLabel: name.slice(separator + 1),
  };
};

const datasetRank = (datasetKey: string): number => {
  const rank = PAPER_DATASET_ORDER.indexOf(
    datasetKey as (typeof PAPER_DATASET_ORDER)[number],
  );
  return rank === -1 ? PAPER_DATASET_ORDER.length : rank;
};

const compareSceneLabels = (
  left: GroupedSceneOption,
  right: GroupedSceneOption,
): number =>
  left.label.localeCompare(right.label, undefined, {
    sensitivity: "base",
    numeric: true,
  });

/** Group generated labels while retaining the source-array index for switches. */
const groupScenesWithoutSize = (
  scenes: readonly ViewerSceneOption[],
): readonly SceneGroup[] => {
  const grouped = new Map<
    string,
    { readonly label: string; readonly scenes: GroupedSceneOption[] }
  >();
  for (const [index, scene] of scenes.entries()) {
    const { datasetKey, sceneLabel } = splitSceneLabel(
      sceneOptionLabel(scene, index),
    );
    const group = grouped.get(datasetKey);
    if (group) group.scenes.push({ index, label: sceneLabel });
    else
      grouped.set(datasetKey, {
        label: DATASET_LABELS[datasetKey] ?? datasetKey,
        scenes: [{ index, label: sceneLabel }],
      });
  }
  return [...grouped.entries()]
    .sort(
      ([left], [right]) =>
        datasetRank(left) - datasetRank(right) ||
        left.localeCompare(right, undefined, { sensitivity: "base" }),
    )
    .map(([datasetKey, group]) => ({
      datasetKey,
      label: group.label,
      scenes: [...group.scenes].sort(compareSceneLabels),
    }));
};

const groupScenesWithSize = (
  scenes: readonly ViewerSceneOption[],
  axis: SceneSizeAxis,
): readonly SceneGroup[] => {
  const grouped = new Map<
    string,
    {
      readonly label: string;
      readonly scenes: Map<
        string,
        { readonly label: string; readonly indexBySize: Record<string, number> }
      >;
    }
  >();
  for (const [index, scene] of scenes.entries()) {
    const { datasetKey, sceneLabel } = splitSceneLabel(
      sceneOptionLabel(scene, index),
    );
    let group = grouped.get(datasetKey);
    if (!group) {
      group = {
        label: DATASET_LABELS[datasetKey] ?? datasetKey,
        scenes: new Map(),
      };
      grouped.set(datasetKey, group);
    }
    let groupedScene = group.scenes.get(sceneLabel);
    if (!groupedScene) {
      groupedScene = { label: sceneLabel, indexBySize: {} };
      group.scenes.set(sceneLabel, groupedScene);
    }
    groupedScene.indexBySize[axis.keyByIndex[index]] = index;
  }
  const defaultKey = axis.keys[defaultSizeIndex(axis.keys.length)];
  return [...grouped.entries()]
    .sort(
      ([left], [right]) =>
        datasetRank(left) - datasetRank(right) ||
        left.localeCompare(right, undefined, { sensitivity: "base" }),
    )
    .map(([datasetKey, group]) => ({
      datasetKey,
      label: group.label,
      scenes: [...group.scenes.values()]
        .map((scene) => ({
          index:
            scene.indexBySize[defaultKey] ??
            Object.values(scene.indexBySize)[0],
          label: scene.label,
          indexBySize: scene.indexBySize,
        }))
        .sort(compareSceneLabels),
    }));
};

export const groupScenesByDataset = (
  scenes: readonly ViewerSceneOption[],
  axis?: SceneSizeAxis | null,
): readonly SceneGroup[] =>
  axis ? groupScenesWithSize(scenes, axis) : groupScenesWithoutSize(scenes);

export const sceneSizeTickFraction = (index: number, count: number): number =>
  count <= 1 ? 0 : index / (count - 1);

/** Keep page-native dataset and scene pills in lockstep with the runtime index. */
export const syncSceneButtonElements = (
  datasetButtons: readonly HTMLButtonElement[],
  sceneButtons: readonly HTMLButtonElement[],
  currentSceneIndex: number | null,
  sceneTriggerLabel?: HTMLSpanElement | null,
  datasetTriggerLabel?: HTMLSpanElement | null,
): void => {
  const currentScene = sceneButtons.find(
    (button) => Number(button.dataset.sceneIndex) === currentSceneIndex,
  );
  const selectedDataset =
    currentScene?.dataset.datasetKey ?? datasetButtons[0]?.dataset.datasetKey;
  if (sceneTriggerLabel)
    sceneTriggerLabel.textContent = currentScene?.textContent ?? "Scene";
  for (const button of datasetButtons) {
    const selected = button.dataset.datasetKey === selectedDataset;
    button.setAttribute("aria-pressed", String(selected));
    button.classList.toggle("is-active", selected);
    if (selected && datasetTriggerLabel)
      datasetTriggerLabel.textContent = button.textContent ?? "Dataset";
  }
  for (const button of sceneButtons) {
    const visible = button.dataset.datasetKey === selectedDataset;
    const selected = Number(button.dataset.sceneIndex) === currentSceneIndex;
    setViewerUiElementHidden(button, !visible);
    button.tabIndex = visible ? 0 : -1;
    button.setAttribute("aria-hidden", String(!visible));
    button.setAttribute("aria-pressed", String(selected));
    button.classList.toggle("is-active", selected);
  }
};

export const createSceneControls = ({
  lifecycle,
  scenes,
  onSelectScene,
  onSelectSize,
}: {
  readonly lifecycle: ViewerLifecycle;
  readonly scenes: readonly ViewerSceneOption[] | null;
  readonly onSelectScene: (index: number) => void;
  readonly onSelectSize?: (sizeKey: string) => void;
}): SceneControls => {
  const container = document.createElement("div");
  container.className = "ffsplat-scenes";
  const rows = document.createElement("div");
  rows.className = "ffsplat-scene-rows";
  const menu = (
    label: string,
  ): readonly [HTMLDetailsElement, HTMLSpanElement, HTMLDivElement] => {
    const details = document.createElement("details");
    details.className = "ffsplat-menu";
    const summary = document.createElement("summary");
    summary.className = "ffsplat-menu-trigger";
    const triggerLabel = document.createElement("span");
    triggerLabel.textContent = label;
    const caret = document.createElement("span");
    caret.setAttribute("aria-hidden", "true");
    caret.textContent = "⌄";
    summary.append(triggerLabel, caret);
    const panel = document.createElement("div");
    panel.className = "ffsplat-menu-panel";
    details.append(summary, panel);
    return [details, triggerLabel, panel];
  };
  const [sceneMenu, sceneTriggerLabel, scenePanel] = menu("Scene");
  const [datasetMenu, datasetTriggerLabel, datasetPanel] = menu("Dataset");
  const datasetRow = document.createElement("div");
  datasetRow.className = "ffsplat-scene-row ffsplat-scene-datasets";
  datasetRow.setAttribute("role", "group");
  datasetRow.setAttribute("aria-label", "Datasets");
  const datasetLabel = document.createElement("span");
  datasetLabel.className = "ffsplat-scene-row-label";
  datasetLabel.textContent = "Dataset";
  const datasetPills = document.createElement("div");
  datasetPills.className = "ffsplat-scene-pills";
  datasetRow.append(datasetLabel, datasetPills);
  datasetPanel.append(datasetRow);
  const sceneRow = document.createElement("div");
  sceneRow.className = "ffsplat-scene-row ffsplat-scene-scenes";
  sceneRow.setAttribute("role", "group");
  sceneRow.setAttribute("aria-label", "Scenes");
  const sceneLabel = document.createElement("span");
  sceneLabel.className = "ffsplat-scene-row-label";
  sceneLabel.textContent = "Scene";
  const scenePills = document.createElement("div");
  scenePills.className = "ffsplat-scene-pills";
  sceneRow.append(sceneLabel, scenePills);
  scenePanel.append(sceneRow);
  const actions = document.createElement("div");
  actions.className = "ffsplat-scene-actions";
  const sizeAxis = scenes ? detectSceneSizeAxis(scenes) : null;
  const defaultSizeKey = sizeAxis
    ? sizeAxis.keys[defaultSizeIndex(sizeAxis.keys.length)]
    : null;
  let activeSizeKey = defaultSizeKey;
  let sizeRow: HTMLDivElement | null = null;
  let sizeSlider: HTMLInputElement | null = null;
  const sizeTicks: HTMLElement[] = [];
  if (sizeAxis) {
    sizeRow = document.createElement("div");
    sizeRow.className = "ffsplat-scene-row ffsplat-scene-sizes";
    sizeRow.setAttribute("role", "group");
    sizeRow.setAttribute("aria-label", "Scene size");
    const sizeLabel = document.createElement("span");
    sizeLabel.className = "ffsplat-scene-row-label ffsplat-size-label";
    sizeLabel.textContent = "Size";
    sizeSlider = document.createElement("input");
    sizeSlider.type = "range";
    sizeSlider.className = "ffsplat-size-slider";
    sizeSlider.min = "0";
    sizeSlider.max = String(sizeAxis.keys.length - 1);
    sizeSlider.step = "1";
    sizeSlider.value = String(defaultSizeIndex(sizeAxis.keys.length));
    sizeSlider.setAttribute("aria-label", "Scene size");
    sizeSlider.setAttribute(
      "aria-valuetext",
      sizeAxis.keys[defaultSizeIndex(sizeAxis.keys.length)],
    );
    const ticks = document.createElement("div");
    ticks.className = "ffsplat-size-ticks";
    for (const [index, key] of sizeAxis.keys.entries()) {
      const tick = document.createElement("span");
      tick.className = "ffsplat-size-tick";
      tick.textContent = key;
      tick.style.setProperty(
        "--ffsplat-tick-fraction",
        String(sceneSizeTickFraction(index, sizeAxis.keys.length)),
      );
      ticks.appendChild(tick);
      sizeTicks.push(tick);
    }
    sizeRow.append(sizeLabel, sizeSlider, ticks);
  }
  rows.append(sceneMenu, datasetMenu);
  container.append(rows);

  const datasetButtons: HTMLButtonElement[] = [];
  const sceneButtons: HTMLButtonElement[] = [];
  const sceneByButton = new Map<HTMLButtonElement, GroupedSceneOption>();
  const groups = scenes ? groupScenesByDataset(scenes, sizeAxis) : [];
  const setActiveSize = (sizeKey: string): void => {
    if (!sizeAxis || !sizeSlider) return;
    const sizeIndex = sizeAxis.keys.indexOf(sizeKey);
    if (sizeIndex < 0) return;
    activeSizeKey = sizeKey;
    sizeSlider.value = String(sizeIndex);
    sizeSlider.setAttribute("aria-valuetext", sizeKey);
    for (const [index, tick] of sizeTicks.entries())
      tick.classList.toggle("is-active", sizeAxis.keys[index] === sizeKey);
    const selectedDataset =
      datasetButtons.find(
        (button) => button.getAttribute("aria-pressed") === "true",
      )?.dataset.datasetKey ?? datasetButtons[0]?.dataset.datasetKey;
    for (const button of sceneButtons) {
      const scene = sceneByButton.get(button)!;
      const index = scene.indexBySize?.[sizeKey];
      if (index === undefined) {
        delete button.dataset.sceneIndex;
        setViewerUiElementHidden(button, true);
        button.tabIndex = -1;
        button.disabled = true;
        button.setAttribute("aria-hidden", "true");
        button.setAttribute("aria-pressed", "false");
        button.classList.toggle("is-active", false);
      } else {
        button.dataset.sceneIndex = String(index);
        button.disabled = false;
        const visible = button.dataset.datasetKey === selectedDataset;
        setViewerUiElementHidden(button, !visible);
        button.tabIndex = visible ? 0 : -1;
        button.setAttribute("aria-hidden", String(!visible));
      }
    }
  };
  const makeButton = (
    label: string,
    parent: HTMLElement,
  ): HTMLButtonElement => {
    const element = document.createElement("button");
    element.type = "button";
    element.className = "ffsplat-scene-pill";
    element.textContent = label;
    parent.appendChild(element);
    return element;
  };
  for (const group of groups) {
    const datasetButton = makeButton(group.label, datasetPills);
    datasetButton.dataset.datasetKey = group.datasetKey;
    datasetButton.setAttribute("aria-pressed", "false");
    lifecycle.listen(datasetButton, "click", () => {
      const selectedSizeKey = activeSizeKey;
      const index =
        sizeAxis && selectedSizeKey !== null
          ? group.scenes.find(
              (scene) => scene.indexBySize?.[selectedSizeKey] !== undefined,
            )?.indexBySize?.[selectedSizeKey]
          : group.scenes[0]?.index;
      if (index !== undefined) onSelectScene(index);
      datasetMenu.open = false;
    });
    datasetButtons.push(datasetButton);
    for (const scene of group.scenes) {
      const sceneButton = makeButton(scene.label, scenePills);
      sceneButton.dataset.datasetKey = group.datasetKey;
      sceneButton.dataset.sceneIndex = String(scene.index);
      sceneButton.setAttribute("aria-pressed", "false");
      sceneByButton.set(sceneButton, scene);
      lifecycle.listen(sceneButton, "click", () => {
        const index =
          sizeAxis && activeSizeKey !== null
            ? scene.indexBySize?.[activeSizeKey]
            : scene.index;
        if (index !== undefined) onSelectScene(index);
        sceneMenu.open = false;
      });
      sceneButtons.push(sceneButton);
    }
  }
  if (sceneButtons.length > 0) {
    syncSceneButtonElements(
      datasetButtons,
      sceneButtons,
      scenes ? defaultSceneIndex(scenes) : null,
      sceneTriggerLabel,
      datasetTriggerLabel,
    );
    if (defaultSizeKey !== null) setActiveSize(defaultSizeKey);
  }
  if (sizeSlider && sizeAxis) {
    const slider = sizeSlider;
    lifecycle.listen(slider, "input", () => {
      const sizeKey = sizeAxis.keys[Number(slider.value)];
      setActiveSize(sizeKey);
      onSelectSize?.(sizeKey);
    });
  }
  container.hidden = !scenes;
  return {
    container,
    sceneRows: rows,
    sceneMenu,
    datasetMenu,
    sceneTriggerLabel,
    datasetTriggerLabel,
    sizeRow,
    datasetButtons,
    sceneButtons,
    actions,
    sizeSlider,
    sizeTicks,
    setActiveSize,
  };
};
