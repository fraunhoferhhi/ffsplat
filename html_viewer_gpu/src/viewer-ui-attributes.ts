import type { AttributeKey, AttributePanelKey } from "./viewer-contracts.js";
import { ViewerLifecycle } from "./viewer-lifecycle.js";
import { ATTRIBUTE_ROWS } from "./viewer-attributes.js";
import { createAttributePanelState } from "./viewer-controls.js";
import { createIconButton } from "./viewer-ui-icons.js";

export interface AttributeControls {
  readonly attributesButton: HTMLButtonElement;
  readonly attributesPanel: HTMLDivElement;
  readonly attributesActionButton: HTMLButtonElement;
  readonly attributeTotal: HTMLSpanElement;
  readonly attributeToggles: Partial<Record<AttributeKey, HTMLButtonElement>>;
  readonly attributeSizes: Partial<Record<AttributePanelKey, HTMLSpanElement>>;
  readonly attributeProgressBars: Partial<
    Record<AttributePanelKey, HTMLDivElement>
  >;
  toggle(): boolean;
}

export const createAttributeControls = ({
  enabled,
  lifecycle,
  onToggleAllAttributes,
  onToggleAttribute,
}: {
  readonly enabled: boolean;
  readonly lifecycle: ViewerLifecycle;
  readonly onToggleAttribute: (key: AttributeKey) => void;
  readonly onToggleAllAttributes: () => void;
}): AttributeControls => {
  const attributesButton = createIconButton(
    "Splat attributes",
    "Splat attributes",
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h10M18 7h2M4 17h2M10 17h10M14 4v6M7 14v6"/></svg>',
  );
  const attributePanelState = createAttributePanelState();
  attributesButton.setAttribute(
    "aria-expanded",
    String(attributePanelState.expanded),
  );
  attributesButton.hidden = !enabled;
  const attributesPanel = document.createElement("div");
  attributesPanel.className = "ffsplat-attributes";
  attributesPanel.hidden = !enabled || !attributePanelState.expanded;
  const attributeToggles: Partial<Record<AttributeKey, HTMLButtonElement>> = {};
  const attributeSizes: Partial<Record<AttributePanelKey, HTMLSpanElement>> =
    {};
  const attributeProgressBars: Partial<
    Record<AttributePanelKey, HTMLDivElement>
  > = {};
  const attributesActionButton = document.createElement("button");
  attributesActionButton.type = "button";
  attributesActionButton.className = "ffsplat-attributes-action";
  attributesActionButton.textContent = "Hide attributes";
  lifecycle.listen(attributesActionButton, "click", onToggleAllAttributes);
  for (const { key, label } of ATTRIBUTE_ROWS) {
    const row = document.createElement("div");
    row.className = "ffsplat-attribute-row";
    const text = document.createElement("label");
    text.append(label);
    const size = document.createElement("span");
    size.className = "ffsplat-attribute-size";
    text.append(size);
    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.setAttribute("role", "switch");
    toggle.setAttribute("aria-label", label);
    toggle.dataset.label = label;
    if (key === "positionCoarse") {
      toggle.disabled = true;
      toggle.classList.add("is-active", "is-fixed");
      toggle.setAttribute("aria-checked", "true");
      toggle.setAttribute("aria-label", `${label}, always on`);
      toggle.title = "Always on";
    } else {
      attributeToggles[key] = toggle;
      lifecycle.listen(toggle, "click", () => onToggleAttribute(key));
    }
    const progressTrack = document.createElement("div");
    progressTrack.className = "ffsplat-progress-track is-idle";
    const progressBar = document.createElement("div");
    progressBar.className = "ffsplat-progress-bar";
    progressTrack.append(progressBar);
    attributeSizes[key] = size;
    attributeProgressBars[key] = progressBar;
    row.append(text, toggle, progressTrack);
    attributesPanel.append(row);
  }
  const totalRow = document.createElement("div");
  totalRow.className = "ffsplat-breakdown-total";
  const attributeTotal = document.createElement("span");
  totalRow.append("Total", attributeTotal);
  attributesPanel.append(totalRow, attributesActionButton);
  return {
    attributesButton,
    attributesPanel,
    attributesActionButton,
    attributeTotal,
    attributeToggles,
    attributeSizes,
    attributeProgressBars,
    toggle: () => attributePanelState.toggle(),
  };
};
