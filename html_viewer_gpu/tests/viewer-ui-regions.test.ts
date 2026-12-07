import { describe, expect, it } from "vitest";

import type {
  ViewerFeatures,
  ViewerUiRegion,
} from "../src/viewer-contracts.js";
import {
  createViewerUiRegions,
  resolveViewerUiAvailability,
  tagViewerUiElement,
  type ViewerUiRegionElements,
} from "../src/viewer-ui-regions.js";

const features = (
  overrides: Partial<Required<ViewerFeatures>> = {},
): Required<ViewerFeatures> => ({
  controls: true,
  hud: false,
  attributeToggles: true,
  showcase: true,
  loadingIndicator: true,
  cameraTour: true,
  explorer: true,
  ...overrides,
});

class FakeElement {
  hidden = false;
  readonly attributes = new Map<string, string>();

  setAttribute(name: string, value: string): void {
    this.attributes.set(name, value);
  }
}

const element = (): FakeElement => new FakeElement();

describe("viewer UI region availability", () => {
  it("derives scene and compression availability from what is rendered", () => {
    const available = resolveViewerUiAvailability({
      features: features(),
      hasBranding: true,
      sceneCount: 1,
      sizeCount: 1,
    });

    expect(available).toEqual([
      "identity",
      "breakdown",
      "explorer",
      "settings",
      "stats",
      "playback",
      "viewport",
    ]);
    expect(
      resolveViewerUiAvailability({
        features: features(),
        hasBranding: true,
        sceneCount: 2,
        sizeCount: 2,
      }),
    ).toContain("compression");
  });

  it("keeps feature-gated regions unavailable", () => {
    expect(
      resolveViewerUiAvailability({
        features: features({ controls: false }),
        hasBranding: false,
        sceneCount: 4,
        sizeCount: 3,
      }),
    ).toEqual(["breakdown", "explorer"]);
  });
});

describe("viewer UI region modes", () => {
  const available: readonly ViewerUiRegion[] = [
    "identity",
    "scenes",
    "compression",
    "breakdown",
    "explorer",
    "settings",
    "stats",
    "playback",
    "viewport",
  ];

  it.each([
    ["standalone", available],
    [
      "free-explore",
      [
        "identity",
        "scenes",
        "compression",
        "breakdown",
        "explorer",
        "settings",
      ],
    ],
    ["tour-step", ["identity"]],
  ] as const)("resolves the %s preset", (mode, expected) => {
    const ui = createViewerUiRegions({
      available,
      initial: { mode },
      elements: {},
    });

    expect(ui.state()).toMatchObject({ mode, available, visible: expected });
  });

  it("treats a configured region list without a mode as custom", () => {
    // `ffsplat html --ui-regions identity,breakdown` writes only a list: an
    // explicit list is the custom mode. Falling back to "standalone" here
    // would show every region and silently discard the configuration.
    const ui = createViewerUiRegions({
      available,
      initial: { regions: ["identity", "breakdown"] },
      elements: {},
    });

    expect(ui.state()).toMatchObject({
      mode: "custom",
      visible: ["identity", "breakdown"],
    });
  });

  it("intersects custom regions with availability and ignores unknown names", () => {
    const ui = createViewerUiRegions({
      available: ["identity", "stats"],
      elements: {},
    });

    expect(
      ui.setVisibleRegions([
        "stats",
        "viewport",
        "identity",
        "not-a-region" as ViewerUiRegion,
      ]),
    ).toMatchObject({ mode: "custom", visible: ["identity", "stats"] });
  });

  it("keeps returned regions in declaration order", () => {
    const ui = createViewerUiRegions({ available, elements: {} });

    expect(
      ui.setVisibleRegions(["viewport", "breakdown", "identity"]),
    ).toMatchObject({
      visible: ["identity", "breakdown", "viewport"],
    });
  });

  it("is present and inert for an empty overlay", () => {
    const ui = createViewerUiRegions({ available: [], elements: {} });

    expect(ui.state()).toEqual({
      mode: "standalone",
      available: [],
      visible: [],
    });
    expect(ui.setMode("free-explore")).toEqual(ui.state());
    expect(ui.setVisibleRegions(["identity"])).toEqual(ui.state());
  });

  it("is idempotent", () => {
    const stats = element();
    const elements: ViewerUiRegionElements = {
      stats: [tagViewerUiElement(stats as unknown as HTMLElement, "stats")],
    };
    const ui = createViewerUiRegions({
      available: ["stats"],
      elements,
    });

    const first = ui.setVisibleRegions(["stats"]);
    const second = ui.setVisibleRegions(["stats"]);
    expect(second).toEqual(first);
    expect(stats.hidden).toBe(false);
  });

  it("toggles the hidden state of every tagged region element", () => {
    const identity = element();
    const stats = element();
    const tagged = [identity, stats];
    const elements: ViewerUiRegionElements = {
      identity: [
        tagViewerUiElement(identity as unknown as HTMLElement, "identity"),
      ],
      stats: [tagViewerUiElement(stats as unknown as HTMLElement, "stats")],
    };
    const ui = createViewerUiRegions({
      available: ["identity", "stats"],
      elements,
    });

    ui.setVisibleRegions([]);
    expect(tagged.every((item) => item.hidden)).toBe(true);
    ui.setVisibleRegions(["stats"]);
    expect(identity.hidden).toBe(true);
    expect(stats.hidden).toBe(false);
    expect(identity.attributes.get("data-ffsplat-region")).toBe("identity");
  });
});
