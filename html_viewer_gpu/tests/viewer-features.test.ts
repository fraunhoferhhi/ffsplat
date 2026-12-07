import { describe, expect, it } from "vitest";

import { resolveViewerFeatures } from "../src/viewer-controller.js";
import { readViewerFlags } from "../src/viewer-flags.js";

const resolve = (
  search = "",
  features: {
    readonly controls?: boolean;
    readonly explorer?: boolean;
    readonly showcase?: boolean;
    readonly cameraTour?: boolean;
  } = {},
) =>
  resolveViewerFeatures({
    features,
    params: new URLSearchParams(search),
  });

describe("viewer explorer feature resolution", () => {
  it("defaults on with the controls and off without them", () => {
    expect(resolve().explorer).toBe(true);
    expect(resolve("", { controls: false }).explorer).toBe(false);
  });

  it("honors URL overrides", () => {
    expect(resolve("explorer=1").explorer).toBe(true);
    expect(resolve("explorer=0").explorer).toBe(false);
  });

  it("enables and auto-opens the explorer for explorer=open", () => {
    const search = "explorer=open";
    const features = resolve(search, { explorer: false });
    expect(features.explorer).toBe(true);
    expect(
      readViewerFlags({
        features,
        options: {},
        params: new URLSearchParams(search),
      }).explorerOpen,
    ).toBe(true);
    expect(
      readViewerFlags({
        features: resolve("explorer=1"),
        options: {},
        params: new URLSearchParams("explorer=1"),
      }).explorerOpen,
    ).toBe(false);
    expect(
      readViewerFlags({
        features: resolve("explorer=0"),
        options: {},
        params: new URLSearchParams("explorer=0"),
      }).explorerOpen,
    ).toBe(false);
  });
});

describe("viewer showcase feature resolution", () => {
  it("defaults on and honors the config override", () => {
    expect(resolve().showcase).toBe(true);
    expect(resolve("", { showcase: false }).showcase).toBe(false);
  });
});

describe("viewer camera tour feature resolution", () => {
  it("defaults on and honors the config override", () => {
    expect(resolve().cameraTour).toBe(true);
    expect(resolve("", { cameraTour: false }).cameraTour).toBe(false);
  });
});

describe("WebGL completion diagnostics", () => {
  it("stays off by default and honors the explicit URL switch", () => {
    const features = resolve();
    const flags = (search: string) =>
      readViewerFlags({
        features,
        options: {},
        params: new URLSearchParams(search),
      });

    expect(flags("").webglFinish).toBe(false);
    expect(flags("webglFinish=1").webglFinish).toBe(true);
  });
});
