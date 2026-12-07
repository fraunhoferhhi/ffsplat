import { describe, expect, it, vi } from "vitest";
import { clampBackgroundColor, toClearColor } from "../src/background-color.js";
import { CONTAINER_EXPLORER_STYLE } from "../src/container-explorer-style.js";

describe("background color", () => {
  it("passes through in-range colors untouched", () => {
    expect(clampBackgroundColor([0, 0.5, 1])).toEqual([0, 0.5, 1]);
    expect(toClearColor([0.25, 0.5, 0.75])).toEqual([0.25, 0.5, 0.75, 1]);
  });

  // The defect this guards: a 0-255 background survives an rgba8unorm
  // accumulation target (which clamps) but saturates an rgba16float one,
  // because the premultiplied blend keeps multiplying the oversized value
  // through the (1 - a) * dst term. The two formats must agree.
  it("clamps a 0-255 white to display white and says so", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    expect(toClearColor([255, 255, 255])).toEqual([1, 1, 1, 1]);
    expect(warn).toHaveBeenCalledOnce();
    expect(String(warn.mock.calls[0][0])).toContain("0 to 255");
    warn.mockRestore();
  });

  it("clamps negatives and replaces non-finite components", () => {
    const warn = vi.spyOn(console, "warn").mockImplementation(() => undefined);
    expect(clampBackgroundColor([-1, Number.NaN, 2])).toEqual([0, 0, 1]);
    warn.mockRestore();
  });

  it("treats missing components as black", () => {
    expect(clampBackgroundColor([0.5])).toEqual([0.5, 0, 0]);
  });
});

describe("container explorer stylesheet", () => {
  // The standalone page styles every canvas `position:fixed;inset:0`, which
  // turned each plane preview into a full-window layer. The wall must undo it.
  it("resets host-page canvas positioning inside the plane wall", () => {
    const rule = CONTAINER_EXPLORER_STYLE.split("\n").find((line) =>
      line.startsWith(".ffsplat-explorer-wall canvas{"),
    );
    expect(rule).toBeDefined();
    expect(rule).toContain("position:static");
    expect(rule).toContain("inset:auto");
  });
});
