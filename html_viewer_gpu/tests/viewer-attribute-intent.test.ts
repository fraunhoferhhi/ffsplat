import { describe, expect, it } from "vitest";

import { ViewerAttributes } from "../src/viewer-attributes.js";

const attributes = (): ViewerAttributes =>
  new ViewerAttributes(
    () => undefined,
    () => undefined,
  );

describe("viewer attribute intent", () => {
  it("honours and supersedes intent recorded before readiness", () => {
    const state = attributes();
    state.setPending(["shAc"]);

    state.set({ shAc: false });
    state.setReady("shAc");
    expect(state.get().shAc).toBe(false);

    state.setPending(["shAc"]);
    state.set({ shAc: false });
    state.set({ shAc: true });
    state.setReady("shAc");
    expect(state.get().shAc).toBe(true);
  });

  it("starts a fresh intent slate for a new scene", () => {
    const state = attributes();
    state.setPending(["shAc"]);
    state.set({ shAc: false });

    state.clearIntent();
    state.setReady("shAc");

    expect(state.get().shAc).toBe(true);
  });
});
