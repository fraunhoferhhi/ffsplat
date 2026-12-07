import type { Locator, Page } from "@playwright/test";

import { expect } from "./fixtures.js";

type PageViewer = {
  readonly backendKind: string;
  readonly debug: {
    readScenePixels(): Promise<{
      readonly width: number;
      readonly height: number;
      readonly nonBlackPixels: number;
    }>;
  };
  getFrameCount(): number;
  requestRender(): void;
  waitForFrame(): Promise<number>;
};

type Picker = "dataset" | "scene";

// Scene pills carry `data-dataset-key` as well, so a `has:` on that attribute
// matches both menus. Address each by the row class its panel wraps instead.
const pickerMenu = (page: Page, picker: Picker): Locator =>
  page.locator("details.ffsplat-menu", {
    has: page.locator(
      picker === "scene" ? ".ffsplat-scene-scenes" : ".ffsplat-scene-datasets",
    ),
  });

export const openPicker = async (page: Page, picker: Picker): Promise<void> => {
  const menu = pickerMenu(page, picker);
  await menu.locator("summary").click();
  await expect(menu).toHaveAttribute("open", "");
};

export const closePicker = async (
  page: Page,
  picker: Picker,
): Promise<void> => {
  const menu = pickerMenu(page, picker);
  await menu.locator("summary").click();
  await expect(menu).not.toHaveAttribute("open", "");
};

// Fully loaded means every attribute row has activated: all seven switches
// report aria-checked. The transfer progress bar is unsuitable —
// it shows the active stage's progress and reads 100% between stages.
export const waitForLoaded = async (page: Page) => {
  await expect
    .poll(
      () =>
        page.evaluate(() => {
          const pageViewers =
            (window as Window & { ffsplatViewers?: PageViewer[] })
              .ffsplatViewers ?? [];
          try {
            if (pageViewers.length !== 1) return false;
            if (!pageViewers.every((viewer) => viewer.getFrameCount() > 0))
              return false;
            const switches = [...document.querySelectorAll('[role="switch"]')];
            return (
              switches.length === 7 &&
              switches.every(
                (element) => element.getAttribute("aria-checked") === "true",
              )
            );
          } catch {
            return false;
          }
        }),
      { timeout: 20_000 },
    )
    .toBe(true);
};

export const expectBackend = async (page: Page, backend: string) => {
  await expect
    .poll(() =>
      page.evaluate(() => {
        try {
          return (
            (
              window as Window & { ffsplatViewers?: PageViewer[] }
            ).ffsplatViewers?.map((viewer) => viewer.backendKind) ?? []
          );
        } catch {
          return [];
        }
      }),
    )
    .toEqual([backend]);
};

export const readScenePixels = (page: Page) =>
  page.evaluate(async () => {
    const viewer = (window as Window & { ffsplatViewers: PageViewer[] })
      .ffsplatViewers[0];
    return await viewer.debug.readScenePixels();
  });
