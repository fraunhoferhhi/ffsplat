import { expect, test } from "./fixtures.js";
import { waitForLoaded } from "./helpers.js";

type UiRegion =
  | "identity"
  | "scenes"
  | "compression"
  | "breakdown"
  | "explorer"
  | "settings"
  | "stats"
  | "playback"
  | "viewport";

type ChromeViewer = {
  readonly controls: {
    readonly explorerButton: HTMLButtonElement | null;
  };
  readonly ui: {
    state(): { readonly visible: readonly UiRegion[] };
    setMode(mode: "standalone"): void;
    setVisibleRegions(regions: Iterable<UiRegion>): void;
  };
};

type ChromeWindow = Window & {
  readonly ffsplatViewers: readonly ChromeViewer[];
};

const pageUrl = (projectName: string): string =>
  `/standalone/index.html${projectName === "webgl2" ? "?backend=webgl2" : ""}`;

test("the viewer chrome keeps its four regression guards", async ({
  page,
}, testInfo) => {
  await page.goto(pageUrl(testInfo.project.name));
  await waitForLoaded(page);

  await test.step("hidden regions stay hidden", async () => {
    // This shipped because a region-card display rule overrode the browser's hidden default.
    await page.evaluate(() => {
      const viewer = (window as ChromeWindow).ffsplatViewers[0];
      viewer.ui.setVisibleRegions(
        viewer.ui.state().visible.filter((region) => region !== "stats"),
      );
    });

    const statsElements = page.locator('[data-ffsplat-region="stats"]');
    expect(await statsElements.count()).toBeGreaterThan(0);
    await expect
      .poll(() =>
        statsElements.evaluateAll((elements) =>
          elements.every(
            (element) => getComputedStyle(element).display === "none",
          ),
        ),
      )
      .toBe(true);

    await page.evaluate(() => {
      (window as ChromeWindow).ffsplatViewers[0].ui.setMode("standalone");
    });
  });

  await test.step("the explorer panel stays mounted in its dock", async () => {
    // This shipped because recomposing the grid moved the explorer dock away from its panel mount point.
    await page.evaluate(() => {
      (
        window as ChromeWindow
      ).ffsplatViewers[0].controls.explorerButton?.click();
    });

    const dock = page.locator(".ffsplat-explorer-dock");
    const panel = dock.locator(":scope > .ffsplat-explorer-hosted");
    await expect(dock).toBeVisible();
    await expect(panel).toHaveCount(1);
    await expect(panel.locator(".ffsplat-explorer-wall")).toBeVisible({
      timeout: 20_000,
    });

    await page.evaluate(() => {
      (
        window as ChromeWindow
      ).ffsplatViewers[0].controls.explorerButton?.click();
    });
    await expect(panel).toBeHidden();
  });

  await test.step("attribute rows keep their byte-share bar inline", async () => {
    // This shipped because an attribute-row grid change let the progress track wrap onto a second row.
    const row = page.locator(".ffsplat-attribute-row").first();
    await expect(row).toBeVisible();
    const bands = await row.evaluate((element) => {
      const label = element.querySelector("label");
      const labelRange = document.createRange();
      labelRange.selectNodeContents(label!);
      const labelBox = labelRange.getBoundingClientRect();
      const toggleBox = element
        .querySelector<HTMLElement>('[role="switch"]')!
        .getBoundingClientRect();
      const trackBox = element
        .querySelector<HTMLElement>(".ffsplat-progress-track")!
        .getBoundingClientRect();
      return [labelBox, toggleBox, trackBox].map(({ bottom, top }) => ({
        bottom,
        top,
      }));
    });
    const sharedTop = Math.max(...bands.map(({ top }) => top));
    const sharedBottom = Math.min(...bands.map(({ bottom }) => bottom));
    expect(sharedBottom).toBeGreaterThan(sharedTop);
  });

  await test.step("default action buttons have visible captions", async () => {
    // This shipped because the icon button's visible caption was only added by a later state-sync call.
    const actionButtons = page.locator(".ffsplat-action-bar button:visible");
    const count = await actionButtons.count();
    expect(count).toBeGreaterThan(0);
    for (let index = 0; index < count; index += 1) {
      const label = actionButtons.nth(index).locator(".ffsplat-action-label");
      await expect(label).toBeVisible();
      await expect(label).toHaveText(/\S+/);
    }
  });
});
