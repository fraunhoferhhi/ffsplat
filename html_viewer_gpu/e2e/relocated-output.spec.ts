import { cp, rm } from "node:fs/promises";
import { fileURLToPath } from "node:url";

import { expect, test } from "./fixtures.js";
import { readScenePixels, waitForLoaded } from "./helpers.js";

test("extracted output keeps working after the directory is relocated", async ({
  page,
}, testInfo) => {
  test.skip(
    testInfo.project.name !== "webgpu",
    "Relocation is backend-independent; one project suffices.",
  );
  const generated = fileURLToPath(new URL(".generated/", import.meta.url));
  const target = `relocated-${Date.now()}`;
  await cp(`${generated}standalone`, `${generated}${target}`, {
    recursive: true,
  });
  try {
    await page.goto(`/${target}/index.html`);
    await waitForLoaded(page);
    expect((await readScenePixels(page)).nonBlackPixels).toBeGreaterThan(1_000);
  } finally {
    await rm(`${generated}${target}`, { recursive: true, force: true });
  }
});
