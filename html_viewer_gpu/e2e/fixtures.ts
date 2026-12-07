import { expect, test as base } from "@playwright/test";

type AllowedError = string | RegExp;

export type PageErrors = {
  /** Permit console/page errors matching these patterns in this test. */
  allow(...patterns: AllowedError[]): void;
};

const matches = (message: string, allowed: AllowedError) =>
  typeof allowed === "string"
    ? message.includes(allowed)
    : allowed.test(message);

// Collects console and page errors for every test and fails the test at
// teardown when any error was not explicitly allowed via errors.allow().
export const test = base.extend<{
  errors: PageErrors;
  reducedMotion: void;
}>({
  reducedMotion: [
    async ({ page }, use, testInfo) => {
      // Most WebGPU tests exercise viewer behavior rather than animation
      // timing. Focused animation specs opt back into full motion explicitly.
      if (testInfo.project.name === "webgpu") {
        await page.emulateMedia({ reducedMotion: "reduce" });
      }
      await use();
    },
    { auto: true },
  ],
  errors: [
    async ({ page }, use) => {
      const allowed: AllowedError[] = [];
      const seen: string[] = [];
      page.on("console", (message) => {
        if (message.type() === "error") seen.push(`console: ${message.text()}`);
      });
      page.on("pageerror", (error) => seen.push(`page: ${error.message}`));

      await use({ allow: (...patterns) => allowed.push(...patterns) });

      const unexpected = seen.filter(
        (message) => !allowed.some((pattern) => matches(message, pattern)),
      );
      expect(
        unexpected,
        `Unexpected browser errors:\n${unexpected.join("\n")}`,
      ).toEqual([]);
    },
    { auto: true },
  ],
});

export { expect };
