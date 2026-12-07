import { expect, test } from "./fixtures.js";

test("radix sort scans block sums beyond one scan chunk", async ({
  page,
}, testInfo) => {
  test.skip(testInfo.project.name === "webgl2", "WebGPU-specific coverage.");
  await page.goto("/radix-sort/index.html");
  const runSortTest = (count: number) =>
    page.evaluate(
      (size) =>
        (
          window as Window & {
            runSortTest(count: number): Promise<{
              ordered: boolean;
              paired: boolean;
            }>;
          }
        ).runSortTest(size),
      count,
    );

  expect(await runSortTest(1_000)).toEqual({
    ordered: true,
    paired: true,
  });
  expect(await runSortTest(2_600_000)).toEqual({ ordered: true, paired: true });
});
