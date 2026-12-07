import { expect, test } from "./fixtures.js";

interface PlaneResult {
  readonly name: string;
  readonly mime: string;
  readonly declaresAlpha: boolean;
  readonly decodedOffThread: boolean;
  readonly identical: boolean;
  readonly width: number | null;
  readonly height: number | null;
  readonly referenceWidth: number;
  readonly referenceHeight: number;
  readonly bitmapAvailable: boolean;
  readonly bitmapIdentical: boolean | null;
}

interface Heartbeat {
  readonly elapsed: number;
  readonly ticks: number;
  readonly longestGap: number | null;
  readonly decoded: number;
}

type Fixture = Window & {
  decodePlanes(): Promise<PlaneResult[]>;
  heartbeatDuringDecode(offThread: boolean): Promise<Heartbeat>;
};

// The reference path uploads an `HTMLImageElement` to a main-thread WebGL2
// context, and neither project's flag set gives this machine one: current Chrome
// refuses software WebGL without being told to. So this file launches its own
// browser — the decode is backend-independent, so it also runs once rather than
// per project.
test.use({
  launchOptions: {
    args: [
      "--js-flags=--expose-gc",
      "--no-sandbox",
      "--use-angle=vulkan",
      "--enable-features=Vulkan",
      // Without this, `canvas.getContext("webgl2")` is null everywhere on a
      // machine with no display, and the path this spec compares against cannot
      // run at all.
      "--enable-unsafe-swiftshader",
    ],
  },
});

const runsOnce = (projectName: string) =>
  test.skip(
    projectName !== "webgl2",
    "One browser is enough: the decode is shared by both backends.",
  );

test("decodes every plane off the main thread, byte-identical to the Image path", async ({
  page,
}, testInfo) => {
  runsOnce(testInfo.project.name);
  await page.goto("/image-decode/index.html");
  const planes = await page.evaluate(() =>
    (window as unknown as Fixture).decodePlanes(),
  );

  expect(planes.length).toBe(9);
  // Exactly one plane of a bundle declares an alpha channel, and it is the
  // rotations: the quaternion is stored scalar-first, so `w` lands in alpha.
  // That is the plane Safari corrupted through the bitmap decode, and the
  // reason the routing rule exists at all.
  expect(
    planes.filter((plane) => plane.declaresAlpha).map((plane) => plane.name),
  ).toEqual(["rotations"]);
  for (const plane of planes) {
    expect(plane.mime, plane.name).toBe("image/webp");
    expect(
      plane.decodedOffThread,
      `${plane.name} was not decoded in a worker`,
    ).toBe(true);
    expect(plane.width, plane.name).toBe(plane.referenceWidth);
    expect(plane.height, plane.name).toBe(plane.referenceHeight);
    expect(
      plane.identical,
      `${plane.name} decoded differently in the worker`,
    ).toBe(true);
    // The bitmap readback is the path a browser without WebCodecs takes. Where
    // it can run it must agree too; where it cannot, say so out loud rather
    // than let a green test imply coverage it does not have.
    if (plane.bitmapIdentical !== null) {
      expect(
        plane.bitmapIdentical,
        `${plane.name} decoded differently through the bitmap readback`,
      ).toBe(true);
    }
  }
  if (planes.every((plane) => plane.bitmapIdentical === null)) {
    testInfo.annotations.push({
      type: "not-covered",
      description:
        "The bitmap readback path could not run here: no WebGL2 context inside a worker. WebCodecs was compared instead.",
    });
  }
});

test("leaves the main thread available while a scene's planes decode", async ({
  page,
}, testInfo) => {
  runsOnce(testInfo.project.name);
  await page.goto("/image-decode/index.html");
  const measure = (offThread: boolean, repeat: number) =>
    page.evaluate(
      ([value, times]) =>
        (window as unknown as Fixture).heartbeatDuringDecode(
          value === 1,
          times,
        ),
      [offThread ? 1 : 0, repeat] as const,
    );
  // The measurement that made this change worth making was six gaps of
  // 100-173 ms in an otherwise 16.7 ms frame interval during a size change,
  // one per plane. Paired, on the same machine, in the same page, because the
  // absolute numbers here mean nothing: this scene's planes are a twentieth of
  // a real one's, and the rasteriser is software. Eight rounds of nine planes
  // to get clear of the noise, after a discarded round that pays the driver's
  // warm-up on the path that is about to be measured first.
  await measure(false, 2);
  const mainThread = await measure(false, 8);
  const worker = await measure(true, 8);
  expect(worker.decoded).toBe(72);
  expect(worker.ticks).toBeGreaterThan(0);
  expect(mainThread.longestGap).not.toBeNull();
  expect(worker.longestGap).not.toBeNull();
  const evidence =
    `longest gap: worker ${worker.longestGap!.toFixed(1)}ms vs main thread ` +
    `${mainThread.longestGap!.toFixed(1)}ms; elapsed ${worker.elapsed.toFixed(
      1,
    )}ms ` +
    `vs ${mainThread.elapsed.toFixed(1)}ms`;
  testInfo.annotations.push({ type: "measured", description: evidence });
  expect(worker.longestGap!, evidence).toBeLessThan(mainThread.longestGap! / 2);
  // WebCodecs is not only elsewhere, it is faster: no canvas, no GPU upload,
  // no readback stall.
  expect(worker.elapsed, evidence).toBeLessThan(mainThread.elapsed);
});
