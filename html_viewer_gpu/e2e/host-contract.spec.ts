import type { Page } from "@playwright/test";

import type {
  InputActivitySource,
  Viewer,
  ViewerOptions,
} from "../src/viewer-contracts.js";
import { expect, test } from "./fixtures.js";

// The KISS-GS project page embeds an export of exactly this shape in an iframe
// and drives it only through `window.ffsplatViewers[0]`. Every call below is
// one the page makes; a change that breaks one of them breaks the live page.

type HostWindow = Window & {
  readonly ffsplatViewers?: readonly Viewer[];
  readonly sse: { readonly config: ViewerOptions };
  hostLog?: string[];
  hostUnsubscribe?: () => void;
};

const pageUrl = (projectName: string): string =>
  `/page-embed/index.html?present=bootstrap${
    projectName === "webgl2" ? "&backend=webgl2" : ""
  }`;

// The page polls for the handle, because the runtime assigns it after the
// iframe's load event, then awaits `ready` (the first rendered frame).
const boot = async (page: Page, projectName: string): Promise<void> => {
  await page.goto(pageUrl(projectName));
  await expect
    .poll(() =>
      page.evaluate(() => Boolean((window as HostWindow).ffsplatViewers?.[0])),
    )
    .toBe(true);
  await page.evaluate(async () => {
    await (window as HostWindow).ffsplatViewers![0].ready;
  });
  await expect
    .poll(
      () =>
        page.evaluate(() =>
          Object.values(
            (window as HostWindow).ffsplatViewers![0].attributes.readiness(),
          ).every(Boolean),
        ),
      { timeout: 20_000 },
    )
    .toBe(true);
  // Under full motion the export starts its own tour; the page replaces it with
  // its own motion, so every check here starts from a still camera.
  await page.evaluate(() =>
    (window as HostWindow).ffsplatViewers![0].tour.stop(),
  );
};

test("boot, state, scenes, attributes, camera and readback", async ({
  page,
}, testInfo) => {
  await boot(page, testInfo.project.name);

  await test.step("bootstrap config the page reads for scene placement", async () => {
    const scenes = await page.evaluate(() =>
      (window as HostWindow).sse.config.scenes!.map((option) => ({
        name: option.name,
        source: option.source,
        authoredTour: (option.settings as { authoredTour?: { url: string } })
          .authoredTour,
      })),
    );
    expect(scenes.map((scene) => scene.name)).toEqual([
      "S/scene-one",
      "S/scene-two",
      "M/scene-one",
      "M/scene-two",
    ]);
    for (const scene of scenes) {
      const source = scene.source as {
        kind: string;
        manifestUrl: string;
        scene: { position: number[]; rotation: number[] };
      };
      expect(source.kind).toBe("plane");
      expect(source.manifestUrl).toContain(`/${scene.name}/`);
      expect(source.scene.position).toHaveLength(3);
      expect(source.scene.rotation).toHaveLength(4);
      expect(scene.authoredTour?.url).toMatch(/\.json$/);
    }
  });

  await test.step("handle and state snapshot", async () => {
    const boot = await page.evaluate(() => {
      const viewer = (window as HostWindow).ffsplatViewers![0];
      const snapshot = viewer.state();
      return {
        backendKind: viewer.backendKind,
        frames: viewer.getFrameCount(),
        sceneName: snapshot.sceneName,
        refName: snapshot.sceneRef?.name,
        sizeKey: snapshot.sizeKey,
        containerBytes: snapshot.sceneStats?.containerBytes,
        splatCount: snapshot.sceneStats?.splatCount,
        attributes: snapshot.attributes,
        paused: snapshot.paused,
        tourPlaying: snapshot.tourPlaying,
        loading: snapshot.loading,
      };
    });
    expect(boot).toMatchObject({
      backendKind: testInfo.project.name,
      sceneName: "S/scene-one",
      refName: "scene-one",
      sizeKey: "S",
      paused: false,
      tourPlaying: false,
      loading: null,
    });
    expect(boot.frames).toBeGreaterThan(0);
    expect(boot.containerBytes).toBeGreaterThan(0);
    expect(boot.splatCount).toBeGreaterThan(0);
    expect(Object.values(boot.attributes).every(Boolean)).toBe(true);

    const pixels = await page.evaluate(async () => {
      const debug = (window as HostWindow).ffsplatViewers![0].debug;
      const { nonBlackPixels } = await debug.readScenePixels();
      const { width, height, rgba } = await debug.readSceneRgba();
      return { nonBlackPixels, size: width * height * 4, bytes: rgba.length };
    });
    expect(pixels.nonBlackPixels).toBeGreaterThan(1_000);
    expect(pixels.bytes).toBe(pixels.size);
  });

  await test.step("attributes", async () => {
    const attributes = await page.evaluate(() => {
      const viewer = (window as HostWindow).ffsplatViewers![0];
      const sizes = viewer.attributes.sizes()!;
      viewer.attributes.set({ ...viewer.attributes.get(), shDc: false });
      return {
        sizes: Object.values(sizes),
        get: viewer.attributes.get().shDc,
        snapshot: viewer.state().attributes.shDc,
      };
    });
    expect(attributes.sizes.length).toBeGreaterThan(0);
    expect(attributes.sizes.every((bytes) => bytes > 0)).toBe(true);
    expect(attributes).toMatchObject({ get: false, snapshot: false });
    await page.evaluate(() =>
      (window as HostWindow).ffsplatViewers![0].attributes.set({ shDc: true }),
    );
  });

  await test.step("subscribe delivers changes until unsubscribed", async () => {
    await page.evaluate(() => {
      const host = window as HostWindow;
      host.hostLog = [];
      host.hostUnsubscribe = host.ffsplatViewers![0].subscribe(
        (snapshot, reason, origin) => {
          host.hostLog!.push(`${reason}:${origin}:${snapshot.sizeKey}`);
        },
      );
    });
    const outcome = await page.evaluate(async () => {
      const viewer = (window as HostWindow).ffsplatViewers![0];
      const before = viewer.camera.getState().position;
      const result = await viewer.scenes!.selectSize("M");
      return {
        status: result.status,
        currentSize: viewer.scenes!.currentSize,
        currentRef: viewer.scenes!.currentRef,
        sizeKey: viewer.state().sizeKey,
        moved: Math.hypot(
          ...viewer.camera.getState().position.map((v, i) => v - before[i]),
        ),
      };
    });
    expect(outcome).toMatchObject({
      status: "applied",
      currentSize: "M",
      currentRef: { name: "scene-one", tier: "M", id: "M/scene-one" },
      sizeKey: "M",
    });
    // A size change keeps the visitor's viewpoint.
    expect(outcome.moved).toBeLessThan(1e-6);
    const log = await page.evaluate(() => {
      const host = window as HostWindow;
      host.hostUnsubscribe!();
      return [...host.hostLog!];
    });
    expect(log).toContain("size:api:M");

    await page.evaluate(() =>
      (window as HostWindow).ffsplatViewers![0].attributes.set({
        scales: false,
      }),
    );
    expect(await page.evaluate(() => (window as HostWindow).hostLog!)).toEqual(
      log,
    );
    await page.evaluate(() =>
      (window as HostWindow).ffsplatViewers![0].attributes.set({
        scales: true,
      }),
    );
  });

  await test.step("scene selection by ref", async () => {
    const result = await page.evaluate(async () => {
      const scenes = (window as HostWindow).ffsplatViewers![0].scenes!;
      const applied = await scenes.selectByRef(
        { name: "scene-two" },
        { instant: true },
      );
      const unchanged = await scenes.selectByRef({
        name: "scene-two",
        tier: "M",
      });
      const unavailable = await scenes.selectByRef({ name: "missing" });
      // The page drops a superseded outcome and lets the newer one land.
      const overtaken = scenes.selectByRef({ name: "scene-one", tier: "S" });
      const latest = await scenes.selectByRef({ name: "scene-one" });
      return {
        overlapping: [(await overtaken).status, latest.status],
        refs: scenes.refs.map((ref) => ref.id),
        sizes: scenes.sizes,
        statuses: [applied.status, unchanged.status, unavailable.status],
        current: scenes.currentRef?.id,
        stateName: (window as HostWindow).ffsplatViewers![0].state().sceneRef
          ?.name,
      };
    });
    expect(result).toEqual({
      refs: ["S/scene-one", "S/scene-two", "M/scene-one", "M/scene-two"],
      sizes: ["S", "M"],
      statuses: ["applied", "unchanged", "unavailable"],
      overlapping: ["superseded", "applied"],
      current: "M/scene-one",
      stateName: "scene-one",
    });
  });

  await test.step("camera pose, reset and frame count", async () => {
    const pose = await page.evaluate(() => {
      const viewer = (window as HostWindow).ffsplatViewers![0];
      viewer.camera.setPose({
        position: [1.5, 0.5, 1.5],
        target: [0.1, 0, 0.1],
        fov: 40,
      });
      return {
        state: viewer.camera.getState(),
        frames: viewer.getFrameCount(),
      };
    });
    expect(pose.state.position.map((v) => Number(v.toFixed(4)))).toEqual([
      1.5, 0.5, 1.5,
    ]);
    expect(pose.state.target.map((v) => Number(v.toFixed(4)))).toEqual([
      0.1, 0, 0.1,
    ]);
    expect(pose.state.fov).toBeCloseTo(40, 4);
    await expect
      .poll(() =>
        page.evaluate(() =>
          (window as HostWindow).ffsplatViewers![0].getFrameCount(),
        ),
      )
      .toBeGreaterThan(pose.frames);

    const reset = await page.evaluate(async () => {
      const viewer = (window as HostWindow).ffsplatViewers![0];
      await viewer.camera.reset();
      return viewer.camera.getState();
    });
    // The fixture's fitted pose is its settings camera.
    expect(reset.position.map((v) => Number(v.toFixed(3)))).toEqual([2, 1, -2]);
    expect(reset.fov).toBeCloseTo(50, 3);
  });
});

test("page-built tours, authored tours and the ramped stop", async ({
  page,
}, testInfo) => {
  // The page's motion envelope (enter glide, ramps) is a full-motion feature.
  await page.emulateMedia({ reducedMotion: "no-preference" });
  const sidecarFetches: string[] = [];
  page.on("request", (request) => {
    if (request.url().includes("/tours/")) sidecarFetches.push(request.url());
  });
  await boot(page, testInfo.project.name);

  await test.step("a self-contained tour object plays, seeks and ramps out", async () => {
    await page.evaluate(() => {
      const viewer = (window as HostWindow).ffsplatViewers![0];
      const duration = 20;
      viewer.tour.start(
        {
          duration,
          loop: true,
          sample(seconds) {
            const angle = (seconds / duration) * Math.PI * 2;
            return {
              position: [3 * Math.sin(angle), 1, 3 * Math.cos(angle)],
              target: [0, 0, 0],
            };
          },
        },
        { enterMs: 200, rampMs: 200, cancelOnInteraction: true },
      );
    });
    expect(
      await page.evaluate(() => {
        const viewer = (window as HostWindow).ffsplatViewers![0];
        return [viewer.tour.playing, viewer.state().tourPlaying];
      }),
    ).toEqual([true, true]);
    // The clock arms once the entry glide lands; then progress advances.
    await expect
      .poll(() =>
        page.evaluate(
          () => (window as HostWindow).ffsplatViewers![0].tour.state().progress,
        ),
      )
      .toBeGreaterThan(0);

    const seeked = await page.evaluate(() => {
      const viewer = (window as HostWindow).ffsplatViewers![0];
      viewer.tour.seekProgress(0.5);
      const { position } = viewer.camera.getState();
      return { state: viewer.tour.state(), position };
    });
    expect(seeked.state).toMatchObject({ playing: true, duration: 20 });
    expect(seeked.state.progress).toBeCloseTo(0.5, 2);
    // Half a revolution puts the camera opposite its start, at -z.
    expect(seeked.position[2]).toBeCloseTo(-3, 1);

    // A ramped stop eases the speed down; the tour reports stopped at the end.
    const ramping = await page.evaluate(() => {
      const viewer = (window as HostWindow).ffsplatViewers![0];
      viewer.tour.stop({ rampMs: 300 });
      return viewer.tour.playing;
    });
    expect(ramping).toBe(true);
    await expect
      .poll(() =>
        page.evaluate(() => {
          const viewer = (window as HostWindow).ffsplatViewers![0];
          return [viewer.tour.playing, viewer.state().tourPlaying];
        }),
      )
      .toEqual([false, false]);
  });

  await test.step("the scene's authored sidecar tour plays", async () => {
    const started = await page.evaluate(async () => {
      const viewer = (window as HostWindow).ffsplatViewers![0];
      const played = await viewer.tour.playAuthored({
        cancelOnInteraction: true,
      });
      return { played, playing: viewer.tour.playing };
    });
    expect(started).toEqual({ played: true, playing: true });
    await expect
      .poll(() =>
        page.evaluate(
          () => (window as HostWindow).ffsplatViewers![0].tour.state().progress,
        ),
      )
      .toBeGreaterThan(0);
    // Every tier of a scene shares one sidecar: replaying it, also after a
    // size change, does not fetch it again.
    const replayed = await page.evaluate(async () => {
      const viewer = (window as HostWindow).ffsplatViewers![0];
      viewer.tour.stop();
      const stopped = viewer.tour.playing;
      await viewer.scenes!.selectSize("M");
      const played = await viewer.tour.playAuthored();
      viewer.tour.stop();
      return { stopped, played };
    });
    expect(replayed).toEqual({ stopped: false, played: true });
    expect(sidecarFetches).toHaveLength(1);
  });
});

test("input activity, selection steering and chrome regions", async ({
  page,
}, testInfo) => {
  await boot(page, testInfo.project.name);

  await test.step("chrome regions", async () => {
    const shownCards = () =>
      page.evaluate(
        () =>
          [...document.querySelectorAll(".ffsplat-chrome > *")].filter(
            (card) => getComputedStyle(card).display !== "none",
          ).length,
      );
    const before = await page.evaluate(() =>
      (window as HostWindow).ffsplatViewers![0].ui.state(),
    );
    expect(before).toMatchObject({ mode: "tour-step", visible: ["identity"] });
    expect(await shownCards()).toBeGreaterThan(0);
    const after = await page.evaluate(() =>
      (window as HostWindow).ffsplatViewers![0].ui.setVisibleRegions([]),
    );
    expect(after.visible).toEqual([]);
    expect(
      await page.evaluate(
        () => (window as HostWindow).ffsplatViewers![0].ui.state().visible,
      ),
    ).toEqual([]);
    await expect.poll(shownCards).toBe(0);
  });

  await test.step("input activity fires on a real drag", async () => {
    await page.evaluate(() => {
      const host = window as HostWindow;
      host.hostLog = [];
      host.ffsplatViewers![0].input.subscribe((activity) => {
        host.hostLog!.push(activity.source satisfies InputActivitySource);
      });
    });
    const box = (await page.locator("canvas").first().boundingBox())!;
    const x = box.x + box.width / 2;
    const y = box.y + box.height / 2;
    await page.mouse.move(x, y);
    await page.mouse.down();
    await page.mouse.move(x + 60, y + 10, { steps: 4 });
    await page.mouse.up();
    await expect
      .poll(() => page.evaluate(() => (window as HostWindow).hostLog!))
      .toContain("pointer");
    expect(
      await page.evaluate(
        () =>
          (window as HostWindow).ffsplatViewers![0].input.lastActivity?.source,
      ),
    ).toBe("pointer");
  });

  await test.step("selection and steering", async () => {
    const selected = await page.evaluate(() => {
      const selection = (window as HostWindow).ffsplatViewers![0].selection;
      selection.set(7);
      const set = selection.get();
      selection.clear();
      return [set, selection.get()];
    });
    expect(selected).toEqual([7, -1]);

    const goal = [0.4, 0.2, -0.3];
    const targetDistance = () =>
      page.evaluate((point) => {
        const { target } = (
          window as HostWindow
        ).ffsplatViewers![0].camera.getState();
        return Math.hypot(...target.map((v, i) => v - point[i]));
      }, goal);
    const start = await targetDistance();
    await page.evaluate(
      (point) =>
        (window as HostWindow).ffsplatViewers![0].selection.steerTo(
          point,
          0.02,
        ),
      goal,
    );
    await expect.poll(targetDistance).toBeLessThan(start / 2);
    // Stopped mid-way, the target stays where it was, short of the new goal.
    const stopped = await page.evaluate(async () => {
      const viewer = (window as HostWindow).ffsplatViewers![0];
      const nextFrame = () =>
        new Promise((resolve) => requestAnimationFrame(resolve));
      viewer.selection.steerTo([-5, 0, 5], 0.02);
      await nextFrame();
      await nextFrame();
      viewer.selection.stopSteering();
      const before = viewer.camera.getState().target;
      for (let i = 0; i < 5; i += 1) await nextFrame();
      const after = viewer.camera.getState().target;
      return {
        drift: Math.hypot(...after.map((v, i) => v - before[i])),
        toGoal: Math.hypot(after[0] + 5, after[1], after[2] - 5),
      };
    });
    expect(stopped.drift).toBe(0);
    expect(stopped.toGoal).toBeGreaterThan(1);
  });
});

test("failures the page can observe: a failed selection and a lost context", async ({
  page,
  errors,
}, testInfo) => {
  errors.allow(
    /Failed to load resource/,
    /Failed to fetch/,
    /Scene load failed/,
    "GPU rendering context lost",
  );
  await page.route(/\/S\/scene-two\/scene\.json$/, (route) => route.abort());
  await boot(page, testInfo.project.name);

  await test.step("a failed selectByRef reports its outcome and state().error", async () => {
    const failed = await page.evaluate(async () => {
      const viewer = (window as HostWindow).ffsplatViewers![0];
      const outcome = await viewer.scenes!.selectByRef({ name: "scene-two" });
      return {
        status: outcome.status,
        error: "error" in outcome ? typeof outcome.error : null,
        current: viewer.scenes!.currentRef?.id,
        stateError: viewer.state().error?.kind,
      };
    });
    expect(failed).toEqual({
      status: "failed",
      error: "string",
      current: "S/scene-one",
      stateError: "load",
    });
    // The page draws its own failure UI and offers its own retry.
    await expect(page.getByRole("button", { name: "Retry" })).toHaveCount(0);
  });

  await test.step("a forced loss is observable through state() and subscribe", async () => {
    const reported = await page.evaluate(async () => {
      const viewer = (window as HostWindow).ffsplatViewers![0];
      const kinds: (string | undefined)[] = [];
      const delivered = new Promise<void>((resolve) => {
        viewer.subscribe((snapshot) => {
          kinds.push(snapshot.error?.kind);
          if (snapshot.error?.kind === "context-lost") resolve();
        });
      });
      await viewer.debug.loseDevice();
      await delivered;
      const frames = viewer.getFrameCount();
      viewer.requestRender();
      for (let i = 0; i < 3; i += 1)
        await new Promise((resolve) => requestAnimationFrame(resolve));
      return {
        kinds,
        stateError: viewer.state().error?.kind,
        newFrames: viewer.getFrameCount() - frames,
      };
    });
    expect(reported.kinds).toContain("context-lost");
    expect(reported).toMatchObject({
      stateError: "context-lost",
      newFrames: 0,
    });
    // Reloading the iframe would strand the page's handle; the page restarts it.
    await expect(page.getByRole("button", { name: "Reload" })).toHaveCount(0);
  });
});
