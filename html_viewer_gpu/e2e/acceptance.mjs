// Large-scene viewer acceptance: boots explicitly configured SOG-XT archives
// in real headless Chrome on both backends and records JSON metrics.
//
// Usage: node e2e/acceptance.mjs Name=/path/to/scene.sog-xt [More=/path.sog-xt]
// Output: $FFSPLAT_ACCEPTANCE_OUT (default outputs/acceptance)/results.json

import { execFileSync, spawn } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { chromium } from "@playwright/test";

const repoRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "../..",
);
const outRoot = process.env.FFSPLAT_ACCEPTANCE_OUT ?? "outputs/acceptance";
const port = Number(process.env.FFSPLAT_ACCEPTANCE_PORT ?? "4179");
const radiusClip = process.env.FFSPLAT_ACCEPTANCE_RADIUS_CLIP ?? "0";
const accumulation = process.env.FFSPLAT_ACCEPTANCE_ACCUMULATION ?? "unorm8";
const steadyFrames = 120;
const budgetMode = process.env.FFSPLAT_ACCEPTANCE_BUDGETS ?? "on";
const budgetScale = Number(process.env.FFSPLAT_ACCEPTANCE_BUDGET_SCALE ?? "1");

// Load-time gates. Each bucket names the largest splat count it covers; above
// the last bucket the budget scales with splat count, so a 5 M scene is judged
// against a proportionally larger budget rather than going ungated. The numbers
// are generous multiples of the cost measured on the development machine: they
// exist to catch the class of regression this renderer already had once - a
// full load an order of magnitude off the other backend - not to police small
// deltas. Scale them with FFSPLAT_ACCEPTANCE_BUDGET_SCALE on slower hardware,
// or set FFSPLAT_ACCEPTANCE_BUDGETS=off to report without failing.
// Reference measurements on the development machine, 1,024,000-splat Truck:
// WebGPU 456 ms first frame / 1300 ms full load; WebGL2 4217 / 4294 (WebGL2
// presents nothing until every plane is decoded, so its two numbers are nearly
// the same).
const loadBudgets = {
  webgpu: [
    { splats: 256_000, firstFrameMs: 1_500, fullLoadMs: 2_500 },
    { splats: 1_024_000, firstFrameMs: 2_000, fullLoadMs: 3_500 },
    { splats: 2_500_000, firstFrameMs: 3_500, fullLoadMs: 8_000 },
  ],
  webgl2: [
    { splats: 256_000, firstFrameMs: 3_000, fullLoadMs: 3_500 },
    { splats: 1_024_000, firstFrameMs: 9_000, fullLoadMs: 9_500 },
    { splats: 2_500_000, firstFrameMs: 22_000, fullLoadMs: 23_000 },
  ],
};

const loadBudgetFor = (backend, splats) => {
  const buckets = loadBudgets[backend];
  if (!buckets || !splats) return null;
  const bucket = buckets.find((entry) => splats <= entry.splats);
  const last = buckets.at(-1);
  const factor = bucket ? 1 : splats / last.splats;
  const base = bucket ?? last;
  return {
    firstFrameMs: Math.round(base.firstFrameMs * factor * budgetScale),
    fullLoadMs: Math.round(base.fullLoadMs * factor * budgetScale),
  };
};

const budgetViolations = (result) => {
  if (budgetMode === "off") return [];
  const budget = loadBudgetFor(result.backend, result.splats);
  if (!budget) return [];
  return ["firstFrameMs", "fullLoadMs"].flatMap((key) =>
    result[key] > budget[key]
      ? [
          `${result.scene}/${result.backend} ${key} ${result[key]} > ${budget[key]}`,
        ]
      : [],
  );
};

const scenes = process.argv.slice(2).map((entry) => {
  const separator = entry.indexOf("=");
  if (separator < 1) {
    throw new Error(`Expected Name=/path/to/scene.sog-xt, got: ${entry}`);
  }
  return {
    name: entry.slice(0, separator),
    archive: entry.slice(separator + 1),
  };
});
if (scenes.length === 0) {
  console.error("No scenes given. Usage: acceptance.mjs Name=/path.sog-xt ...");
  process.exit(2);
}

// Presenting on the display's cadence leaves the GPU ~90% idle at these frame
// costs, and an idle GPU downclocks: repeated runs of untouched code drifted by
// nearly 20% per stage, which is wider than most changes worth measuring. Both
// flags together uncap the frame loop, so the 120 frames run back to back, the
// clocks settle, and steadyFrameMs becomes real throughput instead of the
// refresh interval.
const unthrottled = ["--disable-gpu-vsync", "--disable-frame-rate-limit"];
const launchArgs = {
  webgpu: [
    "--js-flags=--expose-gc",
    "--no-sandbox",
    "--use-angle=vulkan",
    "--enable-features=Vulkan",
    "--disable-vulkan-surface",
    "--enable-unsafe-webgpu",
    "--ignore-gpu-blocklist",
    ...unthrottled,
  ],
  // Vulkan ANGLE for the real GPU, but without --disable-vulkan-surface:
  // that flag costs WebGL2 its context on pages holding no WebGPU device.
  webgl2: [
    "--js-flags=--expose-gc",
    "--no-sandbox",
    "--use-angle=vulkan",
    "--enable-features=Vulkan",
    ...unthrottled,
  ],
};

const adapter = {
  generatePage: (scene, destination) => {
    execFileSync(
      "uv",
      [
        "run",
        "--no-sync",
        "ffsplat",
        "html",
        "--input",
        scene.archive,
        "--output",
        destination,
        "--quiet",
      ],
      { cwd: repoRoot, stdio: "inherit" },
    );
  },
  totalBytes: (sceneName) => {
    const manifest = JSON.parse(
      readFileSync(
        path.join(pagesRoot, sceneName, "index.sog-xt.assets/scene.json"),
        "utf8",
      ),
    );
    return (
      manifest.metadata.bytes +
      Object.values(manifest.planes).reduce(
        (sum, plane) => sum + plane.bytes,
        0,
      )
    );
  },
  install: (page) =>
    page.addInitScript(() => {
      window.__acceptViewer = () => window.ffsplatViewers?.[0];
      window.__acceptReadScenePixels = () =>
        window.__acceptViewer().debug.readScenePixels();
      window.__acceptTiming = (viewer) => viewer.timing.getLastFrame();
      window.__acceptFullLoad = () => {
        const switches = [
          ...document.querySelectorAll('button[role="switch"]'),
        ];
        return switches.length === 7 &&
          switches.every(
            (element) => element.getAttribute("aria-checked") === "true",
          )
          ? performance.now()
          : null;
      };
    }),
};

const firstFramePoll = () => {
  const tick = () => {
    try {
      if (window.__acceptViewer()?.getFrameCount() > 0) {
        window.__acceptFirstFrameMs = performance.now();
        return;
      }
    } catch {
      /* viewer not ready yet */
    }
    requestAnimationFrame(tick);
  };
  window.__acceptFirstFrameMs = null;
  requestAnimationFrame(tick);
};

const measureScene = async (browser, sceneName, backend) => {
  const page = await browser.newPage({
    viewport: { width: 1280, height: 720 },
    // Full load is observed through the attribute switches, and WebGPU staggers
    // each reveal by ATTRIBUTE_FADE_DURATION_MS + REVEAL_PAUSE_MS. Timing that
    // would measure the reveal choreography (~2 s per attribute) instead of the
    // load. Reduced motion is the viewer's own switch for immediate reveals.
    reducedMotion: "reduce",
  });
  const pageErrors = [];
  const consoleErrors = [];
  page.on("pageerror", (error) => pageErrors.push(String(error)));
  page.on("console", (message) => {
    if (message.type() === "error") consoleErrors.push(message.text());
  });
  await adapter.install(page);
  await page.addInitScript(firstFramePoll);

  try {
    return await measureScenePage(page, sceneName, backend, pageErrors);
  } catch (error) {
    // Keep the run going and preserve the page's own errors — they name the
    // real cause (e.g. a scene-load failure) where the timeout does not.
    return { backend, error: String(error), pageErrors, consoleErrors };
  } finally {
    await page.close();
  }
};

const measureScenePage = async (page, sceneName, backend, pageErrors) => {
  const search = `?timing=1&radiusClip=${radiusClip}&accumulation=${accumulation}${
    backend === "webgl2" ? "&backend=webgl2" : ""
  }`;
  await page.goto(`http://127.0.0.1:${port}/${sceneName}/index.html${search}`, {
    waitUntil: "commit",
  });

  await page.waitForFunction(
    () => window.__acceptFirstFrameMs !== null,
    undefined,
    {
      timeout: 120_000,
    },
  );
  const firstFrameMs = await page.evaluate(() => window.__acceptFirstFrameMs);

  const fullLoad = await page.waitForFunction(
    () => window.__acceptFullLoad(),
    undefined,
    { timeout: 600_000 },
  );
  const fullLoadMs = await fullLoad.jsonValue();

  const steady = await page.evaluate(
    async ({ frames, sortEveryFrameYawStep, mixedYawStep }) => {
      const viewer = window.__acceptViewer();
      const kind = viewer.backendKind;
      // Warm up before timing.
      for (let index = 0; index < 10; index += 1) {
        viewer.requestRender();
        await viewer.waitForFrame();
      }
      const median = (values) => {
        const sorted = [...values].sort((a, b) => a - b);
        return sorted.length ? sorted[Math.floor(sorted.length / 2)] : null;
      };
      // Wall-clock per frame is pinned to the display refresh, so it cannot
      // express renderer cost. Keep the GPU stage timings alongside it: their
      // sum is the frame cost a regression gate can actually compare.
      const orbitFrames = async (yawStep) => {
        const timings = [];
        const start = performance.now();
        for (let index = 0; index < frames; index += 1) {
          const orbit = viewer.camera.getState();
          viewer.camera.setOrbit({ yaw: orbit.yaw + yawStep });
          viewer.requestRender();
          await viewer.waitForFrame();
          await viewer.timing.waitForLastFrame();
          // Ask the renderer whether the frame these timings belong to sorted.
          // Two traps here. Inferring it from the sort timing does not work: a
          // frame that reuses the order still records a zero-SPAN sample, and a
          // zero span reads back as ~0.002 ms of timestamp noise rather than 0.
          // And sortStats.lastFrameSorted is the wrong flag, because stepping
          // the camera one frame at a time makes the render loop see input come
          // to rest after every step, so it settles the stale order with an
          // extra forced-sort frame (viewer-render-loop.ts, needsRestSort) that
          // lands while we are still awaiting the timings. Both kinds of frame
          // therefore appear in this loop, roughly half each, and only the flag
          // stored beside the resolved timings identifies which is which.
          timings.push({
            ...(window.__acceptTiming(viewer) ?? {}),
            sorted: viewer.timing.getLastFrameSorted?.() ?? null,
          });
        }
        return { timings, wallMs: performance.now() - start };
      };
      const stageMedians = (timings) => {
        const stages = new Map();
        for (const timing of timings) {
          for (const [stage, value] of Object.entries(timing)) {
            if (typeof value !== "number") continue;
            stages.set(stage, [...(stages.get(stage) ?? []), value]);
          }
        }
        return Object.fromEntries(
          [...stages].map(([stage, values]) => [stage, median(values)]),
        );
      };
      const frameCost = (stageMs) =>
        kind === "webgpu"
          ? Object.values(stageMs).reduce((sum, value) => sum + (value ?? 0), 0)
          : null;

      // Regime 1: rotate past the re-sort epsilon (2 deg) every frame, so every
      // frame pays a full sort. This is the comparable historical number.
      const sorting = await orbitFrames(sortEveryFrameYawStep);
      const gpuStageMs = stageMedians(sorting.timings);
      const gpuFrameMs = frameCost(gpuStageMs);
      const steadyFrameMs = sorting.wallMs / frames;

      // Regime 2: rotate well inside the angle epsilon, so the order survives
      // several frames (during an orbit the position epsilon, 0.01 of the orbit
      // distance, is what trips first). Real interaction lives here, and the two
      // frame kinds cost very different amounts, so a single median over the mix
      // would describe neither; both kinds are interleaved across the same
      // camera arc, which is what makes their medians comparable.
      const mixed = await orbitFrames(mixedYawStep);
      const sortedFrames = mixed.timings.filter((timing) => timing.sorted);
      const reuseFrames = mixed.timings.filter(
        (timing) => timing.sorted === false,
      );
      const sortFrameStageMs = stageMedians(sortedFrames);
      const reuseFrameStageMs = stageMedians(reuseFrames);

      const pixels = await window.__acceptReadScenePixels();
      // How many splats the draw actually walks. Stage-1 and draw costs scale
      // with this, not with the scene's splat count, so the stage medians above
      // are hard to reason about without it.
      const visibleSplats = (await viewer.debug.readVisibleCount?.()) ?? null;
      return {
        backendKind: kind,
        steadyFrameMs,
        // Wall-clock frame time only expresses renderer cost when the renderer
        // is what the frame waits for. With the frame loop uncapped this should
        // now be false — if it is true, something outside the GPU stages (page
        // callbacks, a still-throttled compositor) is pacing the loop, and the
        // wall-clock number describes that instead of the renderer.
        vsyncBound: gpuFrameMs === null ? null : gpuFrameMs * 2 < steadyFrameMs,
        gpuStageMs,
        gpuFrameMs,
        sortMs: median(sorting.timings.map((timing) => timing.sort ?? 0)),
        sortSamples: sorting.timings.length,
        mixedMotion: {
          yawStepRad: mixedYawStep,
          steadyFrameMs: mixed.wallMs / frames,
          sortedFrames: sortedFrames.length,
          reuseFrames: reuseFrames.length,
          sortFrameStageMs,
          reuseFrameStageMs,
          sortFrameMs: frameCost(sortFrameStageMs),
          reuseFrameMs: frameCost(reuseFrameStageMs),
        },
        nonBlackPixels: pixels.nonBlackPixels,
        visibleSplats,
        splats: (() => {
          const text =
            document.querySelector(".ffsplat-info")?.textContent ?? "";
          const match = text.match(/([\d,]+) splats/);
          return match ? Number(match[1].replaceAll(",", "")) : null;
        })(),
      };
    },
    {
      frames: steadyFrames,
      sortEveryFrameYawStep: 0.05,
      mixedYawStep: 0.005,
    },
  );

  return {
    backend,
    firstFrameMs: Math.round(firstFrameMs),
    fullLoadMs: Math.round(fullLoadMs),
    ...steady,
    pageErrors,
  };
};

const pagesRoot = path.join(outRoot, "pages");
mkdirSync(pagesRoot, { recursive: true });
for (const scene of scenes) {
  console.log(`Generating page for ${scene.name} from ${scene.archive}`);
  adapter.generatePage(scene, path.join(pagesRoot, scene.name, "index.html"));
}

const serveScript = `
  import { createServer } from "node:http";
  import { createReadStream, statSync } from "node:fs";
  import path from "node:path";
  const root = ${JSON.stringify(pagesRoot)};
  const mimeTypes = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".webp": "image/webp",
  };
  createServer((request, response) => {
    const pathname = decodeURIComponent(new URL(request.url, "http://x").pathname);
    const file = path.join(root, pathname);
    try {
      if (statSync(file).isFile()) {
        response.writeHead(200, {
          "content-type": mimeTypes[path.extname(file)] ?? "application/octet-stream",
          "cache-control": "no-store",
        });
        createReadStream(file).pipe(response);
        return;
      }
    } catch {}
    response.writeHead(404);
    response.end();
  }).listen(${port}, "127.0.0.1");
`;
const staticServer = spawn("node", ["--input-type=module", "-e", serveScript], {
  stdio: "ignore",
});
await new Promise((resolve) => setTimeout(resolve, 800));

const results = [];
try {
  for (const scene of scenes) {
    const totalBytes = adapter.totalBytes(scene.name, scene);
    for (const backend of ["webgpu", "webgl2"]) {
      console.log(`Measuring ${scene.name} on ${backend}`);
      const browser = await chromium.launch({
        channel: "chrome",
        headless: true,
        args: launchArgs[backend],
      });
      try {
        const metrics = await measureScene(browser, scene.name, backend);
        results.push({
          scene: scene.name,
          archive: scene.archive,
          totalBytes,
          ...metrics,
        });
        console.log(JSON.stringify(results.at(-1)));
      } finally {
        await browser.close();
      }
    }
  }
} finally {
  staticServer.kill();
}

const violations = results.flatMap((result) => budgetViolations(result));
for (const result of results) {
  const budget = loadBudgetFor(result.backend, result.splats);
  if (budget) result.loadBudgetMs = budget;
}

const report = {
  generatedAt: new Date().toISOString(),
  radiusClip: Number(radiusClip),
  accumulation,
  steadyFrames,
  budgetMode,
  budgetScale,
  loadBudgetViolations: violations,
  results,
};
mkdirSync(outRoot, { recursive: true });
const resultsPath = path.join(outRoot, "results.json");
writeFileSync(resultsPath, `${JSON.stringify(report, null, 2)}\n`);
console.log(`Wrote ${resultsPath}`);
const failed = results.filter(
  (result) =>
    result.error !== undefined ||
    result.pageErrors.length > 0 ||
    result.nonBlackPixels < 1_000,
);
if (failed.length > 0) {
  console.error(
    `Acceptance failed for: ${failed.map((f) => f.scene).join(", ")}`,
  );
  process.exit(1);
}
if (violations.length > 0) {
  console.error(`Load budget exceeded:\n  ${violations.join("\n  ")}`);
  process.exit(1);
}
