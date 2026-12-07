import { spawn } from "node:child_process";
import { readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { chromium } from "@playwright/test";

const viewerRoot = path.resolve(
  path.dirname(fileURLToPath(import.meta.url)),
  "..",
);
const cameras = JSON.parse(readFileSync(process.argv[2], "utf8")).cameras;
const output = path.resolve(process.argv[3]);
const radiusClip = process.env.FFSPLAT_VISUAL_PARITY_RADIUS_CLIP ?? "0";
const accumulation = process.env.FFSPLAT_VISUAL_PARITY_ACCUMULATION ?? "unorm8";

const allocatePort = () =>
  new Promise((resolve, reject) => {
    const probe = createServer();
    probe.on("error", reject);
    probe.listen(0, "127.0.0.1", () => {
      const address = probe.address();
      probe.close(() => resolve(address.port));
    });
  });

const port = await allocatePort();
const server = spawn("node", ["e2e/static-server.mjs"], {
  cwd: viewerRoot,
  env: { ...process.env, PORT: String(port) },
  stdio: "ignore",
});

const waitForServer = async () => {
  for (;;) {
    try {
      const response = await fetch(`http://127.0.0.1:${port}/`);
      if (response.ok) return;
    } catch {}
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
};

const launchArgs = {
  webgpu: [
    "--no-sandbox",
    "--use-angle=vulkan",
    "--enable-features=Vulkan",
    "--disable-vulkan-surface",
    "--enable-unsafe-webgpu",
    "--ignore-gpu-blocklist",
  ],
  webgl2: ["--no-sandbox", "--use-angle=vulkan", "--enable-features=Vulkan"],
};

try {
  await waitForServer();
  for (const backend of ["webgpu", "webgl2"]) {
    const browser = await chromium.launch({
      channel: "chrome",
      headless: true,
      args: launchArgs[backend],
    });
    try {
      const first = cameras[0];
      const page = await browser.newPage({
        viewport: { width: first.width, height: first.height },
        deviceScaleFactor: 1,
        reducedMotion: "reduce",
      });
      const errors = [];
      page.on("console", (message) => {
        if (message.type() === "error") errors.push(message.text());
      });
      page.on("pageerror", (error) => errors.push(error.message));
      const suffix = `?radiusClip=${radiusClip}&accumulation=${accumulation}${
        backend === "webgl2" ? "&backend=webgl2" : ""
      }`;
      await page.goto(
        `http://127.0.0.1:${port}/visual-parity/index.html${suffix}`,
      );
      await page.waitForFunction(() => window.__gpuViewer !== undefined);
      await page.evaluate(async () => await window.__gpuViewer.ready);
      await page.waitForFunction(
        () => {
          const switches = [
            ...document.querySelectorAll('button[role="switch"]'),
          ];
          return (
            switches.length === 7 &&
            switches.every(
              (element) => element.getAttribute("aria-checked") === "true",
            )
          );
        },
        undefined,
        { timeout: 120_000 },
      );
      await page.evaluate(
        () =>
          new Promise((resolve) =>
            requestAnimationFrame(() => requestAnimationFrame(resolve)),
          ),
      );
      const actualBackend = await page.evaluate(
        () => window.__gpuViewer.backendKind,
      );
      if (actualBackend !== backend) {
        throw new Error(`Requested ${backend}, got ${actualBackend}`);
      }

      for (const camera of cameras) {
        await page.setViewportSize({
          width: camera.width,
          height: camera.height,
        });
        await page.evaluate(
          async ({ pose, backend }) => {
            const viewer = window.__gpuViewer;
            const nextFrame = viewer.waitForFrame();
            viewer.camera.setPose({
              position: pose.position,
              target: pose.target,
              fov: pose.fovDegrees,
            });
            await nextFrame;
            const settledFrame = viewer.waitForFrame();
            if (backend === "webgpu") viewer.requestRender();
            await settledFrame;
          },
          { pose: camera, backend },
        );
        const pngBase64 = await page.evaluate(async () => {
          const result = await window.__gpuViewer.debug.readSceneRgba();
          const canvas = new OffscreenCanvas(result.width, result.height);
          const context = canvas.getContext("2d");
          context.putImageData(
            new ImageData(
              new Uint8ClampedArray(result.rgba),
              result.width,
              result.height,
            ),
            0,
            0,
          );
          const blob = await canvas.convertToBlob({ type: "image/png" });
          return await new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.addEventListener("load", () =>
              resolve(reader.result.split(",", 2)[1]),
            );
            reader.addEventListener("error", () => reject(reader.error));
            reader.readAsDataURL(blob);
          });
        });
        writeFileSync(
          path.join(output, `${backend}-${camera.name}.png`),
          Buffer.from(pngBase64, "base64"),
        );
        console.log(`Captured ${backend} ${camera.name}`);
      }
      if (errors.length > 0) throw new Error(errors.join("\n"));
    } finally {
      await browser.close();
    }
  }
} finally {
  server.kill();
}
