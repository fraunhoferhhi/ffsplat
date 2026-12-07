import { createServer } from "node:net";

import { defineConfig } from "@playwright/test";

// Bind an ephemeral port so a second suite run — or a leaked server from a
// killed one — cannot fail every spec before any test executes.
const allocatePort = async (): Promise<number> =>
  new Promise((resolve, reject) => {
    const probe = createServer();
    probe.on("error", reject);
    probe.listen(0, "127.0.0.1", () => {
      const address = probe.address();
      if (typeof address !== "object" || address === null) {
        reject(new Error("Could not allocate a port for the static server"));
        return;
      }
      probe.close(() => resolve(address.port));
    });
  });

// Playwright re-imports this config in each worker process, so the chosen
// port has to be recorded in the environment the workers inherit; allocating
// per evaluation would give every worker a different, unserved port.
const port = Number(
  (process.env.FFSPLAT_E2E_PORT ??= String(await allocatePort())),
);
export const baseURL = `http://127.0.0.1:${port}`;

export default defineConfig({
  testDir: "./e2e",
  globalSetup: "./e2e/global-setup.ts",
  timeout: 30_000,
  workers: 4,
  use: {
    baseURL,
    channel: "chrome",
    headless: true,
    viewport: { width: 1280, height: 720 },
    trace: "retain-on-failure",
  },
  outputDir: "./e2e/test-results",
  projects: [
    {
      name: "webgpu",
      use: {
        launchOptions: {
          // The canonical headless-WebGPU flag set for this machine; without
          // --disable-vulkan-surface, GPUBuffer.mapAsync loses the device.
          args: [
            "--js-flags=--expose-gc",
            "--no-sandbox",
            "--use-angle=vulkan",
            "--enable-features=Vulkan",
            "--disable-vulkan-surface",
            "--enable-unsafe-webgpu",
            "--ignore-gpu-blocklist",
          ],
        },
      },
    },
    {
      name: "webgl2",
      use: {
        // Vulkan ANGLE keeps the real GPU here; flagless headless Chrome
        // rasterizes WebGL2 on SwiftShader (18 s/frame at 2.5M splats).
        // Deliberately WITHOUT --disable-vulkan-surface: that flag is what
        // the WebGPU project needs for mapAsync, and it is also what makes
        // WebGL2 contexts spontaneously lose themselves on pages holding no
        // WebGPU device. Omitting --enable-unsafe-webgpu keeps this browser
        // free of a WebGPU adapter; tests still pass ?backend=webgl2 so the
        // selection stays explicit.
        launchOptions: {
          args: [
            "--js-flags=--expose-gc",
            "--no-sandbox",
            "--use-angle=vulkan",
            "--enable-features=Vulkan",
          ],
        },
      },
    },
  ],
  webServer: {
    command: "node e2e/static-server.mjs",
    cwd: import.meta.dirname,
    env: { PORT: String(port) },
    url: baseURL,
    reuseExistingServer: false,
  },
});
