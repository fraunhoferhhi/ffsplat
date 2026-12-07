// Post-rollup step: minify the bundled JS and refresh the Python package
// assets consumed by `ffsplat html`.
import {
  copyFileSync,
  mkdirSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { minify } from "terser";

const configDir = path.dirname(fileURLToPath(import.meta.url));
const distDir = path.resolve(configDir, "dist");
const srcDir = path.resolve(configDir, "src/templates");
const assetDir = path.resolve(
  configDir,
  "../src/ffsplat/html_viewer_gpu_assets",
);
const packageAssets = !process.argv.includes("--no-package");

const minifyBundle = async () => {
  const bundledJs = readFileSync(path.join(distDir, "index.js"), "utf8");
  const result = await minify(bundledJs, {
    compress: { passes: 3, pure_getters: true },
    mangle: true,
    module: true,
    format: { comments: /^!/ },
  });
  const minifiedJs = result.code;

  writeFileSync(path.join(distDir, "index.js"), `${minifiedJs}\n`);

  if (packageAssets) {
    // The build owns this directory outright; clear it so obsolete assets
    // from earlier builds cannot survive a rebuild.
    rmSync(assetDir, { recursive: true, force: true });
    mkdirSync(assetDir, { recursive: true });
    writeFileSync(path.join(assetDir, "__init__.py"), "");
    copyFileSync(
      path.join(srcDir, "index.writer.html"),
      path.join(assetDir, "index.html"),
    );
    writeFileSync(path.join(assetDir, "index.js"), `${minifiedJs}\n`);
  }
};

await minifyBundle();
