import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import path from "node:path";

export default () => {
  // The fixture generator imports the encoder, which imports torch, which wants a
  // CUDA device: on a machine without one this step fails and no spec can run,
  // even though the fixtures it writes may already be sitting in `.generated`.
  // This escape hatch reuses them. It trusts you to have regenerated them after a
  // viewer change — `.generated/*/viewer.js` is a copy of `dist/index.js`, so a
  // stale one tests a bundle you no longer have.
  if (process.env.FFSPLAT_E2E_SKIP_SETUP) return;
  const root = path.resolve(
    path.dirname(fileURLToPath(import.meta.url)),
    "../..",
  );
  execFileSync("make", ["e2e-fixtures"], { cwd: root, stdio: "inherit" });
};
