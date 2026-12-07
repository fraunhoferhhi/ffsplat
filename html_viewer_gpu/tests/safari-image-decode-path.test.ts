import { readFileSync, readdirSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const testDirectory = dirname(fileURLToPath(import.meta.url));
const sourceDirectory = resolve(testDirectory, "../src");

const sourceFiles = (directory: string): string[] =>
  readdirSync(directory, { withFileTypes: true }).flatMap((entry) => {
    const path = resolve(directory, entry.name);
    return entry.isDirectory() ? sourceFiles(path) : [path];
  });

// Comments are stripped before the grep so the prohibition can still be
// explained in prose next to the code it applies to.
const withoutLineComments = (source: string): string =>
  source
    .split("\n")
    .filter((line) => !line.trimStart().startsWith("//"))
    .join("\n");

const decodeModule = resolve(sourceDirectory, "image-decode.ts");

describe("Safari image decode path", () => {
  it("keeps bitmap decoding inside the one module whose rule governs it", () => {
    // This is a source-level grep because the bug only reproduces in a real
    // browser (Safari/WebKit), so no unit test can catch it. It used to forbid
    // bitmap decoding outright; it now confines it to `image-decode.ts`, which is
    // the only place the routing rule that makes it safe can be read. A second
    // caller elsewhere would be a bitmap decode with no rule attached.
    for (const path of sourceFiles(sourceDirectory)) {
      if (path === decodeModule) continue;
      expect(
        withoutLineComments(readFileSync(path, "utf8")),
        path,
      ).not.toContain("createImageBitmap");
    }
  });

  it("never offers the bitmap path an alpha-declaring image on WebKit", () => {
    // The rule itself, as one expression, so a refactor that widens it has to
    // rewrite this line and say why. `image-decode.test.ts` exercises what it
    // does; this asserts it is still the thing being exercised.
    //
    // Rewritten once, and narrowed rather than widened: Firefox was measured
    // returning premultiplied pixels from `ImageDecoder`, so the UA rule is no
    // longer the only thing standing between an alpha-carrying plane and a
    // lossy path. `exact` is the startup measurement, and both conditions must
    // hold.
    const source = withoutLineComments(readFileSync(decodeModule, "utf8"));
    expect(source).toContain(
      "const allowBitmap = !info.declaresAlpha || (bitmapPermitted && exact.bitmap);",
    );
    expect(source).toContain("const bitmapPermitted = !isWebKit(userAgent);");
    // And the same for WebCodecs, which was the path that was trusted outright.
    expect(source).toContain(
      "const canUseImageDecoder = hasImageDecoder && exact.imageDecoder;",
    );
  });

  it("keeps the worker readback on the main thread's pixel-store state", () => {
    // The worker cannot import `readImagePixels` — it is stringified into a Blob
    // URL and may not close over anything — so the readback is duplicated there.
    // What must not diverge is the state that made the readback correct.
    const worker = readFileSync(decodeModule, "utf8");
    for (const line of [
      "UNPACK_COLORSPACE_CONVERSION_WEBGL",
      "UNPACK_PREMULTIPLY_ALPHA_WEBGL",
      "UNPACK_FLIP_Y_WEBGL",
      "RGBA8",
      'premultiplyAlpha: "none"',
      'colorSpaceConversion: "none"',
    ]) {
      expect(worker, line).toContain(line);
    }
  });

  it("keeps WebGPU uploads on the decoded pixel path", () => {
    const sceneLoader = readFileSync(
      resolve(sourceDirectory, "scene-loader.ts"),
      "utf8",
    );
    expect(withoutLineComments(sceneLoader)).not.toContain(
      "copyExternalImageToTexture",
    );
  });

  it("keeps the Safari-safe WebGL2 readback hardening", () => {
    const bundle = readFileSync(
      resolve(sourceDirectory, "sog-xt-bundle.ts"),
      "utf8",
    );
    for (const line of [
      "UNPACK_COLORSPACE_CONVERSION_WEBGL",
      "UNPACK_PREMULTIPLY_ALPHA_WEBGL",
      "UNPACK_FLIP_Y_WEBGL",
      "gl.RGBA8",
    ]) {
      expect(bundle).toContain(line);
    }
  });
});
