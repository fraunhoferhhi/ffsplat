import type { BackendInternals } from "./backend-contracts.js";
import { readbackBuffer } from "./webgpu/readback.js";

const decodeFloat16 = (bits: number): number => {
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits >>> 10) & 0x1f;
  const fraction = bits & 0x03ff;
  if (exponent === 0) return sign * 2 ** -14 * (fraction / 1024);
  if (exponent === 0x1f) return fraction ? Number.NaN : sign * Infinity;
  return sign * 2 ** (exponent - 15) * (1 + fraction / 1024);
};
export const countNonBlackPixels = (
  pixels: Uint8Array,
  width: number,
  height: number,
  bytesPerRow = width * 4,
): number => {
  let count = 0;
  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const offset = y * bytesPerRow + x * 4;
      if (pixels[offset] || pixels[offset + 1] || pixels[offset + 2])
        count += 1;
    }
  }
  return count;
};
export const readScenePixels = async (
  internals: BackendInternals,
  renderFrame: () => void,
): Promise<{ width: number; height: number; nonBlackPixels: number }> => {
  const { width, height, rgba } = await readSceneRgba(internals, renderFrame);
  return {
    width,
    height,
    nonBlackPixels: countNonBlackPixels(rgba, width, height),
  };
};

export const readSceneRgba = async (
  internals: BackendInternals,
  renderFrame: () => void,
): Promise<{ width: number; height: number; rgba: Uint8Array }> => {
  if (internals.kind === "webgl2") {
    const gl = internals.gl!;
    const { width, height } = gl.canvas;
    const bottomUp = new Uint8Array(width * height * 4);
    const rgba = new Uint8Array(bottomUp.length);
    // Draw a fresh frame rather than relying on a retained one: the context is
    // created without preserveDrawingBuffer, so the default framebuffer is only
    // defined until this frame is composited. Nothing may yield to the event
    // loop between here and readPixels — a later `await` in between would read
    // an all-black canvas, with no error to point at it.
    renderFrame();
    gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, bottomUp);
    const rowBytes = width * 4;
    for (let y = 0; y < height; y += 1) {
      rgba.set(
        bottomUp.subarray(y * rowBytes, (y + 1) * rowBytes),
        (height - y - 1) * rowBytes,
      );
    }
    return { width, height, rgba };
  }
  const texture = internals.presenter!.getSceneTexture()!;
  const { device } = internals;
  const float16 = internals.presenter!.sceneFormat === "rgba16float";
  const bytesPerPixel = float16 ? 8 : 4;
  const bytesPerRow = Math.ceil((texture.width * bytesPerPixel) / 256) * 256;
  const rgba = await readbackBuffer(
    device!,
    { size: bytesPerRow * texture.height },
    (buffer, encoder) => {
      encoder.copyTextureToBuffer(
        { texture },
        { buffer, bytesPerRow, rowsPerImage: texture.height },
        { width: texture.width, height: texture.height },
      );
    },
    (range) => {
      const padded = new Uint8Array(range);
      const pixels = new Uint8Array(texture.width * texture.height * 4);
      if (float16) {
        const view = new DataView(
          padded.buffer,
          padded.byteOffset,
          padded.byteLength,
        );
        for (let y = 0; y < texture.height; y += 1) {
          for (let x = 0; x < texture.width; x += 1) {
            for (let channel = 0; channel < 4; channel += 1) {
              const source = y * bytesPerRow + x * 8 + channel * 2;
              const value = decodeFloat16(view.getUint16(source, true));
              pixels[(y * texture.width + x) * 4 + channel] =
                Math.min(1, Math.max(0, value)) * 255;
            }
          }
        }
      } else {
        for (let y = 0; y < texture.height; y += 1) {
          pixels.set(
            padded.subarray(
              y * bytesPerRow,
              y * bytesPerRow + texture.width * 4,
            ),
            y * texture.width * 4,
          );
        }
      }
      return pixels;
    },
  );
  const result = {
    width: texture.width,
    height: texture.height,
    rgba,
  };
  return result;
};
