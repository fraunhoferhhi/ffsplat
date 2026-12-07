import { clamp } from "./math.js";
import type { Color4 } from "./backend-contracts.js";

/**
 * Scene backgrounds are display-space components in [0, 1].
 *
 * Out-of-range components are a units mistake (0-255 colour is the usual one)
 * and they are not harmless. An `rgba8unorm` accumulation target clamps both
 * the clear value and every blend result, so the mistake is invisible there.
 * An `rgba16float` target does not: the premultiplied `dst = src + (1 - a) * dst`
 * term keeps carrying the oversized background, and the frame saturates to it
 * everywhere the accumulated opacity is not close to 1. Clamping at the source
 * keeps the two accumulation formats agreeing on what a scene looks like.
 */
export const clampBackgroundColor = (
  color: readonly number[],
): [number, number, number] => {
  const clamped: [number, number, number] = [0, 0, 0];
  let outOfRange = false;
  for (let index = 0; index < 3; index += 1) {
    const value = color[index] ?? 0;
    if (!Number.isFinite(value)) {
      outOfRange = true;
      continue;
    }
    if (value < 0 || value > 1) outOfRange = true;
    clamped[index] = clamp(value, 0, 1);
  }
  if (outOfRange) {
    console.warn(
      `ffsplat: background colour [${Array.from(color)
        .slice(0, 3)
        .join(
          ", ",
        )}] is outside [0, 1] and was clamped. Background components are floats from 0 to 1, not 0 to 255.`,
    );
  }
  return clamped;
};

export const toClearColor = (color: readonly number[]): Color4 => {
  const [r, g, b] = clampBackgroundColor(color);
  return [r, g, b, 1];
};
