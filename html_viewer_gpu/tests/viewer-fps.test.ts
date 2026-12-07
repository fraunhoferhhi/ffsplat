import { describe, expect, it } from "vitest";

import { createRenderedFpsCounter } from "../src/viewer-fps.js";
import {
  ViewerLifecycle,
  type LifecycleClock,
} from "../src/viewer-lifecycle.js";

const idleClock: LifecycleClock = {
  requestAnimationFrame: () => 0,
  cancelAnimationFrame: () => undefined,
  setTimeout: () => 1,
  clearTimeout: () => undefined,
};

const createCounter = () => {
  const output = { textContent: "" } as HTMLElement;
  const lifecycle = new ViewerLifecycle(idleClock);
  return {
    output,
    counter: createRenderedFpsCounter(output, lifecycle),
    reported: () => Number.parseInt(output.textContent ?? "", 10),
  };
};

// Sixteen milliseconds apart, i.e. a 60 Hz display, for long enough to pass
// the counter's 250 ms display throttle.
const driveFrames = (
  mark: (time: number) => void,
  count: number,
  start = 0,
): number => {
  let time = start;
  for (let index = 0; index < count; index += 1) {
    time += 16;
    mark(time);
  }
  return time;
};

describe("rendered fps counter", () => {
  it("reports the display rate for evenly spaced frames", () => {
    const { counter, reported } = createCounter();

    driveFrames((time) => counter.markFrame(time), 30);

    expect(reported()).toBeGreaterThanOrEqual(58);
    expect(reported()).toBeLessThanOrEqual(64);
  });

  // The defect this guards: the readout counted render invocations, so extra
  // renders inside one browser frame made the number climb as the viewer got
  // slower -- it read 430 fps while the picture was crawling. Callers now pass
  // the animation-frame timestamp, which repeats within a frame, so repeats
  // have to be ignored rather than folded into the average.
  it("ignores duplicate renders inside one animation frame", () => {
    const { counter, reported } = createCounter();

    let time = driveFrames((next) => counter.markFrame(next), 30);
    const steady = reported();

    // Five extra renders in each of the next twenty frames.
    for (let frame = 0; frame < 20; frame += 1) {
      time += 16;
      for (let repeat = 0; repeat < 6; repeat += 1) counter.markFrame(time);
    }

    expect(reported()).toBe(steady);
    expect(reported()).toBeLessThanOrEqual(64);
  });
});
