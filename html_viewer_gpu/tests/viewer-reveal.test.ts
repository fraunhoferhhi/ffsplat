import { describe, expect, it } from "vitest";

import {
  REVEAL_GROUPS,
  REVEAL_SKIP_MS,
  createRevealSchedule,
} from "../src/viewer-reveal.js";
import { PRESENTATION_STAGES } from "../src/viewer-presentation.js";

/** A clock the test moves by hand, so nothing here depends on wall time. */
const clock = (start = 0) => {
  let value = start;
  return {
    now: () => value,
    advance: (ms: number) => {
      value += ms;
    },
  };
};

const flatten = (groups: readonly (readonly string[])[]) => groups.flat();

describe("reveal groups", () => {
  it("covers every progressive stage exactly once", () => {
    const listed = flatten(REVEAL_GROUPS);
    expect([...listed].sort()).toEqual([...PRESENTATION_STAGES].sort());
    expect(new Set(listed).size).toBe(listed.length);
  });
});

describe("createRevealSchedule", () => {
  it("holds a group shut until its last member lands, then reveals it as one", () => {
    const time = clock(1_000);
    const schedule = createRevealSchedule({ reveal: true, now: time.now });

    time.advance(2_000);
    expect(schedule.settle("positionDetail")).toEqual([]);

    time.advance(500);
    const first = schedule.settle("baseColor");
    expect(first.map((entry) => entry.stage)).toEqual([
      "positionDetail",
      "baseColor",
    ]);
    // One timestamp for the whole group: a staggered set of starts is what this
    // replaces.
    expect(new Set(first.map((entry) => entry.startedAt))).toEqual(
      new Set([3_500]),
    );
  });

  it("reveals the second group only when the last of four has landed", () => {
    const time = clock();
    const schedule = createRevealSchedule({ reveal: true, now: time.now });
    time.advance(1_000);
    schedule.settle("positionDetail");
    schedule.settle("baseColor");

    for (const stage of ["opacity", "scales", "rotations"] as const) {
      time.advance(1_000);
      expect(schedule.settle(stage)).toEqual([]);
    }
    time.advance(1_000);
    const revealed = schedule.settle("sh");
    expect(revealed.map((entry) => entry.stage)).toEqual([
      "opacity",
      "scales",
      "rotations",
      "sh",
    ]);
    expect(revealed.every((entry) => entry.startedAt === 5_000)).toBe(true);
  });

  it("does not fade a group that arrived faster than the fade would take", () => {
    const time = clock();
    const schedule = createRevealSchedule({ reveal: true, now: time.now });
    schedule.settle("positionDetail");
    time.advance(REVEAL_SKIP_MS - 1);
    const revealed = schedule.settle("baseColor");
    expect(revealed).toHaveLength(2);
    expect(
      revealed.every((entry) => entry.startedAt === Number.NEGATIVE_INFINITY),
    ).toBe(true);
  });

  it("times each group from when it began waiting, not from the load", () => {
    const time = clock();
    const schedule = createRevealSchedule({ reveal: true, now: time.now });
    // A cached first group: instant.
    schedule.settle("positionDetail");
    time.advance(10);
    expect(schedule.settle("baseColor")[0].startedAt).toBe(
      Number.NEGATIVE_INFINITY,
    );
    // The second group is then timed from that moment. Ten milliseconds of the
    // first group's wait must not push it over the threshold.
    schedule.settle("opacity");
    schedule.settle("scales");
    schedule.settle("rotations");
    time.advance(REVEAL_SKIP_MS - 1);
    expect(schedule.settle("sh")[0].startedAt).toBe(Number.NEGATIVE_INFINITY);
  });

  it("fades a second group that took the time the first one did not", () => {
    const time = clock();
    const schedule = createRevealSchedule({ reveal: true, now: time.now });
    schedule.settle("positionDetail");
    schedule.settle("baseColor");
    schedule.settle("opacity");
    schedule.settle("scales");
    schedule.settle("rotations");
    time.advance(REVEAL_SKIP_MS + 1);
    expect(schedule.settle("sh")[0].startedAt).toBe(REVEAL_SKIP_MS + 1);
  });

  it("reveals every stage on its own, instantly, when reveal is off", () => {
    const time = clock();
    const schedule = createRevealSchedule({ reveal: false, now: time.now });
    for (const stage of PRESENTATION_STAGES) {
      time.advance(5_000);
      expect(schedule.settle(stage)).toEqual([
        { stage, startedAt: Number.NEGATIVE_INFINITY },
      ]);
    }
  });

  it("ignores a stage it has already settled", () => {
    const time = clock();
    const schedule = createRevealSchedule({ reveal: true, now: time.now });
    time.advance(5_000);
    schedule.settle("positionDetail");
    expect(schedule.settle("baseColor")).toHaveLength(2);
    // A retry that lands a second time must not re-fade the group.
    expect(schedule.settle("baseColor")).toEqual([]);
  });
});
