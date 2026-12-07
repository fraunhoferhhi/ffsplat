import type { RequiredSceneStage } from "./progressive-scene-loader.js";

/**
 * How a progressive scene becomes visible.
 *
 * A scene arrives in six stages after its bootstrap, and each one used to begin
 * its own fade the moment it landed. Six independent fades over one scene reads
 * as the representation assembling itself part by part, which is interesting once
 * and confusing afterwards: a viewer cannot tell a load in progress from a scene
 * that is missing an attribute.
 *
 * So the stages reveal in **two groups**, and a group's fade starts only when its
 * last member has landed:
 *
 *   1. detail and colour — the point cloud becomes the real geometry and gains
 *      its base colour;
 *   2. everything that turns a point into a splat — opacity, scale, rotation and
 *      view-dependent colour.
 *
 * The purpose is to cover download latency, so a group that had no latency to
 * cover does not fade at all. `skipMs` is that test: a group whose stages all
 * arrived within it — from the cache, or over a fast enough connection — is
 * revealed instantly, because a fade there only delays a scene that was already
 * there. It is measured per group from when that group became the one being
 * waited for, so a cached first group does not make the second one fade for
 * having "taken" the time the first one did not.
 */
export const REVEAL_GROUPS: readonly (readonly RequiredSceneStage[])[] = [
  ["positionDetail", "baseColor"],
  ["opacity", "scales", "rotations", "sh"],
];

/**
 * Long enough to cover a decode and a same-origin cache hit, short enough that
 * anything a visitor would notice as a wait still gets its fade.
 */
export const REVEAL_SKIP_MS = 300;

/** One stage, and the timestamp its fade should be measured from. */
export interface RevealedStage {
  readonly stage: RequiredSceneStage;
  /**
   * `Number.NEGATIVE_INFINITY` means "already fully revealed": the fade curve
   * evaluates to 1 for it on the next frame with no animation at all.
   */
  readonly startedAt: number;
}

export interface RevealScheduleOptions {
  /**
   * False for a load that must not animate — a scene morph, or a visitor who
   * asked for reduced motion. Every stage then reveals instantly, on its own.
   */
  readonly reveal: boolean;
  readonly now: () => number;
  readonly skipMs?: number;
}

export interface RevealSchedule {
  /**
   * Record a stage that landed, and return the stages whose fade begins now.
   *
   * Empty until the last member of the stage's group has landed; then one entry
   * per member of that group, all sharing one timestamp, so the group fades as
   * one thing rather than as a staggered set.
   */
  settle(stage: RequiredSceneStage): readonly RevealedStage[];
}

const INSTANT = Number.NEGATIVE_INFINITY;

export const createRevealSchedule = ({
  reveal,
  now,
  skipMs = REVEAL_SKIP_MS,
}: RevealScheduleOptions): RevealSchedule => {
  const pending = REVEAL_GROUPS.map((group) => new Set(group));
  // The clock each group is timed from: the load's start for the first, and the
  // previous group's completion for the ones after it.
  let waitingSince = now();
  return {
    settle(stage) {
      if (!reveal) return [{ stage, startedAt: INSTANT }];
      const index = pending.findIndex((group) => group.has(stage));
      if (index < 0) return [];
      const group = pending[index];
      group.delete(stage);
      if (group.size > 0) return [];
      const at = now();
      const startedAt = at - waitingSince < skipMs ? INSTANT : at;
      waitingSince = at;
      return REVEAL_GROUPS[index].map((member) => ({
        stage: member,
        startedAt,
      }));
    },
  };
};
