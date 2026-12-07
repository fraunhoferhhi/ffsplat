import type { RequiredSceneStage } from "./progressive-scene-loader.js";
import type {
  AttributeKey,
  AttributeState,
  ViewerChangeOrigin,
  ViewerControls,
} from "./viewer-contracts.js";
import {
  ATTRIBUTE_FADE_DURATION_MS,
  ATTRIBUTE_KEYS,
  STAGE_ATTRIBUTE_ROWS,
  attributeForStage,
  ViewerAttributes,
} from "./viewer-attributes.js";
import type { ViewerLifecycle } from "./viewer-lifecycle.js";
import { createRevealSchedule } from "./viewer-reveal.js";
import type { RevealSchedule } from "./viewer-reveal.js";
// Held after a reveal step's fade completes, before the next one starts, so the
// two steps read as two changes rather than one long crossfade.
export const REVEAL_PAUSE_MS = 1_000;
type Stage = RequiredSceneStage;
const STAGE_BY_ATTRIBUTE: ReadonlyMap<AttributeKey, Stage> = new Map(
  STAGE_ATTRIBUTE_ROWS.map((row) => [row.key, row.stage]),
);

export const requiredStagesForAttributes = (
  state: AttributeState,
): ReadonlySet<Stage> => {
  const stages = new Set<Stage>();
  for (const key of ATTRIBUTE_KEYS) {
    if (!state[key]) continue;
    const stage = STAGE_BY_ATTRIBUTE.get(key);
    // Every current attribute maps to a stage, but an unmapped one would put
    // `undefined` in the required set, and a stage that can never be marked
    // leaves the readiness promise pending forever — a swap that silently
    // never happens. Skipping is the safe failure.
    if (stage) stages.add(stage);
  }
  // Opacity decoding consumes the base-color plane as well.
  if (stages.has("opacity")) stages.add("baseColor");
  return stages;
};
const ATTRIBUTE_SEQUENCE_KEYS: readonly AttributeKey[] =
  STAGE_ATTRIBUTE_ROWS.map((row) => row.key);
interface SequenceStep {
  /**
   * Revealed together, in one step, sharing one fade. A progressive load's steps
   * are the two groups of `REVEAL_GROUPS`; the visitor's own reveal button still
   * walks one attribute at a time, because there the sequence IS the point.
   */
  readonly keys: readonly AttributeKey[];
  readonly ready: boolean;
  readonly enabled: boolean;
  /** Who asked for this step: progressive loading, or the visitor's button. */
  readonly origin?: ViewerChangeOrigin;
  /**
   * Reveal without a fade and without holding the queue afterwards. Set for a
   * group that arrived faster than a fade would take — from the cache, or over a
   * connection quick enough that there was no wait to cover.
   */
  readonly instant?: boolean;
}
export class ViewerStageStatus {
  private readonly readyStages = new Set<Stage>();
  private readonly revealQueue: SequenceStep[] = [];
  private attributes: ViewerAttributes | null = null;
  private controls: ViewerControls | null = null;
  private revealTimer = 0;
  private sequenceCancelled = false;
  private cancellationPending = false;
  /**
   * Which stages have landed and when their group may be revealed. Rebuilt per
   * load, because its per-group clock is meaningless across two of them.
   */
  private reveal!: RevealSchedule;

  constructor(
    private readonly lifecycle: ViewerLifecycle,
    private readonly immediateReveal = false,
    private restoredState: AttributeState | null = null,
  ) {
    // In the constructor body, not as a field initializer: a field initializer
    // runs before the parameter properties are assigned, and the schedule reads
    // the clock as it is built.
    this.reveal = this.newSchedule();
  }

  private newSchedule(): RevealSchedule {
    // The lifecycle's clock, not `performance.now()` directly: it is the one a
    // test can move by hand, and the skip rule is a timing decision.
    return createRevealSchedule({
      reveal: true,
      now: () => this.lifecycle.now(),
    });
  }

  markReady = (stage: Stage): void => {
    this.readyStages.add(stage);
    const key = attributeForStage(stage);
    if (this.attributes) {
      if (this.restoredState) {
        if (!this.attributes.getReadiness()[key])
          this.attributes.setReady(key, {
            enabled: this.restoredState[key],
            immediate: true,
          });
        return;
      }
      if (this.sequenceCancelled) {
        this.attributes.setReady(key, { enabled: false, immediate: true });
      } else {
        // A group at a time, not an attribute at a time. Six steps of
        // fade-then-pause took nineteen seconds to finish revealing a scene whose
        // planes were all in hand after one; two steps take six, and each of them
        // is a whole idea rather than one more attribute appearing.
        this.enqueue(this.reveal.settle(stage));
        this.revealNext();
      }
    }
  };
  beginLoading(preserved?: AttributeState): void {
    this.restoredState = preserved ?? null;
    this.readyStages.clear();
    this.revealQueue.length = 0;
    if (this.revealTimer) this.lifecycle.clearTimeout(this.revealTimer);
    this.revealTimer = 0;
    this.sequenceCancelled = false;
    this.cancellationPending = false;
    this.reveal = this.newSchedule();
    // Transition loads keep the current scene resident, so their
    // global attribute uniforms must not be blanked while the next scene loads.
    if (!preserved) this.attributes?.setPending(ATTRIBUTE_KEYS);
    this.syncAction();
  }
  preservedState(): AttributeState | undefined {
    // `attach` only runs when the build has attribute toggles, so a viewer
    // exported with `--no-attribute-toggles` reaches this on every scene
    // transition. There is then nothing to preserve, and asserting non-null
    // here turned that configuration into a failed scene load.
    if (!this.attributes) return undefined;
    const state = this.attributes.get();
    const readiness = this.attributes.getReadiness();
    for (const key of ATTRIBUTE_KEYS) {
      if (readiness[key]) continue;
      state[key] = this.restoredState?.[key] ?? !this.sequenceCancelled;
    }
    return state;
  }
  attach(attributes: ViewerAttributes, controls: ViewerControls): void {
    this.attributes = attributes;
    this.controls = controls;
    attributes.setPending(ATTRIBUTE_KEYS);
    if (this.restoredState) {
      for (const stage of this.readyStages) {
        const key = attributeForStage(stage);
        attributes.setReady(key, {
          enabled: this.restoredState[key],
          immediate: true,
        });
      }
      return;
    }
    // Stages that landed before there was anywhere to reveal them. Replayed
    // through the schedule so they group exactly as a live load would.
    for (const stage of this.readyStages)
      this.enqueue(this.reveal.settle(stage));
    this.revealNext();
  }
  toggleAll(): void {
    if (!this.attributes) return;
    if (this.revealTimer || this.revealQueue.length) {
      const queued = this.revealQueue.splice(0);
      this.sequenceCancelled = true;
      this.cancellationPending = true;
      for (const step of queued) {
        if (!step.ready) continue;
        for (const key of step.keys)
          this.attributes.setReady(key, {
            enabled: false,
            immediate: true,
            origin: "user",
          });
      }
      // Landed stages of a still incomplete group wait in the schedule, not in
      // the queue; release them too, or their switches stay pending for good.
      const readiness = this.attributes.getReadiness();
      for (const stage of this.readyStages) {
        const key = attributeForStage(stage);
        if (!readiness[key])
          this.attributes.setReady(key, {
            enabled: false,
            immediate: true,
            origin: "user",
          });
      }
      this.syncAction();
      return;
    }
    this.sequenceCancelled = false;
    const readiness = this.attributes.getReadiness();
    const state = this.attributes.get();
    const readyKeys = ATTRIBUTE_SEQUENCE_KEYS.filter((key) => readiness[key]);
    const enabled = !readyKeys.every((key) => state[key]);
    const orderedKeys = enabled ? readyKeys : [...readyKeys].reverse();
    const keys = orderedKeys.filter((key) => state[key] !== enabled);
    this.revealQueue.push(
      ...keys.map((key) => ({
        keys: [key],
        ready: false,
        enabled,
        origin: "user" as const,
      })),
    );
    this.revealNext();
  }
  syncAction(): void {
    if (!this.attributes || !this.controls) return;
    const readiness = this.attributes.getReadiness();
    const keys = ATTRIBUTE_SEQUENCE_KEYS.filter((key) => readiness[key]);
    const busy = Boolean(this.revealTimer || this.revealQueue.length);
    const button = this.controls.attributesActionButton;
    if (!button) return;
    button.disabled = keys.length === 0 || this.cancellationPending;
    button.textContent = this.cancellationPending
      ? "Finishing current attribute..."
      : busy
        ? "Updating attributes..."
        : keys.every((key) => this.attributes!.get()[key])
          ? "Hide attributes"
          : "Reveal attributes";
  }
  /**
   * Turn what the schedule revealed into at most one queue step.
   *
   * Empty while a group is still incomplete. A group the schedule marked instant
   * — it arrived faster than a fade would take — is enqueued as an instant step
   * rather than skipped, so it still passes through the queue in order and the
   * action button still reports it.
   */
  private enqueue(
    revealed: readonly { stage: Stage; startedAt: number }[],
  ): void {
    if (revealed.length === 0) return;
    this.revealQueue.push({
      keys: revealed.map((entry) => attributeForStage(entry.stage)),
      ready: true,
      enabled: true,
      instant: revealed[0].startedAt === Number.NEGATIVE_INFINITY,
    });
  }

  private revealNext(): void {
    if (this.revealTimer || !this.attributes) return;
    const step = this.revealQueue.shift();
    if (!step) {
      this.syncAction();
      return;
    }
    const immediate = this.immediateReveal || Boolean(step.instant);
    for (const key of step.keys) {
      if (step.ready)
        this.attributes.setReady(key, { immediate, origin: step.origin });
      else
        this.attributes.set(
          { [key]: step.enabled },
          { immediate },
          step.origin,
        );
    }
    this.syncAction();
    const delay = immediate ? 0 : ATTRIBUTE_FADE_DURATION_MS + REVEAL_PAUSE_MS;
    if (delay === 0) {
      this.revealNext();
      return;
    }
    this.revealTimer = this.lifecycle.setTimeout(() => {
      this.revealTimer = 0;
      this.cancellationPending = false;
      this.revealNext();
    }, delay);
    this.syncAction();
  }
}
