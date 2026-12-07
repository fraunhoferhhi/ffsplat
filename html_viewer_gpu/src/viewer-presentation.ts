import type { RequiredSceneStage } from "./progressive-scene-loader.js";
import type {
  ViewerOptions,
  ViewerPresentationConfig,
} from "./viewer-contracts.js";
import type { ViewerLifecycle } from "./viewer-lifecycle.js";
import { STAGE_ATTRIBUTE_ROWS } from "./viewer-attributes.js";

/**
 * Every stage a progressive scene loads after its bootstrap. A scene is
 * "complete" once all of them have arrived.
 */
export const PRESENTATION_STAGES: readonly RequiredSceneStage[] =
  STAGE_ATTRIBUTE_ROWS.map((row) => row.stage);

/**
 * Long enough that a slow connection still gets the complete scene it asked
 * for, short enough that a stalled stage cannot own the stage forever. Nothing
 * else bounds the wait: a stage that never resolves also never fails.
 */
export const DEFAULT_PRESENTATION_HOLD_MS = 20_000;

export interface ResolvedPresentation {
  /**
   * Stages that must settle — arrive or fail — before the first frame is
   * presented. Empty means present as soon as the coarse scene exists, which
   * is what every viewer did before this policy existed.
   */
  readonly requiredStages: ReadonlySet<RequiredSceneStage>;
  readonly holdTimeoutMs: number;
}

const isStage = (value: string): value is RequiredSceneStage =>
  (PRESENTATION_STAGES as readonly string[]).includes(value);

const stageSet = (
  value: ViewerPresentationConfig["requiredStages"],
): ReadonlySet<RequiredSceneStage> => {
  if (value === "complete") return new Set(PRESENTATION_STAGES);
  if (value === undefined || value === "bootstrap")
    return new Set<RequiredSceneStage>();
  return new Set(value);
};

/**
 * The URL parameter wins over the embedder's configuration, like every other
 * viewer flag: it is how a page under test asks for the other policy without
 * being re-exported.
 */
export const resolvePresentation = ({
  options,
  params,
}: {
  readonly options: ViewerOptions;
  readonly params: URLSearchParams;
}): ResolvedPresentation => {
  const requested = params.get("present");
  const fromParams = requested
    ? requested === "complete" || requested === "bootstrap"
      ? requested
      : requested.split(",").filter(isStage)
    : undefined;
  const holdTimeoutMs = Number(
    params.get("presentHoldMs") ??
      options.presentation?.holdTimeoutMs ??
      DEFAULT_PRESENTATION_HOLD_MS,
  );
  return {
    requiredStages: stageSet(
      fromParams ?? options.presentation?.requiredStages,
    ),
    holdTimeoutMs:
      Number.isFinite(holdTimeoutMs) && holdTimeoutMs > 0
        ? holdTimeoutMs
        : DEFAULT_PRESENTATION_HOLD_MS,
  };
};

export type PresentationReleaseReason = "immediate" | "stages" | "timeout";

export interface PresentationGate {
  /** True while the first frame is still being withheld. */
  readonly held: boolean;
  /** Why the gate opened, or null while it is still shut. */
  readonly releasedBy: PresentationReleaseReason | null;
  markReady(stage: RequiredSceneStage): void;
  release(reason: PresentationReleaseReason): void;
  /** Run once the gate is open — immediately if it already is. */
  onRelease(listener: () => void): void;
}

export const createPresentationGate = ({
  requiredStages,
  holdTimeoutMs,
  lifecycle,
}: ResolvedPresentation & {
  readonly lifecycle: ViewerLifecycle;
}): PresentationGate => {
  const pending = new Set(requiredStages);
  const listeners: (() => void)[] = [];
  let releasedBy: PresentationReleaseReason | null =
    pending.size === 0 ? "immediate" : null;
  let timer =
    releasedBy === null
      ? lifecycle.setTimeout(() => {
          timer = 0;
          gate.release("timeout");
        }, holdTimeoutMs)
      : 0;

  const settle = (stage: RequiredSceneStage): void => {
    pending.delete(stage);
    if (pending.size === 0) gate.release("stages");
  };

  const gate: PresentationGate = {
    get held() {
      return releasedBy === null;
    },
    get releasedBy() {
      return releasedBy;
    },
    markReady: settle,
    release(reason) {
      if (releasedBy !== null) return;
      releasedBy = reason;
      if (timer) lifecycle.clearTimeout(timer);
      timer = 0;
      for (const listener of listeners.splice(0)) listener();
    },
    onRelease(listener) {
      if (releasedBy !== null) listener();
      else listeners.push(listener);
    },
  };
  return gate;
};
