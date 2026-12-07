import type { RequiredSceneStage } from "./progressive-scene-loader.js";

export const MORPH_READY_STAGES = new Set<RequiredSceneStage>([
  "positionDetail",
  "baseColor",
  "opacity",
  "scales",
]);

export const createMorphReadiness = (
  requiredStages: ReadonlySet<RequiredSceneStage> = MORPH_READY_STAGES,
) => {
  const required = new Set(requiredStages);
  const ready = new Set<RequiredSceneStage>();
  let resolve!: () => void;
  let reject!: (error: unknown) => void;
  const promise = new Promise<void>((resolvePromise, rejectPromise) => {
    resolve = resolvePromise;
    reject = rejectPromise;
  });
  // Initial-scene loads have nobody awaiting this promise. Keep a failed load
  // from becoming an unhandled rejection while preserving it for a transition.
  void promise.catch(() => {});
  if (ready.size === required.size) resolve();
  return {
    get promise(): Promise<void> {
      return promise;
    },
    mark(stage: RequiredSceneStage): void {
      if (!required.has(stage)) return;
      ready.add(stage);
      if (ready.size === required.size) resolve();
    },
    fail(error: unknown): void {
      reject(error);
    },
  };
};
