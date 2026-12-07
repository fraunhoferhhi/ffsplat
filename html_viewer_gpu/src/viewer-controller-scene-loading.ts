import type { ViewerLoadProgress } from "./backend-contracts.js";
import type { createLoadingOverlay } from "./loading-overlay.js";
import type { ViewerStageStatus } from "./viewer-stage-status.js";
import type { TransitionLoading } from "./viewer-transition-controller.js";
import type { ViewerLoadingStateOwner } from "./viewer-loading-state.js";

export const createSceneLoading = ({
  loadingOverlay,
  reportProgress,
  stageStatus,
  observable,
}: {
  readonly loadingOverlay: ReturnType<typeof createLoadingOverlay>;
  readonly reportProgress: (progress: ViewerLoadProgress) => void;
  readonly stageStatus: ViewerStageStatus;
  readonly observable: ViewerLoadingStateOwner;
}): (() => TransitionLoading) => {
  return (): TransitionLoading => {
    // Keep the outgoing scene's attribute uniforms while the incoming scene loads.
    stageStatus.beginLoading(stageStatus.preservedState());
    // A new attempt supersedes the last failure message, unless the context
    // is gone and nothing will render again.
    if (!observable.lost) loadingOverlay.clearFailure();
    // Transition progress is already represented by the per-attribute bars.
    const loading = loadingOverlay.begin(false);
    return {
      update(progress: ViewerLoadProgress): void {
        loading.update(progress);
        reportProgress(progress);
        observable.update(progress);
      },
      onStageReady: stageStatus.markReady,
      fail: (error: unknown) => {
        console.error("Scene load failed:", error);
        observable.failed(error);
      },
      finish: (success?: boolean) => {
        observable.finish(success);
        loading.finish(success);
      },
    };
  };
};
