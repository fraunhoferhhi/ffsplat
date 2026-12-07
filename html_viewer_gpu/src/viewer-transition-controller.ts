import type {
  BackendSceneHandle,
  Color4,
  RendererBackend,
  SceneSource,
  ViewerLoadProgress,
} from "./backend-contracts.js";
import type { TransitionOptions } from "./viewer-contracts.js";
import type { RequiredSceneStage } from "./progressive-scene-loader.js";
import { clampBackgroundColor } from "./background-color.js";
import {
  smoothstep,
  webGpuTransitionFrame,
} from "./viewer-transition-timeline.js";

export interface TransitionLoading {
  update(progress: ViewerLoadProgress): void;
  onStageReady?(stage: RequiredSceneStage): void;
  fail(error: unknown): void;
  finish(success?: boolean): void;
}

export interface ViewerTransitionHost {
  readonly backend: RendererBackend;
  readonly clearColor: Color4;
  beginLoading(): TransitionLoading;
  resetPresentation(): void;
  requestRender(): void;
}

export interface CurrentScene {
  readonly source: SceneSource;
  readonly handle: BackendSceneHandle;
}

interface TransitionState {
  readonly outgoing: BackendSceneHandle;
  readonly incoming: BackendSceneHandle;
  readonly durationMs: number;
  readonly startMs: number;
  readonly fromColor: number[];
  readonly toColor: number[];
  readonly targetSource: SceneSource;
  readonly completeWork: () => void;
}

interface TransitionOperation {
  skip: boolean;
  readonly generation: number;
  readonly loadController: AbortController;
  work: Promise<void>;
  readonly settle: (error?: Error) => void;
}

/** Wait for backend readiness without letting an obsolete worker block the
 * serialized transition queue forever. `false` means the owning operation was
 * aborted; readiness failures still reject normally. */
const waitForReadiness = async (
  readiness: Promise<void> | undefined,
  signal: AbortSignal,
): Promise<boolean> => {
  if (!readiness) return true;
  if (signal.aborted) return false;
  let onAbort!: () => void;
  const aborted = new Promise<false>((resolve) => {
    onAbort = () => resolve(false);
    signal.addEventListener("abort", onAbort, { once: true });
  });
  try {
    return await Promise.race([readiness.then(() => true as const), aborted]);
  } finally {
    signal.removeEventListener("abort", onAbort);
  }
};

export class ViewerTransitionController {
  private generation = 0;
  private destroyed = false;
  private state: TransitionState | null = null;
  private operation: TransitionOperation | null = null;

  constructor(
    private readonly host: ViewerTransitionHost,
    private currentScene: CurrentScene,
  ) {}

  current(): CurrentScene {
    return this.currentScene;
  }

  replaceCurrent(source: SceneSource, handle: BackendSceneHandle): void {
    this.currentScene = { source, handle };
  }

  get active(): boolean {
    return this.operation !== null;
  }

  get animating(): boolean {
    return this.state !== null;
  }

  to(source: SceneSource, options: TransitionOptions = {}): Promise<void> {
    if (this.destroyed) return Promise.resolve();
    if (this.operation) {
      this.operation.skip = true;
      this.operation.loadController.abort();
      if (this.state) void this.finish();
    }

    const previous = this.operation?.work ?? Promise.resolve();
    let settleDone!: () => void;
    let settleFailed!: (error: Error) => void;
    let settled = false;
    const done = new Promise<void>((resolve, reject) => {
      settleDone = resolve;
      settleFailed = reject;
    });
    const settle = (error?: Error): void => {
      if (settled) return;
      settled = true;
      if (error) settleFailed(error);
      else settleDone();
    };
    const operation: TransitionOperation = {
      skip: false,
      generation: this.generation,
      loadController: new AbortController(),
      work: Promise.resolve(),
      settle,
    };
    const work = previous.then(() => this.run(source, options, operation));
    operation.work = work;
    this.operation = operation;
    void work
      .then(
        () => settle(),
        (error: unknown) =>
          settle(error instanceof Error ? error : new Error(String(error))),
      )
      .finally(() => {
        if (this.operation === operation) this.operation = null;
      });
    return done;
  }

  cancel(): void {
    this.generation += 1;
    this.cancelActiveState();
    this.operation?.loadController.abort();
    this.operation?.settle();
    this.operation = null;
  }

  update(now: number): boolean {
    const transition = this.state;
    if (!transition) return false;
    const elapsed = now - transition.startMs;
    const amount =
      transition.durationMs === 0
        ? 1
        : Math.min(1, Math.max(0, elapsed / transition.durationMs));
    const smooth = smoothstep(amount);
    if (this.host.backend.kind === "webgpu") {
      const frame = webGpuTransitionFrame(amount);
      // This is a multiplier on the user's global scales fade. A value of 1
      // therefore restores the user's state, including scales switched off.
      this.host.backend.setMorph(0, frame.morphT, frame.outgoingScaleFade);
      this.host.backend.setMorph(1, frame.morphT, frame.incomingScaleFade);
      // Keep density smooth without cross-fading the geometry during flight.
      this.host.backend.setFade(0, frame.outgoingFade);
      this.host.backend.setFade(1, frame.incomingFade);
    } else {
      this.host.backend.setFade(0, 1 - smooth);
      this.host.backend.setFade(1, smooth);
    }
    for (let index = 0; index < 3; index += 1) {
      this.host.clearColor[index] =
        transition.fromColor[index] +
        (transition.toColor[index] - transition.fromColor[index]) * smooth;
    }
    if (amount === 1) void this.finish();
    return true;
  }

  destroy(): void {
    if (this.destroyed) return;
    this.destroyed = true;
    this.generation += 1;
    this.cancelActiveState();
    this.operation?.loadController.abort();
    this.operation?.settle();
    this.operation = null;
  }

  private stale(operation: TransitionOperation): boolean {
    return this.destroyed || operation.generation !== this.generation;
  }

  private async run(
    source: SceneSource,
    {
      duration = 1.5,
      background = null,
      requiredStages,
      onStart,
    }: TransitionOptions,
    operation: TransitionOperation,
  ): Promise<void> {
    if (this.stale(operation)) return;
    const targetColor = background
      ? clampBackgroundColor(background)
      : this.host.clearColor.slice(0, 3);
    const loading = this.host.beginLoading();
    let incoming: BackendSceneHandle | undefined;
    try {
      incoming = await this.host.backend.loadScene(source, {
        signal: operation.loadController.signal,
        progressiveReveal: false,
        requiredStages,
        onProgress: (progress) => loading.update(progress),
        onStageReady: (stage) => loading.onStageReady?.(stage),
      });
      await Promise.all([
        // An outgoing scene whose own load failed will not get any readier.
        this.currentScene.handle.morphReady?.catch(() => undefined),
        incoming.morphReady,
      ]);
      // A scene can be morph-ready while later manifest stages are still
      // arriving. Keep the old scene visible and one loading owner alive until
      // the complete progressive stream has settled.
      if (
        !(await waitForReadiness(
          incoming.streamComplete,
          operation.loadController.signal,
        ))
      ) {
        this.host.backend.destroyScene(incoming);
        loading.finish(false);
        return;
      }
    } catch (error) {
      if (incoming) this.host.backend.destroyScene(incoming);
      if (this.stale(operation) || operation.skip) {
        loading.finish(false);
        return;
      }
      loading.fail(error);
      loading.finish(false);
      throw error;
    }
    if (this.stale(operation) || operation.skip) {
      this.host.backend.destroyScene(incoming);
      loading.finish(false);
      return;
    }

    const outgoing = this.currentScene.handle;
    this.host.backend.setScenes([
      { handle: outgoing, fade: 1 },
      { handle: incoming, fade: 0 },
    ]);
    this.host.resetPresentation();
    // WebGL2 sorts in a worker. Its freshly allocated order buffer is identity
    // ordered, so prime one invisible frame and wait for the first real (or
    // confirmed unchanged) order before the incoming scene can gain opacity.
    if (incoming.firstSortReady) {
      this.host.requestRender();
      if (
        !(await waitForReadiness(
          incoming.firstSortReady,
          operation.loadController.signal,
        ))
      ) {
        this.host.backend.setScenes([
          { handle: this.currentScene.handle, fade: 1 },
        ]);
        this.host.backend.destroyScene(incoming);
        this.host.resetPresentation();
        this.host.requestRender();
        loading.finish(false);
        return;
      }
    }
    await this.host.backend.whenIdle();
    if (this.stale(operation) || operation.skip) {
      this.host.backend.destroyScene(incoming);
      loading.finish(false);
      return;
    }
    loading.finish();

    let completeWork!: () => void;
    const done = new Promise<void>((resolve) => {
      completeWork = resolve;
    });
    onStart?.();
    this.state = {
      outgoing,
      incoming,
      durationMs: Math.max(0, duration * 1000),
      startMs: performance.now(),
      fromColor: this.host.clearColor.slice(0, 3),
      toColor: targetColor,
      targetSource: source,
      completeWork,
    };
    if (operation.skip) await this.finish();
    else this.host.requestRender();
    await done;
  }

  private async finish(): Promise<void> {
    const transition = this.state;
    if (!transition) return;
    const finishGeneration = this.generation;
    this.state = null;
    for (let index = 0; index < 3; index += 1) {
      this.host.clearColor[index] = transition.toColor[index];
    }
    this.host.backend.setScenes([{ handle: transition.incoming, fade: 1 }]);
    this.replaceCurrent(transition.targetSource, transition.incoming);
    this.host.resetPresentation();
    this.host.requestRender();
    try {
      await this.host.backend.whenIdle();
      if (!this.destroyed && finishGeneration === this.generation) {
        this.host.backend.destroyScene(transition.outgoing);
      }
    } catch (error) {
      if (!this.destroyed && finishGeneration === this.generation) throw error;
    } finally {
      transition.completeWork();
    }
  }

  private cancelActiveState(): void {
    const transition = this.state;
    if (!transition) return;
    this.state = null;
    this.host.backend.destroyScene(transition.incoming);
    transition.completeWork();
  }
}
