import {
  sortWorkerMain,
  type SortWorkerInboundMessage,
  type SortWorkerOutboundMessage,
} from "./sort-worker-main.js";

export interface SorterTransport {
  readonly sortTimeMs: number;
  readonly firstSortReady: Promise<void>;
  setPositions(positionDetailFade: number): void;
  updatePositions(): void;
  requestSort(cameraPos: readonly number[], viewDir: readonly number[]): void;
  terminate(): void;
}

export interface SorterTransportOptions {
  readonly fullPositions: Float32Array<ArrayBuffer>;
  readonly positionDetailDelta: Float32Array<ArrayBuffer>;
  readonly count: number;
  readonly canApplyOrder: () => boolean;
  readonly applyOrder: (
    order: Uint32Array<ArrayBuffer>,
    sortTimeMs: number,
  ) => void;
  readonly onSortApplied?: () => void;
}

const livePositions = (
  fullPositions: Float32Array<ArrayBuffer>,
  positionDetailDelta: Float32Array<ArrayBuffer>,
  positionDetailFade: number,
): Float32Array<ArrayBuffer> => {
  const positions = new Float32Array(fullPositions.length);
  for (let index = 0; index < positions.length; index += 1) {
    const detail = positionDetailDelta[index];
    positions[index] =
      fullPositions[index] - detail + detail * positionDetailFade;
  }
  return positions;
};

export const createSorterTransport = (
  options: SorterTransportOptions,
): SorterTransport => {
  let requestedGeneration = 0;
  let appliedGeneration = 0;
  let sortTimeMs = 0;
  let workerPositionDetailFade = 1;
  let resolveFirstSort!: () => void;
  let firstSortSettled = false;
  const firstSortReady = new Promise<void>((resolve) => {
    resolveFirstSort = resolve;
  });
  const settleFirstSort = () => {
    if (firstSortSettled) return;
    firstSortSettled = true;
    resolveFirstSort();
  };
  const workerUrl = URL.createObjectURL(
    new Blob([`(${sortWorkerMain.toString()})(self);`], {
      type: "text/javascript",
    }),
  );
  const worker = new Worker(workerUrl);
  URL.revokeObjectURL(workerUrl);
  worker.addEventListener(
    "message",
    (event: MessageEvent<SortWorkerOutboundMessage>) => {
      const message = event.data;
      if (message.type === "order") {
        if (
          options.canApplyOrder() &&
          message.generation >= appliedGeneration
        ) {
          options.applyOrder(message.order, message.sortTimeMs);
          appliedGeneration = message.generation;
          sortTimeMs = message.sortTimeMs;
          options.onSortApplied?.();
        }
        // Even an order that cannot be applied belongs to a scene whose
        // context or lifetime has ended. Release readiness so stale transition
        // work can observe cancellation instead of waiting on a dead worker.
        settleFirstSort();
        const returned: SortWorkerInboundMessage = {
          type: "return",
          buffer: message.order.buffer,
        };
        worker.postMessage(returned, [message.order.buffer]);
      } else if (message.type === "unchanged") {
        appliedGeneration = Math.max(appliedGeneration, message.generation);
        settleFirstSort();
      }
    },
  );
  const workerPositions = livePositions(
    options.fullPositions,
    options.positionDetailDelta,
    workerPositionDetailFade,
  );
  const initMessage: SortWorkerInboundMessage = {
    type: "init",
    positions: workerPositions,
    count: options.count,
  };
  worker.postMessage(initMessage, [workerPositions.buffer]);

  return {
    get sortTimeMs() {
      return sortTimeMs;
    },
    firstSortReady,

    setPositions(positionDetailFade) {
      // Keep the worker on settled positions during the fade; depth-order error is sub-voxel.
      if (positionDetailFade !== 0 && positionDetailFade !== 1) return;
      if (workerPositionDetailFade === positionDetailFade) return;
      const positions = livePositions(
        options.fullPositions,
        options.positionDetailDelta,
        positionDetailFade,
      );
      const message: SortWorkerInboundMessage = {
        type: "positions",
        positions,
      };
      worker.postMessage(message, [positions.buffer]);
      workerPositionDetailFade = positionDetailFade;
    },

    updatePositions() {
      const positions = livePositions(
        options.fullPositions,
        options.positionDetailDelta,
        workerPositionDetailFade,
      );
      const message: SortWorkerInboundMessage = {
        type: "positions",
        positions,
      };
      worker.postMessage(message, [positions.buffer]);
    },

    requestSort(cameraPos, viewDir) {
      requestedGeneration += 1;
      const request: SortWorkerInboundMessage = {
        type: "sort",
        cameraPos,
        viewDir,
        generation: requestedGeneration,
      };
      worker.postMessage(request);
    },

    terminate() {
      settleFirstSort();
      worker.terminate();
    },
  };
};
