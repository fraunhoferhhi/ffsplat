import { mapReadbackBuffer } from "./webgpu/readback.js";

/**
 * GPU frame timer using timestamp queries.
 * Maintains a rolling average of per-stage timings.
 */
export interface FrameTiming {
  readonly current: Readonly<Record<string, number>>;
  readonly average: Readonly<Record<string, number>>;
}

export interface FrameTimer {
  timestampWrites(stageName: string): GPUComputePassTimestampWrites | undefined;
  writeZero(encoder: GPUCommandEncoder, stageName: string): void;
  resolve(encoder: GPUCommandEncoder): boolean;
  readInto(callback: (timing: FrameTiming) => void): Promise<boolean>;
}

export const createFrameTimer = (
  device: GPUDevice,
  stageNames: readonly string[],
): FrameTimer => {
  const hasTimestampQuery = device.features.has("timestamp-query");

  if (!hasTimestampQuery) {
    // Stub implementation when timestamp-query is unavailable
    return {
      timestampWrites: () => undefined,
      writeZero: () => {},
      resolve: () => false,
      readInto: () => Promise.resolve(false),
    };
  }

  const stageCount = stageNames.length;
  const queryCount = stageCount * 2; // 2 timestamps per stage (begin, end)

  const querySet = device.createQuerySet({
    type: "timestamp",
    count: queryCount,
  });

  const queryBuffer = device.createBuffer({
    size: queryCount * 8, // 8 bytes per u64 timestamp
    usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
    mappedAtCreation: false,
  });

  const stagingBuffer = device.createBuffer({
    size: queryCount * 8,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });

  // Rolling average: maintain last 60 frames of per-stage timings
  const frameHistoryMs = new Map<string, number[]>();
  for (const stageName of stageNames) {
    frameHistoryMs.set(stageName, []);
  }
  const MAX_HISTORY = 60;

  let readPending = false;

  return {
    timestampWrites(stageName: string): GPUComputePassTimestampWrites {
      const stageIdx = stageNames.indexOf(stageName);
      if (stageIdx === -1) {
        throw new Error(`Unknown stage: ${stageName}`);
      }

      const beginIdx = stageIdx * 2;
      const endIdx = stageIdx * 2 + 1;

      return {
        querySet,
        beginningOfPassWriteIndex: beginIdx,
        endOfPassWriteIndex: endIdx,
      };
    },

    writeZero(encoder: GPUCommandEncoder, stageName: string): void {
      const stageIdx = stageNames.indexOf(stageName);
      if (stageIdx === -1) {
        throw new Error(`Unknown stage: ${stageName}`);
      }
      // encoder.writeTimestamp() was removed from the WebGPU spec (stable
      // Chrome throws); an empty pass with timestampWrites is the portable
      // way to record a zero-span stage.
      const pass = encoder.beginComputePass({
        timestampWrites: {
          querySet,
          beginningOfPassWriteIndex: stageIdx * 2,
          endOfPassWriteIndex: stageIdx * 2 + 1,
        },
      });
      pass.end();
    },

    resolve(encoder: GPUCommandEncoder): boolean {
      if (readPending) {
        return false;
      }
      encoder.resolveQuerySet(querySet, 0, queryCount, queryBuffer, 0);
      encoder.copyBufferToBuffer(
        queryBuffer,
        0,
        stagingBuffer,
        0,
        queryCount * 8,
      );
      return true;
    },

    async readInto(callback: (timing: FrameTiming) => void): Promise<boolean> {
      if (readPending) {
        return false;
      }
      readPending = true;
      try {
        return await mapReadbackBuffer(stagingBuffer, (buffer) => {
          const timestamps = new BigUint64Array(buffer);

          // Convert timestamps to milliseconds and compute per-stage deltas
          const stageMs: Record<string, number> = {};
          for (let i = 0; i < stageCount; i++) {
            const beginNs = Number(timestamps[i * 2]);
            const endNs = Number(timestamps[i * 2 + 1]);
            const deltaMs = (endNs - beginNs) / 1_000_000;
            stageMs[stageNames[i]] = deltaMs;

            // Add to rolling history
            const history = frameHistoryMs.get(stageNames[i])!;
            history.push(deltaMs);
            if (history.length > MAX_HISTORY) {
              history.shift();
            }
          }

          // Compute averages
          const stageAvgMs: Record<string, number> = {};
          for (const stageName of stageNames) {
            const history = frameHistoryMs.get(stageName)!;
            const avg =
              history.length > 0
                ? history.reduce((a, b) => a + b, 0) / history.length
                : 0;
            stageAvgMs[stageName] = avg;
          }

          callback({ current: stageMs, average: stageAvgMs });
          return true;
        });
      } finally {
        readPending = false;
      }
    },
  };
};

/**
 * Create a fixed-position HUD overlay for timing display.
 */
export interface TimingHud {
  markFrame(): void;
  update(
    stageTiming: Readonly<Record<string, number>>,
    sortWindow?: { readonly sorts: number; readonly frames: number } | null,
  ): void;
  destroy(): void;
}

export const createHud = (): TimingHud => {
  const div = document.createElement("div");
  div.id = "timing-hud";
  div.style.cssText = `
    position: fixed;
    top: 10px;
    left: 10px;
    background: rgba(0, 0, 0, 0.7);
    color: #0f0;
    font-family: monospace;
    font-size: 12px;
    padding: 8px;
    border-radius: 4px;
    pointer-events: none;
    z-index: 9999;
  `;
  document.body.appendChild(div);

  // Wall-clock frame-to-frame time (EMA over continuously rendered frames).
  // On Metal the per-pass GPU timestamps include pipeline/present stalls, so
  // this line is the ground truth for actual frame rate.
  let lastFrameWallMs = 0;
  let wallEmaMs = 0;

  return {
    markFrame(): void {
      const now = performance.now();
      if (lastFrameWallMs > 0) {
        const dt = now - lastFrameWallMs;
        // Reset the EMA after an idle gap (on-demand loop renders sparsely).
        wallEmaMs = dt > 250 ? 0 : wallEmaMs ? wallEmaMs * 0.9 + dt * 0.1 : dt;
      }
      lastFrameWallMs = now;
    },

    update(
      stageTiming: Readonly<Record<string, number>>,
      sortWindow: {
        readonly sorts: number;
        readonly frames: number;
      } | null = null,
    ): void {
      let html = "";
      for (const [stage, time] of Object.entries(stageTiming)) {
        html += `${stage}: ${time.toFixed(2)}ms<br>`;
      }
      if (wallEmaMs > 0) {
        html += `frame: ${wallEmaMs.toFixed(1)}ms (${(1000 / wallEmaMs).toFixed(
          0,
        )} fps)<br>`;
      }
      if (sortWindow) {
        html += `sorts/frames (1s): ${sortWindow.sorts}/${sortWindow.frames}<br>`;
      }
      div.innerHTML = html;
    },

    destroy(): void {
      div.remove();
    },
  };
};
