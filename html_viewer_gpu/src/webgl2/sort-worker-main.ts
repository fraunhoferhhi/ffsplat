// The copyright in this software is being made available under the Clear BSD License, see LICENSE.
// No patent rights, trademark rights and/or other Intellectual Property Rights other than the copyrights
// concerning the Software are granted under this license.
//
// Copyright (c) 2025-2026, Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V. & The ffsplat Authors.
// SPDX-License-Identifier: BSD-3-Clause-Clear AND MIT
// Contains blocks adapted from the PlayCanvas engine (MIT, Copyright (c) 2011-2026 PlayCanvas Ltd.), marked in
// place; see THIRD_PARTY_NOTICES.md.

// Counting-sort structure adapted from PlayCanvas' MIT-licensed
// src/scene/gsplat/gsplat-sort-worker.js.

export interface SortWorkerInitMessage {
  readonly type: "init";
  readonly positions: Float32Array<ArrayBuffer>;
  readonly count: number;
  readonly posEps?: number;
  readonly angEps?: number;
}

export interface SortWorkerRequest {
  readonly type: "sort";
  readonly cameraPos: readonly number[];
  readonly viewDir: readonly number[];
  readonly generation: number;
}

export interface SortWorkerReturnMessage {
  readonly type: "return";
  readonly buffer: ArrayBuffer;
}

export interface SortWorkerPositionsMessage {
  readonly type: "positions";
  readonly positions: Float32Array<ArrayBuffer>;
}

export type SortWorkerInboundMessage =
  | SortWorkerInitMessage
  | SortWorkerPositionsMessage
  | SortWorkerRequest
  | SortWorkerReturnMessage;

export type SortWorkerOutboundMessage =
  | { readonly type: "unchanged"; readonly generation: number }
  | {
      readonly type: "order";
      readonly order: Uint32Array<ArrayBuffer>;
      readonly generation: number;
      readonly count: number;
      readonly sortTimeMs: number;
    };

export interface SortWorkerHost {
  addEventListener(
    type: "message",
    listener: (event: MessageEvent<SortWorkerInboundMessage>) => void,
  ): void;
  postMessage(
    message: SortWorkerOutboundMessage,
    transfer?: Transferable[],
  ): void;
}

export const sortWorkerMain = (self: SortWorkerHost): void => {
  const DEFAULT_POS_EPS = 0.01;
  const DEFAULT_ANG_EPS = (2 * Math.PI) / 180;

  let positions = new Float32Array(new ArrayBuffer(0));
  let count = 0;
  let posEps = DEFAULT_POS_EPS;
  let angEps = DEFAULT_ANG_EPS;
  let bucketCount = 0;
  let depthKeys = new Uint32Array(new ArrayBuffer(0));
  let bucketOffsets = new Uint32Array(new ArrayBuffer(0));
  const orderPool: Uint32Array<ArrayBuffer>[] = [];
  let latestRequest: SortWorkerRequest | null = null;
  let drainTimer: ReturnType<typeof setTimeout> | null = null;

  let minX: number;
  let minY: number;
  let minZ: number;
  let maxX: number;
  let maxY: number;
  let maxZ: number;
  let projectedMinDepth: number;
  let projectedMaxDepth: number;

  let hasLastCamera = false;
  let lastPosX: number;
  let lastPosY: number;
  let lastPosZ: number;
  let lastDirX: number;
  let lastDirY: number;
  let lastDirZ: number;

  const scheduleDrain = () => {
    if (drainTimer !== null) clearTimeout(drainTimer);
    drainTimer = setTimeout(drainLatest, 0);
  };

  const cameraIsUnchanged = (
    px: number,
    py: number,
    pz: number,
    dx: number,
    dy: number,
    dz: number,
  ) => {
    if (!hasLastCamera) return false;

    const tx = px - lastPosX;
    const ty = py - lastPosY;
    const tz = pz - lastPosZ;
    const moved = tx * tx + ty * ty + tz * tz;
    const directionDot = Math.max(
      -1,
      Math.min(1, dx * lastDirX + dy * lastDirY + dz * lastDirZ),
    );
    return moved < posEps * posEps && directionDot > Math.cos(angEps);
  };

  const projectedDepthBounds = (
    dx: number,
    dy: number,
    dz: number,
    cameraDepth: number,
  ) => {
    projectedMinDepth = Infinity;
    projectedMaxDepth = -Infinity;
    for (let corner = 0; corner < 8; corner += 1) {
      const x = corner & 1 ? maxX : minX;
      const y = corner & 2 ? maxY : minY;
      const z = corner & 4 ? maxZ : minZ;
      const depth = x * dx + y * dy + z * dz - cameraDepth;
      projectedMinDepth = Math.min(projectedMinDepth, depth);
      projectedMaxDepth = Math.max(projectedMaxDepth, depth);
    }
  };

  const sort = (
    request: SortWorkerRequest,
    order: Uint32Array<ArrayBuffer>,
  ): void => {
    const sortStart = performance.now();
    const [px, py, pz] = request.cameraPos;
    let [dx, dy, dz] = request.viewDir;
    const inverseDirLength = 1 / Math.hypot(dx, dy, dz);
    dx *= inverseDirLength;
    dy *= inverseDirLength;
    dz *= inverseDirLength;

    if (cameraIsUnchanged(px, py, pz, dx, dy, dz)) {
      orderPool.push(order);
      self.postMessage({ type: "unchanged", generation: request.generation });
      return;
    }

    bucketOffsets.fill(0);
    const cameraDepth = px * dx + py * dy + pz * dz;
    projectedDepthBounds(dx, dy, dz, cameraDepth);
    // Log-depth buckets preserve local resolution when distant floaters make
    // the projected scene bounds much larger than the visible subject.
    const logMinDepth = Math.log(Math.max(projectedMinDepth, 1e-3));
    const logRange = Math.log(Math.max(projectedMaxDepth, 2e-3)) - logMinDepth;
    const bucketScale = logRange > 1e-6 ? (bucketCount - 1) / logRange : 0;

    for (let index = 0; index < count; index += 1) {
      const offset = index * 3;
      const depth =
        positions[offset] * dx +
        positions[offset + 1] * dy +
        positions[offset + 2] * dz -
        cameraDepth;
      const normalized = Math.min(
        bucketCount - 1,
        Math.max(
          0,
          Math.floor(
            (Math.log(Math.max(depth, 1e-6)) - logMinDepth) * bucketScale,
          ),
        ),
      );
      const key = bucketCount - 1 - normalized;
      depthKeys[index] = key;
      bucketOffsets[key] += 1;
    }

    let outputOffset = 0;
    for (let bucket = 0; bucket < bucketCount; bucket += 1) {
      const size = bucketOffsets[bucket];
      bucketOffsets[bucket] = outputOffset;
      outputOffset += size;
    }

    for (let index = 0; index < count; index += 1) {
      const key = depthKeys[index];
      order[bucketOffsets[key]] = index;
      bucketOffsets[key] += 1;
    }

    hasLastCamera = true;
    lastPosX = px;
    lastPosY = py;
    lastPosZ = pz;
    lastDirX = dx;
    lastDirY = dy;
    lastDirZ = dz;

    self.postMessage(
      {
        type: "order",
        order,
        generation: request.generation,
        count,
        sortTimeMs: performance.now() - sortStart,
      },
      [order.buffer],
    );
  };

  function drainLatest() {
    drainTimer = null;
    if (!latestRequest || orderPool.length === 0) return;

    const request = latestRequest;
    latestRequest = null;
    const order = orderPool.pop();
    if (order) sort(request, order);
    if (latestRequest) scheduleDrain();
  }

  const updatePositionBounds = (): void => {
    minX = minY = minZ = Infinity;
    maxX = maxY = maxZ = -Infinity;
    for (let index = 0; index < count; index += 1) {
      const offset = index * 3;
      const x = positions[offset];
      const y = positions[offset + 1];
      const z = positions[offset + 2];
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      minZ = Math.min(minZ, z);
      maxX = Math.max(maxX, x);
      maxY = Math.max(maxY, y);
      maxZ = Math.max(maxZ, z);
    }
    if (count === 0) {
      minX = minY = minZ = 0;
      maxX = maxY = maxZ = 0;
    }
  };

  const initialize = (data: SortWorkerInitMessage): void => {
    positions = data.positions;
    count = data.count;
    posEps = data.posEps ?? DEFAULT_POS_EPS;
    angEps = data.angEps ?? DEFAULT_ANG_EPS;

    updatePositionBounds();

    const bucketBits = Math.max(
      10,
      Math.min(20, Math.ceil(Math.log2(count * 4))),
    );
    bucketCount = 2 ** bucketBits + 1;
    depthKeys = new Uint32Array(count);
    bucketOffsets = new Uint32Array(bucketCount);
    orderPool.length = 0;
    orderPool.push(new Uint32Array(count), new Uint32Array(count));
  };

  self.addEventListener("message", (event) => {
    const data = event.data;
    switch (data.type) {
      case "init":
        initialize(data);
        break;
      case "positions":
        positions = data.positions;
        updatePositionBounds();
        hasLastCamera = false;
        break;
      case "sort":
        latestRequest = data;
        scheduleDrain();
        break;
      case "return":
        orderPool.push(new Uint32Array(data.buffer));
        if (latestRequest) scheduleDrain();
        break;
    }
  });
};
