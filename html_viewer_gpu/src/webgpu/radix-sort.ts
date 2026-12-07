// Portable WebGPU LSD radix sort: stable sort of u32 keys + u32 values.
//
// 3 passes of 8 bits over the 24-bit depth keys Stage 1 writes. Reduce-then-scan
// design, no subgroup ops:
//   1. histogram  — per-tile digit counts, written column-major H[digit*T + tile]
//   2. scanReduce — block-exclusive-scan of H, per-block totals -> blockSums
//   3. scanBlocks — single-workgroup exclusive scan of blockSums
//   4. scanAdd    — add scanned block base back into H (H is now the global
//                   exclusive prefix in digit-major order = each tile's global
//                   start offset for every digit)
//   5. scatter    — per tile, stably sort the tile's elements by digit with
//                   8x 1-bit splits in workgroup memory, then place each valid
//                   element at H[digit*T+tile] + rankWithinTileDigit.
//
// Stability across passes (required for LSD correctness) comes from the local
// sort being stable and tiles being processed in index order via the
// digit-major global prefix.

import { shader } from "../shader-source.js";

const WG = 256; // threads per workgroup (histogram / scatter)
const TILE_KPT = 2; // keys per thread -> TILE = 512
export const TILE = WG * TILE_KPT;
export const RADIX = 256;
const SCAN_KPT = 4; // elements per thread in the H scan -> SCAN_BLOCK = 1024
export const SCAN_BLOCK = WG * SCAN_KPT;
export const PASSES = 3;

// Inclusive Hillis-Steele scan of shared array `NAME[0..256)` in place.
// Requires WG == 256. Leaves NAME[i] = sum_{j<=i} orig[j].
export const scan256Inclusive = (name: string) => shader`
  for (var _off: u32 = 1u; _off < 256u; _off = _off << 1u) {
    var _add: u32 = 0u;
    if (tid >= _off) { _add = ${name}[tid - _off]; }
    workgroupBarrier();
    ${name}[tid] = ${name}[tid] + _add;
    workgroupBarrier();
  }`;

const constantsWgsl = shader`
const WG: u32 = ${WG}u;
const TILE_KPT: u32 = ${TILE_KPT}u;
const TILE: u32 = ${TILE}u;
const RADIX: u32 = ${RADIX}u;
const SCAN_KPT: u32 = ${SCAN_KPT}u;
const SCAN_BLOCK: u32 = ${SCAN_BLOCK}u;

struct Params {
  count: u32,
  numTiles: u32,
  shift: u32,
  numBlocks: u32,
};
`;

const histogramWgsl = shader`
${constantsWgsl}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> keysIn: array<u32>;
@group(0) @binding(2) var<storage, read_write> histograms: array<u32>;

var<workgroup> localHist: array<atomic<u32>, RADIX>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let tile = wid.x;

  for (var i = tid; i < RADIX; i += WG) { atomicStore(&localHist[i], 0u); }
  workgroupBarrier();

  let tileBase = tile * TILE;
  for (var k: u32 = 0u; k < TILE_KPT; k += 1u) {
    let idx = tileBase + tid * TILE_KPT + k;
    if (idx < params.count) {
      let d = extractBits(keysIn[idx], params.shift, 8u);
      atomicAdd(&localHist[d], 1u);
    }
  }
  workgroupBarrier();

  // Column-major layout so a single digit-major exclusive scan of the whole
  // buffer yields each (tile,digit) global start offset.
  for (var d = tid; d < RADIX; d += WG) {
    histograms[d * params.numTiles + tile] = atomicLoad(&localHist[d]);
  }
}
`;

const scanReduceWgsl = shader`
${constantsWgsl}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> histograms: array<u32>;
@group(0) @binding(2) var<storage, read_write> blockSums: array<u32>;

var<workgroup> part: array<u32, WG>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let block = wid.x;
  let n = params.numTiles * RADIX;
  let base = block * SCAN_BLOCK;

  var vals: array<u32, SCAN_KPT>;
  var pref: array<u32, SCAN_KPT>;
  var running: u32 = 0u;
  for (var k: u32 = 0u; k < SCAN_KPT; k += 1u) {
    let slot = base + tid * SCAN_KPT + k;
    var v: u32 = 0u;
    if (slot < n) { v = histograms[slot]; }
    vals[k] = v;
    pref[k] = running;
    running += v;
  }
  part[tid] = running;
  workgroupBarrier();
${scan256Inclusive("part")}
  // exclusive base for this thread = inclusive - own value
  let threadBase = part[tid] - running;
  if (tid == WG - 1u) { blockSums[block] = part[tid]; }
  for (var k: u32 = 0u; k < SCAN_KPT; k += 1u) {
    let slot = base + tid * SCAN_KPT + k;
    if (slot < n) { histograms[slot] = threadBase + pref[k]; }
  }
}
`;

const scanBlocksWgsl = shader`
${constantsWgsl}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> blockSums: array<u32>;

var<workgroup> part: array<u32, WG>;
var<workgroup> carry: u32;

@compute @workgroup_size(WG)
fn main(@builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let n = params.numBlocks;

  if (tid == 0u) { carry = 0u; }
  workgroupBarrier();

  for (var base: u32 = 0u; base < n; base += SCAN_BLOCK) {
    var vals: array<u32, SCAN_KPT>;
    var pref: array<u32, SCAN_KPT>;
    var running: u32 = 0u;
    for (var k: u32 = 0u; k < SCAN_KPT; k += 1u) {
      let slot = base + tid * SCAN_KPT + k;
      var v: u32 = 0u;
      if (slot < n) { v = blockSums[slot]; }
      vals[k] = v;
      pref[k] = running;
      running += v;
    }
    part[tid] = running;
    workgroupBarrier();
${scan256Inclusive("part")}
    let threadBase = part[tid] - running;
    let chunkTotal = part[WG - 1u];
    for (var k: u32 = 0u; k < SCAN_KPT; k += 1u) {
      let slot = base + tid * SCAN_KPT + k;
      if (slot < n) { blockSums[slot] = carry + threadBase + pref[k]; }
    }
    workgroupBarrier();
    if (tid == 0u) { carry = carry + chunkTotal; }
    // Keep the chunk total alive until every invocation has finished using
    // part, then make the carry visible before reusing part in the next chunk.
    workgroupBarrier();
  }
}
`;

const scanAddWgsl = shader`
${constantsWgsl}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> histograms: array<u32>;
@group(0) @binding(2) var<storage, read> blockSums: array<u32>;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let block = wid.x;
  let n = params.numTiles * RADIX;
  let base = block * SCAN_BLOCK;
  let add = blockSums[block];
  for (var k: u32 = 0u; k < SCAN_KPT; k += 1u) {
    let slot = base + tid * SCAN_KPT + k;
    if (slot < n) { histograms[slot] = histograms[slot] + add; }
  }
}
`;

const scatterWgsl = shader`
${constantsWgsl}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> keysIn: array<u32>;
@group(0) @binding(2) var<storage, read> valuesIn: array<u32>;
@group(0) @binding(3) var<storage, read> histograms: array<u32>;
@group(0) @binding(4) var<storage, read_write> keysOut: array<u32>;
@group(0) @binding(5) var<storage, read_write> valuesOut: array<u32>;

var<workgroup> sKeys: array<u32, TILE>;
var<workgroup> sVals: array<u32, TILE>;
var<workgroup> sKeys2: array<u32, TILE>;
var<workgroup> sVals2: array<u32, TILE>;
var<workgroup> part: array<u32, WG>;
var<workgroup> localHist: array<atomic<u32>, RADIX>;
var<workgroup> localBase: array<u32, RADIX>;
var<workgroup> totalZeros: u32;

@compute @workgroup_size(WG)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
  let tid = lid.x;
  let tile = wid.x;
  let tileBase = tile * TILE;
  var numValid: u32 = 0u;
  if (params.count > tileBase) {
    numValid = min(TILE, params.count - tileBase);
  }

  for (var i = tid; i < RADIX; i += WG) { atomicStore(&localHist[i], 0u); }
  workgroupBarrier();

  // Load tile into shared memory (blocked); count valid digits.
  for (var k: u32 = 0u; k < TILE_KPT; k += 1u) {
    let slot = tid * TILE_KPT + k;
    let idx = tileBase + slot;
    if (slot < numValid) {
      let key = keysIn[idx];
      sKeys[slot] = key;
      sVals[slot] = valuesIn[idx];
      atomicAdd(&localHist[extractBits(key, params.shift, 8u)], 1u);
    } else {
      sKeys[slot] = 0xffffffffu;
      sVals[slot] = 0u;
    }
  }
  workgroupBarrier();

  // Exclusive scan localHist -> localBase (start position of each digit within
  // the tile's valid, locally-sorted region).
  localBase[tid] = atomicLoad(&localHist[tid]);
  workgroupBarrier();
${scan256Inclusive("localBase")}
  let incl = localBase[tid];
  workgroupBarrier();
  localBase[tid] = incl - atomicLoad(&localHist[tid]); // inclusive -> exclusive
  workgroupBarrier();

  // Stable local sort by the 8-bit digit via 8 one-bit splits.
  for (var b: u32 = 0u; b < 8u; b += 1u) {
    let bitPos = params.shift + b;
    // per-thread: count zeros among this thread's slots, remember prefixes
    var isZero: array<u32, TILE_KPT>;
    var zpref: array<u32, TILE_KPT>;
    var zrun: u32 = 0u;
    for (var k: u32 = 0u; k < TILE_KPT; k += 1u) {
      let slot = tid * TILE_KPT + k;
      // invalid slots (>= numValid) act as ones so they sink to the end
      var z: u32 = 0u;
      if (slot < numValid && extractBits(sKeys[slot], bitPos, 1u) == 0u) {
        z = 1u;
      }
      isZero[k] = z;
      zpref[k] = zrun;
      zrun += z;
    }
    part[tid] = zrun;
    workgroupBarrier();
${scan256Inclusive("part")}
    let threadZerosBefore = part[tid] - zrun;
    if (tid == WG - 1u) { totalZeros = part[tid]; }
    workgroupBarrier();
    let tz = totalZeros;
    for (var k: u32 = 0u; k < TILE_KPT; k += 1u) {
      let slot = tid * TILE_KPT + k;
      let zerosBefore = threadZerosBefore + zpref[k];
      var dst: u32;
      if (isZero[k] == 1u) {
        dst = zerosBefore;
      } else {
        dst = tz + (slot - zerosBefore);
      }
      sKeys2[dst] = sKeys[slot];
      sVals2[dst] = sVals[slot];
    }
    workgroupBarrier();
    for (var k: u32 = 0u; k < TILE_KPT; k += 1u) {
      let slot = tid * TILE_KPT + k;
      sKeys[slot] = sKeys2[slot];
      sVals[slot] = sVals2[slot];
    }
    workgroupBarrier();
  }

  // Place locally-sorted valid elements at their global positions.
  for (var k: u32 = 0u; k < TILE_KPT; k += 1u) {
    let p = tid * TILE_KPT + k;
    if (p < numValid) {
      let d = extractBits(sKeys[p], params.shift, 8u);
      let dst = histograms[d * params.numTiles + tile] + (p - localBase[d]);
      keysOut[dst] = sKeys[p];
      valuesOut[dst] = sVals[p];
    }
  }
}
`;

const makeStorageEntry = (
  binding: number,
  readOnly: boolean,
): GPUBindGroupLayoutEntry => ({
  binding,
  visibility: GPUShaderStage.COMPUTE,
  buffer: { type: readOnly ? "read-only-storage" : "storage" },
});
const uniformEntry = (binding: number): GPUBindGroupLayoutEntry => ({
  binding,
  visibility: GPUShaderStage.COMPUTE,
  buffer: { type: "uniform" },
});
const bufferResource = (
  bufferOrBinding: GPUBuffer | GPUBufferBinding,
): GPUBufferBinding => {
  if ("buffer" in bufferOrBinding) {
    return bufferOrBinding;
  }
  return { buffer: bufferOrBinding };
};

const boundBuffer = (
  bufferOrBinding: GPUBuffer | GPUBufferBinding,
): GPUBuffer =>
  "buffer" in bufferOrBinding ? bufferOrBinding.buffer : bufferOrBinding;

interface RadixBindGroupBuffers {
  readonly p: GPUBuffer;
  readonly srcKeys: GPUBuffer | GPUBufferBinding;
  readonly srcVals: GPUBuffer | GPUBufferBinding;
  readonly dstKeys: GPUBuffer | GPUBufferBinding;
  readonly dstVals: GPUBuffer | GPUBufferBinding;
}

interface RadixEncodeBuffers {
  readonly keysA: GPUBuffer;
  readonly valuesA: GPUBuffer;
  readonly keysB: GPUBuffer;
  readonly valuesB: GPUBuffer;
  readonly count: number;
  readonly timestampWrites?: GPUComputePassTimestampWrites;
}

interface RadixIndirectBuffers {
  readonly keysA: GPUBuffer;
  readonly valuesA: GPUBuffer | GPUBufferBinding;
  readonly keysB: GPUBuffer;
  readonly valuesB: GPUBuffer | GPUBufferBinding;
  readonly paramsBuffer: GPUBuffer;
  readonly dispatchArgsBuffer: GPUBuffer;
  readonly timestampWrites?: GPUComputePassTimestampWrites;
}

interface RadixPipeline {
  readonly shaderModule: GPUShaderModule;
  readonly pipelineLayout: GPUPipelineLayout;
  readonly pipeline: GPUComputePipeline;
}

interface RadixSorterPipelines {
  readonly histLayout: GPUBindGroupLayout;
  readonly scanReduceLayout: GPUBindGroupLayout;
  readonly scanBlocksLayout: GPUBindGroupLayout;
  readonly scanAddLayout: GPUBindGroupLayout;
  readonly scatterLayout: GPUBindGroupLayout;
  readonly histogram: RadixPipeline;
  readonly scanReduce: RadixPipeline;
  readonly scanBlocks: RadixPipeline;
  readonly scanAdd: RadixPipeline;
  readonly scatter: RadixPipeline;
}

const devicePipelines = new WeakMap<GPUDevice, RadixSorterPipelines>();

interface RadixBindGroups {
  readonly histBg: GPUBindGroup;
  readonly scanReduceBg: GPUBindGroup;
  readonly scanBlocksBg: GPUBindGroup;
  readonly scanAddBg: GPUBindGroup;
  readonly scatterBg: GPUBindGroup;
}

interface IndirectCache {
  readonly keysA: GPUBuffer;
  readonly keysB: GPUBuffer;
  readonly valuesA: GPUBuffer;
  readonly valuesB: GPUBuffer;
  readonly groups: RadixBindGroups[];
}

/**
 * @param {GPUDevice} device
 * @param {number} maxElements
 */
export function createRadixSorter(device: GPUDevice, maxElements: number) {
  const maxTiles = Math.max(1, Math.ceil(maxElements / TILE));
  if (maxTiles > 65_535) {
    throw new Error(
      `radix sort: maxElements ${maxElements} needs ${maxTiles} tiles ` +
        "(> 65535 dispatch workgroups).",
    );
  }
  const histLen = maxTiles * RADIX;
  const maxBlocks = Math.max(1, Math.ceil(histLen / SCAN_BLOCK));

  const histogramBuffer = device.createBuffer({
    size: histLen * 4,
    usage: GPUBufferUsage.STORAGE,
  });
  const blockSumsBuffer = device.createBuffer({
    size: maxBlocks * 4,
    usage: GPUBufferUsage.STORAGE,
  });
  // One uniform buffer per pass, written once, so all dispatches in a pass see
  // the correct shift (a single shared buffer would collapse to the last pass).
  const paramBuffers = Array.from({ length: PASSES }, () =>
    device.createBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    }),
  );

  let pipelines = devicePipelines.get(device);
  if (!pipelines) {
    const histLayout = device.createBindGroupLayout({
      entries: [
        uniformEntry(0),
        makeStorageEntry(1, true),
        makeStorageEntry(2, false),
      ],
    });
    const scanReduceLayout = device.createBindGroupLayout({
      entries: [
        uniformEntry(0),
        makeStorageEntry(1, false),
        makeStorageEntry(2, false),
      ],
    });
    const scanBlocksLayout = device.createBindGroupLayout({
      entries: [uniformEntry(0), makeStorageEntry(1, false)],
    });
    const scanAddLayout = device.createBindGroupLayout({
      entries: [
        uniformEntry(0),
        makeStorageEntry(1, false),
        makeStorageEntry(2, true),
      ],
    });
    const scatterLayout = device.createBindGroupLayout({
      entries: [
        uniformEntry(0),
        makeStorageEntry(1, true),
        makeStorageEntry(2, true),
        makeStorageEntry(3, true),
        makeStorageEntry(4, false),
        makeStorageEntry(5, false),
      ],
    });

    const makePipeline = (
      layout: GPUBindGroupLayout,
      code: string,
    ): RadixPipeline => {
      const shaderModule = device.createShaderModule({ code });
      const pipelineLayout = device.createPipelineLayout({
        bindGroupLayouts: [layout],
      });
      return {
        shaderModule,
        pipelineLayout,
        pipeline: device.createComputePipeline({
          layout: pipelineLayout,
          compute: {
            module: shaderModule,
            entryPoint: "main",
          },
        }),
      };
    };

    pipelines = {
      histLayout,
      scanReduceLayout,
      scanBlocksLayout,
      scanAddLayout,
      scatterLayout,
      histogram: makePipeline(histLayout, histogramWgsl),
      scanReduce: makePipeline(scanReduceLayout, scanReduceWgsl),
      scanBlocks: makePipeline(scanBlocksLayout, scanBlocksWgsl),
      scanAdd: makePipeline(scanAddLayout, scanAddWgsl),
      scatter: makePipeline(scatterLayout, scatterWgsl),
    };
    devicePipelines.set(device, pipelines);
  }
  const {
    histLayout,
    scanReduceLayout,
    scanBlocksLayout,
    scanAddLayout,
    scatterLayout,
  } = pipelines;
  const histogramPipeline = pipelines.histogram.pipeline;
  const scanReducePipeline = pipelines.scanReduce.pipeline;
  const scanBlocksPipeline = pipelines.scanBlocks.pipeline;
  const scanAddPipeline = pipelines.scanAdd.pipeline;
  const scatterPipeline = pipelines.scatter.pipeline;
  let indirectCache: IndirectCache | null = null;

  const runPass = (
    encoder: GPUCommandEncoder,
    pipeline: GPUComputePipeline,
    bindGroup: GPUBindGroup,
    workgroups: number,
    timestampWrites?: GPUComputePassTimestampWrites,
  ) => {
    const desc: GPUComputePassDescriptor = {};
    if (timestampWrites) {
      desc.timestampWrites = timestampWrites;
    }
    const pass = encoder.beginComputePass(desc);
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(workgroups);
    pass.end();
  };
  const runPassIndirect = (
    encoder: GPUCommandEncoder,
    pipeline: GPUComputePipeline,
    bindGroup: GPUBindGroup,
    indirectBuffer: GPUBuffer,
    indirectOffset: number,
    timestampWrites?: GPUComputePassTimestampWrites,
  ) => {
    const desc: GPUComputePassDescriptor = {};
    if (timestampWrites) {
      desc.timestampWrites = timestampWrites;
    }
    const pass = encoder.beginComputePass(desc);
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroupsIndirect(indirectBuffer, indirectOffset);
    pass.end();
  };

  const makeBindGroups = ({
    p,
    srcKeys,
    srcVals,
    dstKeys,
    dstVals,
  }: RadixBindGroupBuffers): RadixBindGroups => ({
    histBg: device.createBindGroup({
      layout: histLayout,
      entries: [
        { binding: 0, resource: { buffer: p } },
        { binding: 1, resource: bufferResource(srcKeys) },
        { binding: 2, resource: { buffer: histogramBuffer } },
      ],
    }),
    scanReduceBg: device.createBindGroup({
      layout: scanReduceLayout,
      entries: [
        { binding: 0, resource: { buffer: p } },
        { binding: 1, resource: { buffer: histogramBuffer } },
        { binding: 2, resource: { buffer: blockSumsBuffer } },
      ],
    }),
    scanBlocksBg: device.createBindGroup({
      layout: scanBlocksLayout,
      entries: [
        { binding: 0, resource: { buffer: p } },
        { binding: 1, resource: { buffer: blockSumsBuffer } },
      ],
    }),
    scanAddBg: device.createBindGroup({
      layout: scanAddLayout,
      entries: [
        { binding: 0, resource: { buffer: p } },
        { binding: 1, resource: { buffer: histogramBuffer } },
        { binding: 2, resource: { buffer: blockSumsBuffer } },
      ],
    }),
    scatterBg: device.createBindGroup({
      layout: scatterLayout,
      entries: [
        { binding: 0, resource: { buffer: p } },
        { binding: 1, resource: bufferResource(srcKeys) },
        { binding: 2, resource: bufferResource(srcVals) },
        { binding: 3, resource: { buffer: histogramBuffer } },
        { binding: 4, resource: bufferResource(dstKeys) },
        { binding: 5, resource: bufferResource(dstVals) },
      ],
    }),
  });

  return {
    /**
     * Records the radix passes. Sorted keys/values end back in keysA/valuesA.
     * Buffers must have usage STORAGE | COPY_SRC | COPY_DST. count <= maxElements.
     */
    encode(
      encoder: GPUCommandEncoder,
      {
        keysA,
        valuesA,
        keysB,
        valuesB,
        count,
        timestampWrites,
      }: RadixEncodeBuffers,
    ): void {
      if (count <= 1) {
        return;
      }
      const numTiles = Math.ceil(count / TILE);
      const n = numTiles * RADIX;
      const numBlocks = Math.ceil(n / SCAN_BLOCK);

      for (let pass = 0; pass < PASSES; pass++) {
        device.queue.writeBuffer(
          paramBuffers[pass],
          0,
          new Uint32Array([count, numTiles, pass * 8, numBlocks]),
        );
      }

      let srcKeys = keysA;
      let srcVals = valuesA;
      let dstKeys = keysB;
      let dstVals = valuesB;

      for (let pass = 0; pass < PASSES; pass++) {
        const p = paramBuffers[pass];
        const { histBg, scanReduceBg, scanBlocksBg, scanAddBg, scatterBg } =
          makeBindGroups({ p, srcKeys, srcVals, dstKeys, dstVals });

        runPass(
          encoder,
          histogramPipeline,
          histBg,
          numTiles,
          pass === 0 && timestampWrites
            ? {
                querySet: timestampWrites.querySet,
                beginningOfPassWriteIndex:
                  timestampWrites.beginningOfPassWriteIndex,
              }
            : undefined,
        );
        runPass(encoder, scanReducePipeline, scanReduceBg, numBlocks);
        runPass(encoder, scanBlocksPipeline, scanBlocksBg, 1);
        runPass(encoder, scanAddPipeline, scanAddBg, numBlocks);
        runPass(
          encoder,
          scatterPipeline,
          scatterBg,
          numTiles,
          pass === PASSES - 1 && timestampWrites
            ? {
                querySet: timestampWrites.querySet,
                endOfPassWriteIndex: timestampWrites.endOfPassWriteIndex,
              }
            : undefined,
        );

        [srcKeys, dstKeys] = [dstKeys, srcKeys];
        [srcVals, dstVals] = [dstVals, srcVals];
      }

      // Odd pass count leaves the sorted data in the B buffers; copy back so
      // the "sorted result ends in A" contract holds.
      if (PASSES % 2 === 1) {
        encoder.copyBufferToBuffer(keysB, 0, keysA, 0, count * 4);
        encoder.copyBufferToBuffer(valuesB, 0, valuesA, 0, count * 4);
      }
    },

    /**
     * GPU-count path. paramsBuffer is PASSES packed Params structs written by the
     * prep pass; dispatchArgsBuffer holds histogram, scanReduce, scanAdd, and
     * scatter dispatch args as vec3<u32>. Sorted data ends back in A.
     */
    encodeIndirect(
      encoder: GPUCommandEncoder,
      {
        keysA,
        valuesA,
        keysB,
        valuesB,
        paramsBuffer,
        dispatchArgsBuffer,
        timestampWrites,
      }: RadixIndirectBuffers,
    ): void {
      for (let pass = 0; pass < PASSES; pass++) {
        encoder.copyBufferToBuffer(
          paramsBuffer,
          pass * 16,
          paramBuffers[pass],
          0,
          16,
        );
      }

      let srcKeys = keysA;
      let srcVals = valuesA;
      let dstKeys = keysB;
      let dstVals = valuesB;

      let cached = indirectCache;
      const valuesABuffer = boundBuffer(valuesA);
      const valuesBBuffer = boundBuffer(valuesB);
      if (
        !cached ||
        cached.keysA !== keysA ||
        cached.keysB !== keysB ||
        cached.valuesA !== valuesABuffer ||
        cached.valuesB !== valuesBBuffer
      ) {
        cached = {
          keysA,
          keysB,
          valuesA: valuesABuffer,
          valuesB: valuesBBuffer,
          groups: [],
        };
        indirectCache = cached;
      }
      for (let pass = 0; pass < PASSES; pass++) {
        const p = paramBuffers[pass];
        const groups =
          cached.groups[pass] ??
          makeBindGroups({ p, srcKeys, srcVals, dstKeys, dstVals });
        cached.groups[pass] = groups;
        const { histBg, scanReduceBg, scanBlocksBg, scanAddBg, scatterBg } =
          groups;

        runPassIndirect(
          encoder,
          histogramPipeline,
          histBg,
          dispatchArgsBuffer,
          0,
          pass === 0 && timestampWrites
            ? {
                querySet: timestampWrites.querySet,
                beginningOfPassWriteIndex:
                  timestampWrites.beginningOfPassWriteIndex,
              }
            : undefined,
        );
        runPassIndirect(
          encoder,
          scanReducePipeline,
          scanReduceBg,
          dispatchArgsBuffer,
          12,
        );
        runPass(encoder, scanBlocksPipeline, scanBlocksBg, 1);
        runPassIndirect(
          encoder,
          scanAddPipeline,
          scanAddBg,
          dispatchArgsBuffer,
          24,
        );
        runPassIndirect(
          encoder,
          scatterPipeline,
          scatterBg,
          dispatchArgsBuffer,
          36,
          pass === PASSES - 1 && timestampWrites
            ? {
                querySet: timestampWrites.querySet,
                endOfPassWriteIndex: timestampWrites.endOfPassWriteIndex,
              }
            : undefined,
        );

        [srcKeys, dstKeys] = [dstKeys, srcKeys];
        [srcVals, dstVals] = [dstVals, srcVals];
      }

      // Odd pass count: copy the sorted B buffers back to A (the draw and
      // any caller readback bind A). The GPU-side count is unknown on the
      // CPU, so copy the full (fixed-size) buffers.
      if (PASSES % 2 === 1) {
        const valuesAOffset = "buffer" in valuesA ? valuesA.offset ?? 0 : 0;
        const bytes = Math.min(
          keysB.size,
          keysA.size,
          valuesBBuffer.size,
          "buffer" in valuesA
            ? valuesA.size ?? valuesABuffer.size - valuesAOffset
            : valuesA.size,
        );
        encoder.copyBufferToBuffer(keysB, 0, keysA, 0, bytes);
        encoder.copyBufferToBuffer(
          valuesBBuffer,
          0,
          valuesABuffer,
          valuesAOffset,
          bytes,
        );
      }
    },

    destroy() {
      histogramBuffer.destroy();
      blockSumsBuffer.destroy();
      paramBuffers.forEach((b) => b.destroy());
    },
  };
}
