// Sizing constants must match the sorter's shaders exactly.
import { PASSES, RADIX, SCAN_BLOCK, TILE } from "./radix-sort.js";
import { shader } from "../shader-source.js";

const prepShader = shader`
const TILE: u32 = ${TILE}u;
const RADIX: u32 = ${RADIX}u;
const SCAN_BLOCK: u32 = ${SCAN_BLOCK}u;
const PASSES: u32 = ${PASSES}u;

struct Params {
  count: u32,
  numTiles: u32,
  shift: u32,
  numBlocks: u32,
};

struct Survivors {
  counter: atomic<u32>,
  pad: array<u32, 63>,
  values: array<u32>,
};

@group(0) @binding(0) var<storage, read_write> survivors: Survivors;
@group(0) @binding(1) var<storage, read_write> paramsOut: array<Params, PASSES>;
@group(0) @binding(2) var<storage, read_write> dispatchArgs: array<u32>;
@group(0) @binding(3) var<storage, read_write> drawArgs: array<u32>;

@compute @workgroup_size(1)
fn main() {
  let count = atomicLoad(&survivors.counter);
  let numTiles = (count + TILE - 1u) / TILE;
  let histLen = numTiles * RADIX;
  let numBlocks = (histLen + SCAN_BLOCK - 1u) / SCAN_BLOCK;

  for (var radixPass: u32 = 0u; radixPass < PASSES; radixPass += 1u) {
    paramsOut[radixPass] = Params(count, numTiles, radixPass * 8u, numBlocks);
  }

  dispatchArgs[0] = numTiles;   // histogram
  dispatchArgs[1] = 1u;
  dispatchArgs[2] = 1u;
  dispatchArgs[3] = numBlocks;  // scanReduce
  dispatchArgs[4] = 1u;
  dispatchArgs[5] = 1u;
  dispatchArgs[6] = numBlocks;  // scanAdd
  dispatchArgs[7] = 1u;
  dispatchArgs[8] = 1u;
  dispatchArgs[9] = numTiles;   // scatter
  dispatchArgs[10] = 1u;
  dispatchArgs[11] = 1u;

  drawArgs[0] = count * 6u;
  drawArgs[1] = 1u;
  drawArgs[2] = 0u;
  drawArgs[3] = 0u;
}
`;

export interface IndirectBuffers {
  readonly survivors: GPUBuffer;
  readonly params: GPUBuffer;
  readonly dispatchArgs: GPUBuffer;
  readonly drawArgs: GPUBuffer;
}

interface IndirectPrepPipeline {
  readonly shaderModule: GPUShaderModule;
  readonly pipeline: GPUComputePipeline;
}

const devicePipelines = new WeakMap<GPUDevice, IndirectPrepPipeline>();

const getIndirectPrepPipeline = (device: GPUDevice): IndirectPrepPipeline => {
  const cached = devicePipelines.get(device);
  if (cached) return cached;

  const shaderModule = device.createShaderModule({ code: prepShader });
  const created = {
    shaderModule,
    pipeline: device.createComputePipeline({
      layout: "auto",
      compute: {
        module: shaderModule,
        entryPoint: "main",
      },
    }),
  };
  devicePipelines.set(device, created);
  return created;
};

export const createIndirectPrep = (device: GPUDevice, io: IndirectBuffers) => {
  const { pipeline } = getIndirectPrepPipeline(device);

  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: io.survivors } },
      { binding: 1, resource: { buffer: io.params } },
      { binding: 2, resource: { buffer: io.dispatchArgs } },
      { binding: 3, resource: { buffer: io.drawArgs } },
    ],
  });

  return {
    encode(
      encoder: GPUCommandEncoder,
      {
        timestampWrites,
      }: { timestampWrites?: GPUComputePassTimestampWrites } = {},
    ) {
      const pass = encoder.beginComputePass({ timestampWrites });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(1);
      pass.end();
    },
    // The bind group references this renderer's buffers. WebGPU bind groups
    // have no explicit destruction API, and the buffers are released by the
    // renderer that owns them.
    destroy() {},
  };
};
