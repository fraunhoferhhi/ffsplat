import {
  WORKGROUP,
  SCAN_BLOCK,
  addBlockOffsetsShader,
  centroidObservedReduceShader,
  maskLocalScanShader,
  observedReduceShader,
  scanBlockSumsShader,
  scanTopSumsShader,
  scatterActiveShader,
} from "./decode-shaders.js";
import type { GpuTexturePlane } from "./decode-textures.js";
import { readbackBuffer } from "./readback.js";

export interface ObservedRanges {
  readonly meansLo: number;
  readonly meansHi: number;
  readonly opacityLo: number;
  readonly opacityHi: number;
  readonly scaleLo: number;
  readonly scaleHi: number;
  readonly quatLo: number;
  readonly quatHi: number;
  readonly sh0Lo: number;
  readonly sh0Hi: number;
}

export const runComputeOnce = (
  device: GPUDevice,
  pipeline: GPUComputePipeline,
  entries: Iterable<GPUBindGroupEntry>,
  workItems: number,
  encoder: GPUCommandEncoder,
): void => {
  const bindGroup = device.createBindGroup({
    layout: pipeline.getBindGroupLayout(0),
    entries,
  });
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(Math.ceil(workItems / WORKGROUP));
  pass.end();
};

const makePipeline = (device: GPUDevice, code: string): GPUComputePipeline =>
  device.createComputePipeline({
    layout: "auto",
    compute: {
      module: device.createShaderModule({ code }),
      entryPoint: "main",
    },
  });

const buildObservedObject = (u32: Uint32Array): ObservedRanges => ({
  meansLo: u32[0],
  meansHi: u32[1],
  opacityLo: u32[2],
  opacityHi: u32[3],
  scaleLo: u32[4],
  scaleHi: u32[5],
  quatLo: u32[6],
  quatHi: u32[7],
  sh0Lo: u32[8],
  sh0Hi: u32[9],
});

interface LoadPrepTextures {
  readonly mask: GPUTexture;
  readonly meansLow: GPUTexture;
  readonly meansHigh: GPUTexture;
  readonly opacities: GPUTexture;
  readonly scales: GPUTexture;
  readonly quats: GPUTexture;
  readonly sh0: GPUTexture;
  readonly shCentroids: GpuTexturePlane | null;
}

export const runLoadPrep = async (
  device: GPUDevice,
  gridSide: number,
  textures: LoadPrepTextures,
) => {
  const gridEntries = gridSide * gridSide;
  const blockCount = Math.ceil(gridEntries / WORKGROUP);
  const topBlockCount = Math.ceil(blockCount / SCAN_BLOCK);
  const prep = new Uint32Array([
    gridEntries,
    gridSide,
    blockCount,
    topBlockCount,
  ]);
  const scratchBuffers: GPUBuffer[] = [];
  const createScratchBuffer = (descriptor: GPUBufferDescriptor): GPUBuffer => {
    const buffer = device.createBuffer(descriptor);
    scratchBuffers.push(buffer);
    return buffer;
  };
  let activeIndices: GPUBuffer | null = null;

  try {
    const prepBuffer = createScratchBuffer({
      size: 16,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(prepBuffer, 0, prep);
    const centroidPlane = textures.shCentroids
      ? new Uint32Array([
          textures.shCentroids.width * textures.shCentroids.height,
          textures.shCentroids.width,
          0,
          0,
        ])
      : null;
    const centroidPlaneBuffer = centroidPlane
      ? createScratchBuffer({
          size: 16,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        })
      : null;
    if (centroidPlaneBuffer) {
      device.queue.writeBuffer(centroidPlaneBuffer, 0, centroidPlane!);
    }

    const localRanks = createScratchBuffer({
      size: gridEntries * 4,
      usage: GPUBufferUsage.STORAGE,
    });
    const blockSums = createScratchBuffer({
      size: Math.max(4, blockCount * 4),
      usage: GPUBufferUsage.STORAGE,
    });
    const topSums = createScratchBuffer({
      size: Math.max(4, topBlockCount * 4),
      usage: GPUBufferUsage.STORAGE,
    });
    const activeCountBuffer = createScratchBuffer({
      size: 4,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(activeCountBuffer, 0, new Uint32Array([0]));

    activeIndices = device.createBuffer({
      size: Math.max(4, gridEntries * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });
    const preparedActiveIndices = activeIndices;

    const observedInit = new Uint32Array([
      0xffffffff, 0, 0xffffffff, 0, 0xffffffff, 0, 0xffffffff, 0, 0xffffffff, 0,
      0xffffffff, 0,
    ]);
    const observedBuffer = createScratchBuffer({
      size: observedInit.byteLength,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(observedBuffer, 0, observedInit);

    const { activeCount, observedU32 } = await readbackBuffer(
      device,
      { size: 64 },
      (staging, encoder) => {
        const pipelines = {
          mask: makePipeline(device, maskLocalScanShader),
          scanBlocks: makePipeline(device, scanBlockSumsShader),
          scanTop: makePipeline(device, scanTopSumsShader),
          addOffsets: makePipeline(device, addBlockOffsetsShader),
          scatter: makePipeline(device, scatterActiveShader),
          observed: makePipeline(device, observedReduceShader),
          centroidObserved: textures.shCentroids
            ? makePipeline(device, centroidObservedReduceShader)
            : null,
        };

        runComputeOnce(
          device,
          pipelines.mask,
          [
            { binding: 0, resource: { buffer: prepBuffer } },
            { binding: 1, resource: textures.mask.createView() },
            { binding: 2, resource: { buffer: localRanks } },
            { binding: 3, resource: { buffer: blockSums } },
            { binding: 4, resource: { buffer: activeCountBuffer } },
          ],
          gridEntries,
          encoder,
        );
        runComputeOnce(
          device,
          pipelines.scanBlocks,
          [
            { binding: 0, resource: { buffer: prepBuffer } },
            { binding: 1, resource: { buffer: blockSums } },
            { binding: 2, resource: { buffer: topSums } },
          ],
          blockCount,
          encoder,
        );
        runComputeOnce(
          device,
          pipelines.scanTop,
          [
            { binding: 0, resource: { buffer: prepBuffer } },
            { binding: 1, resource: { buffer: topSums } },
          ],
          topBlockCount,
          encoder,
        );
        runComputeOnce(
          device,
          pipelines.addOffsets,
          [
            { binding: 0, resource: { buffer: prepBuffer } },
            { binding: 1, resource: { buffer: blockSums } },
            { binding: 2, resource: { buffer: topSums } },
          ],
          blockCount,
          encoder,
        );
        runComputeOnce(
          device,
          pipelines.scatter,
          [
            { binding: 0, resource: { buffer: prepBuffer } },
            { binding: 1, resource: textures.mask.createView() },
            { binding: 2, resource: { buffer: localRanks } },
            { binding: 3, resource: { buffer: blockSums } },
            { binding: 4, resource: { buffer: preparedActiveIndices } },
          ],
          gridEntries,
          encoder,
        );
        runComputeOnce(
          device,
          pipelines.observed,
          [
            { binding: 0, resource: { buffer: prepBuffer } },
            { binding: 1, resource: textures.meansLow.createView() },
            { binding: 2, resource: textures.meansHigh.createView() },
            { binding: 3, resource: textures.opacities.createView() },
            { binding: 4, resource: textures.scales.createView() },
            { binding: 5, resource: textures.quats.createView() },
            { binding: 6, resource: textures.sh0.createView() },
            { binding: 7, resource: { buffer: observedBuffer } },
          ],
          gridEntries,
          encoder,
        );
        if (textures.shCentroids) {
          runComputeOnce(
            device,
            pipelines.centroidObserved!,
            [
              { binding: 0, resource: { buffer: centroidPlaneBuffer! } },
              {
                binding: 1,
                resource: textures.shCentroids.texture.createView(),
              },
              { binding: 2, resource: { buffer: observedBuffer } },
            ],
            centroidPlane![0],
            encoder,
          );
        }
        encoder.copyBufferToBuffer(activeCountBuffer, 0, staging, 0, 4);
        encoder.copyBufferToBuffer(
          observedBuffer,
          0,
          staging,
          16,
          observedInit.byteLength,
        );
      },
      (bytes) => ({
        activeCount: new Uint32Array(bytes.slice(0, 4))[0],
        observedU32: new Uint32Array(
          bytes.slice(16, 16 + observedInit.byteLength),
        ),
      }),
    );

    return {
      activeCount,
      activeIndices: preparedActiveIndices,
      observed: buildObservedObject(observedU32),
      shObserved: textures.shCentroids
        ? { observedLo: observedU32[10], observedHi: observedU32[11] }
        : null,
    };
  } catch (error) {
    activeIndices?.destroy();
    throw error;
  } finally {
    for (const buffer of scratchBuffers) buffer.destroy();
  }
};
