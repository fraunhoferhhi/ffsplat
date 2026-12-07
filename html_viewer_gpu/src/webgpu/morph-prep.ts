import { shader } from "../shader-source.js";
import { POSITION_RECORD_F32 } from "./decode-shaders.js";

const WORKGROUP = 256;

const morphPrepShader = shader`
struct Params {
  count: u32,
  otherCount: u32,
  morphT: f32,
  recordBase: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> positions: array<f32>;
@group(0) @binding(2) var<storage, read> sh0Opacity: array<u32>;
@group(0) @binding(3) var<storage, read> otherPositions: array<f32>;
@group(0) @binding(4) var<storage, read> otherSh0Opacity: array<u32>;
@group(0) @binding(5) var<storage, read_write> outputPositions: array<f32>;
@group(0) @binding(6) var<storage, read_write> outputSh0Opacity: array<u32>;
@group(0) @binding(7) var<storage, read_write> outputRecords: array<vec4<f32>>;

@compute @workgroup_size(${WORKGROUP})
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  if (i >= params.count) { return; }

  let pairCount = min(params.count, params.otherCount);
  let recordBase = (params.recordBase + i) * 4u;
  // The larger scene owns the surplus tail. Its alpha is driven by the same
  // morph parameter as position and colour; matched records stay visible in
  // both resident scene buffers.
  outputRecords[recordBase + 2u].w = select(
    1.0 - params.morphT,
    1.0,
    i < pairCount,
  );

  // SOG-XT stores splats in PLAS order, which is a spatial sort. Proportional
  // indices therefore pair spatially nearby splats well enough to produce a
  // smooth motion field, while avoiding a correspondence readback or search.
  let otherIndex = min(
    u32(floor(f32(i) * f32(params.otherCount) / f32(params.count))),
    params.otherCount - 1u,
  );
  let positionBase = i * ${POSITION_RECORD_F32}u;
  let otherPositionBase = otherIndex * ${POSITION_RECORD_F32}u;
  for (var component: u32 = 0u; component < 3u; component += 1u) {
    outputPositions[positionBase + component] = mix(
      positions[positionBase + component],
      otherPositions[otherPositionBase + component],
      params.morphT,
    );
  }
  // The packed detail is a sub-voxel residual. Dropping it during the flight
  // is invisible, and writing zero keeps the scratch record's representation
  // valid without trying to interpolate packed f16 words as integers.
  outputPositions[positionBase + 3u] = 0.0;
  outputPositions[positionBase + 4u] = 0.0;

  let packedBase = i * 2u;
  let otherPackedBase = otherIndex * 2u;
  // Packed f16 values are unpacked, interpolated in f32, then packed again;
  // this device does not expose shader-f16.
  let sh0xy = mix(
    unpack2x16float(sh0Opacity[packedBase]),
    unpack2x16float(otherSh0Opacity[otherPackedBase]),
    params.morphT,
  );
  let sh0zOpacity = mix(
    unpack2x16float(sh0Opacity[packedBase + 1u]),
    unpack2x16float(otherSh0Opacity[otherPackedBase + 1u]),
    params.morphT,
  );
  outputSh0Opacity[packedBase] = pack2x16float(sh0xy);
  outputSh0Opacity[packedBase + 1u] = pack2x16float(sh0zOpacity);
}
`;

interface MorphPrepPipeline {
  readonly shaderModule: GPUShaderModule;
  readonly pipeline: GPUComputePipeline;
}

const devicePipelines = new WeakMap<GPUDevice, MorphPrepPipeline>();

const getMorphPrepPipeline = (device: GPUDevice): MorphPrepPipeline => {
  const cached = devicePipelines.get(device);
  if (cached) return cached;

  const shaderModule = device.createShaderModule({ code: morphPrepShader });
  const created = {
    shaderModule,
    pipeline: device.createComputePipeline({
      layout: "auto",
      compute: { module: shaderModule, entryPoint: "main" },
    }),
  };
  devicePipelines.set(device, created);
  return created;
};

export interface MorphPrepScene {
  readonly count: number;
  readonly otherCount: number;
  readonly positions: GPUBuffer;
  readonly sh0Opacity: GPUBuffer;
  readonly otherPositions: GPUBuffer;
  readonly otherSh0Opacity: GPUBuffer;
  readonly outputPositions: GPUBuffer;
  readonly outputSh0Opacity: GPUBuffer;
  readonly outputRecords: GPUBuffer;
}

export const createMorphPrep = (
  device: GPUDevice,
  scenes: readonly MorphPrepScene[],
) => {
  const { pipeline } = getMorphPrepPipeline(device);
  const params = new ArrayBuffer(16);
  const paramsUint32 = new Uint32Array(params);
  const paramsFloat32 = new Float32Array(params);
  const bindings = scenes.map((scene) => {
    const uniformBuffer = device.createBuffer({
      size: 256,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: uniformBuffer } },
        { binding: 1, resource: { buffer: scene.positions } },
        { binding: 2, resource: { buffer: scene.sh0Opacity } },
        { binding: 3, resource: { buffer: scene.otherPositions } },
        { binding: 4, resource: { buffer: scene.otherSh0Opacity } },
        { binding: 5, resource: { buffer: scene.outputPositions } },
        { binding: 6, resource: { buffer: scene.outputSh0Opacity } },
        { binding: 7, resource: { buffer: scene.outputRecords } },
      ],
    });
    return { scene, uniformBuffer, bindGroup };
  });

  return {
    encode(
      encoder: GPUCommandEncoder,
      morphT: readonly number[],
      recordBases: readonly number[],
      {
        timestampWrites,
      }: { timestampWrites?: GPUComputePassTimestampWrites } = {},
    ) {
      const desc: GPUComputePassDescriptor = {};
      if (timestampWrites) desc.timestampWrites = timestampWrites;
      const pass = encoder.beginComputePass(desc);
      pass.setPipeline(pipeline);
      for (let index = 0; index < bindings.length; index += 1) {
        const { scene, uniformBuffer, bindGroup } = bindings[index];
        paramsUint32[0] = scene.count;
        paramsUint32[1] = scene.otherCount;
        paramsFloat32[2] = morphT[index];
        paramsUint32[3] = recordBases[index];
        device.queue.writeBuffer(uniformBuffer, 0, params);
        pass.setBindGroup(0, bindGroup);
        pass.dispatchWorkgroups(Math.ceil(scene.count / WORKGROUP));
      }
      pass.end();
    },
    destroy() {
      for (const { uniformBuffer } of bindings) uniformBuffer.destroy();
    },
  };
};
