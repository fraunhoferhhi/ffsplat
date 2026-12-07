// Stage-3 draw: one non-indexed draw of 6×visible vertices with
// vertex pulling. splatId = sortedValues[vertexIndex / 6]; the pre-shaded
// compact record index (from Stage-1) is expanded into a screen-space quad.
//
// Blends premultiplied "over" into the presenter's scene target.
//
import { RECORD_STRIDE_VEC4 } from "./stage1.js";
import { shader } from "../shader-source.js";

const drawShader = shader`
const REC: u32 = ${RECORD_STRIDE_VEC4}u;

@group(0) @binding(0) var<storage, read> sortedValues: array<u32>;
@group(0) @binding(1) var<storage, read> records: array<vec4<f32>>;

struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) color: vec4<f32>,
};

@vertex
fn vs(@builtin(vertex_index) vid: u32) -> VOut {
  var out: VOut;
  let recordIndex = sortedValues[vid / 6u];
  let base = recordIndex * REC;
  let alpha = records[base + 2u].w;
  if (alpha <= 0.0) {
    // Culled: degenerate triangle outside the clip volume.
    out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
    out.uv = vec2<f32>(0.0);
    out.color = vec4<f32>(0.0);
    return out;
  }

  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(1.0, -1.0),
    vec2<f32>(1.0, 1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>(1.0, 1.0),
    vec2<f32>(-1.0, 1.0),
  );
  let corner = corners[vid % 6u];

  let centerClip = records[base + 0u];
  let axes = records[base + 1u];
  let axis1 = axes.xy;
  let axis2 = axes.zw;
  let color = records[base + 2u].xyz;
  let uvScale = records[base + 3u].x;

  out.pos = centerClip + vec4<f32>(corner.x * axis1 + corner.y * axis2, 0.0, 0.0);
  out.uv = corner * uvScale;
  out.color = vec4<f32>(color, alpha);
  return out;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
  let r2 = dot(in.uv, in.uv);
  let a = min(0.99, exp(-0.5 * r2) * in.color.a);
  if (a < (1.0 / 255.0)) { discard; }
  return vec4<f32>(in.color.rgb * a, a);
}
`;

/**
 * @param {GPUDevice} device
 * @param {object} io - { values (sorted splatIds), records }
 * @param {string} format - scene target format (e.g. "rgba16float")
 */
export interface SplatDrawBuffers {
  readonly values: GPUBuffer | GPUBufferBinding;
  readonly records: GPUBuffer;
}

interface SplatDrawPipeline {
  readonly shaderModule: GPUShaderModule;
  readonly bindGroupLayout: GPUBindGroupLayout;
  readonly pipelineLayout: GPUPipelineLayout;
  readonly pipeline: GPURenderPipeline;
}

const bufferBinding = (
  value: GPUBuffer | GPUBufferBinding,
): GPUBufferBinding => ("buffer" in value ? value : { buffer: value });

const devicePipelines = new WeakMap<
  GPUDevice,
  Map<GPUTextureFormat, SplatDrawPipeline>
>();

const getSplatDrawPipeline = (
  device: GPUDevice,
  format: GPUTextureFormat = "rgba16float",
): SplatDrawPipeline => {
  let cache = devicePipelines.get(device);
  if (!cache) {
    cache = new Map<GPUTextureFormat, SplatDrawPipeline>();
    devicePipelines.set(device, cache);
  }
  const cached = cache.get(format);
  if (cached) return cached;

  const module = device.createShaderModule({ code: drawShader });

  const bindGroupLayout = device.createBindGroupLayout({
    entries: [
      {
        binding: 0,
        visibility: GPUShaderStage.VERTEX,
        buffer: { type: "read-only-storage" },
      },
      {
        binding: 1,
        visibility: GPUShaderStage.VERTEX,
        buffer: { type: "read-only-storage" },
      },
    ],
  });

  const pipelineLayout = device.createPipelineLayout({
    bindGroupLayouts: [bindGroupLayout],
  });
  const created = {
    shaderModule: module,
    bindGroupLayout,
    pipelineLayout,
    pipeline: device.createRenderPipeline({
      layout: pipelineLayout,
      vertex: { module, entryPoint: "vs" },
      fragment: {
        module,
        entryPoint: "fs",
        targets: [
          {
            format,
            blend: {
              color: {
                srcFactor: "one",
                dstFactor: "one-minus-src-alpha",
                operation: "add",
              },
              alpha: {
                srcFactor: "one",
                dstFactor: "one-minus-src-alpha",
                operation: "add",
              },
            },
          },
        ],
      },
      primitive: { topology: "triangle-list" },
    }),
  };
  cache.set(format, created);
  return created;
};

export const createSplatDraw = (
  device: GPUDevice,
  io: SplatDrawBuffers,
  format: GPUTextureFormat = "rgba16float",
) => {
  const { bindGroupLayout, pipeline } = getSplatDrawPipeline(device, format);

  const bindGroup = device.createBindGroup({
    layout: bindGroupLayout,
    entries: [
      {
        binding: 0,
        resource: bufferBinding(io.values),
      },
      { binding: 1, resource: { buffer: io.records } },
    ],
  });

  return {
    encode(pass: GPURenderPassEncoder, count: number) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.draw(6 * count);
    },
    encodeIndirect(pass: GPURenderPassEncoder, drawArgs: GPUBuffer) {
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.drawIndirect(drawArgs, 0);
    },

    // Pipelines and bind groups have no explicit destruction API. Keeping a
    // destroy hook makes specialized variants interchangeable with Stage-1
    // passes and gives the renderer one cleanup path for retired variants.
    destroy() {},
  };
};
