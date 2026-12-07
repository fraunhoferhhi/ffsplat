import { shader } from "../shader-source.js";

/**
 * Stage-4 present path: blit from the offscreen scene target to the swapchain.
 */
export const createPresenter = (
  device: GPUDevice,
  canvas: HTMLCanvasElement,
  {
    sceneFormat = "rgba8unorm",
  }: { readonly sceneFormat?: GPUTextureFormat } = {},
) => {
  const context = canvas.getContext("webgpu");
  if (!context) {
    throw new Error("Failed to get WebGPU context from canvas");
  }

  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({
    device,
    format,
    // COPY_SRC lets a headless harness read back the presented frame.
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
  });

  let colorTexture: GPUTexture | null = null;
  let colorTextureView: GPUTextureView | null = null;
  let currentSceneFormat = sceneFormat;
  let blitPipeline: {
    readonly renderPipeline: GPURenderPipeline;
    readonly bindGroupLayout: GPUBindGroupLayout;
  } | null = null;
  let sampler: GPUSampler | null = null;
  let bindGroup: GPUBindGroup | null = null;

  const createSceneTarget = (
    format: GPUTextureFormat,
    width: number,
    height: number,
  ): { readonly texture: GPUTexture; readonly view: GPUTextureView } => {
    const texture = device.createTexture({
      size: { width, height },
      format,
      usage:
        GPUTextureUsage.RENDER_ATTACHMENT |
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_SRC,
    });
    return { texture, view: texture.createView() };
  };

  const createSceneTargetBindGroup = (
    view: GPUTextureView,
  ): GPUBindGroup | null =>
    blitPipeline
      ? device.createBindGroup({
          layout: blitPipeline.bindGroupLayout,
          entries: [
            { binding: 0, resource: sampler! },
            { binding: 1, resource: view },
          ],
        })
      : null;

  const updateSceneTargetBindGroup = (): void => {
    bindGroup = colorTextureView
      ? createSceneTargetBindGroup(colorTextureView)
      : null;
  };

  const createOffscreenTarget = (width: number, height: number): void => {
    const target = createSceneTarget(currentSceneFormat, width, height);
    const previous = colorTexture;
    colorTexture = target.texture;
    colorTextureView = target.view;
    updateSceneTargetBindGroup();
    previous?.destroy();
  };

  const createBlitPipeline = (): void => {
    const blitShader = device.createShaderModule({
      code: shader`
        @vertex
        fn vs(@builtin(vertex_index) vIdx: u32) -> @builtin(position) vec4f {
          // Fullscreen triangle
          let uv = vec2f(f32(vIdx & 1u), f32((vIdx >> 1u) & 1u)) * 2.0;
          return vec4f(uv * 2.0 - 1.0, 0.0, 1.0);
        }

        @group(0) @binding(0) var colorSampler: sampler;
        @group(0) @binding(1) var colorTexture: texture_2d<f32>;

        // The scene target already holds display-space color (the as-trained
        // space gsplat blends in), so the blit is a plain copy.
        @fragment
        fn fs(@builtin(position) pos: vec4f) -> @location(0) vec4f {
          let uv = pos.xy / vec2f(textureDimensions(colorTexture, 0));
          return textureSample(colorTexture, colorSampler, uv);
        }
      `,
    });

    const bindGroupLayout = device.createBindGroupLayout({
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: "filtering" },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: "float", viewDimension: "2d" },
        },
      ],
    });

    const pipelineLayout = device.createPipelineLayout({
      bindGroupLayouts: [bindGroupLayout],
    });

    blitPipeline = {
      renderPipeline: device.createRenderPipeline({
        layout: pipelineLayout,
        vertex: {
          module: blitShader,
          entryPoint: "vs",
        },
        fragment: {
          module: blitShader,
          entryPoint: "fs",
          targets: [{ format }],
        },
        primitive: {
          topology: "triangle-list",
        },
      }),
      bindGroupLayout,
    };
  };

  createBlitPipeline();
  sampler = device.createSampler({ magFilter: "linear", minFilter: "linear" });
  createOffscreenTarget(canvas.width, canvas.height);

  return {
    prepareSceneFormat(nextFormat: GPUTextureFormat) {
      if (nextFormat === currentSceneFormat) {
        return {
          commit() {},
          discard() {},
        };
      }

      const target = createSceneTarget(nextFormat, canvas.width, canvas.height);
      let nextBindGroup: GPUBindGroup | null;
      try {
        nextBindGroup = createSceneTargetBindGroup(target.view);
      } catch (error) {
        target.texture.destroy();
        throw error;
      }
      let committed = false;
      return {
        commit() {
          if (committed) return;
          committed = true;
          const previous = colorTexture;
          currentSceneFormat = nextFormat;
          colorTexture = target.texture;
          colorTextureView = target.view;
          bindGroup = nextBindGroup;
          previous?.destroy();
        },
        discard() {
          if (!committed) target.texture.destroy();
        },
      };
    },

    setSceneFormat(nextFormat: GPUTextureFormat): void {
      const prepared = this.prepareSceneFormat(nextFormat);
      prepared.commit();
    },

    beginScenePass(
      encoder: GPUCommandEncoder,
      {
        clearColor = [0.0, 0.0, 0.0, 1.0],
        timestampWrites,
      }: {
        readonly clearColor?: GPUColor;
        readonly timestampWrites?: GPURenderPassTimestampWrites;
      } = {},
    ): GPURenderPassEncoder {
      const passDescriptor: GPURenderPassDescriptor = {
        ...(timestampWrites ? { timestampWrites } : {}),
        colorAttachments: [
          {
            view: colorTextureView!,
            clearValue: clearColor,
            loadOp: "clear",
            storeOp: "store",
          },
        ],
      };

      return encoder.beginRenderPass(passDescriptor);
    },

    blit(
      encoder: GPUCommandEncoder,
      {
        timestampWrites,
      }: {
        readonly timestampWrites?: GPURenderPassTimestampWrites;
      } = {},
    ): void {
      // Render pass
      const swapchainTexture = context.getCurrentTexture();
      const passDescriptor: GPURenderPassDescriptor = {
        ...(timestampWrites ? { timestampWrites } : {}),
        colorAttachments: [
          {
            view: swapchainTexture.createView(),
            clearValue: [0, 0, 0, 1],
            loadOp: "clear",
            storeOp: "store",
          },
        ],
      };

      const pass = encoder.beginRenderPass(passDescriptor);
      pass.setPipeline(blitPipeline!.renderPipeline);
      pass.setBindGroup(0, bindGroup);
      pass.draw(3);
      pass.end();
    },

    recreateOnResize(width: number, height: number): void {
      if (
        !colorTexture ||
        colorTexture.width !== width ||
        colorTexture.height !== height
      ) {
        if (colorTexture) {
          colorTexture.destroy();
        }
        createOffscreenTarget(width, height);
      }
    },

    get sceneFormat(): GPUTextureFormat {
      return currentSceneFormat;
    },
    getSceneTexture(): GPUTexture | null {
      return colorTexture;
    },

    destroy(): void {
      if (colorTexture) {
        colorTexture.destroy();
      }
    },
  };
};
