// Assembles the per-frame WebGPU splat pipeline into a single submit:
//   morph prep → Stage-1 compute (cull/project/shade)  →  GPU radix sort by
//   camera depth
//   →  vertex-pulling draw into the presenter's selected scene target
//   →  present blit (pass-through copy to the swapchain).
//
// No per-frame CPU work beyond writing the small camera uniform; no readbacks.
// Attribute buffers come in resident from decodeSogXtSceneToGpu (world space).

import { PASSES, createRadixSorter } from "./radix-sort.js";
import { createIndirectPrep } from "./indirect-prep.js";
import { createMorphPrep } from "./morph-prep.js";
import {
  RECORD_STRIDE_F32,
  buildStage1Camera,
  createStage1Pass,
} from "./stage1.js";
import { createSplatDraw } from "./splat-draw.js";
import type { DecodedGpuScene } from "./decode-scene.js";
import { POSITION_RECORD_F32 } from "./decode-shaders.js";
import type { createPresenter } from "./present.js";
import type { FrameTimer } from "../timing-hud.js";
import { readbackBuffer } from "./readback.js";
import type {
  BackendCamera,
  RenderOptions,
  RenderingSettings,
} from "../render-types.js";

// Deliberately a function, not a module-level constant: `GPUBufferUsage` is a
// WebGPU namespace object, and browsers without WebGPU at all (Firefox on
// macOS) do not define it. Evaluating it at module scope throws a ReferenceError
// while the bundle is still being imported, which takes the WebGL2 backend down
// with it and leaves the page blank. Every reference to a `GPU*` global has to
// sit behind a call that only runs once a device exists.
const sortBufferUsage = (): GPUBufferUsageFlags =>
  GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
const VALUE_OFFSET = 256;
const DEFAULT_RENDERING_VARIANTS = [
  { radiusClip: 0, accumulation: "float16" },
  { radiusClip: 0, accumulation: "unorm8" },
  { radiusClip: 1, accumulation: "float16" },
  { radiusClip: 1, accumulation: "unorm8" },
] as const satisfies readonly RenderingSettings[];

const sceneFormatFor = (
  accumulation: Required<RenderingSettings>["accumulation"],
): GPUTextureFormat =>
  accumulation === "float16" ? "rgba16float" : "rgba8unorm";

/**
 * @param {GPUDevice} device
 * @param {object} opts
 *   presenter   - from createPresenter (owns the scene target + blit)
 *   decoded     - single-scene sugar for scenes: [{ decoded, fade: 1 }]
 *   scenes      - 1..2 resident decoded scenes with mutable fade values
 *   sceneFormat - scene target format (default "rgba16float")
 *   frameTimer  - optional createFrameTimer with stages
 *                 ["stage1","sort","draw","blit"]
 *   clearColor  - background in the as-trained color space (default black)
 *
 * Colors are blended in the as-trained ("gamma") space and blitted without
 * sRGB re-encoding — the space gsplat and the WebGL2 backend blend in.
 */
interface SceneRendererOptions {
  readonly presenter: ReturnType<typeof createPresenter>;
  readonly decoded?: DecodedGpuScene;
  readonly scenes?: readonly {
    readonly decoded: DecodedGpuScene;
    readonly fade: number;
  }[];
  readonly sceneFormat?: GPUTextureFormat;
  readonly radiusClip?: number;
  readonly frameTimer?: FrameTimer | null;
  readonly clearColor?: GPUColor;
}

export const createSceneRenderer = (
  device: GPUDevice,
  opts: SceneRendererOptions,
) => {
  const {
    presenter,
    decoded,
    scenes: sceneOptions,
    sceneFormat = "rgba16float",
    radiusClip = 0,
    frameTimer = null,
    clearColor = [0, 0, 0, 1],
  } = opts;
  const scenes = (sceneOptions ?? [{ decoded: decoded!, fade: 1 }]).map(
    (scene) => {
      const sr = scene.decoded.sceneRotation;
      return {
        decoded: scene.decoded,
        fade: scene.fade,
        sceneRotInv: [-sr[0], -sr[1], -sr[2], sr[3]],
      };
    },
  );
  const counts = scenes.map((scene) => scene.decoded.activeCount);
  const totalCount = counts.reduce((sum, count) => sum + count, 0);
  let selectedIndex = -1;
  let currentSettings: Required<RenderingSettings> = {
    radiusClip,
    accumulation: sceneFormat === "rgba16float" ? "float16" : "unorm8",
  };
  const stage1Variants = new Map<string, ReturnType<typeof createStage1Pass>>();
  const drawVariants = new Map<string, ReturnType<typeof createSplatDraw>>();

  // Sort ping-pong buffers + Stage-1 outputs. keysA/valuesA hold Stage-1's
  // (key, splatId); the radix sort leaves the sorted result back in A.
  const keysA = device.createBuffer({
    size: Math.max(4, totalCount * 4),
    usage: sortBufferUsage(),
  });
  const valuesA = device.createBuffer({
    size: VALUE_OFFSET + Math.max(4, totalCount * 4),
    usage: sortBufferUsage(),
  });
  const keysB = device.createBuffer({
    size: Math.max(4, totalCount * 4),
    usage: sortBufferUsage(),
  });
  const valuesB = device.createBuffer({
    size: Math.max(4, totalCount * 4),
    usage: sortBufferUsage(),
  });
  const records = device.createBuffer({
    size: Math.max(4, totalCount * RECORD_STRIDE_F32 * 4),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const indirectParams = device.createBuffer({
    size: PASSES * 16,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
  });
  const dispatchArgs = device.createBuffer({
    size: 4 * 3 * 4,
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT,
  });
  const drawArgs = device.createBuffer({
    size: 4 * 4,
    usage:
      GPUBufferUsage.STORAGE |
      GPUBufferUsage.INDIRECT |
      GPUBufferUsage.COPY_SRC,
  });

  const stage1Buffers = scenes.map(({ decoded: scene }) => ({
    positions: scene.positions,
    quats: scene.quats,
    scales: scene.scales,
    sh0Opacity: scene.sh0Opacity,
    shData: scene.shData,
    records,
    keys: keysA,
    values: valuesA,
  }));
  type MorphScratch = {
    readonly positions: GPUBuffer;
    readonly sh0Opacity: GPUBuffer;
  };
  const morphStates = scenes.map(() => ({ morphT: 0, scaleFade: 1 }));
  let morphScratch: MorphScratch[] | null = null;
  let morphPrep: ReturnType<typeof createMorphPrep> | null = null;
  const stage1VariantKey = (settings: Required<RenderingSettings>): string =>
    `${settings.radiusClip}:${morphScratch ? "morph" : "resident"}`;
  const drawVariantKey = (settings: Required<RenderingSettings>): string =>
    settings.accumulation;
  const getStage1Variant = (settings: Required<RenderingSettings>) => {
    const key = stage1VariantKey(settings);
    const cached = stage1Variants.get(key);
    if (cached) return cached;
    const inputs = morphScratch
      ? stage1Buffers.map((buffer, index) => ({
          ...buffer,
          positions: morphScratch![index].positions,
          sh0Opacity: morphScratch![index].sh0Opacity,
        }))
      : stage1Buffers;
    const created = createStage1Pass(device, inputs, settings.radiusClip);
    stage1Variants.set(key, created);
    return created;
  };
  const getDrawVariant = (settings: Required<RenderingSettings>) => {
    const key = drawVariantKey(settings);
    const cached = drawVariants.get(key);
    if (cached) return cached;
    const created = createSplatDraw(
      device,
      {
        values: { buffer: valuesA, offset: VALUE_OFFSET, size: totalCount * 4 },
        records,
      },
      sceneFormatFor(settings.accumulation),
    );
    drawVariants.set(key, created);
    return created;
  };
  let stage1 = getStage1Variant(currentSettings);
  const startMorph = (): boolean => {
    // A morph pairs each scene with the other one, so it is only defined while
    // two are resident. Refusing here rather than at the call site keeps
    // `scenes[1 - index]` from reading past the end if anything ever asks for
    // a morph on the single-scene renderer a finished transition installs.
    if (scenes.length !== 2) return false;
    if (morphScratch) return true;
    morphScratch = scenes.map(({ decoded: scene }) => ({
      positions: device.createBuffer({
        size: Math.max(4, scene.activeCount * POSITION_RECORD_F32 * 4),
        usage: GPUBufferUsage.STORAGE,
      }),
      sh0Opacity: device.createBuffer({
        size: Math.max(4, scene.activeCount * 2 * 4),
        usage: GPUBufferUsage.STORAGE,
      }),
    }));
    morphPrep = createMorphPrep(
      device,
      scenes.map((scene, index) => {
        const other = scenes[1 - index];
        return {
          count: scene.decoded.activeCount,
          otherCount: other.decoded.activeCount,
          positions: scene.decoded.positions,
          sh0Opacity: scene.decoded.sh0Opacity,
          otherPositions: other.decoded.positions,
          otherSh0Opacity: other.decoded.sh0Opacity,
          outputPositions: morphScratch![index].positions,
          outputSh0Opacity: morphScratch![index].sh0Opacity,
          outputRecords: records,
        };
      }),
    );
    stage1 = getStage1Variant(currentSettings);
    return true;
  };
  const prep = createIndirectPrep(device, {
    survivors: valuesA,
    params: indirectParams,
    dispatchArgs,
    drawArgs,
  });
  const sorter = createRadixSorter(device, totalCount);
  let draw = getDrawVariant(currentSettings);
  let settingsUpdate = Promise.resolve();
  let destroyed = false;

  const prepareRenderingSettings = (
    settings: readonly RenderingSettings[] = DEFAULT_RENDERING_VARIANTS,
  ): Promise<void> => {
    const update = settingsUpdate.then(() => {
      if (destroyed) return;
      for (const requested of settings) {
        const nextSettings: Required<RenderingSettings> = {
          ...currentSettings,
          ...requested,
        };
        getStage1Variant(nextSettings);
        getDrawVariant(nextSettings);
      }
    });
    settingsUpdate = update.catch(() => {});
    return update;
  };

  const applyRenderingSettings = (
    settings: RenderingSettings,
  ): Promise<void> => {
    if (destroyed) return Promise.resolve();
    const nextSettings: Required<RenderingSettings> = {
      ...currentSettings,
      ...settings,
    };
    const stage1Changed =
      nextSettings.radiusClip !== currentSettings.radiusClip;
    const drawChanged =
      stage1Changed ||
      nextSettings.accumulation !== currentSettings.accumulation;
    const targetFormat = sceneFormatFor(nextSettings.accumulation);
    const targetChanged = targetFormat !== presenter.sceneFormat;
    if (!stage1Changed && !drawChanged && !targetChanged)
      return Promise.resolve();

    const nextStage1 = getStage1Variant(nextSettings);
    const nextDraw = getDrawVariant(nextSettings);
    let preparedTarget: Awaited<
      ReturnType<typeof presenter.prepareSceneFormat>
    > | null = null;
    try {
      if (targetChanged) {
        preparedTarget = presenter.prepareSceneFormat(targetFormat);
      }
    } catch (error) {
      preparedTarget?.discard();
      throw error;
    }

    // All replacement resources are ready before this synchronous commit. A
    // frame can therefore observe either the old or the new specialized set,
    // never a mixture of radius and accumulation variants.
    preparedTarget?.commit();
    stage1 = nextStage1;
    draw = nextDraw;
    currentSettings = nextSettings;
    return Promise.resolve();
  };

  const setRenderingSettings = (settings: RenderingSettings): Promise<void> => {
    const update = settingsUpdate.then(() => {
      if (destroyed) return;
      return applyRenderingSettings(settings);
    });
    settingsUpdate = update.catch(() => {});
    return update;
  };

  const ts = (stage: string): GPUComputePassTimestampWrites | undefined =>
    frameTimer?.timestampWrites(stage);

  return {
    /**
     * Records and submits one frame.
     * @param {object} cam - { view, proj, width, height, cameraPos }
     */
    renderFrame(
      cam: BackendCamera,
      {
        sort = true,
        attributeFades = [1, 1, 1, 1, 1],
        pointScale = 0.002,
        positionDetailFade = 1,
      }: RenderOptions = {},
    ): void {
      let minDepth = Infinity;
      let maxDepth = 0;
      for (const scene of scenes) {
        const { center, radius } = scene.decoded.sceneBounds;
        const centerDepth = -(
          cam.view[2] * center[0] +
          cam.view[6] * center[1] +
          cam.view[10] * center[2] +
          cam.view[14]
        );
        minDepth = Math.min(minDepth, centerDepth - radius);
        maxDepth = Math.max(maxDepth, centerDepth + radius);
      }
      let recordBase = 0;
      const recordBases: number[] = [];
      for (let i = 0; i < scenes.length; i += 1) {
        const scene = scenes[i];
        recordBases.push(recordBase);
        const morphState = morphScratch ? morphStates[i] : null;
        const sceneAttributeFades = morphState
          ? [
              attributeFades[0],
              attributeFades[1],
              attributeFades[2] * morphState.scaleFade,
              attributeFades[3],
              attributeFades[4],
            ]
          : attributeFades;
        stage1.setCamera(
          i,
          buildStage1Camera({
            view: cam.view,
            proj: cam.proj,
            width: cam.width,
            height: cam.height,
            cameraPos: cam.cameraPos,
            count: counts[i],
            sceneRotInv: scene.sceneRotInv,
            shTileArea: scene.decoded.shTileArea ?? 0,
            minDepth,
            maxDepth,
            sortThisFrame: sort,
            morphActive: morphScratch !== null,
            recordBase,
            fadeAlpha: scene.fade,
            attributeFades: sceneAttributeFades,
            pointScale,
            positionDetailFade,
            selectedIndex:
              selectedIndex >= recordBase &&
              selectedIndex < recordBase + counts[i]
                ? selectedIndex - recordBase
                : -1,
          }),
        );
        recordBase += counts[i];
      }

      const encoder = device.createCommandEncoder();
      if (morphPrep) {
        // The shared morphT runs outgoing -> incoming. The incoming scene
        // reverses it so it starts at the outgoing match and flies home.
        morphPrep.encode(
          encoder,
          morphStates.map((state, index) =>
            index === 0 ? state.morphT : 1 - state.morphT,
          ),
          recordBases,
        );
      }
      if (sort) {
        encoder.clearBuffer(valuesA, 0, 4);
      }
      stage1.encode(encoder, counts, { timestampWrites: ts("stage1") });
      if (sort) {
        prep.encode(encoder, { timestampWrites: ts("prep") });
        sorter.encodeIndirect(encoder, {
          keysA,
          valuesA: {
            buffer: valuesA,
            offset: VALUE_OFFSET,
            size: totalCount * 4,
          },
          keysB,
          valuesB,
          paramsBuffer: indirectParams,
          dispatchArgsBuffer: dispatchArgs,
          timestampWrites: ts("sort"),
        });
      } else if (frameTimer) {
        // Indirect prep and the sort only run on sorting frames; record them as
        // zero-span so every stage has a sample in each measured frame.
        frameTimer.writeZero(encoder, "prep");
        frameTimer.writeZero(encoder, "sort");
      }

      const scenePass = presenter.beginScenePass(encoder, {
        clearColor,
        timestampWrites: ts("draw"),
      });
      draw.encodeIndirect(scenePass, drawArgs);
      scenePass.end();

      presenter.blit(encoder, { timestampWrites: ts("blit") });

      if (frameTimer) {
        frameTimer.resolve(encoder);
      }
      device.queue.submit([encoder.finish()]);
    },

    prepareRenderingSettings,
    setRenderingSettings,

    records,
    keysA,
    valuesA,

    setFade(index: number, value: number): void {
      scenes[index].fade = value;
    },

    setMorph(index: number, morphT: number, scaleFade: number): void {
      if (!startMorph()) return;
      morphStates[index].morphT = morphT;
      morphStates[index].scaleFade = scaleFade;
    },

    setHighlight(index: number) {
      selectedIndex = index;
    },

    async readVisibleCount() {
      return readbackBuffer(
        device,
        { size: 4 },
        (staging, encoder) => {
          encoder.copyBufferToBuffer(valuesA, 0, staging, 0, 4);
        },
        (range) => new Uint32Array(range)[0],
      );
    },

    destroy() {
      if (destroyed) return;
      destroyed = true;
      for (const variant of stage1Variants.values()) variant.destroy();
      for (const variant of drawVariants.values()) variant.destroy();
      morphPrep?.destroy();
      morphScratch?.forEach((scratch) => {
        scratch.positions.destroy();
        scratch.sh0Opacity.destroy();
      });
      prep.destroy();
      sorter.destroy();
      keysA.destroy();
      valuesA.destroy();
      keysB.destroy();
      valuesB.destroy();
      records.destroy();
      indirectParams.destroy();
      dispatchArgs.destroy();
      drawArgs.destroy();
    },
  };
};
