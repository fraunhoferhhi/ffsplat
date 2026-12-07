import type { RequiredSceneStage } from "./progressive-scene-loader.js";
import type { ProgressiveSceneStage } from "./progressive-scene-loader.js";
import type { ScenePlaneName } from "./scene-manifest.js";
import type {
  AttributeFades,
  AttributeKey,
  AttributePanelKey,
  AttributeReadiness,
  AttributeState,
  ViewerChangeOrigin,
} from "./viewer-contracts.js";

interface AttributeRow {
  /** The loader's and the manifest's name for the stage that delivers it. */
  readonly stage: ProgressiveSceneStage;
  /** The public API's name for it. */
  readonly key: AttributePanelKey;
  readonly planes: readonly ScenePlaneName[];
  readonly label: string;
}

interface StageAttributeRow extends AttributeRow {
  readonly stage: RequiredSceneStage;
  readonly key: AttributeKey;
}

/**
 * Every attribute a progressive scene delivers, in the order the stages load,
 * which is also the attribute panel's order. Stage and plane names come from
 * the loader and the manifest, keys from the public API; both are visible to
 * hosts, and this table is the one place the two vocabularies meet.
 */
export const ATTRIBUTE_ROWS: readonly AttributeRow[] = [
  {
    stage: "bootstrap",
    key: "positionCoarse",
    planes: ["positionCoarse"],
    label: "Position (coarse)",
  },
  {
    stage: "positionDetail",
    key: "positionDetail",
    planes: ["positionDetail"],
    label: "Position detail",
  },
  {
    stage: "baseColor",
    key: "shDc",
    planes: ["baseColor"],
    label: "Base color",
  },
  { stage: "opacity", key: "opacity", planes: ["opacity"], label: "Opacity" },
  { stage: "scales", key: "scales", planes: ["scales"], label: "Scales" },
  {
    stage: "rotations",
    key: "rotations",
    planes: ["rotations"],
    label: "Rotations",
  },
  {
    stage: "sh",
    key: "shAc",
    planes: ["shCentroids", "shLabels"],
    label: "View-dep color",
  },
];

/** The stages after the bootstrap, each carrying one attribute a host can toggle. */
export const STAGE_ATTRIBUTE_ROWS = ATTRIBUTE_ROWS.slice(
  1,
) as readonly StageAttributeRow[];

export const attributeForStage = (stage: RequiredSceneStage): AttributeKey =>
  STAGE_ATTRIBUTE_ROWS.find((row) => row.stage === stage)!.key;

/**
 * The order of the per-attribute fade slots the renderers read, and of the keys
 * in every attribute record the API hands out.
 */
export const ATTRIBUTE_KEYS: readonly AttributeKey[] = [
  "positionDetail",
  "shDc",
  "shAc",
  "scales",
  "rotations",
  "opacity",
];
export const RENDER_ATTRIBUTE_KEYS: readonly AttributeKey[] =
  ATTRIBUTE_KEYS.filter((key) => key !== "positionDetail");

export const combinePositionDetailFade = (
  userFade: number,
  readinessFade: number,
): number => userFade * readinessFade;
export const ATTRIBUTE_FADE_DURATION_MS = 2_250;

/** Smoothstepped progress of a fade-in that began at `startedAt`, 0 if it has not. */
export const attributeFadeAt = (startedAt: number | null): number => {
  if (startedAt === null) return 0;
  const amount = Math.min(
    1,
    (performance.now() - startedAt) / ATTRIBUTE_FADE_DURATION_MS,
  );
  return amount * amount * (3 - 2 * amount);
};

const createState = <T>(value: T): Record<AttributeKey, T> =>
  Object.fromEntries(ATTRIBUTE_KEYS.map((key) => [key, value])) as Record<
    AttributeKey,
    T
  >;
export class ViewerAttributes {
  readonly fades: AttributeFades = createState(1);
  private readonly state: AttributeState = createState(true);
  private readonly readiness: AttributeReadiness = createState(true);
  private readonly desired: Partial<AttributeState> = {};
  private readonly animations: Partial<
    Record<
      AttributeKey,
      { readonly from: number; readonly to: number; readonly startMs: number }
    >
  > = {};

  constructor(
    private readonly requestRender: () => void,
    private readonly syncControls: (
      state: AttributeState,
      readiness: AttributeReadiness,
    ) => void,
    private readonly onStateChanged: (
      origin: ViewerChangeOrigin,
    ) => void = () => {},
  ) {}

  get(): AttributeState {
    return { ...this.state };
  }

  getReadiness(): AttributeReadiness {
    return { ...this.readiness };
  }

  clearIntent(): void {
    for (const key of ATTRIBUTE_KEYS) delete this.desired[key];
  }

  setPending(keys: readonly AttributeKey[]): void {
    const previous = this.get();
    for (const key of keys) {
      this.readiness[key] = false;
      this.state[key] = false;
      this.fades[key] = 0;
      delete this.animations[key];
    }
    this.sync();
    this.notifyStateChanged(previous, "system");
  }

  setReady(
    key: AttributeKey,
    {
      enabled = true,
      immediate = false,
      origin = "system",
    }: {
      readonly enabled?: boolean;
      readonly immediate?: boolean;
      readonly origin?: ViewerChangeOrigin;
    } = {},
  ): void {
    const previous = this.get();
    this.readiness[key] = true;
    const desired = this.desired[key] ?? enabled;
    this.state[key] = desired;
    this.set({ [key]: desired }, { immediate }, origin);
    this.notifyStateChanged(previous, origin);
  }

  set(
    next: Partial<AttributeState>,
    { immediate = false }: { readonly immediate?: boolean } = {},
    origin: ViewerChangeOrigin = "system",
  ): void {
    const previous = this.get();
    const now = performance.now();
    this.update(now);
    const changed = new Set<AttributeKey>();
    for (const key of ATTRIBUTE_KEYS) {
      const enabled = next[key];
      if (enabled === undefined) continue;
      this.desired[key] = enabled;
      if (!this.readiness[key]) continue;
      this.state[key] = enabled;
      changed.add(key);
    }
    for (const key of changed) {
      const target = this.state[key] ? 1 : 0;
      if (immediate) {
        this.fades[key] = target;
        delete this.animations[key];
      } else if (this.fades[key] !== target) {
        this.animations[key] = {
          from: this.fades[key],
          to: target,
          startMs: now,
        };
      }
    }
    this.sync();
    this.notifyStateChanged(previous, origin);
    this.requestRender();
  }

  update(now: number): {
    readonly changed: boolean;
    readonly animating: boolean;
  } {
    let changed = false;
    let animating = false;
    for (const key of ATTRIBUTE_KEYS) {
      const animation = this.animations[key];
      if (!animation) continue;
      const amount = Math.min(
        1,
        (now - animation.startMs) / ATTRIBUTE_FADE_DURATION_MS,
      );
      const smooth = amount * amount * (3 - 2 * amount);
      this.fades[key] =
        animation.from + (animation.to - animation.from) * smooth;
      changed = true;
      if (amount === 1) delete this.animations[key];
      else animating = true;
    }
    return { changed, animating };
  }

  get animating(): boolean {
    return Object.keys(this.animations).length > 0;
  }

  sync(): void {
    this.syncControls(this.state, this.readiness);
  }

  private notifyStateChanged(
    previous: AttributeState,
    origin: ViewerChangeOrigin,
  ): void {
    if (ATTRIBUTE_KEYS.some((key) => previous[key] !== this.state[key]))
      this.onStateChanged(origin);
  }
}
