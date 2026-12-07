import type { ViewerSceneOption } from "./viewer-contracts.js";

export interface SceneSizeAxis {
  /** Size keys in ascending order, e.g. ["XXS","XS","S","M","L","XL","XXL"]. */
  readonly keys: readonly string[];
  /** Manifest index -> size key, for every scene. */
  readonly keyByIndex: readonly string[];
}

const LETTER_SIZE_PATTERN = /^(X*)([SL])$/i;
const NUMBER_SIZE_PATTERN = /^-?(?:\d+\.?\d*|\.\d+)$/;

const sceneOptionLabel = (scene: ViewerSceneOption, index: number): string =>
  scene.name ?? scene.label ?? `Scene ${index + 1}`;

export const parseSizeToken = (
  raw: string,
): { kind: "letter" | "number"; rank: number } | null => {
  const letterMatch = LETTER_SIZE_PATTERN.exec(raw);
  if (letterMatch) {
    const suffix = letterMatch[2].toUpperCase();
    const distance = letterMatch[1].length + 1;
    return { kind: "letter", rank: suffix === "S" ? -distance : distance };
  }
  if (NUMBER_SIZE_PATTERN.test(raw))
    return { kind: "number", rank: Number(raw) };
  if (raw.toUpperCase() === "M") return { kind: "letter", rank: 0 };
  return null;
};

const canonicalSizeKey = (raw: string, kind: "letter" | "number"): string =>
  kind === "letter" ? raw.toUpperCase() : raw;

export const detectSceneSizeAxis = (
  scenes: readonly ViewerSceneOption[],
): SceneSizeAxis | null => {
  const parsedScenes: { readonly key: string; readonly rank: number }[] = [];
  let kind: "letter" | "number" | null = null;
  for (const [index, scene] of scenes.entries()) {
    const label = sceneOptionLabel(scene, index);
    const separator = label.indexOf("/");
    if (separator < 0) return null;
    const remainder = label.slice(separator + 1);
    if (!remainder) return null;
    const parsed = parseSizeToken(label.slice(0, separator));
    if (!parsed) return null;
    if (kind !== null && kind !== parsed.kind) return null;
    kind = parsed.kind;
    parsedScenes.push({
      key: canonicalSizeKey(label.slice(0, separator), parsed.kind),
      rank: parsed.rank,
    });
  }
  const rankByKey = new Map<string, number>();
  for (const scene of parsedScenes) rankByKey.set(scene.key, scene.rank);
  if (rankByKey.size < 2) return null;
  const keys = [...rankByKey.entries()]
    .sort(
      ([leftKey, leftRank], [rightKey, rightRank]) =>
        leftRank - rightRank || leftKey.localeCompare(rightKey),
    )
    .map(([key]) => key);
  return {
    keys,
    keyByIndex: parsedScenes.map((scene) => scene.key),
  };
};

export const defaultSizeIndex = (count: number): number =>
  Math.floor((count - 1) / 2);

export const defaultSceneIndex = (
  scenes: readonly ViewerSceneOption[] | null,
): number => {
  if (!scenes?.length) return 0;
  const axis = detectSceneSizeAxis(scenes);
  if (!axis) return 0;
  const defaultKey = axis.keys[defaultSizeIndex(axis.keys.length)];
  const index = axis.keyByIndex.indexOf(defaultKey);
  return index < 0 ? 0 : index;
};

export const stripSizePrefix = (label: string): string => {
  const separator = label.indexOf("/");
  return separator < 0 ? label : label.slice(separator + 1);
};

export const nextSceneInSize = (
  axis: SceneSizeAxis | null,
  scenesLength: number,
  current: number,
): number => {
  if (!axis) return (current + 1) % scenesLength;
  const currentKey = axis.keyByIndex[current];
  for (let offset = 1; offset <= scenesLength; offset += 1) {
    const candidate = (current + offset) % scenesLength;
    if (axis.keyByIndex[candidate] === currentKey) return candidate;
  }
  return current;
};
