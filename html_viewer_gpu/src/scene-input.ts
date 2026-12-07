import type { SceneManifestV1 } from "./scene-manifest.js";

export type Vec3 = readonly [number, number, number];
export type Quaternion = readonly [number, number, number, number];

export interface SceneTransform {
  readonly position: Vec3;
  readonly rotation: Quaternion;
}

export interface PlaneSceneInput {
  readonly kind: "plane";
  readonly manifestUrl: string;
  readonly scene: SceneTransform;
}

export interface EmbeddedSceneInput {
  readonly kind: "embedded";
  readonly manifest: SceneManifestV1;
  readonly scene: SceneTransform;
}

export type SceneInput = PlaneSceneInput | EmbeddedSceneInput;
