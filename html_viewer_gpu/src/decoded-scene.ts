import {
  createProgressiveDecodedSceneSplats,
  updateProgressiveDecodedSceneSplats,
  type DecodedSceneView,
  type DecodedSplats,
  type ProgressiveDecodedPlane,
} from "./sog-xt-splats.js";
import type { DecodedTexture, SogXtMeta } from "./sog-xt-bundle.js";
import type { PreparedAnimationTrack } from "./camera-tour.js";
import type { SceneTransform, Vec3 } from "./scene-input.js";

export interface SceneSettings {
  readonly background?: { readonly color?: Vec3 };
  readonly camera?: {
    readonly fov?: number;
    readonly position?: Vec3;
    readonly target?: Vec3;
  };
  /** A prepared tour, inline or as a sidecar the viewer fetches on first play. */
  readonly authoredTour?:
    | PreparedAnimationTrack
    | { readonly url: string; readonly bytes: number };
}

export interface DecodedScenePayload {
  readonly format: "sog-xt";
  readonly profile: string | undefined;
  readonly gaussianCount: number;
  readonly meta: SogXtMeta;
  readonly textures: Map<string, DecodedTexture>;
  readonly splats: DecodedSplats | null;
  readonly view: DecodedSceneView;
}

const createProgressiveDecodedScenePayload = ({
  meta,
  textures,
  scene,
  previous,
  changedPlanes,
}: {
  readonly meta: SogXtMeta;
  readonly textures: readonly DecodedTexture[];
  readonly scene: SceneTransform;
  readonly previous?: DecodedScenePayload;
  readonly changedPlanes?: Iterable<ProgressiveDecodedPlane>;
}): DecodedScenePayload => {
  const view: DecodedSceneView = { scene };
  const textureMap = new Map(
    textures.map((texture) => [texture.filename, texture]),
  );
  const splats =
    previous?.splats && changedPlanes
      ? updateProgressiveDecodedSceneSplats(previous.splats, {
          meta,
          images: textureMap,
          view,
          changedPlanes,
        })
      : createProgressiveDecodedSceneSplats(meta, textureMap, view);
  return {
    format: "sog-xt",
    profile: meta.profile,
    gaussianCount: Number(meta.count ?? 0),
    meta,
    textures: textureMap,
    splats,
    view,
  };
};

export { createProgressiveDecodedScenePayload };
