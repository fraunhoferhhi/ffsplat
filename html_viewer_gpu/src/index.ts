// viewer-runtime boots the page at its top level. Re-exporting from it keeps it in
// the bundle: the "smallest" treeshake preset drops side-effect-only imports.
export { createViewer } from "./viewer-runtime.js";
export { createRadixSorter } from "./webgpu/radix-sort.js";
/**
 * The plane decoder, on its own. A scene's planes are ordinary encoded images and
 * turning them into pixels is useful outside a viewer — and it is the surface the
 * equivalence check needs: `decodeImagePixels(bytes, { offThread: false })` is the
 * `Image` path that has always been correct, `decodeImageBytesOffThread` is the
 * worker, and the two must agree byte for byte.
 */
export { decodeImageBytesToRgba as decodeImagePixels } from "./sog-xt-bundle.js";
export {
  decodeImageBytesOffThread,
  inspectEncodedImage,
  shutdownImageDecodeWorkers,
} from "./image-decode.js";
export type { DecodedImagePixels, EncodedImageInfo } from "./image-decode.js";
export type { SceneSource } from "./backend-contracts.js";
export type {
  Viewer,
  ViewerBranding,
  ViewerOptions,
  ViewerUiConfig,
  ViewerUiMode,
  ViewerUiRegion,
  ViewerUiState,
} from "./viewer-contracts.js";
export type {
  SceneAsset,
  SceneManifestV1,
  ScenePlaneAssets,
  ScenePlaneName,
} from "./scene-manifest.js";
