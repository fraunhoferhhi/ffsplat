import {
  decodeImageBytesOffThread,
  type DecodedImagePixels,
} from "./image-decode.js";

export interface SogXtField {
  readonly files: readonly string[];
  readonly mins: SogXtRange;
  readonly maxs: SogXtRange;
}

export interface SogXtShField extends SogXtField {
  readonly centroidSide: number;
  readonly tileRows: number;
  readonly tileCols: number;
  readonly centroidsMins: SogXtRange;
  readonly centroidsMaxs: SogXtRange;
}

export type SogXtRange = number | readonly number[];

export const expandSogXtRange = (
  value: SogXtRange,
  count: number,
): number[] => {
  if (typeof value === "number") return new Array<number>(count).fill(value);
  return value.length === count
    ? [...value]
    : new Array<number>(count).fill(value[0]);
};

export interface SogXtMeta {
  readonly mask: SogXtField;
  readonly means: SogXtField;
  readonly opacities: SogXtField;
  readonly scales: SogXtField;
  readonly quats: SogXtField;
  readonly sh0: SogXtField;
  readonly shN: SogXtShField;
  readonly count: number;
  readonly gridSide: number;
  readonly format: string;
  readonly profile: string;
}

export interface BundleFile {
  readonly filename: string;
  readonly compression: string;
  readonly data: Uint8Array;
}

export interface LoadProgress {
  readonly phase: string;
  readonly fraction: number | null;
  readonly receivedBytes?: number;
  readonly totalBytes?: number | null;
}

export interface DecodedTexture {
  readonly filename: string;
  readonly width: number;
  readonly height: number;
  data?: Uint8ClampedArray;
}

export type BundleContents = Response | ArrayBuffer | Blob | ArrayBufferView;

const readResponseBytes = async (
  contentsPromise: BundleContents | PromiseLike<BundleContents>,
  onProgress?: (progress: LoadProgress) => void,
): Promise<ArrayBuffer> => {
  const contents = await contentsPromise;
  if (contents instanceof Response) {
    const totalBytes = Number(contents.headers.get("Content-Length")) || null;
    if (!contents.body || contents.type === "opaque") {
      const bytes = await contents.arrayBuffer();
      onProgress?.({
        phase: "download",
        fraction: totalBytes ? 1 : null,
        receivedBytes: bytes.byteLength,
        totalBytes,
      });
      return bytes;
    }
    const reader = contents.body.getReader();
    const chunks: Uint8Array[] = [];
    let receivedBytes = 0;
    onProgress?.({
      phase: "download",
      fraction: totalBytes ? 0 : null,
      receivedBytes,
      totalBytes,
    });
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      receivedBytes += value.byteLength;
      onProgress?.({
        phase: "download",
        fraction: totalBytes ? receivedBytes / totalBytes : null,
        receivedBytes,
        totalBytes,
      });
    }
    const bytes = new Uint8Array(receivedBytes);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
    return bytes.buffer;
  }
  if (contents instanceof ArrayBuffer) {
    return contents;
  }
  if (contents instanceof Blob) {
    return contents.arrayBuffer();
  }
  if (ArrayBuffer.isView(contents)) {
    return contents.buffer.slice(
      contents.byteOffset,
      contents.byteOffset + contents.byteLength,
    );
  }
  throw new Error("Unsupported bundle contents");
};

/**
 * Either canvas kind, asked only for the one context this decoder wants.
 *
 * It is structural rather than `HTMLCanvasElement | OffscreenCanvas` because
 * `getContext` is overloaded per canvas kind: asking the union for a context
 * resolves to the widest of the overloads' return types, and *which* overload set
 * is in play turned out to depend on what else the program had already checked —
 * adding an import to this file was enough to break the assignment below. One
 * signature, one answer, no dependence on file order.
 */
interface ReadbackCanvas {
  width: number;
  height: number;
  getContext(
    id: "webgl2",
    options?: WebGLContextAttributes,
  ): WebGL2RenderingContext | null;
}

let readbackCanvas: ReadbackCanvas | null = null;
let readbackGl: WebGL2RenderingContext | null = null;

const ensureReadbackGl = (width: number, height: number) => {
  // A context can be taken away — a GPU process restart, a driver reset, or
  // simply another consumer on this machine claiming one — and a cached lost
  // context reads back as garbage rather than as an error. Rebuild on the canvas
  // too: a lost context's canvas does not reliably give out a new one.
  if (readbackGl?.isContextLost()) {
    readbackGl = null;
    readbackCanvas = null;
  }
  if (!readbackCanvas) {
    readbackCanvas =
      typeof OffscreenCanvas !== "undefined"
        ? new OffscreenCanvas(width, height)
        : document.createElement("canvas");
  }
  if (readbackCanvas.width !== width) {
    readbackCanvas.width = width;
  }
  if (readbackCanvas.height !== height) {
    readbackCanvas.height = height;
  }
  if (!readbackGl) {
    readbackGl = readbackCanvas.getContext("webgl2", {
      alpha: true,
      antialias: false,
      premultipliedAlpha: false,
      preserveDrawingBuffer: true,
    });
  }
  if (!readbackGl) throw new Error("WebGL2 is unavailable for texture decode");
  return readbackGl;
};

// This is the decode path of last resort, and the only one that is correct in
// every browser. Safari corrupted `quaternions.webp` bytes when the legacy
// renderer used `createImageBitmap(...)` before the WebGL readback stage, while
// the PlayCanvas `HTMLImageElement` path stayed correct. `quaternions.webp` is the
// only RGBA plane in a bundle (the quaternion is stored scalar-first as
// `(w, x, y, z)` -> `(R, G, B, A)`), which is why alpha handling in the decoder
// corrupts rotations and nothing else.
//
// It is no longer the *first* path: `image-decode.ts` decodes in a worker where
// it can do so exactly, because doing this on the main thread is what a visitor
// reads as a stutter when the scene changes. Read the rule there — it is narrower
// than this comment used to be, and it is read off the encoded bytes rather than
// from any knowledge of what a plane holds. See
// `tests/safari-image-decode-path.test.ts` for the guard that keeps both halves.
const loadImageElement = async (bytes: BlobPart) => {
  const url = URL.createObjectURL(new Blob([bytes]));
  try {
    return await new Promise<HTMLImageElement>((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => reject(new Error("Failed to decode image"));
      image.src = url;
    });
  } finally {
    URL.revokeObjectURL(url);
  }
};

const readImagePixels = (image: HTMLImageElement): Uint8ClampedArray => {
  // Match the PlayCanvas image upload/readback state that fixed the Safari
  // quaternion mismatch in the Truck scene.
  const width = image.naturalWidth || image.width;
  const height = image.naturalHeight || image.height;
  const gl = ensureReadbackGl(width, height);
  const texture = gl.createTexture();
  const framebuffer = gl.createFramebuffer();

  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
  gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
  gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
  gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1);
  gl.pixelStorei(gl.PACK_ALIGNMENT, 1);
  gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE, image);

  gl.bindFramebuffer(gl.FRAMEBUFFER, framebuffer);
  gl.framebufferTexture2D(
    gl.FRAMEBUFFER,
    gl.COLOR_ATTACHMENT0,
    gl.TEXTURE_2D,
    texture,
    0,
  );

  const pixels = new Uint8Array(width * height * 4);
  gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);

  gl.bindFramebuffer(gl.FRAMEBUFFER, null);
  gl.bindTexture(gl.TEXTURE_2D, null);
  gl.deleteFramebuffer(framebuffer);
  gl.deleteTexture(texture);

  return new Uint8ClampedArray(pixels.buffer);
};

/**
 * The worker needs the encoded bytes themselves — to sniff the container and to
 * post them on. A `BlobPart` that is not already a view over memory (a `Blob`,
 * a string) is not worth unwrapping asynchronously here; those callers keep the
 * main-thread path.
 */
const asEncodedBytes = (source: BlobPart): Uint8Array | null => {
  if (source instanceof Uint8Array) return source;
  if (source instanceof ArrayBuffer) return new Uint8Array(source);
  if (ArrayBuffer.isView(source)) {
    return new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
  }
  return null;
};

/**
 * Bytes to pixels: in a worker when this browser and this image allow it, on the
 * main thread otherwise.
 *
 * `offThread: false` forces the `Image` path, which is what the equivalence test
 * compares the worker's output against.
 */
const decodeImageBytesToRgba = async (
  bytes: BlobPart,
  { offThread = true }: { readonly offThread?: boolean } = {},
): Promise<DecodedImagePixels> => {
  const source = offThread ? asEncodedBytes(bytes) : null;
  if (source) {
    const offloaded = await decodeImageBytesOffThread(source);
    if (offloaded) return offloaded;
  }
  const image = await loadImageElement(bytes);
  return {
    data: readImagePixels(image),
    width: image.naturalWidth || image.width,
    height: image.naturalHeight || image.height,
  };
};

const decodeTextureEntries = async (
  files: ReadonlyMap<string, BundleFile>,
  filenames: readonly string[],
): Promise<DecodedTexture[]> => {
  const wanted = [...new Set(filenames)].filter((filename) =>
    files.has(filename),
  );
  // Concurrent: each decode runs on the image-decode worker, so a sequential
  // loop would be the only thing serialising them.
  return Promise.all(
    wanted.map(async (filename): Promise<DecodedTexture> => {
      const pixels = await decodeImageBytesToRgba(files.get(filename)!.data);
      return {
        filename,
        width: pixels.width,
        height: pixels.height,
        data: pixels.data,
      };
    }),
  );
};

export {
  decodeImageBytesToRgba,
  decodeTextureEntries,
  loadImageElement,
  readResponseBytes,
};
