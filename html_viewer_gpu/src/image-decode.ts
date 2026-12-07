/**
 * Encoded plane bytes to RGBA pixels, off the main thread when that is safe.
 *
 * A scene is nine encoded images and every one of them has to become raw RGBA
 * before it can be uploaded. Doing that on the main thread is what a visitor
 * reads as a stutter when the scene changes: measured on a size change, six
 * gaps of 100-173 ms in an otherwise 16.7 ms frame interval, one per plane.
 * The decode itself is not slow — it is unyielding, and the thread that owes the
 * next frame is the thread doing it.
 *
 * So the decode moves into a worker, and the interesting part is which decoder
 * the worker is allowed to use. There is a real bug behind that question:
 * Safari corrupted `quaternions.webp` when the legacy renderer decoded it with
 * `createImageBitmap`, while the `HTMLImageElement` path stayed correct. That
 * plane is the only one in a bundle whose alpha channel carries data (the
 * quaternion is stored scalar-first, `(w, x, y, z)` -> `(R, G, B, A)`), which is
 * why the corruption showed up in rotations and nowhere else.
 *
 * The rule that follows is narrower than "never decode with bitmaps", and it is
 * read off the encoded bytes rather than off any knowledge of what a plane
 * means:
 *
 *   - `ImageDecoder` (WebCodecs) is exact by construction — it hands back the
 *     decoder's own unpremultiplied output, never touches a canvas, and never
 *     touches the GPU. Any image may take it.
 *   - the bitmap path (`createImageBitmap` with alpha and colour conversion
 *     switched off, read back through the same WebGL2 state the main-thread path
 *     uses) is used for images that declare no alpha channel anywhere, and for
 *     images that do declare one everywhere except WebKit, where the corruption
 *     was observed.
 *   - anything else stays on the main thread, on the `Image` path that has always
 *     been correct.
 *
 * `tests/safari-image-decode-path.test.ts` is the guard that keeps this shape.
 */

/** Pixels as the GPU wants them: tightly packed, unpremultiplied RGBA8. */
export interface DecodedImagePixels {
  readonly data: Uint8ClampedArray;
  readonly width: number;
  readonly height: number;
}

export interface EncodedImageInfo {
  /** The container's media type, or `""` when the bytes are not recognised. */
  readonly mime: string;
  /**
   * The encoded stream declares an alpha channel. Conservative: an unrecognised
   * container is assumed to carry one, because the cost of being wrong the other
   * way is silently corrupted data.
   */
  readonly declaresAlpha: boolean;
}

const readUint32Le = (bytes: Uint8Array, offset: number): number =>
  bytes[offset] |
  (bytes[offset + 1] << 8) |
  (bytes[offset + 2] << 16) |
  (bytes[offset + 3] << 24);

const matchesAscii = (
  bytes: Uint8Array,
  offset: number,
  text: string,
): boolean =>
  [...text].every(
    (character, index) => bytes[offset + index] === character.charCodeAt(0),
  );

/**
 * What the container itself says about the bytes.
 *
 * Both answers come from the header, and both are needed before the decode
 * starts: `ImageDecoder` has to be told the media type, and the routing rule
 * above turns on whether an alpha channel is declared. WebP says so three
 * different ways depending on which of its three chunk layouts it uses.
 */
export const inspectEncodedImage = (bytes: Uint8Array): EncodedImageInfo => {
  if (
    bytes.byteLength >= 30 &&
    matchesAscii(bytes, 0, "RIFF") &&
    matchesAscii(bytes, 8, "WEBP")
  ) {
    // Simple lossless: a 0x2f signature byte, then 14 bits of width, 14 of
    // height, and the alpha flag as the bit above them.
    if (matchesAscii(bytes, 12, "VP8L")) {
      return {
        mime: "image/webp",
        declaresAlpha: ((readUint32Le(bytes, 21) >>> 28) & 1) === 1,
      };
    }
    // Extended: a flags byte, of which 0x10 is ALPHA.
    if (matchesAscii(bytes, 12, "VP8X")) {
      return { mime: "image/webp", declaresAlpha: (bytes[20] & 0x10) !== 0 };
    }
    // Simple lossy has no alpha channel at all.
    if (matchesAscii(bytes, 12, "VP8 ")) {
      return { mime: "image/webp", declaresAlpha: false };
    }
    return { mime: "image/webp", declaresAlpha: true };
  }
  if (
    bytes.byteLength >= 26 &&
    bytes[0] === 0x89 &&
    matchesAscii(bytes, 1, "PNG") &&
    matchesAscii(bytes, 12, "IHDR")
  ) {
    // Colour types 4 (grey + alpha) and 6 (truecolour + alpha) carry one; 0, 2
    // and 3 do not. Bit 2 of the colour type is exactly that distinction.
    return { mime: "image/png", declaresAlpha: (bytes[25] & 4) !== 0 };
  }
  if (bytes.byteLength >= 3 && bytes[0] === 0xff && bytes[1] === 0xd8) {
    return { mime: "image/jpeg", declaresAlpha: false };
  }
  return { mime: "", declaresAlpha: true };
};

/**
 * The one browser-specific judgement in this file, kept to one expression.
 *
 * WebKit is where the bitmap decode corrupted a plane's alpha, and iOS browsers
 * are WebKit whatever their name says — Chrome for iOS reports `CriOS` and no
 * `Chrome/`, so it is caught here as it should be.
 */
export const isWebKit = (userAgent: string): boolean =>
  /AppleWebKit/.test(userAgent) && !/Chrome\/|Chromium\/|Edg\//.test(userAgent);

/* -- the alpha probe ------------------------------------------------------- */

/**
 * A four-pixel image whose alpha channel carries data, and the pixels it must
 * decode to.
 *
 * The rule above trusted two APIs for a property neither of them promises to a
 * caller who cannot see the difference. `ImageDecoder` is exact *by
 * specification*; Firefox implements it on top of a premultiplied surface and
 * hands back `round(channel * alpha / 255)`, measured at up to 79/255 of error
 * on a real `quaternions.webp`. That is the Safari bug again, in another engine,
 * and it corrupts rotations for the same reason: the quaternion is the only
 * plane whose alpha is data rather than opacity.
 *
 * So the exactness is *measured* rather than assumed. Each candidate path
 * decodes this image once, at pool startup, and a path that does not return it
 * byte for byte is not offered an image that declares alpha. The two low alphas
 * are the point: at `a = 1` a premultiplying decoder cannot even represent the
 * colour, so the difference is unmistakable and no threshold has to be chosen.
 *
 * PNG, not WebP: premultiplication happens in an engine's surface rather than in
 * a codec, so the cheapest container that can express the pixels is enough, and
 * a lossless PNG is 85 bytes of arithmetic here rather than a hand-built VP8L
 * Huffman stream.
 */
export const ALPHA_PROBE_PIXELS: readonly number[] = [
  255, 128, 3, 1, 7, 200, 255, 2, 250, 5, 120, 128, 33, 66, 99, 255,
];

const crc32Table = Array.from({ length: 256 }, (_unused, index) => {
  let value = index;
  for (let bit = 0; bit < 8; bit += 1) {
    value = value & 1 ? 0xedb88320 ^ (value >>> 1) : value >>> 1;
  }
  return value >>> 0;
});

const crc32 = (bytes: readonly number[]): number => {
  let value = 0xffffffff;
  for (const byte of bytes) {
    value = crc32Table[(value ^ byte) & 0xff] ^ (value >>> 8);
  }
  return (value ^ 0xffffffff) >>> 0;
};

const adler32 = (bytes: readonly number[]): number => {
  let low = 1;
  let high = 0;
  for (const byte of bytes) {
    low = (low + byte) % 65521;
    high = (high + low) % 65521;
  }
  return ((high << 16) | low) >>> 0;
};

const bigEndian32 = (value: number): number[] => [
  (value >>> 24) & 0xff,
  (value >>> 16) & 0xff,
  (value >>> 8) & 0xff,
  value & 0xff,
];

const pngChunk = (type: string, payload: readonly number[]): number[] => {
  const body = [...type].map((character) => character.charCodeAt(0));
  body.push(...payload);
  return [...bigEndian32(payload.length), ...body, ...bigEndian32(crc32(body))];
};

/** The probe as encoded bytes: one row of RGBA8, in a single stored deflate block. */
export const alphaProbeImage = (): Uint8Array => {
  const width = ALPHA_PROBE_PIXELS.length / 4;
  // Filter type 0, then the row itself. One stored (uncompressed) deflate block
  // keeps this to arithmetic: no compressor is needed to write a legal PNG.
  const raw = [0, ...ALPHA_PROBE_PIXELS];
  const deflate = [
    0x78,
    0x01,
    0x01,
    raw.length & 0xff,
    (raw.length >>> 8) & 0xff,
    ~raw.length & 0xff,
    (~raw.length >>> 8) & 0xff,
    ...raw,
    ...bigEndian32(adler32(raw)),
  ];
  return Uint8Array.from([
    0x89,
    0x50,
    0x4e,
    0x47,
    0x0d,
    0x0a,
    0x1a,
    0x0a,
    ...pngChunk("IHDR", [
      ...bigEndian32(width),
      ...bigEndian32(1),
      8,
      6,
      0,
      0,
      0,
    ]),
    ...pngChunk("IDAT", deflate),
    ...pngChunk("IEND", []),
  ]);
};

/* -- the worker ------------------------------------------------------------ */

/**
 * The worker's whole program.
 *
 * This function is stringified into a Blob URL, because the viewer ships as one
 * bundle inlined into a single HTML file and a second entry point would have
 * nowhere to live. Two consequences, both load-bearing: it may not reference
 * anything outside itself (an outer name would be mangled to something that does
 * not exist in the worker's scope), and the WebGL readback below is a deliberate
 * duplicate of `readImagePixels` rather than a call to it. The duplication is
 * the price of the single file; the guard test asserts the two keep the same
 * pixel-store state, which is the part that matters.
 */
const imageDecodeWorkerProgram = (): void => {
  interface DecodeRequest {
    readonly id: number;
    readonly bytes: Uint8Array;
    readonly mime: string;
    readonly allowBitmap: boolean;
    /** Set by the equivalence check to exercise the path WebKit will take. */
    readonly skipImageDecoder: boolean;
    /**
     * The pixels `bytes` must decode to. Present only for the startup probe,
     * which asks each path for the same image and answers with which of them
     * returned it exactly rather than with pixels.
     */
    readonly probe?: readonly number[];
  }
  interface FrameLike {
    readonly format: string | null;
    readonly displayWidth: number;
    readonly displayHeight: number;
    readonly codedWidth: number;
    readonly codedHeight: number;
    allocationSize(): number;
    copyTo(target: ArrayBufferView): Promise<unknown>;
    close(): void;
  }
  interface DecoderLike {
    decode(): Promise<{ readonly image: FrameLike }>;
    close(): void;
  }
  /**
   * Structural on purpose: naming `OffscreenCanvas` here makes this module the
   * first place in the program to ask a canvas union for a WebGL2 context, which
   * is enough to change how the compiler resolves that overload in
   * `sog-xt-bundle.ts` — a real error, in unrelated code, from an import.
   */
  interface ReadbackCanvas {
    width: number;
    height: number;
    getContext(
      id: "webgl2",
      options?: WebGLContextAttributes,
    ): WebGL2RenderingContext | null;
  }
  interface Scope {
    postMessage(message: unknown, transfer?: readonly Transferable[]): void;
    onmessage: ((event: MessageEvent<DecodeRequest>) => void) | null;
    ImageDecoder?: new (init: {
      readonly type: string;
      readonly data: Uint8Array;
    }) => DecoderLike;
    OffscreenCanvas?: new (width: number, height: number) => ReadbackCanvas;
    createImageBitmap?: (
      source: Blob,
      options?: ImageBitmapOptions,
    ) => Promise<ImageBitmap>;
  }
  const scope = self as unknown as Scope;
  const hasImageDecoder = typeof scope.ImageDecoder === "function";
  const hasBitmap =
    typeof scope.createImageBitmap === "function" &&
    typeof scope.OffscreenCanvas === "function";

  let canvas: ReadbackCanvas | null = null;
  let gl: WebGL2RenderingContext | null = null;

  /** The main-thread readback, verbatim, on an OffscreenCanvas. */
  const readBitmapPixels = (bitmap: ImageBitmap): Uint8ClampedArray => {
    const width = bitmap.width;
    const height = bitmap.height;
    // As on the main thread: a lost context reads back as garbage rather than as
    // an error, so it is replaced rather than reused.
    if (gl?.isContextLost()) {
      gl = null;
      canvas = null;
    }
    if (!canvas) canvas = new scope.OffscreenCanvas!(width, height);
    if (canvas.width !== width) canvas.width = width;
    if (canvas.height !== height) canvas.height = height;
    if (!gl) {
      gl = canvas.getContext("webgl2", {
        alpha: true,
        antialias: false,
        premultipliedAlpha: false,
        preserveDrawingBuffer: true,
      });
    }
    if (!gl) throw new Error("WebGL2 is unavailable for texture decode");
    const context = gl;
    const texture = context.createTexture();
    const framebuffer = context.createFramebuffer();
    context.bindTexture(context.TEXTURE_2D, texture);
    context.texParameteri(
      context.TEXTURE_2D,
      context.TEXTURE_MIN_FILTER,
      context.NEAREST,
    );
    context.texParameteri(
      context.TEXTURE_2D,
      context.TEXTURE_MAG_FILTER,
      context.NEAREST,
    );
    context.texParameteri(
      context.TEXTURE_2D,
      context.TEXTURE_WRAP_S,
      context.CLAMP_TO_EDGE,
    );
    context.texParameteri(
      context.TEXTURE_2D,
      context.TEXTURE_WRAP_T,
      context.CLAMP_TO_EDGE,
    );
    context.pixelStorei(
      context.UNPACK_COLORSPACE_CONVERSION_WEBGL,
      context.NONE,
    );
    context.pixelStorei(context.UNPACK_FLIP_Y_WEBGL, 0);
    context.pixelStorei(context.UNPACK_PREMULTIPLY_ALPHA_WEBGL, 0);
    context.pixelStorei(context.UNPACK_ALIGNMENT, 1);
    context.pixelStorei(context.PACK_ALIGNMENT, 1);
    context.texImage2D(
      context.TEXTURE_2D,
      0,
      context.RGBA8,
      context.RGBA,
      context.UNSIGNED_BYTE,
      bitmap,
    );
    context.bindFramebuffer(context.FRAMEBUFFER, framebuffer);
    context.framebufferTexture2D(
      context.FRAMEBUFFER,
      context.COLOR_ATTACHMENT0,
      context.TEXTURE_2D,
      texture,
      0,
    );
    const pixels = new Uint8Array(width * height * 4);
    context.readPixels(
      0,
      0,
      width,
      height,
      context.RGBA,
      context.UNSIGNED_BYTE,
      pixels,
    );
    context.bindFramebuffer(context.FRAMEBUFFER, null);
    context.bindTexture(context.TEXTURE_2D, null);
    context.deleteFramebuffer(framebuffer);
    context.deleteTexture(texture);
    return new Uint8ClampedArray(pixels.buffer);
  };

  /**
   * WebCodecs, and the fastest of the three paths: no canvas, no GPU, and the
   * bytes arrive in the decoder's own layout. Everything about that layout is
   * checked rather than assumed — a lossy WebP decodes to planar YUV, and copying
   * that into an RGBA buffer would produce plausible garbage rather than an
   * error, which is the one failure mode this decoder must not have.
   */
  const decodeWithImageDecoder = async (
    request: DecodeRequest,
  ): Promise<{
    pixels: Uint8ClampedArray;
    width: number;
    height: number;
  } | null> => {
    if (!hasImageDecoder || request.skipImageDecoder || !request.mime)
      return null;
    const decoder = new scope.ImageDecoder!({
      type: request.mime,
      data: request.bytes,
    });
    try {
      const { image } = await decoder.decode();
      try {
        const format = image.format ?? "";
        const swapRedBlue = format === "BGRA" || format === "BGRX";
        const opaqueX = format === "RGBX" || format === "BGRX";
        if (!swapRedBlue && format !== "RGBA" && format !== "RGBX") return null;
        const width = image.displayWidth;
        const height = image.displayHeight;
        if (image.codedWidth !== width || image.codedHeight !== height) {
          return null;
        }
        if (image.allocationSize() !== width * height * 4) return null;
        const pixels = new Uint8ClampedArray(width * height * 4);
        await image.copyTo(pixels);
        for (let index = 0; index < pixels.length; index += 4) {
          if (swapRedBlue) {
            const red = pixels[index];
            pixels[index] = pixels[index + 2];
            pixels[index + 2] = red;
          }
          // The fourth byte of an X format is padding. The `Image` path this
          // stands in for reads 255 there, so this one must too.
          if (opaqueX) pixels[index + 3] = 255;
        }
        return { pixels, width, height };
      } finally {
        image.close();
      }
    } finally {
      decoder.close();
    }
  };

  const decodeWithBitmap = async (
    request: DecodeRequest,
  ): Promise<{
    pixels: Uint8ClampedArray;
    width: number;
    height: number;
  } | null> => {
    if (!hasBitmap || !request.allowBitmap) return null;
    const blob = request.mime
      ? new Blob([request.bytes], { type: request.mime })
      : new Blob([request.bytes]);
    const bitmap = await scope.createImageBitmap!(blob, {
      premultiplyAlpha: "none",
      colorSpaceConversion: "none",
    });
    try {
      return {
        pixels: readBitmapPixels(bitmap),
        width: bitmap.width,
        height: bitmap.height,
      };
    } finally {
      bitmap.close();
    }
  };

  /** Did this path return the probe's pixels, byte for byte? */
  const matches = (
    decoded: { pixels: Uint8ClampedArray } | null,
    expected: readonly number[],
  ): boolean =>
    decoded !== null &&
    decoded.pixels.length === expected.length &&
    expected.every((value, index) => decoded.pixels[index] === value);

  const runProbe = async (
    request: DecodeRequest,
    expected: readonly number[],
  ): Promise<void> => {
    // Each path is asked independently, and a path that throws is simply not
    // exact. Nothing here can fail the pool: the answer is two booleans.
    const attempt = async (
      run: () => Promise<{ pixels: Uint8ClampedArray } | null>,
    ): Promise<boolean> => {
      try {
        return matches(await run(), expected);
      } catch {
        return false;
      }
    };
    scope.postMessage({
      id: request.id,
      probe: true,
      imageDecoderExact: await attempt(() => decodeWithImageDecoder(request)),
      bitmapExact: await attempt(() => decodeWithBitmap(request)),
    });
  };

  scope.onmessage = (event) => {
    const request = event.data;
    void (async () => {
      try {
        if (request.probe) {
          await runProbe(request, request.probe);
          return;
        }
        const decoded =
          (await decodeWithImageDecoder(request)) ??
          (await decodeWithBitmap(request));
        if (!decoded) {
          scope.postMessage({
            id: request.id,
            message: "no worker decode path",
          });
          return;
        }
        scope.postMessage(
          {
            id: request.id,
            width: decoded.width,
            height: decoded.height,
            data: decoded.pixels.buffer,
          },
          [decoded.pixels.buffer],
        );
      } catch (error) {
        scope.postMessage({ id: request.id, message: String(error) });
      }
    })();
  };
  scope.postMessage({
    ready: true,
    imageDecoder: hasImageDecoder,
    bitmap: hasBitmap,
  });
};

interface WorkerCapabilities {
  readonly imageDecoder: boolean;
  readonly bitmap: boolean;
}

interface DecodeReply {
  readonly id?: number;
  readonly ready?: boolean;
  readonly probe?: boolean;
  readonly imageDecoderExact?: boolean;
  readonly bitmapExact?: boolean;
  readonly imageDecoder?: boolean;
  readonly bitmap?: boolean;
  readonly width?: number;
  readonly height?: number;
  readonly data?: ArrayBuffer;
  readonly message?: string;
}

interface PooledWorker {
  readonly worker: Worker;
  readonly pending: Map<number, (result: DecodedImagePixels | null) => void>;
  inflight: number;
}

/**
 * Workers are terminated after this long with nothing to do. A viewer that
 * loads one scene and then renders it for an hour should not hold three decode
 * workers and their GL contexts open for the whole hour, and the next scene pays
 * a few milliseconds to start them again.
 */
const workerIdleMs = 30_000;

/**
 * Which paths returned the alpha probe exactly. Measured once per pool, because
 * it is a property of the engine rather than of an image, and consulted only for
 * images that declare alpha — premultiplying by 255 is the identity, so an
 * opaque plane is unaffected by an inexact path and keeps the fast one.
 */
interface DecodeExactness {
  readonly imageDecoder: boolean;
  readonly bitmap: boolean;
}

interface DecodePool {
  readonly workers: readonly PooledWorker[];
  capabilities: WorkerCapabilities | null;
  ready: Promise<WorkerCapabilities | null>;
  exactness: DecodeExactness | null;
  exact: Promise<DecodeExactness> | null;
}

let pool: DecodePool | null = null;
let poolFailed = false;
let nextRequestId = 1;
/** Probe replies, settled by the worker handler and awaited by `probeExactness`. */
const probePending = new Map<number, (result: DecodeExactness) => void>();
let idleTimer: ReturnType<typeof setTimeout> | undefined;

const workerCount = (): number => {
  const cores = globalThis.navigator?.hardwareConcurrency ?? 2;
  return Math.max(1, Math.min(3, cores - 1));
};

const shutdownPool = (): void => {
  if (idleTimer !== undefined) clearTimeout(idleTimer);
  idleTimer = undefined;
  const current = pool;
  pool = null;
  if (!current) return;
  // A probe whose worker is going away answers "nothing is exact", which routes
  // every alpha-carrying plane to the main thread — the path that has always
  // been correct — rather than leaving a caller awaiting a dead worker.
  for (const settle of probePending.values()) {
    settle({ imageDecoder: false, bitmap: false });
  }
  probePending.clear();
  for (const entry of current.workers) {
    // A pending request whose worker is going away is answered with "no worker
    // decode", which the caller reads as "decode it here" rather than as a
    // failure. Nothing is dropped.
    for (const settle of entry.pending.values()) settle(null);
    entry.pending.clear();
    entry.worker.terminate();
  }
};

const scheduleIdleShutdown = (): void => {
  if (idleTimer !== undefined) clearTimeout(idleTimer);
  idleTimer = setTimeout(() => {
    idleTimer = undefined;
    if (!pool) return;
    if (pool.workers.every((entry) => entry.inflight === 0)) shutdownPool();
    // Something is still decoding. Ask again later rather than leaving the pool
    // with nothing scheduled to close it.
    else scheduleIdleShutdown();
  }, workerIdleMs);
};

/** Terminate the decode workers now. Exported for tests and teardown. */
export const shutdownImageDecodeWorkers = (): void => {
  poolFailed = false;
  shutdownPool();
};

const createPool = (): DecodePool | null => {
  if (
    typeof Worker !== "function" ||
    typeof Blob !== "function" ||
    typeof URL?.createObjectURL !== "function"
  ) {
    return null;
  }
  const source = `(${imageDecodeWorkerProgram.toString()})()`;
  const url = URL.createObjectURL(
    new Blob([source], { type: "text/javascript" }),
  );
  try {
    const workers: PooledWorker[] = [];
    let resolveReady!: (capabilities: WorkerCapabilities | null) => void;
    const ready = new Promise<WorkerCapabilities | null>((resolve) => {
      resolveReady = resolve;
    });
    for (let index = 0; index < workerCount(); index += 1) {
      const worker = new Worker(url);
      const entry: PooledWorker = { worker, pending: new Map(), inflight: 0 };
      worker.onmessage = (event: MessageEvent<DecodeReply>) => {
        const reply = event.data;
        if (reply.ready) {
          const capabilities = {
            imageDecoder: reply.imageDecoder === true,
            bitmap: reply.bitmap === true,
          };
          if (pool) pool.capabilities = capabilities;
          resolveReady(capabilities);
          return;
        }
        if (reply.id === undefined) return;
        if (reply.probe) {
          const settleProbe = probePending.get(reply.id);
          probePending.delete(reply.id);
          entry.inflight -= 1;
          if (entry.inflight === 0) scheduleIdleShutdown();
          settleProbe?.({
            imageDecoder: reply.imageDecoderExact === true,
            bitmap: reply.bitmapExact === true,
          });
          return;
        }
        const settle = entry.pending.get(reply.id);
        if (!settle) return;
        entry.pending.delete(reply.id);
        entry.inflight -= 1;
        if (entry.inflight === 0) scheduleIdleShutdown();
        settle(
          reply.data && reply.width && reply.height
            ? {
                data: new Uint8ClampedArray(reply.data),
                width: reply.width,
                height: reply.height,
              }
            : null,
        );
      };
      // A worker that cannot even parse its own program is not a decode failure
      // to report; it is a capability this browser does not have.
      worker.onerror = () => {
        resolveReady(null);
        poolFailed = true;
        shutdownPool();
      };
      workers.push(entry);
    }
    return { workers, capabilities: null, ready, exactness: null, exact: null };
  } catch {
    return null;
  } finally {
    // The workers have already been constructed from it; a revoked URL does not
    // unmake a running worker, and holding it open leaks the blob for the life
    // of the document.
    URL.revokeObjectURL(url);
  }
};

/**
 * Ask one worker which of its paths decodes the alpha probe exactly.
 *
 * Once per pool, and the answer is cached on it: two decodes of an 85-byte image
 * against several megabytes of planes. It runs before the first real decode
 * because the first plane a scene loads may be the one that declares alpha.
 */
const probeExactness = (active: DecodePool): Promise<DecodeExactness> => {
  if (active.exact) return active.exact;
  const capabilities = active.capabilities;
  if (!capabilities?.imageDecoder && !capabilities?.bitmap) {
    active.exactness = { imageDecoder: false, bitmap: false };
    active.exact = Promise.resolve(active.exactness);
    return active.exact;
  }
  const entry = active.workers[0];
  const id = nextRequestId;
  nextRequestId += 1;
  entry.inflight += 1;
  active.exact = new Promise<DecodeExactness>((resolve) => {
    probePending.set(id, resolve);
    entry.worker.postMessage({
      id,
      bytes: alphaProbeImage(),
      mime: "image/png",
      allowBitmap: true,
      skipImageDecoder: false,
      probe: ALPHA_PROBE_PIXELS,
    });
  }).then((result) => {
    active.exactness = result;
    return result;
  });
  return active.exact;
};

const ensurePool = async (): Promise<DecodePool | null> => {
  if (poolFailed) return null;
  if (!pool) {
    pool = createPool();
    if (!pool) {
      poolFailed = true;
      return null;
    }
  }
  const capabilities = pool.capabilities ?? (await pool.ready);
  if (!capabilities || (!capabilities.imageDecoder && !capabilities.bitmap)) {
    poolFailed = true;
    shutdownPool();
    return null;
  }
  return pool;
};

/**
 * Decode `bytes` in a worker, or answer `null` to mean "not from here" — an
 * unavailable worker, a browser whose only worker path is not trusted with this
 * image's alpha, or a decode the worker could not complete. Every `null` is a
 * decode the caller performs itself, so this function never fails a load.
 */
export const decodeImageBytesOffThread = async (
  bytes: Uint8Array,
  {
    userAgent = globalThis.navigator?.userAgent ?? "",
    skipImageDecoder = false,
  }: {
    readonly userAgent?: string;
    /**
     * Decode without WebCodecs even where it exists, which is the path a browser
     * without it takes. The equivalence check uses this to compare the bitmap
     * readback against the `Image` path on machines where both can run.
     */
    readonly skipImageDecoder?: boolean;
  } = {},
): Promise<DecodedImagePixels | null> => {
  const active = await ensurePool();
  if (!active) return null;
  const info = inspectEncodedImage(bytes);
  const hasImageDecoder =
    active.capabilities?.imageDecoder === true && !skipImageDecoder;
  const bitmapPermitted = !isWebKit(userAgent);
  // Only an alpha-carrying image needs the measurement, and only when a path
  // whose use depends on the answer is actually on offer: WebKit with no
  // WebCodecs has already been ruled out by the line above, and asking would
  // cost a decode to learn nothing.
  const exact =
    info.declaresAlpha &&
    (hasImageDecoder ||
      (active.capabilities?.bitmap === true && bitmapPermitted))
      ? active.exactness ?? (await probeExactness(active))
      : { imageDecoder: true, bitmap: true };
  const allowBitmap = !info.declaresAlpha || (bitmapPermitted && exact.bitmap);
  const canUseImageDecoder = hasImageDecoder && exact.imageDecoder;
  if (!canUseImageDecoder && !allowBitmap) return null;
  const entry = active.workers.reduce((least, candidate) =>
    candidate.inflight < least.inflight ? candidate : least,
  );
  const id = nextRequestId;
  nextRequestId += 1;
  if (idleTimer !== undefined) clearTimeout(idleTimer);
  idleTimer = undefined;
  entry.inflight += 1;
  return new Promise<DecodedImagePixels | null>((resolve) => {
    entry.pending.set(id, resolve);
    // The bytes are cloned rather than transferred: they belong to the plane
    // cache, and other consumers — the WebGL2 backend, the container explorer —
    // read the same buffer after this decode.
    entry.worker.postMessage({
      id,
      bytes,
      mime: info.mime,
      allowBitmap,
      // A path measured as inexact is skipped as firmly as one the browser does
      // not have: the request never offers it.
      skipImageDecoder: skipImageDecoder || !canUseImageDecoder,
    });
  });
};
