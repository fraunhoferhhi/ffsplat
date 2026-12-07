import { afterEach, describe, expect, it, vi } from "vitest";

import {
  ALPHA_PROBE_PIXELS,
  alphaProbeImage,
  decodeImageBytesOffThread,
  inspectEncodedImage,
  isWebKit,
  shutdownImageDecodeWorkers,
} from "../src/image-decode.js";

/* -- what the container says ----------------------------------------------- */

const riff = (chunk: string, payload: readonly number[]): Uint8Array => {
  const bytes = new Uint8Array(64);
  const write = (offset: number, text: string) => {
    for (let index = 0; index < text.length; index += 1) {
      bytes[offset + index] = text.charCodeAt(index);
    }
  };
  write(0, "RIFF");
  write(8, "WEBP");
  write(12, chunk);
  bytes.set(payload, 20);
  return bytes;
};

/** A lossless WebP header: signature byte, 14+14 bits of size, the alpha bit. */
const vp8l = (alpha: boolean): Uint8Array => {
  const bits = 255 | (255 << 14) | ((alpha ? 1 : 0) << 28);
  return riff("VP8L", [
    0x2f,
    bits & 0xff,
    (bits >>> 8) & 0xff,
    (bits >>> 16) & 0xff,
    (bits >>> 24) & 0xff,
  ]);
};

const png = (colorType: number): Uint8Array => {
  const bytes = new Uint8Array(64);
  bytes.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a], 0);
  bytes.set([0x49, 0x48, 0x44, 0x52], 12);
  bytes[24] = 8;
  bytes[25] = colorType;
  return bytes;
};

describe("inspectEncodedImage", () => {
  it("reads the alpha declaration out of each WebP layout", () => {
    // This is the whole routing rule's input, and the reason it can be a rule
    // about images rather than about which plane is which: in a real export
    // exactly one plane of nine sets this bit, and it is the quaternions.
    expect(inspectEncodedImage(vp8l(true))).toEqual({
      mime: "image/webp",
      declaresAlpha: true,
    });
    expect(inspectEncodedImage(vp8l(false))).toEqual({
      mime: "image/webp",
      declaresAlpha: false,
    });
    // Extended layout: 0x10 of the flags byte is ALPHA.
    expect(inspectEncodedImage(riff("VP8X", [0x10])).declaresAlpha).toBe(true);
    expect(inspectEncodedImage(riff("VP8X", [0x08])).declaresAlpha).toBe(false);
    // Simple lossy has no alpha channel at all.
    expect(inspectEncodedImage(riff("VP8 ", [0x9d])).declaresAlpha).toBe(false);
  });

  it("reads PNG colour types and defaults to alpha when it cannot tell", () => {
    expect(inspectEncodedImage(png(6))).toEqual({
      mime: "image/png",
      declaresAlpha: true,
    });
    expect(inspectEncodedImage(png(4)).declaresAlpha).toBe(true);
    expect(inspectEncodedImage(png(2)).declaresAlpha).toBe(false);
    expect(inspectEncodedImage(new Uint8Array([0xff, 0xd8, 0xff]))).toEqual({
      mime: "image/jpeg",
      declaresAlpha: false,
    });
    // Unrecognised bytes take the conservative answer: no media type to hand a
    // decoder, and an alpha channel assumed, because being wrong the other way
    // corrupts data silently.
    expect(inspectEncodedImage(new Uint8Array([1, 2, 3]))).toEqual({
      mime: "",
      declaresAlpha: true,
    });
  });
});

describe("isWebKit", () => {
  it("recognises WebKit engines, including iOS browsers wearing other names", () => {
    const safari =
      "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Safari/605.1.15";
    const chromeOnIos =
      "Mozilla/5.0 (iPhone; CPU iPhone OS 17_4 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/122.0 Mobile/15E148 Safari/604.1";
    const chrome =
      "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36";
    const firefox =
      "Mozilla/5.0 (X11; Linux x86_64; rv:124.0) Gecko/20100101 Firefox/124.0";
    expect([safari, chromeOnIos, chrome, firefox].map(isWebKit)).toEqual([
      true,
      true,
      false,
      false,
    ]);
  });
});

/* -- routing --------------------------------------------------------------- */

interface PostedRequest {
  readonly id: number;
  readonly mime: string;
  readonly allowBitmap: boolean;
  readonly bytes: Uint8Array;
  readonly skipImageDecoder?: boolean;
  readonly probe?: readonly number[];
}

class FakeWorker {
  static instances: FakeWorker[] = [];
  static capabilities = { imageDecoder: true, bitmap: true };
  /** What the worker answers with: pixels, or "no path here". */
  static answer: "pixels" | "none" = "pixels";
  /** What the startup probe finds: which paths returned its pixels exactly. */
  static exact = { imageDecoder: true, bitmap: true };
  onmessage: ((event: { data: unknown }) => void) | null = null;
  onerror: (() => void) | null = null;
  readonly posted: PostedRequest[] = [];
  terminated = false;

  constructor() {
    FakeWorker.instances.push(this);
    queueMicrotask(
      () =>
        this.onmessage?.({ data: { ready: true, ...FakeWorker.capabilities } }),
    );
  }

  postMessage(message: PostedRequest): void {
    this.posted.push(message);
    queueMicrotask(() => {
      if (message.probe) {
        this.onmessage?.({
          data: {
            id: message.id,
            probe: true,
            imageDecoderExact: FakeWorker.exact.imageDecoder,
            bitmapExact: FakeWorker.exact.bitmap,
          },
        });
        return;
      }
      this.onmessage?.({
        data:
          FakeWorker.answer === "pixels"
            ? {
                id: message.id,
                width: 2,
                height: 1,
                data: new Uint8ClampedArray([1, 2, 3, 4, 5, 6, 7, 8]).buffer,
              }
            : { id: message.id, message: "no worker decode path" },
      });
    });
  }

  terminate(): void {
    this.terminated = true;
  }
}

const installWorkers = (
  capabilities: { imageDecoder: boolean; bitmap: boolean },
  answer: "pixels" | "none" = "pixels",
  exact = { imageDecoder: true, bitmap: true },
) => {
  FakeWorker.instances = [];
  FakeWorker.capabilities = capabilities;
  FakeWorker.answer = answer;
  FakeWorker.exact = exact;
  vi.stubGlobal("Worker", FakeWorker);
  vi.stubGlobal("URL", {
    createObjectURL: () => "blob:decode",
    revokeObjectURL: () => undefined,
  });
  return FakeWorker.instances;
};

const posted = () =>
  FakeWorker.instances.flatMap((instance) => instance.posted);

afterEach(() => {
  shutdownImageDecodeWorkers();
  vi.unstubAllGlobals();
});

const SAFARI =
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.4 Safari/605.1.15";
const CHROME =
  "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36";

describe("alphaProbeImage", () => {
  it("is a PNG that declares alpha, so the probe travels the alpha rule", () => {
    const bytes = alphaProbeImage();
    expect(inspectEncodedImage(bytes)).toEqual({
      mime: "image/png",
      declaresAlpha: true,
    });
    // 85 bytes: an 8-byte signature and three chunks, one row of four pixels in
    // a single stored deflate block. Small enough that measuring costs nothing.
    expect(bytes.byteLength).toBe(85);
    expect(ALPHA_PROBE_PIXELS).toHaveLength(16);
    // Two of the four alphas are 1 and 2. That is the sensitivity: a
    // premultiplying decoder cannot represent those colours at all, so no
    // tolerance has to be chosen for the comparison.
    expect([ALPHA_PROBE_PIXELS[3], ALPHA_PROBE_PIXELS[7]]).toEqual([1, 2]);
  });
});

describe("decodeImageBytesOffThread", () => {
  it("decodes in a worker and hands back the transferred pixels", async () => {
    installWorkers({ imageDecoder: true, bitmap: true });
    const decoded = await decodeImageBytesOffThread(vp8l(false), {
      userAgent: CHROME,
    });
    expect(decoded).toEqual({
      data: new Uint8ClampedArray([1, 2, 3, 4, 5, 6, 7, 8]),
      width: 2,
      height: 1,
    });
    expect(posted()).toHaveLength(1);
    expect(posted()[0].mime).toBe("image/webp");
  });

  it("lets the bitmap path have an alpha-free image on any engine", async () => {
    installWorkers({ imageDecoder: false, bitmap: true });
    expect(
      await decodeImageBytesOffThread(vp8l(false), { userAgent: SAFARI }),
    ).not.toBeNull();
    expect(posted()[0].allowBitmap).toBe(true);
  });

  it("keeps an alpha-declaring image off the bitmap path on WebKit", async () => {
    // The one browser-specific rule, and the plane it exists for: Safari
    // corrupted the quaternions' alpha through the bitmap decode, so on WebKit an
    // image that declares alpha is only decoded off-thread by WebCodecs, which is
    // exact by construction. A bitmap-only worker is not offered the job at all.
    installWorkers({ imageDecoder: false, bitmap: true });
    expect(
      await decodeImageBytesOffThread(vp8l(true), { userAgent: SAFARI }),
    ).toBeNull();
    expect(posted()).toEqual([]);
  });

  it("sends an alpha-declaring image to a WebCodecs worker, but forbids its fallback", async () => {
    installWorkers({ imageDecoder: true, bitmap: true });
    expect(
      await decodeImageBytesOffThread(vp8l(true), { userAgent: SAFARI }),
    ).not.toBeNull();
    // `posted()[0]` is the exactness probe now; the plane is the request after it.
    const work = () => posted().filter((request) => !request.probe);
    expect(work()[0].allowBitmap).toBe(false);
    // On an engine where the corruption was never seen, the fallback is allowed.
    shutdownImageDecodeWorkers();
    await decodeImageBytesOffThread(vp8l(true), { userAgent: CHROME });
    expect(work().at(-1)!.allowBitmap).toBe(true);
  });

  it("measures a path's exactness before trusting it with alpha", async () => {
    // Firefox, measured: `ImageDecoder` exists and returns premultiplied pixels,
    // up to 79/255 wrong on a real `quaternions.webp`. Presence is not
    // exactness, so the pool asks — once, with a four-pixel image whose alpha
    // carries data — and an alpha-declaring plane then skips the path that
    // failed. The opaque planes keep it: premultiplying by 255 is the identity.
    installWorkers({ imageDecoder: true, bitmap: true }, "pixels", {
      imageDecoder: false,
      bitmap: true,
    });
    expect(
      await decodeImageBytesOffThread(vp8l(true), { userAgent: CHROME }),
    ).not.toBeNull();
    const probes = posted().filter((request) => request.probe);
    expect(probes).toHaveLength(1);
    expect(probes[0].mime).toBe("image/png");
    const work = posted().filter((request) => !request.probe);
    expect(work).toHaveLength(1);
    expect(work[0].skipImageDecoder).toBe(true);
    expect(work[0].allowBitmap).toBe(true);
    // Measured once per pool, not once per plane.
    expect(
      await decodeImageBytesOffThread(vp8l(true), { userAgent: CHROME }),
    ).not.toBeNull();
    expect(posted().filter((request) => request.probe)).toHaveLength(1);
  });

  it("keeps an alpha plane on the main thread when no path is exact", async () => {
    // Firefox in a container with no WebGL: WebCodecs is inexact and the bitmap
    // readback cannot run, so the one plane whose alpha is data goes back to the
    // `Image` path that has always been correct. Nothing is decoded wrongly and
    // nothing fails.
    installWorkers({ imageDecoder: true, bitmap: true }, "pixels", {
      imageDecoder: false,
      bitmap: false,
    });
    expect(
      await decodeImageBytesOffThread(vp8l(true), { userAgent: CHROME }),
    ).toBeNull();
    expect(posted().filter((request) => !request.probe)).toEqual([]);
    // The opaque planes are untouched by the measurement.
    expect(
      await decodeImageBytesOffThread(vp8l(false), { userAgent: CHROME }),
    ).not.toBeNull();
  });

  it("does not probe at all for an image that declares no alpha", async () => {
    installWorkers({ imageDecoder: true, bitmap: true });
    await decodeImageBytesOffThread(vp8l(false), { userAgent: CHROME });
    expect(posted().filter((request) => request.probe)).toEqual([]);
  });

  it("answers null when the worker has no path, so the caller decodes it", async () => {
    installWorkers({ imageDecoder: true, bitmap: true }, "none");
    expect(
      await decodeImageBytesOffThread(vp8l(false), { userAgent: CHROME }),
    ).toBeNull();
  });

  it("stops asking once the workers report they can decode nothing", async () => {
    installWorkers({ imageDecoder: false, bitmap: false });
    expect(
      await decodeImageBytesOffThread(vp8l(false), { userAgent: CHROME }),
    ).toBeNull();
    const created = FakeWorker.instances.length;
    expect(created).toBeGreaterThan(0);
    expect(FakeWorker.instances.every((instance) => instance.terminated)).toBe(
      true,
    );
    // Sticky: a browser without a worker decode path does not get probed again
    // on every plane of every scene.
    expect(
      await decodeImageBytesOffThread(vp8l(false), { userAgent: CHROME }),
    ).toBeNull();
    expect(FakeWorker.instances).toHaveLength(created);
  });

  it("decodes without a worker at all by answering null", async () => {
    vi.stubGlobal("Worker", undefined);
    expect(
      await decodeImageBytesOffThread(vp8l(false), { userAgent: CHROME }),
    ).toBeNull();
  });
});
