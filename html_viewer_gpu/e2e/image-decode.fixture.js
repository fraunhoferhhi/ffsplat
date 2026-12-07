// Decodes every plane of the generated scene twice — once in a worker, once on
// the main thread's `Image` path — and compares the results byte for byte. The
// worker exists to keep the decode off the thread that owes the next frame; it is
// only allowed to exist if it produces exactly the same pixels, and for the one
// plane whose alpha channel carries data that is the whole question.
//
// This runs against `dist/index.js`, which is the MINIFIED bundle. That matters:
// the worker's program is a function stringified into a Blob URL, so this is also
// the check that the minifier did not mangle it into something that cannot run on
// its own.
import {
  decodeImageBytesOffThread,
  decodeImagePixels,
  inspectEncodedImage,
} from "./viewer.js";

const assetsBase = "../standalone/index.sog-xt.assets/";

const assetUrl = (url) => new URL(`${assetsBase}${url}`, location.href).href;

const fetchBytes = async (url) =>
  new Uint8Array(await (await fetch(url)).arrayBuffer());

const planeBytes = async () => {
  const manifest = await (await fetch(assetUrl("scene.json"))).json();
  return Promise.all(
    Object.entries(manifest.planes).map(async ([name, asset]) => ({
      name,
      bytes: await fetchBytes(assetUrl(asset.url)),
    })),
  );
};

const matches = (decoded, reference) =>
  decoded !== null &&
  decoded.width === reference.width &&
  decoded.height === reference.height &&
  decoded.data.length === reference.data.length &&
  decoded.data.every((value, index) => value === reference.data[index]);

window.decodePlanes = async () => {
  const planes = await planeBytes();
  const results = [];
  for (const { name, bytes } of planes) {
    const info = inspectEncodedImage(bytes);
    const offThread = await decodeImageBytesOffThread(bytes);
    const reference = await decodeImagePixels(bytes, { offThread: false });
    // The path a browser without WebCodecs takes — Safari's, and the one the
    // routing rule is careful about. It needs a WebGL2 context inside a worker,
    // which not every machine has, so the answer may legitimately be "could not
    // run here" and the spec reports that rather than passing quietly.
    const viaBitmap = await decodeImageBytesOffThread(bytes, {
      skipImageDecoder: true,
    });
    results.push({
      name,
      mime: info.mime,
      declaresAlpha: info.declaresAlpha,
      decodedOffThread: offThread !== null,
      width: offThread?.width ?? null,
      height: offThread?.height ?? null,
      referenceWidth: reference.width,
      referenceHeight: reference.height,
      // The claim the whole change rests on: the same pixels, not similar ones.
      identical: matches(offThread, reference),
      bitmapAvailable: viaBitmap !== null,
      bitmapIdentical:
        viaBitmap === null ? null : matches(viaBitmap, reference),
    });
  }
  return results;
};

/**
 * How long the main thread is unavailable while a scene's planes decode.
 *
 * A heartbeat on the task queue rather than `requestAnimationFrame`: a headless
 * page with nothing to composite may never be asked for a frame, but it always
 * runs its timers, and a blocked thread delays them by exactly as long as it is
 * blocked. Run both ways on the same machine, because the absolute numbers here
 * mean nothing — a software rasteriser makes every readback slower than a
 * visitor's — and the difference between the two means everything.
 */
window.heartbeatDuringDecode = async (offThread, repeat = 1) => {
  const planes = await planeBytes();
  const work = Array.from({ length: repeat }, () => planes).flat();
  const stamps = [performance.now()];
  let running = true;
  const tick = () => {
    stamps.push(performance.now());
    if (running) setTimeout(tick, 2);
  };
  setTimeout(tick, 2);
  const started = performance.now();
  const decoded = await Promise.all(
    work.map(({ bytes }) =>
      offThread
        ? decodeImageBytesOffThread(bytes)
        : decodeImagePixels(bytes, { offThread: false }),
    ),
  );
  const elapsed = performance.now() - started;
  running = false;
  const gaps = stamps.slice(1).map((stamp, index) => stamp - stamps[index]);
  return {
    elapsed,
    ticks: stamps.length - 1,
    longestGap: gaps.length ? Math.max(...gaps) : null,
    decoded: decoded.filter(Boolean).length,
  };
};
