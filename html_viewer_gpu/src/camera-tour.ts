import { add, normalize, scale, sub } from "./math.js";

const ARC_SAMPLES_PER_SEGMENT = 96;

export interface TourSample {
  readonly position: number[];
  readonly target: number[];
  readonly fov?: number;
}

export interface CameraTour {
  readonly duration: number;
  readonly loop?: boolean;
  readonly waypointTimes?: readonly number[];
  sample(timeSeconds: number): TourSample;
}

export interface PreparedAnimationTrack {
  readonly version: 1;
  readonly playback: "ping-pong";
  readonly duration: number;
  readonly legDuration: number;
  readonly turnaroundSeconds: number;
  readonly waypoints: {
    readonly position: readonly (readonly number[])[];
    readonly forward: readonly (readonly number[])[];
    readonly fov?: readonly number[];
  };
  readonly preparation?: {
    readonly order?: string;
    readonly smoothingSigma?: number;
  };
}

// Scalar series (fov) ride along as [value, 0, 0] so they can reuse the
// 3-component helpers - the padded components cancel out of every difference,
// including the centripetal knots.
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const distance = (a: readonly number[], b: readonly number[]): number =>
  Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

const reflectedPoint = (a: readonly number[], b: readonly number[]): number[] =>
  add(b, sub(b, a));

/** The path is open; its ends extend by reflection rather than wrapping. */
const controlPoint = (
  points: readonly (readonly number[])[],
  i: number,
): readonly number[] => {
  const n = points.length;
  if (i < 0) return reflectedPoint(points[1], points[0]);
  if (i >= n) return reflectedPoint(points[n - 2], points[n - 1]);
  return points[i];
};

const centripetalPoint = (
  p0: readonly number[],
  p1: readonly number[],
  p2: readonly number[],
  p3: readonly number[],
  u: number,
): number[] => {
  const tj = (ti: number, a: readonly number[], b: readonly number[]) =>
    ti + Math.sqrt(distance(a, b) || 1e-9);
  const t0 = 0;
  const t1 = tj(t0, p0, p1);
  const t2 = tj(t1, p1, p2);
  const t3 = tj(t2, p2, p3);
  const t = lerp(t1, t2, u);
  const mix = (
    a: readonly number[],
    b: readonly number[],
    ta: number,
    tb: number,
  ) => add(scale(a, (tb - t) / (tb - ta)), scale(b, (t - ta) / (tb - ta)));
  const a1 = mix(p0, p1, t0, t1);
  const a2 = mix(p1, p2, t1, t2);
  const a3 = mix(p2, p3, t2, t3);
  const b1 = mix(a1, a2, t0, t2);
  const b2 = mix(a2, a3, t1, t3);
  return mix(b1, b2, t1, t2);
};

const sampleSegment = (
  items: readonly (readonly number[])[],
  segmentIndex: number,
  u: number,
): number[] =>
  centripetalPoint(
    controlPoint(items, segmentIndex - 1),
    controlPoint(items, segmentIndex),
    controlPoint(items, segmentIndex + 1),
    controlPoint(items, segmentIndex + 2),
    u,
  );

const buildArcLengthTable = (
  positions: readonly (readonly number[])[],
): {
  readonly totalLength: number;
  readonly lengthToSegment: (targetLength: number) => {
    readonly segment: number;
    readonly u: number;
  };
} => {
  const segmentCount = positions.length - 1;
  // One packed cumulative-length array replaces an object per sample. Segment
  // and local u are implicit in the index, keeping a 300-camera path from
  // retaining roughly thirty thousand small objects for its whole lifetime.
  const arcLengths = new Float64Array(
    segmentCount * ARC_SAMPLES_PER_SEGMENT + 1,
  );
  let totalLength = 0;

  for (let segment = 0; segment < segmentCount; segment += 1) {
    let prev = sampleSegment(positions, segment, 0);
    for (let s = 1; s <= ARC_SAMPLES_PER_SEGMENT; s += 1) {
      const u = s / ARC_SAMPLES_PER_SEGMENT;
      const p = sampleSegment(positions, segment, u);
      totalLength += distance(prev, p);
      arcLengths[segment * ARC_SAMPLES_PER_SEGMENT + s] = totalLength;
      prev = p;
    }
  }

  const sampleAddress = (index: number) => {
    if (index === 0) return { segment: 0, u: 0 };
    const zeroBased = index - 1;
    return {
      segment: Math.floor(zeroBased / ARC_SAMPLES_PER_SEGMENT),
      u: ((zeroBased % ARC_SAMPLES_PER_SEGMENT) + 1) / ARC_SAMPLES_PER_SEGMENT,
    };
  };
  const lengthToSegment = (targetLength: number) => {
    let lo = 0;
    let hi = arcLengths.length - 1;
    while (lo < hi) {
      const mid = Math.floor((lo + hi) / 2);
      if (arcLengths[mid] < targetLength) lo = mid + 1;
      else hi = mid;
    }
    const next = sampleAddress(lo);
    const prevIndex = Math.max(0, lo - 1);
    const prev = sampleAddress(prevIndex);
    const span = arcLengths[lo] - arcLengths[prevIndex] || 1;
    const alpha = (targetLength - arcLengths[prevIndex]) / span;
    // A boundary-straddling prev belongs to the previous segment where u≈1;
    // reinterpret it as u=0 of next.segment or the sample jumps to the far
    // end of the new segment for one frame at every waypoint crossing.
    const prevU = prev.segment === next.segment ? prev.u : 0;
    return {
      segment: next.segment,
      u: lerp(prevU, next.u, alpha),
    };
  };
  return { totalLength, lengthToSegment };
};

/** Constant-speed travel along the centripetal Catmull-Rom through prepared
 * control points, from the first at 0 to the last at `duration`. Forward and
 * fov ride on the same spline so aim is as continuous as position. */
const openPathTour = (
  waypoints: PreparedAnimationTrack["waypoints"],
  duration: number,
): ((timeSeconds: number) => TourSample) => {
  const positions = waypoints.position;
  const forwards = waypoints.forward.map(normalize);
  const fovs = waypoints.fov?.map((fov) => [fov, 0, 0]);
  const { totalLength, lengthToSegment } = buildArcLengthTable(positions);
  const at = (index: number): TourSample => ({
    position: [...positions[index]],
    target: add(positions[index], forwards[index]),
    fov: waypoints.fov?.[index],
  });
  return (tSeconds) => {
    const time = Math.max(0, Math.min(duration, tSeconds));
    if (time === 0) return at(0);
    if (time === duration) return at(positions.length - 1);
    const { segment, u } = lengthToSegment((time / duration) * totalLength);
    const position = sampleSegment(positions, segment, u);
    return {
      position,
      target: add(position, normalize(sampleSegment(forwards, segment, u))),
      fov: fovs ? sampleSegment(fovs, segment, u)[0] : undefined,
    };
  };
};

/** Integrate a smoothstep velocity ramp at each end of a traversal. The
 * middle remains constant-speed; only the short reversal windows ease. */
const easedLegProgress = (progress: number, easeFraction: number): number => {
  const x = Math.max(0, Math.min(1, progress));
  const q = Math.max(0, Math.min(0.45, easeFraction));
  if (q === 0) return x;
  const rampIntegral = (r: number) => q * (r * r * r - 0.5 * r * r * r * r);
  const total = 1 - q;
  if (x < q) return rampIntegral(x / q) / total;
  if (x > 1 - q) return (total - rampIntegral((1 - x) / q)) / total;
  return (q / 2 + x - q) / total;
};

/** Play an exported, already repaired and smoothed camera path forward and
 * back. The return leg is procedural, so it costs no serialized points. */
export const tourFromPreparedTrack = (
  track: PreparedAnimationTrack,
): CameraTour => {
  const { position, forward, fov } = track.waypoints;
  if (
    track.version !== 1 ||
    track.playback !== "ping-pong" ||
    position.length < 2 ||
    forward.length !== position.length ||
    (fov && fov.length !== position.length)
  )
    throw new Error("Invalid prepared authored camera tour.");
  const legDuration = Math.max(Number.EPSILON, track.legDuration);
  const duration = Math.max(legDuration * 2, track.duration);
  const forwardLeg = openPathTour(track.waypoints, legDuration);
  return {
    duration,
    loop: true,
    sample: (timeSeconds: number) => {
      const phase = ((timeSeconds % duration) + duration) % duration;
      const legProgress =
        phase <= legDuration
          ? phase / legDuration
          : (duration - phase) / legDuration;
      const eased = easedLegProgress(
        legProgress,
        track.turnaroundSeconds / legDuration,
      );
      return forwardLeg(eased * legDuration);
    },
  };
};
