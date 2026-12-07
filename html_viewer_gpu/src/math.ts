// Small-vector helpers shared by the camera, the tour spline and the decoders.
// Written out per component: the tour samples these every frame and the
// decoders per splat.

export const clamp = (value: number, low: number, high: number): number =>
  Math.min(high, Math.max(low, value));

export const add = (
  a: readonly number[],
  b: readonly number[],
): [number, number, number] => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];

export const sub = (
  a: readonly number[],
  b: readonly number[],
): [number, number, number] => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

export const scale = (
  a: readonly number[],
  s: number,
): [number, number, number] => [a[0] * s, a[1] * s, a[2] * s];

export const addScaled = (
  a: readonly number[],
  b: readonly number[],
  s: number,
): [number, number, number] => [
  a[0] + b[0] * s,
  a[1] + b[1] * s,
  a[2] + b[2] * s,
];

const dot = (a: readonly number[], b: readonly number[]): number =>
  a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

export const cross = (
  a: readonly number[],
  b: readonly number[],
): [number, number, number] => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

export const normalize = (
  value: readonly number[],
): [number, number, number] => {
  const length = Math.hypot(value[0], value[1], value[2]) || 1;
  return [value[0] / length, value[1] / length, value[2] / length];
};

export const normalizeQuaternion = ([x, y, z, w]: readonly number[]): [
  number,
  number,
  number,
  number,
] => {
  const length = Math.hypot(x, y, z, w) || 1;
  return [x / length, y / length, z / length, w / length];
};

export const createPerspectiveMatrix = (
  fovDegrees: number,
  aspectRatio: number,
  near: number,
  far: number,
): Float32Array => {
  const f = 1 / Math.tan((fovDegrees * Math.PI) / 360);
  const rangeInverse = 1 / (near - far);
  return new Float32Array([
    f / aspectRatio,
    0,
    0,
    0,
    0,
    f,
    0,
    0,
    0,
    0,
    (near + far) * rangeInverse,
    -1,
    0,
    0,
    2 * near * far * rangeInverse,
    0,
  ]);
};

export const createLookAtMatrix = (
  eye: readonly number[],
  target: readonly number[],
  up: readonly number[],
): Float32Array => {
  const forward = normalize(sub(eye, target));
  const right = normalize(cross(up, forward));
  const cameraUp = cross(forward, right);
  return new Float32Array([
    right[0],
    cameraUp[0],
    forward[0],
    0,
    right[1],
    cameraUp[1],
    forward[1],
    0,
    right[2],
    cameraUp[2],
    forward[2],
    0,
    -dot(right, eye),
    -dot(cameraUp, eye),
    -dot(forward, eye),
    1,
  ]);
};
