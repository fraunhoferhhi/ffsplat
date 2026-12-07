import type { Orbit } from "./backend-contracts.js";

export const CAMERA_FIT_MAX_SAMPLES = 65_536;

export const quickselect = (
  values: Float32Array,
  targetIndex: number,
): number => {
  let left = 0;
  let right = values.length - 1;
  while (left < right) {
    const pivot = values[Math.floor((left + right) / 2)];
    let lower = left;
    let current = left;
    let upper = right;
    while (current <= upper) {
      if (values[current] < pivot) {
        const value = values[lower];
        values[lower] = values[current];
        values[current] = value;
        lower += 1;
        current += 1;
      } else if (values[current] > pivot) {
        const value = values[current];
        values[current] = values[upper];
        values[upper] = value;
        upper -= 1;
      } else {
        current += 1;
      }
    }
    if (targetIndex < lower) {
      right = lower - 1;
    } else if (targetIndex > upper) {
      left = upper + 1;
    } else {
      return values[targetIndex];
    }
  }
  return values[left];
};

const sourceIndexForSample = (
  sampleIndex: number,
  sourceCount: number,
  sampleCount: number,
): number =>
  sampleCount === 1
    ? 0
    : Math.round((sampleIndex * (sourceCount - 1)) / (sampleCount - 1));

export const fitCameraToScene = (
  positions: Float32Array,
  stride: number,
  sampleCount: number,
  fovDegrees: number,
): Orbit => {
  const sourceCount = positions.length / stride;
  const count = Math.min(sourceCount, sampleCount);
  const target = [0, 0, 0];
  for (let sampleIndex = 0; sampleIndex < count; sampleIndex += 1) {
    const positionIndex = sourceIndexForSample(sampleIndex, sourceCount, count);
    const offset = positionIndex * stride;
    target[0] += positions[offset];
    target[1] += positions[offset + 1];
    target[2] += positions[offset + 2];
  }
  target[0] /= count;
  target[1] /= count;
  target[2] /= count;

  const distances = new Float32Array(count);
  for (let sampleIndex = 0; sampleIndex < count; sampleIndex += 1) {
    const positionIndex = sourceIndexForSample(sampleIndex, sourceCount, count);
    const offset = positionIndex * stride;
    distances[sampleIndex] = Math.hypot(
      positions[offset] - target[0],
      positions[offset + 1] - target[1],
      positions[offset + 2] - target[2],
    );
  }
  const objectRadius =
    quickselect(distances, Math.min(count - 1, Math.floor(count * 0.5))) || 1;
  const radius = (objectRadius / Math.tan((fovDegrees * Math.PI) / 360)) * 1.1;
  const direction = [0.6, 0.5, -0.7];
  const length = Math.hypot(...direction);
  return {
    target,
    radius,
    yaw: Math.atan2(direction[0], direction[2]),
    pitch: Math.asin(direction[1] / length),
  };
};
