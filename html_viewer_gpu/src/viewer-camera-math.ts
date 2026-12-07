import type { Orbit } from "./backend-contracts.js";
import type { CameraPose } from "./viewer-contracts.js";
import { sub } from "./math.js";

export const UP = [0, 1, 0] as const;
export const TOUR_SPEED_REFERENCE = 0.35;

export const tourTimeSeconds = (
  offsetSeconds: number,
  elapsedMs: number,
  speed: number,
): number => offsetSeconds + (elapsedMs / 1000) * speed * TOUR_SPEED_REFERENCE;

export const orbitFromCamera = ({ position, target }: CameraPose): Orbit => {
  const delta = sub(position, target);
  const radius = Math.hypot(delta[0], delta[1], delta[2]) || 1;
  return {
    target: [...target],
    radius,
    yaw: Math.atan2(delta[0], delta[2]),
    pitch: Math.asin(delta[1] / radius),
  };
};
