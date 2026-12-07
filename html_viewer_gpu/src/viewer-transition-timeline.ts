export interface WebGpuTransitionFrame {
  readonly morphT: number;
  readonly outgoingScaleFade: number;
  readonly incomingScaleFade: number;
  readonly outgoingFade: number;
  readonly incomingFade: number;
}

const clamp01 = (value: number): number => Math.min(1, Math.max(0, value));

export const smoothstep = (value: number): number => {
  const amount = clamp01(value);
  return amount * amount * (3 - 2 * amount);
};

export const webGpuTransitionFrame = (
  amount: number,
): WebGpuTransitionFrame => {
  const normalized = clamp01(amount);
  const collapse = smoothstep(normalized / 0.2);
  const flight = smoothstep((normalized - 0.2) / 0.6);
  const restore = smoothstep((normalized - 0.8) / 0.2);
  const morphT = normalized <= 0.2 ? 0 : normalized >= 0.8 ? 1 : flight;
  const collapseScaleFade =
    normalized <= 0.2 ? 1 - collapse : normalized <= 0.8 ? 0 : restore;
  const outgoingScaleFade = normalized <= 0.2 ? collapseScaleFade : 0;
  const incomingScaleFade = collapseScaleFade;

  return {
    morphT,
    outgoingScaleFade,
    incomingScaleFade,
    outgoingFade: normalized < 0.8 ? 1 : 1 - restore,
    incomingFade: normalized < 0.2 ? collapse : 1,
  };
};
