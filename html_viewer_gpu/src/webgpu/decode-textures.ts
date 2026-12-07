export interface GpuTexturePlane {
  readonly width: number;
  readonly height: number;
  readonly texture: GPUTexture;
}

export interface DecodePlanes {
  readonly meansLow: GpuTexturePlane;
  readonly meansHigh: GpuTexturePlane;
  readonly opacities: GpuTexturePlane;
  readonly scales: GpuTexturePlane;
  readonly quats: GpuTexturePlane;
  readonly sh0: GpuTexturePlane;
}

export interface DecodeMeta {
  readonly meansMins: number[];
  readonly meansMaxs: number[];
  readonly opacityMin: number;
  readonly opacityMax: number;
  readonly scaleMins: number[];
  readonly scaleMaxs: number[];
  readonly quatMins: number[];
  readonly quatMaxs: number[];
  readonly sh0Mins: number[];
  readonly sh0Maxs: number[];
}
