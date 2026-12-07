// The per-frame inputs every renderer takes. A leaf on purpose: the GPU passes
// import these, and nothing here may pull the backends or the viewer API back in.

export interface BackendCamera {
  readonly view: Float32Array;
  readonly proj: Float32Array;
  readonly width: number;
  readonly height: number;
  readonly cameraPos: number[];
}

export interface RenderOptions {
  readonly sort?: boolean;
  readonly attributeFades?: readonly number[];
  readonly pointScale?: number;
  readonly positionDetailFade?: number;
}

export interface RenderingSettings {
  readonly radiusClip?: number;
  readonly accumulation?: "unorm8" | "float16";
}
