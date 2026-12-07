import {
  SH_COEFFICIENTS,
  packSplatTextureAttributes,
  type SplatTextureName,
} from "./splat-textures.js";
import type { DecodedSplats } from "../sog-xt-splats.js";

export interface TextureLayout {
  readonly width: number;
  readonly height: number;
}

export interface GlResources {
  readonly textures: readonly (WebGLTexture | null)[];
  readonly vertexArray: WebGLVertexArrayObject | null;
  readonly cornerBuffer: WebGLBuffer | null;
  readonly cornerIndexBuffer: WebGLBuffer | null;
  readonly orderBuffer: WebGLBuffer | null;
  readonly splatLayout: TextureLayout;
  readonly shLayout: TextureLayout;
}

const createTextureLayout = (
  gl: WebGL2RenderingContext,
  texelCount: number,
): TextureLayout => {
  const maxTextureSize: unknown = gl.getParameter(gl.MAX_TEXTURE_SIZE);
  const maxSize = Number(maxTextureSize);
  const width = Math.min(
    maxSize,
    Math.max(1, Math.ceil(Math.sqrt(texelCount))),
  );
  return { width, height: Math.max(1, Math.ceil(texelCount / width)) };
};

const uploadTexture = (
  gl: WebGL2RenderingContext,
  unit: number,
  attribute: SplatTextureName,
  layout: TextureLayout,
  data: Float32Array,
): WebGLTexture | null => {
  const texture = gl.createTexture();
  gl.activeTexture(gl.TEXTURE0 + unit);
  gl.bindTexture(gl.TEXTURE_2D, texture);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
  gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
  gl.texImage2D(
    gl.TEXTURE_2D,
    0,
    attribute === "meansOpacity" || attribute === "positionDetail"
      ? gl.RGBA32F
      : gl.RGBA16F,
    layout.width,
    layout.height,
    0,
    gl.RGBA,
    gl.FLOAT,
    data,
  );
  return texture;
};

const textureUnitByName: Readonly<Record<SplatTextureName, number>> = {
  meansOpacity: 0,
  quats: 1,
  scales: 2,
  sh0: 3,
  shRest: 4,
  positionDetail: 5,
};

const createDefaultTextureData = (
  attribute: SplatTextureName,
  splatTexelCount: number,
  shTexelCount: number,
  activeCount: number,
): Float32Array => {
  const texelCount = attribute === "shRest" ? shTexelCount : splatTexelCount;
  const data = new Float32Array(texelCount * 4);
  const count = attribute === "shRest" ? shTexelCount : activeCount;
  for (let index = 0; index < count; index += 1) {
    const offset = index * 4;
    if (attribute === "meansOpacity") data[offset + 3] = 1;
    if (attribute === "quats") data[offset + 3] = 1;
    if (attribute === "scales") data.set([1, 1, 1, 1], offset);
    if (attribute === "sh0") data[offset + 3] = 1;
    if (attribute === "shRest") data[offset + 3] = 1;
  }
  return data;
};

export const uploadSplatTextureAttributes = (
  gl: WebGL2RenderingContext,
  resources: GlResources,
  splats: DecodedSplats,
  attributes: readonly SplatTextureName[],
): void => {
  const packed = packSplatTextureAttributes(
    splats,
    resources.splatLayout.width * resources.splatLayout.height,
    resources.shLayout.width * resources.shLayout.height,
    attributes,
  );
  for (const attribute of attributes) {
    const data = packed[attribute];
    if (!data) continue;
    const unit = textureUnitByName[attribute];
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, resources.textures[unit]);
    const layout =
      attribute === "shRest" ? resources.shLayout : resources.splatLayout;
    gl.texSubImage2D(
      gl.TEXTURE_2D,
      0,
      0,
      0,
      layout.width,
      layout.height,
      gl.RGBA,
      gl.FLOAT,
      data,
    );
  }
};

export const createGlResources = (
  gl: WebGL2RenderingContext,
  splats: DecodedSplats,
  attributes: readonly SplatTextureName[] = ["meansOpacity", "positionDetail"],
): GlResources => {
  const splatLayout = createTextureLayout(gl, splats.activeCount);
  const shLayout = createTextureLayout(
    gl,
    splats.activeCount * SH_COEFFICIENTS,
  );
  const splatTexelCount = splatLayout.width * splatLayout.height;
  const shTexelCount = shLayout.width * shLayout.height;
  const defaultTexture = (attribute: SplatTextureName) =>
    createDefaultTextureData(
      attribute,
      splatTexelCount,
      shTexelCount,
      splats.activeCount,
    );
  const textures = [
    uploadTexture(
      gl,
      0,
      "meansOpacity",
      splatLayout,
      defaultTexture("meansOpacity"),
    ),
    uploadTexture(gl, 1, "quats", splatLayout, defaultTexture("quats")),
    uploadTexture(gl, 2, "scales", splatLayout, defaultTexture("scales")),
    uploadTexture(gl, 3, "sh0", splatLayout, defaultTexture("sh0")),
    uploadTexture(gl, 4, "shRest", shLayout, defaultTexture("shRest")),
    uploadTexture(
      gl,
      5,
      "positionDetail",
      splatLayout,
      defaultTexture("positionDetail"),
    ),
  ];
  const vertexArray = gl.createVertexArray();
  gl.bindVertexArray(vertexArray);
  const cornerBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, cornerBuffer);
  gl.bufferData(
    gl.ARRAY_BUFFER,
    new Float32Array([-1, -1, 1, -1, 1, 1, -1, 1]),
    gl.STATIC_DRAW,
  );
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
  const cornerIndexBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, cornerIndexBuffer);
  gl.bufferData(
    gl.ELEMENT_ARRAY_BUFFER,
    new Uint16Array([0, 1, 2, 0, 2, 3]),
    gl.STATIC_DRAW,
  );
  const orderBuffer = gl.createBuffer();
  gl.bindBuffer(gl.ARRAY_BUFFER, orderBuffer);
  gl.bufferData(
    gl.ARRAY_BUFFER,
    Uint32Array.from({ length: splats.activeCount }, (_, index) => index),
    gl.DYNAMIC_DRAW,
  );
  gl.enableVertexAttribArray(1);
  gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 0, 0);
  gl.vertexAttribDivisor(1, 1);
  gl.bindVertexArray(null);
  const resources = {
    textures,
    vertexArray,
    cornerBuffer,
    cornerIndexBuffer,
    orderBuffer,
    splatLayout,
    shLayout,
  };
  uploadSplatTextureAttributes(gl, resources, splats, attributes);
  return resources;
};

export const destroyGlResources = (
  gl: WebGL2RenderingContext,
  resources: GlResources,
): void => {
  for (const texture of resources.textures) gl.deleteTexture(texture);
  gl.deleteBuffer(resources.cornerBuffer);
  gl.deleteBuffer(resources.cornerIndexBuffer);
  gl.deleteBuffer(resources.orderBuffer);
  gl.deleteVertexArray(resources.vertexArray);
};
