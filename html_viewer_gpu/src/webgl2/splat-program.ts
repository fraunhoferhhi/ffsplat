// The copyright in this software is being made available under the Clear BSD License, see LICENSE.
// No patent rights, trademark rights and/or other Intellectual Property Rights other than the copyrights
// concerning the Software are granted under this license.
//
// Copyright (c) 2025-2026, Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V. & The ffsplat Authors.
// SPDX-License-Identifier: BSD-3-Clause-Clear AND MIT
// Contains blocks adapted from the PlayCanvas engine (MIT, Copyright (c) 2011-2026 PlayCanvas Ltd.), marked in
// place; see THIRD_PARTY_NOTICES.md.

import { SH_COEFFICIENTS } from "./splat-textures.js";
import { shader } from "../shader-source.js";

export interface ProgramUniforms {
  readonly meansOpacity: WebGLUniformLocation | null;
  readonly positionDetail: WebGLUniformLocation | null;
  readonly quats: WebGLUniformLocation | null;
  readonly scales: WebGLUniformLocation | null;
  readonly sh0: WebGLUniformLocation | null;
  readonly shRest: WebGLUniformLocation | null;
  readonly view: WebGLUniformLocation | null;
  readonly projection: WebGLUniformLocation | null;
  readonly splatTextureSize: WebGLUniformLocation | null;
  readonly shTextureSize: WebGLUniformLocation | null;
  readonly viewportSize: WebGLUniformLocation | null;
  readonly cameraPosition: WebGLUniformLocation | null;
  readonly scenePosition: WebGLUniformLocation | null;
  readonly sceneRotation: WebGLUniformLocation | null;
  readonly sceneRotationInverse: WebGLUniformLocation | null;
  readonly fade: WebGLUniformLocation | null;
  readonly attributeFades: WebGLUniformLocation | null;
  readonly opacityFade: WebGLUniformLocation | null;
  readonly pointScale: WebGLUniformLocation | null;
  readonly positionDetailFade: WebGLUniformLocation | null;
  readonly selectedIndex: WebGLUniformLocation | null;
}

export interface GlProgram {
  readonly program: WebGLProgram;
  readonly uniforms: ProgramUniforms;
}

const compileShader = (
  gl: WebGL2RenderingContext,
  type: number,
  source: string,
  errors: string[],
): WebGLShader => {
  const shader = gl.createShader(type)!;
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    const message = gl.getShaderInfoLog(shader) ?? "Shader compile failed";
    errors.push(message);
    gl.deleteShader(shader);
    throw new Error(message);
  }
  return shader;
};

export const createProgram = (
  gl: WebGL2RenderingContext,
  errors: string[],
  radiusClip: number,
): GlProgram => {
  const vertexShader = compileShader(
    gl,
    gl.VERTEX_SHADER,
    shader`#version 300 es
    precision highp float;
    const float SQRT_8 = 2.8284271247461903;
    const float RADIUS_CLIP = ${radiusClip.toFixed(8)};
    layout(location = 0) in vec2 aCorner;
    layout(location = 1) in uint aSplatIndex;
    uniform sampler2D uMeansOpacity;
    uniform sampler2D uPositionDetail;
    uniform sampler2D uQuats;
    uniform sampler2D uScales;
    uniform sampler2D uSh0;
    uniform sampler2D uShRest;
    uniform mat4 uView;
    uniform mat4 uProjection;
    uniform ivec2 uSplatTextureSize;
    uniform ivec2 uShTextureSize;
    uniform vec4 uViewportSize;
    uniform vec3 uCameraPosition;
    uniform vec3 uScenePosition;
    uniform vec4 uSceneRotation;
    uniform vec4 uSceneRotationInverse;
    uniform float uFade;
    uniform vec4 uAttributeFades;
    uniform float uOpacityFade;
    uniform float uPointScale;
    uniform float uPositionDetailFade;
    uniform uint uSelectedIndex;
    out mediump vec2 vGaussianUv;
    out mediump vec4 vGaussianColor;

    vec4 fetchSplat(sampler2D textureSampler, int splatIndex) {
      int x = splatIndex % uSplatTextureSize.x;
      int y = splatIndex / uSplatTextureSize.x;
      return texelFetch(textureSampler, ivec2(x, y), 0);
    }

    vec3 fetchShCoefficient(int splatIndex, int coeffIndex) {
      int texelIndex = splatIndex * ${SH_COEFFICIENTS} + coeffIndex;
      int x = texelIndex % uShTextureSize.x;
      int y = texelIndex / uShTextureSize.x;
      return texelFetch(uShRest, ivec2(x, y), 0).rgb;
    }

    // Adapted from the PlayCanvas engine (MIT),
    // src/scene/shader-lib/glsl/chunks/gsplat/vert/gsplatQuatToMat3.js (quatToMat3).
    mat3 quatWxyzToMat3(vec4 quaternionWxyz) {
      vec4 q = quaternionWxyz;
      vec4 q2 = q + q;
      float x = q2.x * q.w;
      vec4 y = q2.y * q;
      vec4 z = q2.z * q;
      float w = q2.w * q.w;
      return mat3(
        1.0 - z.z - w,
        y.z + x,
        y.w - z.x,
        y.z - x,
        1.0 - y.y - w,
        z.w + y.x,
        y.w + z.x,
        z.w - y.x,
        1.0 - y.y - z.z
      );
    }

    vec3 rotateVectorByQuaternionXyzw(vec3 vector, vec4 quaternionXyzw) {
      vec4 q = normalize(quaternionXyzw);
      vec3 xyz = q.xyz;
      float w = q.w;
      return 2.0 * dot(xyz, vector) * xyz +
        (w * w - dot(xyz, xyz)) * vector +
        2.0 * w * cross(xyz, vector);
    }

    // Hamilton product, written as in the PlayCanvas engine (MIT),
    // src/scene/shader-lib/glsl/chunks/gsplat/vert/gsplatQuatToMat3.js (quatMul).
    vec4 multiplyQuaternionsXyzw(vec4 a, vec4 b) {
      return normalize(vec4(
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
      ));
    }

    float blendAttribute(float offValue, float value, float fade) {
      if (fade >= 1.0) return value;
      if (fade <= 0.0) return offValue;
      return mix(offValue, value, fade);
    }

    vec3 blendAttribute(vec3 offValue, vec3 value, float fade) {
      if (fade >= 1.0) return value;
      if (fade <= 0.0) return offValue;
      return mix(offValue, value, fade);
    }

    vec4 blendRotation(vec4 value, float fade) {
      vec4 identity = vec4(0.0, 0.0, 0.0, 1.0);
      if (fade >= 1.0) return value;
      if (fade <= 0.0) return identity;
      return normalize(mix(identity, value.w < 0.0 ? -value : value, fade));
    }

    // Coefficient order and signs adapted from the PlayCanvas engine (MIT),
    // src/scene/shader-lib/glsl/chunks/gsplat/vert/gsplatEvalSH.js; the constants are the 3DGS SH basis.
    vec3 evalSH(int splatIndex, vec3 dir) {
      float x = dir.x;
      float y = dir.y;
      float z = dir.z;
      vec3 result = 0.4886025119029199 *
        (-fetchShCoefficient(splatIndex, 0) * y +
          fetchShCoefficient(splatIndex, 1) * z -
          fetchShCoefficient(splatIndex, 2) * x);
      float xx = x * x;
      float yy = y * y;
      float zz = z * z;
      float xy = x * y;
      float yz = y * z;
      float xz = x * z;
      result +=
        fetchShCoefficient(splatIndex, 3) * (1.0925484305920792 * xy) +
        fetchShCoefficient(splatIndex, 4) * (-1.0925484305920792 * yz) +
        fetchShCoefficient(splatIndex, 5) *
          (0.31539156525252005 * (2.0 * zz - xx - yy)) +
        fetchShCoefficient(splatIndex, 6) * (-1.0925484305920792 * xz) +
        fetchShCoefficient(splatIndex, 7) * (0.5462742152960396 * (xx - yy));
      result +=
        fetchShCoefficient(splatIndex, 8) *
          (-0.5900435899266435 * y * (3.0 * xx - yy)) +
        fetchShCoefficient(splatIndex, 9) * (2.890611442640554 * xy * z) +
        fetchShCoefficient(splatIndex, 10) *
          (-0.4570457994644658 * y * (4.0 * zz - xx - yy)) +
        fetchShCoefficient(splatIndex, 11) *
          (0.3731763325901154 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy)) +
        fetchShCoefficient(splatIndex, 12) *
          (-0.4570457994644658 * x * (4.0 * zz - xx - yy)) +
        fetchShCoefficient(splatIndex, 13) *
          (1.445305721320277 * z * (xx - yy)) +
        fetchShCoefficient(splatIndex, 14) *
          (-0.5900435899266435 * x * (xx - 3.0 * yy));
      return result;
    }

    // Adapted from the PlayCanvas engine (MIT), src/scene/shader-lib/glsl/chunks/gsplat/vert/gsplatCommon.js
    // (clipCorner), with gsplat's 3.33-sigma extent and 1/255 alpha cutoff.
    void clipCorner(inout vec2 offset, inout vec2 uv, float alpha) {
      float clip = min(3.33 / SQRT_8, sqrt(log(255.0 * alpha)) * 0.5);
      offset *= clip;
      uv *= clip * SQRT_8;
    }

    void main() {
      int splatIndex = int(aSplatIndex);
      vec4 coarseOpacity = fetchSplat(uMeansOpacity, splatIndex);
      vec3 detail = fetchSplat(uPositionDetail, splatIndex).xyz;
      vec3 localMean = coarseOpacity.xyz + detail * uPositionDetailFade;
      float opacity = blendAttribute(1.0, coarseOpacity.w, uOpacityFade) * uFade;
      vec3 q = fetchSplat(uQuats, splatIndex).xyz;
      float qw = sqrt(max(0.0, 1.0 - dot(q, q)));
      vec4 localQuatXyzw = vec4(q, qw);
      vec3 mean = rotateVectorByQuaternionXyzw(localMean, uSceneRotation) +
        uScenePosition;
      vec4 quatXyzw = blendRotation(
        multiplyQuaternionsXyzw(uSceneRotation, localQuatXyzw),
        uAttributeFades.w
      );
      vec3 scales = blendAttribute(
        vec3(uPointScale),
        max(fetchSplat(uScales, splatIndex).xyz, vec3(0.0005)),
        uAttributeFades.z
      );
      vec3 sh0Term = blendAttribute(
        vec3(0.5), fetchSplat(uSh0, splatIndex).rgb, uAttributeFades.x
      );
      if (255.0 * opacity <= 1.0) {
        gl_Position = vec4(2.0, 2.0, 1.0, 1.0);
        vGaussianColor = vec4(0.0);
        vGaussianUv = vec2(0.0);
        return;
      }
      vec4 centerView = uView * vec4(mean, 1.0);
      if (centerView.z > -0.01) {
        gl_Position = vec4(2.0, 2.0, 1.0, 1.0);
        vGaussianColor = vec4(0.0);
        vGaussianUv = vec2(0.0);
        return;
      }
      vec4 centerClip = uProjection * centerView;
      centerClip.z = clamp(centerClip.z, -abs(centerClip.w), abs(centerClip.w));

      // Covariance projection, eigen decomposition, frustum test and corner
      // axes are adapted from the PlayCanvas engine (MIT),
      // src/scene/shader-lib/glsl/chunks/gsplat/vert/gsplatCorner.js (computeCovariance, initCornerCov); the slope
      // clamp and eps2d follow 3DGS and gsplat.
      mat3 rotation = quatWxyzToMat3(quatXyzw.wxyz);
      mat3 M = transpose(mat3(
        scales.x * rotation[0],
        scales.y * rotation[1],
        scales.z * rotation[2]
      ));
      vec3 covA = vec3(dot(M[0], M[0]), dot(M[0], M[1]), dot(M[0], M[2]));
      vec3 covB = vec3(dot(M[1], M[1]), dot(M[1], M[2]), dot(M[2], M[2]));
      mat3 Vrk = mat3(
        covA.x, covA.y, covA.z,
        covA.y, covB.x, covB.y,
        covA.z, covB.y, covB.z
      );
      float focal = uViewportSize.x * uProjection[0][0];
      vec3 v = centerView.xyz;
      vec2 slopeLimit = vec2(
        1.3 / uProjection[0][0], 1.3 / uProjection[1][1]
      );
      vec2 clampedSlope = clamp(v.xy / -v.z, -slopeLimit, slopeLimit);
      vec2 projectedVxy = clampedSlope * -v.z;
      float J1 = focal / v.z;
      vec2 J2 = -J1 / v.z * projectedVxy;
      mat3 J = mat3(J1, 0.0, J2.x, 0.0, J1, J2.y, 0.0, 0.0, 0.0);
      mat3 W = transpose(mat3(uView));
      mat3 T = W * J;
      mat3 cov = transpose(T) * Vrk * T;
      float eps2d = 1.2;
      float diagonal1 = cov[0][0] + eps2d;
      float diagonal2 = cov[1][1] + eps2d;
      float offDiagonal = cov[0][1];
      float mid = 0.5 * (diagonal1 + diagonal2);
      float radius = length(vec2((diagonal1 - diagonal2) * 0.5, offDiagonal));
      float lambda1 = mid + radius;
      float lambda2 = max(mid - radius, 0.1);
      float vmin = min(1024.0, min(uViewportSize.x, uViewportSize.y));
      float minPx = 2.0 * (1.0 - uAttributeFades.z);
      float l1 = max(2.0 * min(sqrt(2.0 * lambda1), vmin), minPx);
      float l2 = max(2.0 * min(sqrt(2.0 * lambda2), vmin), minPx);
      if (l1 < 2.0 * RADIUS_CLIP && l2 < 2.0 * RADIUS_CLIP) {
        gl_Position = vec4(2.0, 2.0, 1.0, 1.0);
        vGaussianColor = vec4(0.0);
        vGaussianUv = vec2(0.0);
        return;
      }
      vec2 clipScale = centerClip.ww * uViewportSize.zw;
      if (any(greaterThan(
        abs(centerClip.xy) - vec2(max(l1, l2)) * clipScale,
        centerClip.ww
      ))) {
        gl_Position = vec4(2.0, 2.0, 1.0, 1.0);
        vGaussianColor = vec4(0.0);
        vGaussianUv = vec2(0.0);
        return;
      }
      vec2 diagonalVector = normalize(vec2(offDiagonal, lambda1 - diagonal1));
      vec2 v1 = l1 * diagonalVector;
      vec2 v2 = l2 * vec2(diagonalVector.y, -diagonalVector.x);
      vec2 cornerOffset = (aCorner.x * v1 + aCorner.y * v2) * clipScale;
      vec2 cornerUv = aCorner;
      vec3 localViewDirection = normalize(rotateVectorByQuaternionXyzw(
        normalize(mean - uCameraPosition),
        uSceneRotationInverse
      ));
      vec3 shRest = blendAttribute(
        vec3(0.0), evalSH(splatIndex, localViewDirection), uAttributeFades.y
      );
      vec3 color = max(
        vec3(0.0),
        sh0Term + shRest
      );
      bool selected = uint(splatIndex) == uSelectedIndex;
      if (selected) {
        color = vec3(1.0, 0.22, 0.03);
        cornerOffset *= 1.6;
      }
      clipCorner(cornerOffset, cornerUv, opacity);
      gl_Position = centerClip + vec4(cornerOffset, 0.0, 0.0);
      vGaussianColor = vec4(color, opacity);
      vGaussianUv = cornerUv;
    }`,
    errors,
  );
  const fragmentShader = compileShader(
    gl,
    gl.FRAGMENT_SHADER,
    shader`#version 300 es
    precision highp float;
    in mediump vec2 vGaussianUv;
    in mediump vec4 vGaussianColor;
    out vec4 fragColor;
    void main() {
      mediump float radiusSquared = dot(vGaussianUv, vGaussianUv);
      mediump float alpha = min(0.99, exp(-0.5 * radiusSquared) * vGaussianColor.a);
      if (alpha < (1.0 / 255.0)) discard;
      fragColor = vec4(vGaussianColor.xyz * alpha, alpha);
    }`,
    errors,
  );
  const program = gl.createProgram();
  gl.attachShader(program, vertexShader);
  gl.attachShader(program, fragmentShader);
  gl.linkProgram(program);
  gl.deleteShader(vertexShader);
  gl.deleteShader(fragmentShader);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    const message = gl.getProgramInfoLog(program) ?? "Program link failed";
    errors.push(message);
    gl.deleteProgram(program);
    throw new Error(message);
  }
  return {
    program,
    uniforms: {
      meansOpacity: gl.getUniformLocation(program, "uMeansOpacity"),
      positionDetail: gl.getUniformLocation(program, "uPositionDetail"),
      quats: gl.getUniformLocation(program, "uQuats"),
      scales: gl.getUniformLocation(program, "uScales"),
      sh0: gl.getUniformLocation(program, "uSh0"),
      shRest: gl.getUniformLocation(program, "uShRest"),
      view: gl.getUniformLocation(program, "uView"),
      projection: gl.getUniformLocation(program, "uProjection"),
      splatTextureSize: gl.getUniformLocation(program, "uSplatTextureSize"),
      shTextureSize: gl.getUniformLocation(program, "uShTextureSize"),
      viewportSize: gl.getUniformLocation(program, "uViewportSize"),
      cameraPosition: gl.getUniformLocation(program, "uCameraPosition"),
      scenePosition: gl.getUniformLocation(program, "uScenePosition"),
      sceneRotation: gl.getUniformLocation(program, "uSceneRotation"),
      sceneRotationInverse: gl.getUniformLocation(
        program,
        "uSceneRotationInverse",
      ),
      fade: gl.getUniformLocation(program, "uFade"),
      attributeFades: gl.getUniformLocation(program, "uAttributeFades"),
      opacityFade: gl.getUniformLocation(program, "uOpacityFade"),
      pointScale: gl.getUniformLocation(program, "uPointScale"),
      positionDetailFade: gl.getUniformLocation(program, "uPositionDetailFade"),
      selectedIndex: gl.getUniformLocation(program, "uSelectedIndex"),
    },
  };
};
