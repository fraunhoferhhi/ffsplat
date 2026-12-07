import typescript from "@rollup/plugin-typescript";
import { shaderSourcePlugin } from "./shader-source-transform.mjs";

// Kept through minification (Terser preserves `/*!` comments) so every copy of
// the bundle, including the one inlined into `--bundled` exports, carries the
// notice the PlayCanvas engine's MIT license asks for. See THIRD_PARTY_NOTICES.md.
const banner = `/*! ffsplat HTML viewer.
 * Copyright (c) 2025-2026, Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V. & The ffsplat Authors.
 * Available under the Clear BSD License (BSD-3-Clause-Clear); no patent rights are granted.
 *
 * Contains code adapted from the PlayCanvas engine (https://github.com/playcanvas/engine):
 *
 * Copyright (c) 2011-2026 PlayCanvas Ltd.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */`;

export default [
  {
    input: "src/index.ts",
    plugins: [
      shaderSourcePlugin(),
      typescript({ tsconfig: "./tsconfig.json" }),
    ],
    treeshake: "smallest",
    output: {
      file: "dist/index.js",
      format: "esm",
      banner,
      sourcemap: false,
    },
  },
];
