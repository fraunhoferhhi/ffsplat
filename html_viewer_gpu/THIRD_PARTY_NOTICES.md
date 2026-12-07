# Third-party notices

This file covers the browser viewer in `html_viewer_gpu/` and the bundle built
from it (`src/ffsplat/html_viewer_gpu_assets/index.js`, which `ffsplat html`
copies next to an exported page or inlines with `--bundled`). The rest of ffsplat
is covered by `THIRD_PARTY_NOTICES.md` in the repository root.

## PlayCanvas engine

Source: https://github.com/playcanvas/engine, MIT license.

Parts of the viewer are adapted from the engine. Each adapted block carries a
comment naming its source file.

| Viewer file                      | Adapted from (engine path)                                                                                                  |
| -------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `src/webgl2/splat-program.ts`    | `src/scene/shader-lib/glsl/chunks/gsplat/vert/gsplatQuatToMat3.js`, `gsplatEvalSH.js`, `gsplatCorner.js`, `gsplatCommon.js` |
| `src/webgpu/stage1.ts`           | the same chunks, through the WebGL2 splat program                                                                           |
| `src/webgl2/sort-worker-main.ts` | `src/scene/gsplat/gsplat-sort-worker.js`                                                                                    |

```text
Copyright (c) 2011-2026 PlayCanvas Ltd.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```
