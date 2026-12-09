# Third-party notices

ffsplat is licensed under the Clear BSD License (`LICENSE`), copyright Fraunhofer-Gesellschaft zur Förderung der
angewandten Forschung e.V. & The ffsplat Authors (`AUTHORS.md`). That holds for every file without a licence header.
The files listed below contain code adapted from other projects. They keep their upstream licence, which their
`SPDX-License-Identifier` header names; the licence texts are in `LICENSES/` or below. Each such file names its source
and states what Fraunhofer HHI changed.

## Files under other licences

| file                                                                                                                                                                                                                   | adapted from                                                                                                                                                                                                          | licence                                | copyright                             |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------- | ------------------------------------- |
| `src/ffsplat/training/trainer.py`                                                                                                                                                                                      | gsplat `examples/simple_trainer.py` @ [b60e917](https://github.com/nerfstudio-project/gsplat/blob/b60e917c95afc449c5be33a634f1f457e116ff5e/examples/simple_trainer.py)                                                | Apache-2.0                             | 2025 Nerfstudio Team                  |
| `src/ffsplat/training/gsplat_viewer.py`                                                                                                                                                                                | gsplat `examples/gsplat_viewer.py` @ b60e917                                                                                                                                                                          | Apache-2.0                             | 2025 Nerfstudio Team                  |
| `src/ffsplat/datasets/colmapparser.py`                                                                                                                                                                                 | gsplat `examples/datasets/colmap.py` (`Parser`) @ [0880d2b](https://github.com/nerfstudio-project/gsplat/blob/0880d2b471e6650d458aa09fe2b2834531f6e93b/examples/datasets/colmap.py)                                   | Apache-2.0                             | 2025 Nerfstudio Team                  |
| `src/ffsplat/datasets/dataset.py`                                                                                                                                                                                      | gsplat `examples/datasets/colmap.py` (`Dataset`) @ 0880d2b                                                                                                                                                            | Apache-2.0                             | 2025 Nerfstudio Team                  |
| `src/ffsplat/datasets/traj.py`                                                                                                                                                                                         | gsplat `examples/datasets/traj.py` @ b60e917, itself from multinerf [`internal/camera_utils.py`](https://github.com/google-research/multinerf/blob/5b4d4f64608ec8077222c52fdf814d40acc10bc1/internal/camera_utils.py) | Apache-2.0                             | 2022 Google LLC; 2025 Nerfstudio Team |
| `src/ffsplat/render/_renderer.py`, `src/ffsplat/render/viewer.py`                                                                                                                                                      | [nerfview](https://github.com/nerfstudio-project/nerfview) (formerly `hangg7/nerfview`) `_renderer.py`, `viewer.py`                                                                                                   | Apache-2.0 (see note)                  | The nerfview authors                  |
| `src/ffsplat/compaction/gaussian_spa.py`                                                                                                                                                                               | GaussianSpa [`optimizing_spa.py`](https://github.com/noodle-lab/GaussianSpa/blob/abdfaf6401834bbf9348079f7bd380f7514822a5/optimizing_spa.py)                                                                          | MIT                                    | 2024 Miao Yin                         |
| `html_viewer_gpu/src/webgl2/splat-program.ts`, `html_viewer_gpu/src/webgpu/stage1.ts`, `html_viewer_gpu/src/webgl2/sort-worker-main.ts` and the bundle built from them (`src/ffsplat/html_viewer_gpu_assets/index.js`) | [PlayCanvas engine](https://github.com/playcanvas/engine) (blocks named in each file)                                                                                                                                 | MIT (adapted blocks), Clear BSD (rest) | 2011-2026 PlayCanvas Ltd.             |

Fraunhofer HHI's changes inside the Apache-2.0 and MIT files are made available under the same licence as the file.

**nerfview:** the repository had no licence file and declared MIT in its package metadata until 2025-05-16, when an
Apache-2.0 licence file was added; ffsplat treats the adapted files as Apache-2.0. The nerfview Apache-2.0 licence names
no copyright holder.

**gsplat** has no NOTICE file at the commits above, so Apache-2.0 §4(d) adds no notice text.

## Licence texts

- Apache License 2.0: `LICENSES/Apache-2.0.txt`.
- PlayCanvas engine (MIT): `html_viewer_gpu/THIRD_PARTY_NOTICES.md`; the same notice is kept as a banner in the built
  viewer bundle `src/ffsplat/html_viewer_gpu_assets/index.js`.
- GaussianSpa (MIT):

```text
MIT License

Copyright (c) 2024 Miao Yin

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Methods reimplemented (no code copied; credited as courtesy)

| ffsplat file                                                                                  | method                                                            | reference                                                                                                                           |
| --------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `src/ffsplat/compaction/effective_rank.py`                                                    | effective-rank regularisation, written from the paper's equations | J. Hyung et al., "Effective Rank Analysis and Regularization for Enhanced 3D Gaussian Splatting", NeurIPS 2024                      |
| `src/ffsplat/codecs/jpeg_gray.py`                                                             | differentiable JPEG surrogates, IJG quality scaling               | C. Reich et al., "Differentiable JPEG: The Devil is in the Details", WACV 2024 ([Diff-JPEG](https://github.com/necla-ml/Diff-JPEG)) |
| `src/ffsplat/models/kmeans.py`                                                                | k-means labels with torchpq's distance arithmetic and tie order   | [TorchPQ](https://github.com/DeMoriarty/TorchPQ) (MIT), used as a library                                                           |
| `src/ffsplat/containers/sog_xt.py`, `src/ffsplat/models/transformations/metadata_profiles.py` | SOG file layout (`meta.json`), for interoperability               | PlayCanvas [splat-transform](https://github.com/playcanvas/splat-transform) (MIT)                                                   |

## Test data

`tests/data/SyntheticNeRF-Chair-8k/` is a KISS-GS model (Fraunhofer HHI) trained on the "chair" scene of the NeRF
synthetic dataset (Mildenhall et al., 2020); the Blender model "chair" is by 1DInc, CC0. Details:
`tests/data/README.md`.

## Images in the documentation

Two images show photos of public datasets next to renders of our models, and are not under ffsplat's license:
`docs/images/tutorial_truck.jpg` has a photo of the "Truck" scene of [Tanks and Temples](https://www.tanksandtemples.org/)
(A. Knapitsch et al., 2017; the benchmark data is published under CC BY 4.0), and `docs/images/report.jpg` a photo of
the "Garden" scene of [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) (J. T. Barron et al., 2022).

## Runtime dependencies

Dependencies are installed by the package manager, not distributed with ffsplat; see `pyproject.toml`. Two of them ship
GPL-licensed binaries:

- `pillow-heif` (optional extra `heif`, AVIF image I/O): its binary wheels bundle x265 (GPLv2) and libheif/libde265
  (LGPLv3). ffsplat imports it only when an AVIF image is read or written.
- `opencv-python`: its wheels bundle an LGPL build of FFmpeg.

gsplat is installed from the fork [fraunhoferhhi/gsplat](https://github.com/fraunhoferhhi/gsplat): gsplat (Apache-2.0)
plus Fraunhofer HHI's POP importance additions, which are under the Clear BSD License with no patent rights granted.
