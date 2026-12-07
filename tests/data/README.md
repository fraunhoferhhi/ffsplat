# Test data

`SyntheticNeRF-Chair-8k/` is the published KISS-GS scene of the same name (8,000 Gaussians, the smallest level):
SOG-XT, 9 WebP planes + `meta.json`, 125,734 bytes. It is the unpacked release asset `SyntheticNeRF-Chair-8k.zip`
(sha256 `febd437e5a72b46d74c66c8c5f5a8b43260038e497a194f9e9ba0325952437e0`) of
<https://github.com/fraunhoferhhi/KISS-GS> (tag `scenes-eccv2026`). `tests/conftest.py` decodes it once per session
(fixture `chair`), writes it as a 3DGS ply (`chair_ply`) and renders a small Blender-layout dataset from it
(`chair_dataset`, needs CUDA).

- Origin: KISS-GS model (Fraunhofer HHI) trained on the "chair" scene of the NeRF synthetic dataset (Mildenhall et
  al., "NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis", ECCV 2020).
- The Blender model "chair" is by 1DInc, CC0 (<https://www.blendswap.com/blend/8261>).
- Licence: distributed with ffsplat under its licence (`LICENSE`), copyright Fraunhofer-Gesellschaft zur Förderung der
  angewandten Forschung e.V. & The ffsplat Authors.

## Tests that need more than this folder

Tests marked `gpu` (k-means, PLAS, the lossy formats, fine-tuning, rendering) need a CUDA device and are skipped
without one; the CPU tests include the ply formats, SOG-lossless and the decode of this scene. The 21 camera parity
tests of `tests/test_reproduce_parsers.py` also need datasets and are skipped unless `KISS_GS_DATA_ROOT` points at a
folder with the layout of `scripts/kiss_gs/reproduce.py` (`360_v2/`, `nerf_synthetic/`, `tandt_db/`); they also need
pycolmap (extra `reconstruct`) and gsplat's `examples/` folder (`GSPLAT_EXAMPLES`).
Tests marked `slow` take more than 5 s on a GPU.
