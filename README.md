# ffsplat

ffsplat is a toolkit for research on 3D Gaussian Splatting compression.

It is a set of command line tools written in Python: compress a trained scene, measure its size and quality, fine-tune
it, try out the parameters of a format, look at the result. Encoding, rendering and training run on an NVIDIA GPU
with CUDA.

[KISS-GS](https://fraunhoferhhi.github.io/KISS-GS/) (ECCV 2026) and its SOG-XT format were built with ffsplat, and
their code lives here.

## Install

You need Linux, an NVIDIA GPU, [uv](https://docs.astral.sh/uv/getting-started/installation/) and a CUDA toolkit with
`nvcc` (12.8 or newer, or 13.x). The install compiles gsplat and fused-ssim, which takes a few minutes.

```bash
git clone https://github.com/fraunhoferhhi/ffsplat.git
cd ffsplat
uv sync --locked --extra cu13    # CUDA 12: --extra cu12
source .venv/bin/activate
```

## Compress a ply file

Convert a trained scene (an INRIA-style `point_cloud.ply`) to SOG-XT, the KISS-GS format: nine WebP images and a
`meta.json` in one ZIP file.

```bash
ffsplat convert --input point_cloud.ply --output-format SOG-XT --output scene.sog-xt
```

Compare both on the test views of the dataset the scene was trained on (a COLMAP or Blender folder; here Mip-NeRF 360
_garden_, [download links](scripts/kiss_gs/README.md#datasets)), then look at the result:

```bash
ffsplat eval --dataset-path 360_v2/garden --input point_cloud.ply --input scene.sog-xt
ffsplat view --input scene.sog-xt              # in your browser, rendered on your GPU
```

Fine-tune the scene for SOG-XT against its training images to get back quality that the plain conversion loses (here
at 1/4 resolution, as in the paper). The result is `ft/scene.sog-xt`.

```bash
ffsplat finetune --input point_cloud.ply --dataset-path 360_v2/garden \
    --train-data-factor 4 --output ft
```

Starting from photos, or aiming for a certain file size? The [tutorial](docs/tutorial.md) takes you from photos to a
fine-tuned SOG-XT file of the size you choose, no paper needed.

## Explore the parameters of a format

A format is a YAML file that combines standard operations such as sorting, codebooks, quantization and image codecs
([CONTAINER_FORMAT.md](CONTAINER_FORMAT.md)). `ffsplat live` opens a scene in your browser. Pick a format, change the
parameters of its operations and hit Convert: each result lands in the Scenes tab to fly through and compare, and with
`--dataset-path` the Evaluation tab measures it. Unchanged steps come from a cache, so trying the next value is quick.

```bash
ffsplat live --input point_cloud.ply --dataset-path 360_v2/garden
```

![ffsplat live: the Garden scene with the Convert tab of the format SOG-XT](docs/images/live.jpg)

## Understand where the bytes go

Add `--report-html DIR` to `convert`, `eval`, `compare` or `sweep` and you get a report to open in any browser: size
and quality of each result, where the bytes go, how long each step took, and the test views next to the ground truth.
Handy to find out which part of a format is worth working on, or to send a result to a colleague. `compare` encodes a
scene with several formats, `sweep` with several values of one parameter.

```bash
ffsplat convert --input point_cloud.ply --output-format SOG-XT --output scene.sog-xt \
    --dataset-path 360_v2/garden --report-html reports
```

![HTML report: metrics, size per file, and a test view next to its ground truth](docs/images/report.jpg)

## Share a scene as a web page

`ffsplat html --bundled` packs a SOG-XT scene and its viewer into one HTML file. Send that file to anyone: it opens in
their browser straight from disk, with nothing to install. Here is one to try, Garden with 256,000 Gaussians:
[MipNeRF360-Garden-256k.html](https://github.com/fraunhoferhhi/KISS-GS/releases/download/scenes-eccv2026/MipNeRF360-Garden-256k.html)
(5.5 MB).

```bash
ffsplat html --input scene.sog-xt --bundled \
    --dataset-path 360_v2/garden               # scene.html
```

`--dataset-path` gives the page its camera: without it the scene is neither upright nor centered.

Bundling costs size. The viewer adds about 270 kB, and the scene takes a third more space inside the HTML file than
as `.sog-xt`: the Garden example is 3.9 MB as SOG-XT and 5.5 MB as a page. If a web server hosts the page, leave out
`--bundled`. You then get a small page, the viewer script and the scene's images at their own size, and the scene
shows up while it loads. This version does not open from disk.

```bash
ffsplat html --input scene.sog-xt --output web/index.html \
    --dataset-path 360_v2/garden
```

It is the viewer of the [KISS-GS project page](https://fraunhoferhhi.github.io/KISS-GS/). Hosting, embedding and
options: [HTML_VIEWER.md](HTML_VIEWER.md).

## Reproduce KISS-GS

The scenes of the paper are published. Download one and evaluate it:

```bash
curl -fLO https://github.com/fraunhoferhhi/KISS-GS/releases/download/scenes-eccv2026/MipNeRF360-Garden-256k.zip
unzip MipNeRF360-Garden-256k.zip
ffsplat eval --dataset-path 360_v2/garden --input MipNeRF360-Garden-256k
```

[scripts/kiss_gs/README.md](scripts/kiss_gs/README.md) has the rest: where each part of the paper is in the code, a
script that checks all 168 published scenes against the paper's numbers, one that re-runs the whole pipeline from
reconstruction to fine-tuning, and what to expect from a re-run.

## Use KISS-GS in your own project

[docs/integrating.md](docs/integrating.md) shows how to read and write SOG-XT from your own 3DGS code, and how to put
the fine-tuning or the compaction into your trainer.

People have started to build KISS-GS into their own tools, which makes us very happy. These are independent projects
that we have not reviewed. Built your own? Open an issue or a pull request and we'll add it here.

- [LichtFeld Studio](https://github.com/MrNeRF/LichtFeld-Studio) has KISS-GS's compaction (POPSpa) as an optional
  step after training, since [v0.5.4.2](https://github.com/MrNeRF/LichtFeld-Studio/releases/tag/v0.5.4.2).
- [KissGsVanilla](https://github.com/OpsiClear/KissGsVanilla) is a clean-room implementation of the whole pipeline on
  gsplat, with SOG-XT and SOG v2 output.

## Learn more

- KISS-GS: [project page](https://fraunhoferhhi.github.io/KISS-GS/) and [paper](https://arxiv.org/abs/2608.26948)
- [docs/](docs/index.md): all commands (`ffsplat --help` lists them), install options, the Python API
- [docs/sog-xt.md](docs/sog-xt.md): the SOG-XT format, enough to write your own reader or writer
- [CONTAINER_FORMAT.md](CONTAINER_FORMAT.md): the format YAMLs and ffsplat's YAML container
- [CONTRIBUTING.md](CONTRIBUTING.md): development setup, checks and tests
- Questions: open an issue, or write to Wieland Morgenstern (wieland.morgenstern@hhi.fraunhofer.de)

## License

ffsplat is released under the [BSD 3-Clause Clear License](LICENSE). You may use, modify and redistribute it under its
terms, research and teaching included. The license grants no patent rights. For commercial use and licensing
questions, contact Peter Eisert (peter.eisert@hhi.fraunhofer.de). Some files come from other projects and keep their
own licenses: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Authors and LLM use

The compression pipeline, the SOG-XT format and the KISS-GS method were designed by people. Much of the thought went
into the fine-tuning, which has to train through discrete steps such as the sorting.

- [Wieland Morgenstern](https://github.com/w-m): design of the format YAML, the formats, codebooks, SOG-XT,
  encoding-aware fine-tuning, covariance symmetry, comparison and ablation tools
- [Friedrich Elias Branschke](https://github.com/fbranschke): design and implementation of the format YAML,
  operations and their cache, dataset loading, evaluation, `view` and `live`, compaction (POPSpa)
- [Florian Fleischmann](https://github.com/ff-3d): covariance parameterization, covariance symmetry and PRAS,
  sorting options

LLMs wrote a large part of the implementation under our direction, and did most of the cleanup for this release. The
code of the HTML reports and the web viewer is LLM-generated almost entirely.

- OpenAI/Codex: o3, GPT-5 to GPT-5.5, GPT-5.6 Sol, Luna and Terra, GPT-6 Astra, GPT-6.2 Astra
- Anthropic/Claude Code: Claude Opus 4.8, 5 and 5.5, Claude Fable 5, 5.1 and 5.2
- others for reviews and small tasks

## Acknowledgements

KISS-GS builds on what the community made of
[Self-Organizing Gaussians](https://fraunhoferhhi.github.io/Self-Organizing-Gaussians/): gsplat's PNG compression
added a codebook, Vincent Woo brought it into PlayCanvas and showed what it can do with his
[Sutro Tower](https://vincentwoo.com/3d/sutro_tower/), and PlayCanvas turned it into the open
[SOG format](https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog/), now in its third version.
All of this was very useful to us, and we hope KISS-GS gives something back with better numbers.

ffsplat renders and trains with [gsplat](https://github.com/nerfstudio-project/gsplat). Its compaction (POPSpa) combines
two simplification methods: [GaussianSpa](https://noodle-lab.github.io/gaussianspa/), which alternates between
optimizing a scene and sparsifying it, and [GaussianPOP](https://fraunhoferhhi.github.io/GaussianPOP/), which picks the
Gaussians to prune by an error measure derived from the rendering equation.

Thanks to the [MrNeRF Discord](https://discord.gg/TbxJST2BbC) community for the discussions on a
[common metadata format](https://github.com/SharkWipf/gaussian-splatting-container-format) for 3DGS compression.

## Citation

If you use ffsplat or KISS-GS in your research, please cite:

```bibtex
@InProceedings{morgenstern2026kissgs,
  author    = {Wieland Morgenstern and Friedrich Elias Branschke and
               Florian Fleischmann and Adrian Szatmari and Paul Schlack and
               Florian Barthel and Peter Eisert and Anna Hilsmann},
  title     = {{KISS-GS}: {3D} Gaussian Splatting Compression Kept Simple},
  booktitle = {Computer Vision -- {ECCV} 2026},
  year      = {2026},
  publisher = {Springer Nature Switzerland},
  address   = {Cham},
  pages     = {677--694},
  doi       = {10.1007/978-3-032-37461-5_37},
  url       = {https://fraunhoferhhi.github.io/KISS-GS/},
}
```
