# Tutorial: compress your own scene

This page takes you from a set of photos to a small KISS-GS scene: one `.sog-xt` file of about 1 to 35 MB that you can
evaluate, share and look at in a browser. You don't need to have read the paper.

A 3D Gaussian Splatting (3DGS) scene is a cloud of small, semi-transparent, colored blobs (Gaussians), optimized until
its renders match your photos. A trained scene is usually a `point_cloud.ply` of several hundred MB. Getting it small
takes four steps:

1. **Reconstruct** the scene from your photos, with more Gaussians than you want to keep.
2. **Compact** it to a budget: the number of Gaussians, which sets the final size.
3. **Fine-tune** it into SOG-XT, the KISS-GS format, so the Gaussians adapt to how they are stored.
4. **Evaluate** it on photos that no step trained on, and look at it.

You need a CUDA GPU. On an RTX 4090 the four steps take about 7 minutes for the Tanks and Temples _Truck_ scene (251
photos of 979 x 546 px) at a budget of 64,000 Gaussians. The times below are from that run.

## What you need

**ffsplat**, installed as in the [README](../README.md#install), with `--extra reconstruct` added to the `uv sync`
line.

**gsplat's example trainer** for step 1. It is not part of the gsplat package, so you need a checkout at the right
commit: run `python scripts/kiss_gs/mcmc.py` without arguments and it prints the `git clone` line for it.

**Your photos as a COLMAP reconstruction** with undistorted pinhole cameras: run [COLMAP](https://colmap.github.io/),
then its `image_undistorter`, and use the folder it writes (called `my_scene` below, with the photos in `images/` and
the cameras in `sparse/`).

Every 8th photo (sorted by name) is held out as a test view. No step trains on these, and all quality numbers are
measured on them, so they tell you how the scene looks from where you did not take a photo.

**Large photos?** Training works on images of roughly 1000 to 1600 px on the long side. For larger ones, pass a
downscale factor to every training step (`--data-factor` in step 1, `--train-data-factor` in steps 2 and 3); the paper
uses 4 for photos of about 5000 x 3300 px. For a factor of 4, put quarter-size copies of the photos into
`my_scene/images_4/` before step 1; if they are JPEGs, step 1 writes PNGs to `my_scene/images_4_png/`, so the scene
folder has to be writable. Evaluation ignores the factor: it uses a long side of 1600 px, or less if your photos are
smaller.

## Choose a budget

The budget is the number of Gaussians in the final scene. Size and quality follow from it: a fine-tuned SOG-XT scene
takes about 12 to 16 bytes per Gaussian. The paper's levels on two scenes, after fine-tuning (PSNR in dB on the test
views, higher is better):

| budget             | Garden size | Garden PSNR | Truck size | Truck PSNR |
| ------------------ | ----------: | ----------: | ---------: | ---------: |
| 64k                |      1.0 MB |       23.98 |     1.0 MB |      24.78 |
| 256k               |      3.9 MB |       25.80 |     3.8 MB |      26.12 |
| 1024k              |     14.0 MB |       26.81 |    13.4 MB |      26.52 |
| 3000k (no pruning) |     34.9 MB |       26.83 |    33.6 MB |      26.52 |

Doubling the budget roughly doubles the size, and the quality gain gets smaller towards the top. The commands below
use a budget of 64,000 and a downscale factor of 1.

## 1. Reconstruct

Train with five times as many Gaussians as the budget, at most 3 million: compaction works best when it can pick from
more Gaussians than it keeps. For a budget of 64,000 that is 320,000.

```bash
python scripts/kiss_gs/mcmc.py --gsplat-examples gsplat/examples mcmc \
    --data-dir my_scene --data-factor 1 --result-dir work/mcmc --strategy.cap-max 320000 \
    --no-normalize-world-space --save-ply --ply-steps 30000 --eval-steps -1 --disable-viewer --disable-video
```

This runs 30,000 steps of [3DGS-MCMC](https://arxiv.org/abs/2404.09591), which grows the scene to exactly
`--strategy.cap-max` Gaussians, and writes `work/mcmc/ply/point_cloud_29999.ply`. It takes 3 minutes on Truck, and
about 6 minutes for 1.28 million Gaussians on Mip-NeRF 360 _Garden_. `--no-normalize-world-space` keeps the scene in
COLMAP's coordinates, which the later steps rely on.

**Already have a trained scene?** Skip this step. Any INRIA-style 3DGS `.ply` with SH degree 3 in COLMAP's coordinates
(not normalized) works as the input of the next one.

## 2. Compact to the budget

```bash
ffsplat compact --input work/mcmc/ply/point_cloud_29999.ply --dataset-path my_scene --train-data-factor 1 \
    --output work/compact --budget 64000
```

Compaction trains the scene for 10,000 more steps and removes Gaussians twice, each time the ones that contribute
least to the training views. In between it pushes the opacities of the least useful ones to zero, so the second removal
costs little. The result is `work/compact/ply/point_cloud_10000.ply`, an ordinary 3DGS ply with 64,000 Gaussians. It
takes 51 s on Truck, about 3 minutes for 1 million Gaussians.

## 3. Fine-tune into SOG-XT

SOG-XT stores the Gaussians as nine small images: their attributes are sorted onto a 2D grid so that neighbors are
similar, quantized to 8 or 16 bits and saved as lossless WebP, with a `meta.json`, in one ZIP file. You can convert
the compacted ply right away (12 s on Truck):

```bash
ffsplat convert --input work/compact/ply/point_cloud_10000.ply --output-format SOG-XT --output work/converted.sog-xt
```

That costs some quality, because the scene was trained without knowing how it would be stored. Fine-tuning trains it
through the SOG-XT encode and decode, so the Gaussians adapt to the format. The result is both smaller and closer to
the photos:

```bash
ffsplat finetune --input work/compact/ply/point_cloud_10000.ply --dataset-path my_scene --train-data-factor 1 \
    --output work/ft
```

You get `work/ft/scene.sog-xt`, and `work/ft/finetune_summary.html` compares the scene before and after. It takes
107 s on Truck, about 5 minutes for 1 million Gaussians.

## 4. Evaluate and look at it

Compare the three versions on the test views:

```bash
ffsplat eval --dataset-path my_scene --input work/compact/ply/point_cloud_10000.ply --input work/converted.sog-xt \
    --input work/ft/scene.sog-xt --report-html work/reports
```

It prints size and quality per input and writes `work/reports/eval_<time>_<id>/index.html` with the metrics and
renders of the test views (50 s on Truck). Our Truck run:

| input                                   |    size |  PSNR |  SSIM | LPIPS |
| --------------------------------------- | ------: | ----: | ----: | ----: |
| compacted ply (`point_cloud_10000.ply`) | 15.1 MB | 25.04 | 0.842 | 0.239 |
| converted without fine-tuning           | 1.05 MB | 24.57 | 0.830 | 0.249 |
| fine-tuned (`work/ft/scene.sog-xt`)     | 1.02 MB | 24.93 | 0.837 | 0.246 |

PSNR measures pixel error, SSIM (up to 1) structure, LPIPS perceived difference; for LPIPS lower is better. Your
numbers will differ a little from run to run, because training on the GPU is not bit-reproducible.

Then fly through the scene, or write a web page that renders it in any browser with WebGPU or WebGL2, to share it:

```bash
ffsplat view --input work/ft/scene.sog-xt    # in your browser, rendered on your GPU
ffsplat html --input work/ft/scene.sog-xt --dataset-path my_scene --output web/index.html --bundled
```

`--bundled` gives one self-contained HTML file, and with `--dataset-path` the page starts upright at one of your camera
positions and plays a tour along them. Hosting and embedding: [HTML_VIEWER.md](../HTML_VIEWER.md).

## Where next

[scripts/kiss_gs/README.md](../scripts/kiss_gs/README.md) runs all of the above for many scenes and levels, with
resume. [integrating.md](integrating.md) is for SOG-XT in your own code, and [usage.md](usage.md) lists what else the
`ffsplat` command can do.
