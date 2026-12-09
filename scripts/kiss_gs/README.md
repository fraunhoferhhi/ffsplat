# Reproducing KISS-GS

[KISS-GS](https://fraunhoferhhi.github.io/KISS-GS/) ([paper](https://arxiv.org/abs/2608.26948), ECCV 2026) makes a
3D Gaussian Splatting scene small in separate steps: **reconstruct** the scene with a standard trainer, **compact**
it to a budget of Gaussians, **encode** it as SOG-XT, and **fine-tune** it for that format. SOG-XT is the file
format: the Gaussians are sorted onto 2D grids and stored as nine lossless WebP images with a `meta.json`, which any
browser can decode.

This page is for checking the paper's results. There are two ways, and a script for each:

- **[Validate the paper's numbers](#validate-the-papers-numbers)**: `eval_published.py` downloads the scenes we
  published and measures them. This gives the paper's numbers to within 0.003 dB. It takes a minute for one scene and
  about 15 minutes for all of them.
- **[Run the full pipeline](#run-the-full-pipeline)**: `reproduce.py` makes the scenes again, from the photos.
  Everything takes roughly 28 GPU hours, and the numbers come out close to the paper's, not equal:
  [why](#why-your-numbers-differ-from-the-papers).

New to this? The [tutorial](../../docs/tutorial.md) goes through the four steps by hand on one scene.

## Datasets

The paper uses the 21 scenes that the original 3DGS paper
([Kerbl et al., 2023](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/)) was evaluated on, and that most
work on 3DGS compression has reported on since. They come from four datasets:

| dataset           | scenes                                                  | what it is                              |
| ----------------- | ------------------------------------------------------- | --------------------------------------- |
| Mip-NeRF 360      | Bicycle, Flowers, Garden, Stump, Treehill (outdoor)     | photos taken in a circle around a scene |
|                   | Bonsai, Counter, Kitchen, Room (indoor)                 |                                         |
| Tanks and Temples | Train, Truck                                            | frames of a video around a vehicle      |
| Deep Blending     | Drjohnson, Playroom                                     | photos of rooms                         |
| Synthetic NeRF    | Chair, Drums, Ficus, Hotdog, Lego, Materials, Mic, Ship | rendered objects on an empty background |

The photos differ a lot in size, and the large ones are not used at full size. One scene of each kind:

| scene                          | photos               |  photo size |        trained at | evaluated at |
| ------------------------------ | -------------------- | ----------: | ----------------: | -----------: |
| Garden (Mip-NeRF 360, outdoor) | 185                  | 5187 x 3361 |  1297 x 840 (1/4) |  1600 x 1037 |
| Bonsai (Mip-NeRF 360, indoor)  | 292                  | 3118 x 2078 | 1559 x 1039 (1/2) |  1600 x 1066 |
| Truck (Tanks and Temples)      | 251                  |   979 x 546 |         979 x 546 |    979 x 546 |
| Playroom (Deep Blending)       | 225                  |  1264 x 832 |        1264 x 832 |   1264 x 832 |
| Lego (Synthetic NeRF)          | 100, and 200 to test |   800 x 800 |         800 x 800 |    800 x 800 |

So a Mip-NeRF 360 scene is trained at one size and measured at another: Garden is trained on images 1297 px wide and
evaluated on images 1600 px wide.

**Download.** Mip-NeRF 360: both archives from <https://jonbarron.info/mipnerf360/> (`flowers` and `treehill` are in
the second one, `360_extra_scenes.zip`). Tanks and Temples and Deep Blending: `tandt_db.zip` from
<https://github.com/graphdeco-inria/gaussian-splatting>, the versions the 3DGS authors prepared. Synthetic NeRF:
`nerf_synthetic` from the NeRF authors (<https://github.com/bmild/nerf>). Unpack them into one folder, called `DATA`
below:

```
DATA/360_v2/{bicycle,bonsai,counter,flowers,garden,kitchen,room,stump,treehill}   # Mip-NeRF 360
DATA/tandt_db/tandt/{train,truck}                                                  # Tanks and Temples
DATA/tandt_db/db/{drjohnson,playroom}                                              # Deep Blending
DATA/nerf_synthetic/{chair,drums,ficus,hotdog,lego,materials,mic,ship}             # Synthetic NeRF
```

The Mip-NeRF 360 scene folders must be writable: the first reconstruction writes the downscaled training images
next to `images/`, as `images_2_png/` or `images_4_png/`.

## Evaluation protocol

The original 3DGS paper set the way scenes are trained and measured, through its public code, and the
[3DGS.zip survey](https://w-m.github.io/3dgs-compression-survey/) wrote it down. KISS-GS follows it. The scripts on
this page train with these settings, and `ffsplat eval` measures this way by default:

- **Scenes:** the 21 scenes above.
- **Test views:** every 8th photo of a real-world scene (sorted by name) is held out and never trained on. Synthetic
  NeRF comes with its own test split of 200 images. All metrics are measured on these held-out images only.
- **Training resolution:** 1/4 of the photo size for the Mip-NeRF 360 outdoor scenes, 1/2 for the indoor scenes, full
  size for everything else.
- **Evaluation resolution:** photos with a longest side above 1600 px are downscaled to 1600 px. That concerns
  Mip-NeRF 360 only.
- **Downscaling:** PIL, bicubic.
- **Background:** white for Synthetic NeRF, black otherwise.
- **Metrics:** PSNR, SSIM and LPIPS. LPIPS uses the VGG network, on images in the range [0, 1] (not rescaled to
  [-1, 1]).

Two of these points change the numbers a lot when a method does them differently: the evaluation resolution (a scene
measured at its training resolution scores higher) and the LPIPS input range. Keep that in mind when you compare with
numbers from other papers.

## Validate the paper's numbers

### What is published

We published the final scene of every run in the paper: SOG-XT after fine-tuning, 21 scenes at 8 sizes, 168 scenes in
1.28 GB. They are the assets of the release
[`scenes-eccv2026`](https://github.com/fraunhoferhhi/KISS-GS/releases/tag/scenes-eccv2026) of the KISS-GS repository:

```text
MipNeRF360-Garden-256k.zip      one zip per scene and level, named <Dataset>-<Scene>-<level>.zip
MipNeRF360-Garden-512k.zip
...
scenes.json                     the list of all 168: Gaussians, bytes, sha256
```

A zip holds a folder with the scene, the nine images and `meta.json` of SOG-XT:

```text
MipNeRF360-Garden-256k/
    active_mask.webp  f_dc.webp  f_rest_centroids.webp  f_rest_labels.webp  means_bytes_0.webp  means_bytes_1.webp
    opacities.webp  quaternions.webp  scales.webp  meta.json
```

The intermediate results (the reconstructions and the compacted scenes) are not published.
[The pipeline](#run-the-full-pipeline) makes them again.

### Levels

Each scene exists at several sizes. A level is named by its budget, the number of Gaussians that compaction keeps:
`64k` is 64,000 Gaussians. The budget doubles from level to level. `max` is the reconstruction without pruning. Each
level is compacted from its own reconstruction, which has five times the budget, up to a limit of 3 million.

The real-world scenes, with the mean size and PSNR of the published scenes:

| level   | paper point | Gaussians | reconstructed with | Mip-NeRF 360      | Tanks and Temples | Deep Blending     |
| ------- | :---------: | --------: | -----------------: | ----------------- | ----------------- | ----------------- |
| `32k`   |      –      |    32,000 |            160,000 | 0.5 MB, 24.85 dB  | 0.5 MB, 22.47 dB  | 0.5 MB, 28.21 dB  |
| `64k`   |      1      |    64,000 |            320,000 | 1.0 MB, 25.84 dB  | 1.0 MB, 23.29 dB  | 1.0 MB, 28.99 dB  |
| `128k`  |      2      |   128,000 |            640,000 | 1.9 MB, 26.69 dB  | 2.0 MB, 23.92 dB  | 2.0 MB, 29.45 dB  |
| `256k`  |      3      |   256,000 |          1,280,000 | 3.8 MB, 27.36 dB  | 3.8 MB, 24.48 dB  | 3.9 MB, 29.74 dB  |
| `512k`  |      4      |   512,000 |          2,560,000 | 7.5 MB, 27.75 dB  | 7.5 MB, 24.72 dB  | 7.7 MB, 29.76 dB  |
| `1024k` |      5      | 1,024,000 |          3,000,000 | 13.4 MB, 27.94 dB | 13.3 MB, 24.86 dB | 13.5 MB, 29.71 dB |
| `2048k` |      6      | 2,048,000 |          3,000,000 | 23.9 MB, 27.97 dB | 24.0 MB, 24.89 dB | 23.5 MB, 29.81 dB |
| `max`   |      7      | 3,000,000 |          3,000,000 | 33.4 MB, 27.93 dB | 33.8 MB, 24.89 dB | 23.5 MB, 29.71 dB |

Deep Blending is reconstructed with at most 2,048,000 Gaussians, so its `max` has that many.

Synthetic NeRF scenes are small objects and get a quarter of each budget, with a limit of 640,000:

| level  | paper point | Gaussians | reconstructed with | Synthetic NeRF   |
| ------ | :---------: | --------: | -----------------: | ---------------- |
| `8k`   |      –      |     8,000 |             40,000 | 0.1 MB, 29.56 dB |
| `16k`  |      1      |    16,000 |             80,000 | 0.3 MB, 30.83 dB |
| `32k`  |      2      |    32,000 |            160,000 | 0.5 MB, 31.86 dB |
| `64k`  |      3      |    64,000 |            320,000 | 1.0 MB, 32.75 dB |
| `128k` |      4      |   128,000 |            640,000 | 1.9 MB, 33.20 dB |
| `256k` |      5      |   256,000 |            640,000 | 3.8 MB, 33.54 dB |
| `512k` |      6      |   512,000 |            640,000 | 7.3 MB, 33.74 dB |
| `max`  |      7      |   640,000 |            640,000 | 8.5 MB, 33.75 dB |

The paper's tables and curves show points 1 to 7. The lowest level is not in the paper. Both scripts take `--level`
with a name or a point (`--level 3` is `256k`, on Synthetic NeRF `64k`); without it they run the seven paper points,
and `--level '*'` adds the lowest level.

### Download and measure

The plain [install](../../README.md#install) is enough for this.

```bash
python scripts/kiss_gs/eval_published.py --data-root DATA --output OUT --scene Garden --level 256k   # one scene, ~1 min
python scripts/kiss_gs/eval_published.py --data-root DATA --output OUT --dataset DeepBlending       # one dataset, 7 levels
python scripts/kiss_gs/eval_published.py --data-root DATA --output OUT --level '*'                  # all 168 scenes
```

The script downloads each zip, checks it against the sha256 in `scenes.json`, unpacks it and runs `ffsplat eval` on
it. Then it prints your numbers next to the paper's. For the first command:

```text
OUT/results.csv (1 rows); mean over scenes, difference to the paper where it has the stage:
  MipNeRF360       256k ft4000   n=1  PSNR 25.799  SSIM 0.7654  LPIPS 0.2813  3.941 MB  | d PSNR +0.000  SSIM +0.0000  LPIPS +0.0001  size -3.4 kB
max |difference| per scene: psnr 0.0003, ssim 3e-05, lpips 7e-05
```

`OUT/results.csv` has one row per scene and level: your `psnr`, `ssim`, `lpips` and `size_bytes`, the paper's
(`paper_psnr`, ..., from `paper_metrics.csv` in this folder) and the differences (`d_psnr`, ...). The downloads are
in `OUT/assets/`, the unpacked scenes in `OUT/scenes/`. A rerun skips the scenes it has already evaluated. All 168
take about 15 minutes on an RTX 4090.

Expect per scene |ΔPSNR| ≤ 0.003 dB, |ΔSSIM| ≤ 3e-4 and |ΔLPIPS| ≤ 8e-4 to the paper. What is left comes from the
renderer: the paper used gsplat 1.4, this code installs 1.5.3. Sizes are 3.4 kB below the paper's: the scenes carry a
`meta.json` (4.1 kB), the paper counted the older `container_meta.yaml` (7.5 kB).

## Run the full pipeline

`reproduce.py` runs five stages for every scene and level: reconstruct, compact, convert, finetune, eval. Each stage
is one command that you could also type yourself, as the [tutorial](../../docs/tutorial.md) does.

**Install** with the extra `reconstruct`, which adds the packages of gsplat's example trainer (CUDA 12:
`--extra cu12`). A later `uv sync` without it, or `make install`, removes them again.

```bash
uv sync --locked --extra cu13 --extra reconstruct
source .venv/bin/activate
```

**Get gsplat's example trainer.** It is not part of the gsplat package, so you need a clone of gsplat at the commit
of the installed one. Run `reproduce.py` without `--gsplat-examples` and it prints this line with the commit filled
in:

```bash
git clone https://github.com/fraunhoferhhi/gsplat gsplat && git -C gsplat checkout <commit>
```

**Run.** Start with one scene and level, which takes about 10 minutes:

```bash
R="python scripts/kiss_gs/reproduce.py --data-root DATA --output OUT --gsplat-examples gsplat/examples"
$R --scene Garden --level 256k    # one scene and level: MCMC with 1280k, compact, convert, finetune, eval
$R --dataset TanksAndTemples      # one dataset, the seven paper points
$R                                # everything: 21 scenes x 7 levels, 95 MCMC runs
$R --dry-run                      # only write OUT/plan.json, the command lines of all jobs
$R --scene Garden --ft-steps 8000 # fine-tune twice as long as the paper: adds ft8000/ next to ft4000/
$R --scene Garden --mcmc-ply 'MCMC/{dataset}/{scene}/{cap}/point_cloud.ply'    # your own MCMC plys
```

`--dataset`, `--scene` and `--level` are case-insensitive glob patterns and take several values; `--stage` runs a
subset of the five stages. Your own MCMC plys must be INRIA-layout plys in the COLMAP world frame (not normalized),
trained at the train factor below, one per MCMC size (`{cap}`, like `1280k`).

**Look at the result.** After the first command, `OUT` holds:

```text
OUT/results.csv                                your numbers, the paper's and the differences, as above
OUT/MipNeRF360/Garden/mcmc-1280k/              the reconstruction, shared by the levels that start from it
OUT/MipNeRF360/Garden/256k/compact/            point_cloud.ply, the compacted scene
OUT/MipNeRF360/Garden/256k/convert/            scene.sog-xt, encoded without fine-tuning
OUT/MipNeRF360/Garden/256k/ft4000/             scene.sog-xt, fine-tuned: the result
OUT/logs/MipNeRF360/Garden/                    one log per stage
```

`results.csv` has three rows per scene and level, one per stage: `compact`, `convert` and `ft4000`. The paper's
tables report `ft4000`.

### Settings

Each stage runs the `ffsplat` command of its name; `reconstruct` runs `mcmc.py`, which is gsplat's
`examples/simple_trainer.py mcmc`. The settings are the defaults of the commands:

| stage       | settings                                                                                                 |
| ----------- | -------------------------------------------------------------------------------------------------------- |
| reconstruct | 30k steps, not normalized; train factor 4 (Mip-NeRF 360 outdoor), 2 (indoor), 1 (others)                 |
|             | opacity reg. 0.001 on Deep Blending; Synthetic NeRF: random init, white background                       |
| compact     | 10k steps; POP pruning at steps 0 and 5000, GaussianSpa from 200 to 5000, effective-rank loss until 5000 |
| convert     | SOG-XT from the compacted ply, without fine-tuning                                                       |
| finetune    | 4000 steps, batch 8, `--global-step-offset 40000`, from the compacted ply                                |
| eval        | the three results of a level on the test views                                                           |

### Time, memory, disk, resume

Wall clock on one RTX 4090, in seconds:

| stage                   | Garden 256k | Garden 1024k |  Truck 64k |  Lego 16k |
| ----------------------- | ----------: | -----------: | ---------: | --------: |
| reconstruct (MCMC size) | 365 (1280k) |    – (3000k) | 189 (320k) | 302 (80k) |
| compact                 |          78 |          174 |         46 |        57 |
| convert                 |          18 |           53 |         14 |        13 |
| finetune                |         140 |          309 |         97 |        97 |
| eval (3 results)        |          16 |           17 |         13 |        29 |

A 24 GB card is enough: the largest fine-tuning job, Room `max`, peaked at 14.9 GiB. A full run writes about 53 GB
under `--output` and about 9 GB of images outside it, into the Mip-NeRF 360 scene folders and
`$TMPDIR/ffsplat_image_cache/` (`FFSPLAT_IMAGE_CACHE_DIR` moves that cache).

To resume, run the same command again: finished stages are skipped. Run one process per `--output`, because a run deletes
unfinished stage folders, also those another process is working in.

**Changed the code?** Use a new `--output`: finished stages are skipped even if the code behind them changed.
`--mcmc-ply 'OLD_OUT/{dataset}/{scene}/mcmc-{cap}/point_cloud.ply'` reuses the reconstructions of the earlier run.

## The ablation table

The paper's ablation of SOG-XT leaves out one feature at a time, on the compacted Bicycle `256k` scene without
fine-tuning. The rows are the manifest `src/ffsplat/conf/ablation/SOG-XT-loo.yaml`, each one a format YAML in
`src/ffsplat/conf/ablation/templates/`. Without `--manifest` you get another table, which is not in the paper.

```bash
$R --scene Bicycle --level 256k --stage reconstruct compact    # the input, if you have not run it yet
ffsplat ablate-format --input OUT/MipNeRF360/Bicycle/256k/compact/point_cloud.ply --dataset-path DATA/360_v2/bicycle \
    --output OUT/ablation --manifest src/ffsplat/conf/ablation/SOG-XT-loo.yaml
python scripts/loo_csv_to_tex.py --ablation-output OUT/ablation    # OUT/ablation/run_<time>/ablation.csv -> .tex
```

## Where the paper is in the code

By the subsections of the paper's method section. A path without a folder is in the folder of the row above it.

| paper                                                    | code                                                                                                                      |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| 3D Reconstruction                                        | `scripts/kiss_gs/mcmc.py`: gsplat's MCMC example trainer, from the [gsplat fork](https://github.com/fraunhoferhhi/gsplat) |
| Compaction with POPSpa                                   | `src/ffsplat/compaction/` (`ffsplat compact`); the schedule is `CompactTrainer` in `compact.py`                           |
| – Effective Rank Regularization                          | `effective_rank.py`                                                                                                       |
| – First Pruning Stage, Second Pruning                    | `_pop_scores` in `compact.py`; its kernel is `rasterization_importance` in the gsplat fork                                |
| – Optimize-Sparsify Refinement                           | `gaussian_spa.py`                                                                                                         |
| Encoding with SOG-XT                                     | `src/ffsplat/conf/format/SOG-XT.yaml` (`ffsplat convert`): the encoder as a list of operations                            |
| – the operations                                         | `src/ffsplat/models/transformations/`: `mask_ops.py` (padding, active mask), `sort_ops.py` (PLAS), `cluster.py` (k-means) |
|                                                          | `tensor_ops.py` (signed log, quantization, byte planes, UV labels, tiling), `io_ops.py` (WebP, `meta.json`)               |
| Covariance Symmetry and PRAS                             | `src/ffsplat/models/covariance_symmetry_opt.py`, the operation `covariance_symmetry_optimize`                             |
| SOG-XT format                                            | [docs/sog-xt.md](../../docs/sog-xt.md), the reference decoder `scripts/decode_sog_xt_reference.py`                        |
| – in ffsplat                                             | `src/ffsplat/containers/sog_xt.py` reads and writes `meta.json`                                                           |
| Adapting the SOG-XT Format in Encoding-aware Fine-tuning | `src/ffsplat/finetuning/` (`ffsplat finetune`)                                                                            |
| – the paper's settings, the trainer                      | `SogXtFormatConfig`, `SogXtTrainConfig` and `FinetuneTrainer` in `fine_tune.py`                                           |
| – round trip, refreshes, loss weights                    | `SogXtFineTuneAdapter` in `sogxt_finetune.py`                                                                             |
| – the differentiable codec, the losses                   | `src/ffsplat/sogxt/`: `core.py`, `losses.py`                                                                              |
| Evaluation protocol for 3DGS compression                 | `ffsplat eval` (`src/ffsplat/reports/evaluation.py`), see [Evaluation protocol](#evaluation-protocol)                     |
| the ablation table of SOG-XT                             | `ffsplat ablate-format`, see [above](#the-ablation-table)                                                                 |
| the figures with crops of test views                     | `scripts/kiss_gs/view_comparisons.py`: renders the views and writes the LaTeX                                             |

SOG-XT is implemented twice: as the operation list of `SOG-XT.yaml` for `ffsplat convert`, so that it can be ablated,
swept and edited in `ffsplat live`, and as a differentiable torch module, `src/ffsplat/sogxt/`, for fine-tuning. A
change to the format goes into both.

## Why your numbers differ from the paper's

**The published scenes are the paper's numbers.** [Measuring them](#download-and-measure) agrees with the paper to
0.003 dB.

**A re-run trains new scenes, and they come out a little different.** PSNR of our re-runs minus the paper's, in dB:

| scene and level | after compact | after convert | after finetune |
| --------------- | ------------: | ------------: | -------------: |
| Garden 256k     |         +0.29 |         +0.26 |          +0.20 |
| Garden 1024k    |         +0.32 |         +0.31 |          +0.07 |
| Truck 64k       |         +0.06 |         +0.04 |          +0.08 |
| Lego 16k        |         −0.00 |         −0.04 |          +0.07 |

Where the differences come from:

- **Seed noise is about 0.1 dB.** The MCMC reconstruction alone varies that much between seeds (Garden with 1280k:
  26.586, 26.689, 26.664 dB), and a second Lego run moved by about 0.1 dB after fine-tuning. Only the encoding is
  deterministic for a given seed.
- **Compaction differs from the paper's run in three ways**, and that puts Garden 0.2 to 0.3 dB higher. In the
  paper's run, the pruning score got the color (SH) coefficients in the wrong layout, and training read the JPG
  `images_4` that come with Mip-NeRF 360. Here the score is computed correctly and training reads PNGs downscaled from
  the full-size photos. The third is a setting: the learning rate of the positions restarts its schedule here, where
  the paper's run continued the schedule of the reconstruction. After fine-tuning, most of the difference is gone from
  512k up.
- **Fine-tuning leaves the positions almost where they are.** `--global-step-offset 40000` continues the positions'
  learning-rate schedule after the 40,000 steps of reconstruction and compaction, where it has decayed to 1e-20 of its
  start value (0.01^(40000/4000)). The paper ran it this way and the runner keeps it; offset 0 gave +0.02 dB at equal
  bytes on Garden.
- **Sizes:** SOG-XT scenes are 3.4 kB below the paper's, like the published ones, and compacted plys 4.8 % (236
  instead of 248 bytes per primitive).

**Fine-tuning longer than the paper.** The paper fine-tunes for 4,000 steps, and that is the default here. Twice as
long takes twice the time and helps some scenes: in single runs, Garden gained 0.12 dB at 256k and 0.16 dB at 1024k
with files 0.5 % smaller, and Truck at 64k gained nothing (+0.01 dB). `--ft-steps 8000` adds the longer run as
`ft8000` next to `ft4000` and reuses the stages before it; by hand it is `ffsplat finetune --max-steps 8000`.
