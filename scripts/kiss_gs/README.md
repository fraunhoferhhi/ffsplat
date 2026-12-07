# Reproducing KISS-GS

Two scripts for the experiments of the KISS-GS paper (ECCV 2026):

- `eval_published.py` downloads the published scenes and evaluates them. This gives the paper's numbers to within
  0.003 dB: a minute for one scene, about 15 minutes for all of them.
- `reproduce.py` re-runs the whole pipeline: MCMC reconstruction, compaction, SOG-XT encoding, fine-tuning,
  evaluation. Everything takes roughly 28 GPU hours, and the numbers come out close to the paper's, not equal:
  [what to expect](#what-to-expect-from-a-re-run).

Both write a `results.csv` with your numbers next to the paper's (`paper_metrics.csv`) and the differences.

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
| Evaluation protocol for 3DGS compression                 | `ffsplat eval` (`src/ffsplat/reports/evaluation.py`), settings under [Datasets](#datasets)                                |
| the ablation table of SOG-XT                             | `ffsplat ablate-format`, see [below](#the-ablation-table)                                                                 |

SOG-XT is implemented twice: as the operation list of `SOG-XT.yaml` for `ffsplat convert`, so that it can be ablated,
swept and edited in `ffsplat live`, and as a differentiable torch module, `src/ffsplat/sogxt/`, for fine-tuning. A
change to the format goes into both.

## Install

From the repository root (CUDA 12: `--extra cu12`). The extra `reconstruct` adds the packages of gsplat's example
trainer; a later `uv sync` without it, or `make install`, removes them again.

```bash
uv sync --locked --extra cu13 --extra reconstruct
source .venv/bin/activate
```

## Datasets

```
DATA/360_v2/{bicycle,bonsai,counter,flowers,garden,kitchen,room,stump,treehill}   # Mip-NeRF 360
DATA/tandt_db/tandt/{train,truck}                                                  # Tanks and Temples (3DGS version)
DATA/tandt_db/db/{drjohnson,playroom}                                              # Deep Blending (3DGS version)
DATA/nerf_synthetic/{chair,drums,ficus,hotdog,lego,materials,mic,ship}             # Synthetic NeRF
```

Mip-NeRF 360: both archives from <https://jonbarron.info/mipnerf360/> (`flowers` and `treehill` are in the second one,
`360_extra_scenes.zip`). Tanks and Temples and Deep Blending: `tandt_db.zip` from
<https://github.com/graphdeco-inria/gaussian-splatting>. Synthetic NeRF: `nerf_synthetic` from the NeRF authors
(<https://github.com/bmild/nerf>). The Mip-NeRF 360 scene folders must be writable: the first run writes
`images_2_png/` or `images_4_png/` next to `images/`.

Evaluation follows the paper: every 8th image is a test view, images with a longest side above 1600 px are downscaled
to 1600 px (that is Mip-NeRF 360 only), Synthetic NeRF uses its test split on white. LPIPS is VGG on [0, 1] inputs.

## Levels

A level is named by its primitive budget: `64k`, `128k` and so on up to `2048k`, then `max`, the reconstruction without
pruning (3000k primitives, Deep Blending 2048k). These are the paper's points 1 to 7, and `--level` takes either:
`--level 3` is `256k`. Synthetic NeRF has a quarter of each budget, `16k` to `512k`, and its `max` is 640k. Each level
is compacted from an MCMC reconstruction with 5 × its budget, at most the `max` count.

Without `--level` both scripts run the seven paper points. `--level '*'` adds a half-size level that is not in the
paper, `32k` (Synthetic NeRF `8k`).

## Check the published scenes

```bash
python scripts/kiss_gs/eval_published.py --data-root DATA --out OUT --scene Garden --level 256k   # one scene, ~1 min
python scripts/kiss_gs/eval_published.py --data-root DATA --out OUT --dataset DeepBlending       # one dataset, 7 levels
python scripts/kiss_gs/eval_published.py --data-root DATA --out OUT --level '*'                  # all 168 scenes
```

The scenes are the release assets of <https://github.com/fraunhoferhhi/KISS-GS> (tag `scenes-eccv2026`), one zip per
scene and level. All 168 are a 1.28 GB download and take about 15 minutes on an RTX 4090. A rerun skips the scenes it
has already evaluated.

Expect per scene |ΔPSNR| ≤ 0.003 dB, |ΔSSIM| ≤ 3e-4 and |ΔLPIPS| ≤ 8e-4 to the paper; the script prints the largest
differences. What is left comes from gsplat 1.5.3, where the paper had 1.4. Sizes are 3.4 kB below the paper's: the
scenes carry a `meta.json` (4.1 kB), the paper counted the older `container_meta.yaml` (7.5 kB).

## Re-run the pipeline

The reconstruction uses gsplat's example trainer, which is not part of the gsplat package. Clone gsplat at the commit
of the installed one: run `reproduce.py` without `--gsplat-examples` and it prints the first line below with that
commit.

```bash
git clone https://github.com/fraunhoferhhi/gsplat gsplat && git -C gsplat checkout <commit>

R="python scripts/kiss_gs/reproduce.py --data-root DATA --out OUT --gsplat-examples gsplat/examples"
$R --scene Garden --level 256k    # one scene and level: MCMC with 1280k, compact, convert, finetune, eval
$R --dataset TanksAndTemples      # one dataset, the seven paper points
$R                                # everything: 21 scenes x 7 levels, 95 MCMC runs
$R --dry-run                      # only write OUT/plan.json, the command lines of all jobs
$R --scene Garden --mcmc-ply 'MCMC/{dataset}/{scene}/{cap}/point_cloud.ply'    # your own MCMC plys
```

`--dataset`, `--scene` and `--level` are case-insensitive glob patterns and take several values; `--stages` runs a
subset of the five stages. Your own MCMC plys must be INRIA-layout plys in the COLMAP world frame (not normalized),
trained at the train factor below, one per MCMC size (`{cap}`, like `1280k`).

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
under `--out` and about 9 GB of images outside it, into the Mip-NeRF 360 scene folders and
`$TMPDIR/ffsplat_image_cache/` (`FFSPLAT_IMAGE_CACHE_DIR` moves that cache).

To resume, run the same command again: finished stages are skipped. Run one process per `--out`, because a run deletes
unfinished stage folders, also those another process is working in. The numbers are in `OUT/results.csv`, the scenes
in `OUT/<Dataset>/<Scene>/<level>/{compact,convert,ft4000}/`, the logs in `OUT/logs/`.

**Changed the code?** Use a new `--out`: finished stages are skipped even if the code behind them changed.
`--mcmc-ply 'OLD_OUT/{dataset}/{scene}/mcmc-{cap}/point_cloud.ply'` reuses the reconstructions of the earlier run.

### The ablation table

The paper's ablation of SOG-XT leaves out one feature at a time, on the compacted Bicycle `256k` scene without
fine-tuning. The rows are the manifest `src/ffsplat/conf/ablation/SOG-XT-loo.yaml`, each one a format YAML in
`src/ffsplat/conf/ablation/templates/`. Without `--manifest` you get another table, which is not in the paper.

```bash
$R --scene Bicycle --level 256k --stages reconstruct compact    # the input, if you have not run it yet
ffsplat ablate-format --input OUT/MipNeRF360/Bicycle/256k/compact/point_cloud.ply --dataset-path DATA/360_v2/bicycle \
    --output OUT/ablation --manifest src/ffsplat/conf/ablation/SOG-XT-loo.yaml
python scripts/loo_csv_to_tex.py --ablation-output OUT/ablation    # OUT/ablation/run_<time>/ablation.csv -> .tex
```

## What to expect from a re-run

The published scenes are the paper's numbers. A re-run trains new scenes: it differs by seed noise, and on Garden it
comes out above the paper. PSNR of our re-runs minus the paper's, in dB:

| scene and level | after compact | after convert | after finetune |
| --------------- | ------------: | ------------: | -------------: |
| Garden 256k     |         +0.29 |         +0.26 |          +0.20 |
| Garden 1024k    |         +0.32 |         +0.31 |          +0.07 |
| Truck 64k       |         +0.06 |         +0.04 |          +0.08 |
| Lego 16k        |         −0.00 |         −0.04 |          +0.07 |

- **Seed noise is about 0.1 dB.** The MCMC reconstruction alone varies that much between seeds (Garden with 1280k:
  26.586, 26.689, 26.664 dB), and a second Lego run moved by about 0.1 dB after fine-tuning. Only the encoding is
  deterministic for a given seed.
- **Garden comes out 0.2 to 0.3 dB higher**, because of three fixes in compaction since the paper: the POP score read
  the SH coefficients wrongly, training read the JPG `images_4` instead of PNGs, and the means learning rate continued
  the MCMC schedule instead of restarting. After fine-tuning, most of the difference is gone from 512k up.
- **`--global-step-offset 40000` freezes the means in fine-tuning.** The means learning rate decays by 0.01 over the
  run and starts as if 40000 steps were already done: at 0.01^(40000/4000) = 1e-20 of its initial value. The paper ran
  it this way and the runner keeps it; offset 0 gave +0.02 dB at equal bytes on Garden.

Sizes: SOG-XT scenes are 3.4 kB below the paper's, like the published ones, and compacted plys 4.8 % (236 instead of
248 bytes per primitive).
