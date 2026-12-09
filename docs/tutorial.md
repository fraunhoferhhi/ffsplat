# Tutorial: compress your own scene

This page turns a set of photos into a small KISS-GS scene: one `.sog-xt` file that you can measure, look at in a
browser and send to someone. You don't need to have read the paper.

We go through it with a real example, the _Truck_ scene of Tanks and Temples: 251 photos of a truck parked on a
street, each 979 x 546 px. At the end the truck is a file of 1 MB. On an RTX 4090 all of it takes about 7 minutes.
The last two sections say what to change for another size and for your own photos.

![A photo of the Truck scene next to a render of the 1 MB scene from the same viewpoint](images/tutorial_truck.jpg)

_Left: one of the photos, which no step trained on. Right: the 1 MB scene, rendered from the same viewpoint. Photo:
[Tanks and Temples](https://www.tanksandtemples.org/) (Knapitsch et al., 2017), CC BY 4.0._

## The idea

A 3D Gaussian Splatting (3DGS) scene is a cloud of small, semi-transparent, colored blobs, the Gaussians. Training
moves and reshapes them until pictures rendered from the cloud match your photos.

A trained scene is usually stored as a `.ply` file. It holds 59 numbers for every Gaussian: 3 for the position, 3 for
the size, 4 for the rotation, 1 for the opacity, 3 for the color and 45 for how the color changes with the viewing
direction. Each number is a 4-byte float, which makes 236 bytes per Gaussian. A scene with a million Gaussians is
236 MB.

Two things make a scene small:

- **Fewer Gaussians.** You pick a _budget_, the number of Gaussians to keep. Here it is 64,000.
- **Fewer bytes per Gaussian.** The SOG-XT format of KISS-GS stores a Gaussian in about 16 bytes instead of 236.

To tell what each step costs in quality, every 8th photo (sorted by name) is held out as a _test view_: 32 of the 251
Truck photos. No step trains on them. After each step, the scene is rendered from their viewpoints and compared with
them. The usual measure is PSNR, in dB: higher means closer to the photo.

This is what the steps below do to the truck:

| step           | what happens                               | Gaussians | file size |     PSNR |  time |
| -------------- | ------------------------------------------ | --------: | --------: | -------: | ----: |
| 1. Reconstruct | photos become a scene                      |   320,000 |   75.5 MB | 25.45 dB | 3 min |
| 2. Compact     | only the most useful Gaussians stay        |    64,000 |   15.1 MB | 24.97 dB |  56 s |
| 3. Encode      | the `.ply` becomes a SOG-XT file           |    64,000 |   1.05 MB | 24.49 dB |  12 s |
| 4. Fine-tune   | the Gaussians adapt to the format          |    64,000 |   1.02 MB | 24.86 dB | 106 s |
| 5. Evaluate    | all four results, measured in one table    |           |           |          |  67 s |
| 6. Look        | fly through it, or send it as an HTML file |           |           |          |       |

So the truck goes from 75.5 MB to 1 MB and loses 0.6 dB on the way. Your numbers will differ a little from ours in
the second decimal, because training on the GPU does not give the same result twice.

## Set up

You need a CUDA GPU and three things.

**ffsplat**, installed as in the [README](../README.md#install), with `--extra reconstruct` added to the `uv sync`
line. The extra brings what step 1 needs.

```bash
uv sync --locked --extra cu13 --extra reconstruct    # CUDA 12: --extra cu12
source .venv/bin/activate
```

**gsplat's example trainer** for step 1. It is not part of the gsplat package, so you need a checkout of gsplat at
the commit that is installed. This prints the line that gets it:

```bash
python scripts/kiss_gs/mcmc.py
```

```text
gsplat's example trainer is not in the gsplat package. Check out the installed commit and pass its
examples dir:
  git clone https://github.com/fraunhoferhhi/gsplat gsplat && git -C gsplat checkout 8d12b87d...
```

Run the `git clone` line it prints.

**The photos.** Truck is in the archive of Tanks and Temples and Deep Blending scenes that the 3DGS authors provide
(650 MB):

```bash
curl -fLO https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip
unzip -q tandt_db.zip -d tandt_db
```

`tandt_db/tandt/truck` now has the photos in `images/` and, in `sparse/`, where each photo was taken from. The second
part is what [COLMAP](https://colmap.github.io/) computes from the photos; for this scene it is already done.

All commands below run from the ffsplat folder and write to `work/`.

## 1. Reconstruct

First the photos become a 3DGS scene. We train it with five times as many Gaussians as the budget, 320,000, because
the next step works best when it can choose which ones to keep.

```bash
python scripts/kiss_gs/mcmc.py --gsplat-examples gsplat/examples mcmc \
    --data-dir tandt_db/tandt/truck --data-factor 1 --result-dir work/mcmc --strategy.cap-max 320000 \
    --no-normalize-world-space --save-ply --ply-steps 30000 --eval-steps -1 --disable-viewer --disable-video
```

This runs 30,000 training steps of [3DGS-MCMC](https://arxiv.org/abs/2404.09591), a 3DGS trainer that grows the scene
to exactly the number of Gaussians given with `--strategy.cap-max`. The progress bar shows the step, and the run takes
3 minutes. The other options, in short: `--data-factor 1` trains on the photos at full size,
`--no-normalize-world-space` keeps the scene in COLMAP's coordinates, which the later steps rely on, and the rest
switches off extras of the trainer that we don't need.

**You now have** `work/mcmc/ply/point_cloud_29999.ply`: 320,000 Gaussians, 75.5 MB. Have a look at it:

```bash
ffsplat view --input work/mcmc/ply/point_cloud_29999.ply
```

It prints an address, `http://localhost:8080`: open it in your browser, drag to turn the scene and scroll to zoom.
Stop the viewer with Ctrl+C.

## 2. Compact to the budget

Now 256,000 of the 320,000 Gaussians have to go. Which ones? Compaction ranks them by how much each contributes to
the training photos, removes the least useful ones, and keeps training so the rest fill the gaps.

```bash
ffsplat compact --input work/mcmc/ply/point_cloud_29999.ply --dataset-path tandt_db/tandt/truck \
    --train-data-factor 1 --output work/compact --budget 64000
```

It trains for 10,000 more steps and removes Gaussians twice, which you can follow in what it prints:

```text
Model initialized. Number of GS: 320000
Raw PSNR: 25.452, SSIM: 0.8739, LPIPS: 0.1685 Time: 0.007s/image Number of GS: 320000
320000 Gaussians before pruning
Running second pruning stage
128000 Gaussians before pruning
Raw PSNR: 24.974, SSIM: 0.8415, LPIPS: 0.2397 Time: 0.001s/image Number of GS: 64000
```

(These are the lines that matter, between progress bars.) First it goes from 320,000 to 128,000. Then, while training
goes on, it pushes the opacities of the least useful Gaussians to zero, so that the second removal, down to 64,000,
costs little. The `Raw PSNR` lines are measured on the test views: 25.45 dB before, 24.97 dB after. A fifth of the
Gaussians is left, and the scene lost 0.48 dB.

**You now have** `work/compact/ply/point_cloud_10000.ply`: 64,000 Gaussians, 15.1 MB. It is an ordinary 3DGS `.ply`,
and `ffsplat view` shows it like the one before. The step takes 56 s.

## 3. Encode as SOG-XT

The file is still 236 bytes per Gaussian. SOG-XT brings that down:

```bash
ffsplat convert --input work/compact/ply/point_cloud_10000.ply --output-format SOG-XT \
    --output work/converted.sog-xt
```

```text
Successfully converted work/compact/ply/point_cloud_10000.ply to work/converted.sog-xt (1.05 MB)
```

15.1 MB became 1.05 MB, in 12 s (the first conversion on a machine can take a minute). A `.sog-xt` file is a ZIP
file, so you can look inside:

```bash
unzip -l work/converted.sog-xt
```

```text
  Length      Date    Time    Name
---------  ---------- -----   ----
      168  1980-01-01 00:00   active_mask.webp
   127610  1980-01-01 00:00   f_dc.webp
   162998  1980-01-01 00:00   f_rest_centroids.webp
    99202  1980-01-01 00:00   f_rest_labels.webp
   169204  1980-01-01 00:00   means_bytes_0.webp
    94600  1980-01-01 00:00   means_bytes_1.webp
     4265  1980-01-01 00:00   meta.json
    55484  1980-01-01 00:00   opacities.webp
   187552  1980-01-01 00:00   quaternions.webp
   146228  1980-01-01 00:00   scales.webp
---------                     -------
  1047311                     10 files
```

Nine images and a small `meta.json`. Most of the images are a grid of 256 x 256 pixels, and each pixel belongs to one
Gaussian: its position is in `means_bytes_0.webp` and `means_bytes_1.webp`, its base color in `f_dc.webp`, its size in
`scales.webp`, and so on. (The grid has 65,536 pixels for 64,000 Gaussians; `active_mask.webp` marks the unused ones.)
Three things make this small:

- **Sorting.** The Gaussians are arranged on the grid so that neighbors are similar. An image of similar neighbors
  compresses well.
- **Quantization.** Every value is rounded to 8 or 16 bits, where the `.ply` had 32.
- **A codebook** for the 45 numbers of the view-dependent color: similar Gaussians share one entry of
  `f_rest_centroids.webp`, and `f_rest_labels.webp` only says which.

The images are then saved as lossless WebP. Unzip the file and open them in an image viewer to see the sorting at
work. Three of the truck's images:

![Three images of the Truck scene file: positions, base colors and sizes](images/tutorial_planes.png)

_Left to right: `means_bytes_1.webp` (the coarse part of the positions), `f_dc.webp` (base colors) and `scales.webp`
(sizes). The plain blobs are the unused pixels._

Rounding the values costs quality: step 5 will show 0.49 dB less than for the `.ply`. The scene was trained without
knowing how it would be stored. That is what the next step repairs.

## 4. Fine-tune for the format

Fine-tuning trains the scene for 4,000 more steps, but with the storage in the loop: every step sends the Gaussians
through the SOG-XT encoding and decoding before it renders them and compares the picture with the photo. The Gaussians
learn to look right after the rounding.

```bash
ffsplat finetune --input work/compact/ply/point_cloud_10000.ply --dataset-path tandt_db/tandt/truck \
    --train-data-factor 1 --output work/ft
```

It starts from the compacted `.ply` of step 2, not from the file of step 3, and does the encoding itself. It measures
the test views before the first and after the last step:

```text
Raw PSNR: 24.974, SSIM: 0.8415, LPIPS: 0.2397 Time: 0.002s/image Number of GS: 64000
SOG-XT PSNR: 24.538, SSIM: 0.8291, LPIPS: 0.2500 Proxy(PNG): 1.26 MB @ 0.015s
...
Raw PSNR: 24.663, SSIM: 0.8319, LPIPS: 0.2485 Time: 0.001s/image Number of GS: 64000
SOG-XT PSNR: 24.864, SSIM: 0.8357, LPIPS: 0.2463 Final(webp): 1.02 MB @ 0.418s
```

`Raw` is the scene as plain numbers, `SOG-XT` the same scene encoded and decoded again. Before fine-tuning the encoded
scene is 0.44 dB behind the raw one. Afterwards it is 0.20 dB ahead: the Gaussians now look better after the rounding
than without it. (The fine-tuning encodes the scene on its own, so its starting value is not exactly that of step
3's file.)

**You now have** `work/ft/scene.sog-xt`: 64,000 Gaussians, 1.02 MB, 16 bytes per Gaussian. It is a little smaller
than the file of step 3 and 0.38 dB closer to the photos. `work/ft/finetune_summary.html` shows before and after side
by side. The step takes 106 s.

## 5. Evaluate

Each step printed its own numbers. To measure all four files in the same way and see them in one table:

```bash
ffsplat eval --dataset-path tandt_db/tandt/truck --input work/mcmc/ply/point_cloud_29999.ply \
    --input work/compact/ply/point_cloud_10000.ply --input work/converted.sog-xt --input work/ft/scene.sog-xt \
    --report-html work/reports
```

```text
 No.  Status    Format             Size (MB)      Ratio     ↑ PSNR      ΔPSNR     ↑ SSIM      ΔSSIM    ↓ LPIPS     ΔLPIPS
----  --------  -----------------  ---------  ---------  ---------  ---------  ---------  ---------  ---------  ---------
BASE  BASE      point_cloud_29999     75.521     1.00:1    25.4516          -     0.8739          -     0.1685          -
 1/3  ✓ ok      point_cloud_10000     15.105     5.00:1    24.9744    -0.4772     0.8415    -0.0324     0.2397     0.0712
 2/3  ✓ ok      converted              1.047    72.11:1    24.4867    -0.9649     0.8290    -0.0449     0.2500     0.0815
 3/3  ✓ ok      scene                  1.021    73.98:1    24.8638    -0.5878     0.8357    -0.0382     0.2463     0.0777
```

(Three timing columns on the right are left out here.) The first input is the reference, and the other rows show the
difference to it. `Ratio` is how many times smaller
the file is. Next to PSNR there are two more measures: SSIM compares structure (up to 1, higher is better), LPIPS
estimates the difference a person perceives (lower is better).

Numbers only say so much. The command also wrote a report, `work/reports/eval_<time>_<id>/index.html`, with the
renders of every test view next to the photo. Open it in a browser and flip between the four versions.

## 6. Look at it and pass it on

```bash
ffsplat view --input work/ft/scene.sog-xt
ffsplat html --input work/ft/scene.sog-xt --dataset-path tandt_db/tandt/truck --output truck.html --bundled
```

The first command is the viewer you know from step 1. The second writes `truck.html` (1.6 MB), the scene and a web
viewer in one file. Double-click it, or send it to someone: it opens in a browser, with nothing to install. With
`--dataset-path` the page starts upright at one of the photos' viewpoints and plays a camera tour along them. To put
a scene on a web site instead, see [HTML_VIEWER.md](../HTML_VIEWER.md).

## Another size

The budget sets the size: a fine-tuned SOG-XT scene takes about 12 to 16 bytes per Gaussian. The paper's levels on
two scenes, after fine-tuning:

| budget             | Garden size | Garden PSNR | Truck size | Truck PSNR |
| ------------------ | ----------: | ----------: | ---------: | ---------: |
| 64k                |      1.0 MB |       23.98 |     1.0 MB |      24.78 |
| 256k               |      3.9 MB |       25.80 |     3.8 MB |      26.12 |
| 1024k              |     14.0 MB |       26.81 |    13.4 MB |      26.52 |
| 3000k (no pruning) |     34.9 MB |       26.83 |    33.6 MB |      26.52 |

Doubling the budget roughly doubles the size, and the quality gain gets smaller towards the top. For another budget,
change two numbers:

- step 1: `--strategy.cap-max` is five times the budget, at most 3,000,000
- step 2: `--budget`

For 256,000 Gaussians that is `--strategy.cap-max 1280000` and `--budget 256000`. Larger scenes take longer:
reconstruction about 6 minutes for 1.28 million Gaussians, compaction about 3 minutes and fine-tuning about 5 minutes
for 1 million.

## Your own photos

Replace `tandt_db/tandt/truck` by your own scene folder in every command. Four things to know:

**The folder is a COLMAP reconstruction** with undistorted pinhole cameras: run [COLMAP](https://colmap.github.io/)
on your photos, then its `image_undistorter`, and use the folder it writes. Like Truck, it has the photos in `images/`
and the cameras in `sparse/`.

**Large photos need a downscale factor.** Training works on images of roughly 1000 to 1600 px on the long side. For
larger ones, pass a factor to every training step (`--data-factor` in step 1, `--train-data-factor` in steps 2 and
4); the paper uses 4 for photos of about 5000 x 3300 px. For a factor of 4, put quarter-size copies of the photos
into `images_4/` in your scene folder before step 1. If they are JPEGs, step 1 writes PNGs to `images_4_png/`, so the
folder has to be writable. Evaluation ignores the factor: it uses a long side of 1600 px, or less if your photos are
smaller.

**Few photos?** Every 8th photo is held out as a test view, so an eighth of your photos never reaches the scene.
`--test-every N` in steps 1, 2 and 4 holds out every Nth photo instead: with `--test-every 30`, a set of 60 photos
keeps 2 for testing instead of 8. The numbers that steps 2 and 4 print are then measured on those test views.
`ffsplat eval` has no such option and always measures every 8th photo, so with another N it also measures photos the
scene was trained on, and its numbers come out too good.

**Already have a trained scene?** Skip step 1. Any INRIA-style 3DGS `.ply` with SH degree 3 in COLMAP's coordinates
(not normalized) works as the input of step 2.

## Where next

[scripts/kiss_gs/README.md](../scripts/kiss_gs/README.md) runs all of the above for many scenes and levels, with
resume. [integrating.md](integrating.md) is for SOG-XT in your own code, and [usage.md](usage.md) lists what else the
`ffsplat` command can do.
