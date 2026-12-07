# Using KISS-GS in your project

You want parts of KISS-GS in your own 3DGS code: read or write SOG-XT scenes, fine-tune for the format, or compact a
scene. Each case has a short example below. To compress a scene from the command line, see the [tutorial](tutorial.md).

The SOG-XT format is the stable part: the published KISS-GS scenes use it, and [sog-xt.md](sog-xt.md) specifies it
without the code. The Python API is research code. It is tested, but names and signatures can change, so pin a commit.

## The pieces

| piece             | where                                                                        | what it is                                                        |
| ----------------- | ---------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| SOG-XT format     | [sog-xt.md](sog-xt.md)                                                       | nine lossless WebP images and a `meta.json`, in a ZIP or a folder |
| reference decoder | [scripts/decode_sog_xt_reference.py](../scripts/decode_sog_xt_reference.py)  | the whole decoding in one file, numpy and Pillow only             |
| web viewer        | `html_viewer_gpu/` ([HTML_VIEWER.md](../HTML_VIEWER.md))                     | TypeScript, WebGPU and WebGL2                                     |
| scene I/O         | `ffsplat.coding.scene_decoder`, `ffsplat.coding.scene_encoder`               | any supported format to `Gaussians` and back                      |
| encoder           | `src/ffsplat/conf/format/SOG-XT.yaml`, `src/ffsplat/models/transformations/` | SOG-XT as a list of operations, and the operations                |
| fine-tuning       | `src/ffsplat/finetuning/`, `src/ffsplat/sogxt/`                              | a differentiable SOG-XT encode and decode, and its losses         |
| compaction        | `src/ffsplat/compaction/`                                                    | POP pruning, GaussianSpa sparsification, effective-rank loss      |

In Python, a scene is a `Gaussians` object. Its five fields keep their tensors in `.data`: `means` [N, 3],
`quaternions` [N, 4], `scales` [N, 3] (after `exp`), `opacities` [N, 1] (after `sigmoid`) and `sh` [N, 16, 3] (degree 3,
DC first).

## Load SOG-XT files

Without ffsplat, start from the reference decoder. It turns a scene folder (unzip a `.sog-xt` first) into a ply that
any 3DGS renderer reads:

```bash
python scripts/decode_sog_xt_reference.py --input tests/data/SyntheticNeRF-Chair-8k --output chair.ply
```

Writing your own reader from [sog-xt.md](sog-xt.md)? Check `"format": "sog-xt"` and `"version": 1` in `meta.json`
first: PlayCanvas SOG has other `version` values and no `format`.

With ffsplat, one call decodes a scene to torch tensors, on the GPU if there is one:

```python
from ffsplat.coding.scene_decoder import decode_gaussians

g = decode_gaussians("tests/data/SyntheticNeRF-Chair-8k")
print(g)  # means [N, 3], quaternions [N, 4], scales [N, 3], opacities [N, 1], sh [N, 16, 3]
```

In the browser, `ffsplat html` writes a page with our viewer: [HTML_VIEWER.md](../HTML_VIEWER.md).

## Write SOG-XT from your training code

Build a `Gaussians` object from your parameters, as activated values, and encode it. For a gsplat-style parameter dict:

```python
from pathlib import Path

import torch

from ffsplat.coding.scene_encoder import encode_gaussians_to_path
from ffsplat.models.gaussians import Gaussians


def save_sog_xt(splats: dict[str, torch.Tensor], path: Path) -> None:
    """splats: gsplat-style parameters (log scales, logit opacities, sh0 [N, 1, 3], shN [N, 15, 3]) on the GPU."""
    gaussians = Gaussians.from_tensor_components(
        means=splats["means"],
        quaternions=splats["quats"],
        scales=torch.exp(splats["scales"]),
        opacities=torch.sigmoid(splats["opacities"]),
        sh=torch.cat([splats["sh0"], splats["shN"]], dim=1),
    )
    encode_gaussians_to_path(gaussians, destination=path, output_format="SOG-XT")
```

The scene needs SH degree 3, and encoding needs a CUDA GPU for the sorting and the k-means. `ffsplat convert` of 256k
Gaussians takes about 18 s on an RTX 4090, start-up included. The same scene gives the same bytes. If your trainer
saves a ply, you need no Python: `ffsplat convert --input point_cloud.ply --output-format SOG-XT --output scene.sog-xt`.
For a writer of your own, [sog-xt.md](sog-xt.md#what-an-encoder-may-choose) lists what is fixed and what you may choose.

## Fine-tuning or compaction in your trainer

The simplest way is not to integrate at all: export a ply and run `ffsplat compact` and `ffsplat finetune` on it, as in
the [tutorial](tutorial.md). They need only the ply and its COLMAP or Blender dataset.

### Encoding-aware fine-tuning

In your own loop, render the SOG-XT round trip of your Gaussians instead of the Gaussians themselves, and add the
format's auxiliary losses. `SogXtFineTuneAdapter` does both with the paper's settings. Below, `gaussians` is your scene
as a `Gaussians` object; `render` and `my_photometric_loss` are yours:

```python
import torch

from ffsplat.finetuning.fine_tune import FinetuneConfig
from ffsplat.finetuning.sogxt_finetune import SogXtFineTuneAdapter
from ffsplat.training.splats import TrainableSplats

cfg = FinetuneConfig(input="", dataset_path="", output="out/ft", max_steps=4000)  # SOG-XT settings of the paper
cfg.sog_xt_train.covsym_steps = [int(f * cfg.max_steps) for f in cfg.sog_xt_train.covsym_step_fracs]  # PRAS re-runs
sog = SogXtFineTuneAdapter(cfg=cfg)
splats = TrainableSplats.from_gaussians(gaussians, device="cuda")  # parameters as gsplat keeps them
optimizer = torch.optim.Adam(splats.parameters(), lr=1e-3)  # your optimizer
sog.refresh_if_due(step=0, splats=splats)  # sort into the grid, build the SH codebook and the value ranges
for step in range(cfg.max_steps):
    decoded, images = sog.roundtrip_with_images(splats.as_gaussians())  # differentiable SOG-XT encode + decode
    loss = my_photometric_loss(render(decoded), step)  # your renderer and loss
    loss = loss + sog.compute_aux_losses(images=images, step=step, max_steps=cfg.max_steps).total
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    sog.refresh_if_due(step=step + 1, splats=splats)
path, size, *_ = sog.write_final_container(sog.encode_storage(splats.as_gaussians()), step=cfg.max_steps)
```

The result is `out/ft/scene.sog-xt`. `FinetuneTrainer` in `src/ffsplat/finetuning/fine_tune.py` is the full version,
with per-parameter learning rates and batches of 8 images.

### Compaction

Three parts you can take one by one: the effective-rank loss, POP pruning and GaussianSpa's opacity sparsification.
`CompactTrainer` in `src/ffsplat/compaction/compact.py` runs the paper's schedule of 10,000 steps: prune at steps 0 and
5000, GaussianSpa from step 200 to 5000, effective-rank loss until 5000. The first two parts, with `splats` a
`TrainableSplats` as above, `optimizers` a dict with one optimizer per parameter (`splats.PARAM_KEYS`) and
`train_cameras` your world-to-camera matrices and intrinsics:

```python
from gsplat.rendering import rasterization_importance  # in ffsplat's gsplat fork

from ffsplat.compaction.effective_rank import effective_rank_regularization
from ffsplat.training.splats import prune_trainable_splats_and_optimizers

loss = loss + effective_rank_regularization(splats.scales_phys())  # pure torch, pushes Gaussians to flat disks

# means, quats, scales, opacities and colors, activated, in the argument order of gsplat's rasterization()
scene = (splats.means, splats.quats, splats.scales_phys(), splats.opacities_phys(), splats.sh())
scores = sum(  # POP importance, summed over the training views
    rasterization_importance(*scene, viewmats=view[None], Ks=K[None], width=W, height=H, sh_degree=3)[0].squeeze(0)
    for view, K in train_cameras
)
prune_trainable_splats_and_optimizers(splats, optimizers, scores, prune_ratio=0.5)  # drops Adam state rows too
```

Upstream gsplat has no `rasterization_importance`: the kernel is in the
[fork](https://github.com/fraunhoferhhi/gsplat) that ffsplat installs. For the sparsification, create a `GaussianSpa`
(`src/ffsplat/compaction/gaussian_spa.py`) at the start step; on every 50th step until the second pruning, add
`add_spa_loss(loss)` to the loss and call `update()` after the backward pass.

## Scene I/O in Python

Decode any supported scene, encode it in memory and write files only where you need them:

```python
from pathlib import Path

from ffsplat.coding.scene_decoder import decode_gaussians
from ffsplat.coding.scene_encoder import encode_gaussians_to_memory
from ffsplat.containers import write_container
from ffsplat.reports import write_html_report

gaussians = decode_gaussians(Path("point_cloud.ply"))
encoded = encode_gaussians_to_memory(gaussians, output_format="SOG-XT", report="full")
print(encoded.container.list(), encoded.container.total_size_bytes())  # every file is in memory

write_container(encoded.container, Path("scene.sog-xt"), output_format="SOG-XT")
write_html_report(report=encoded.report, destination=Path("reports"))
```

`decode_gaussians` infers the format from the path: a 3DGS `.ply`, a SOG-XT folder or archive, or ffsplat's
[YAML container](../CONTAINER_FORMAT.md). `output_format` takes any format name of `ffsplat convert`. `report="full"`
records timings, file sizes and the operations of the pipeline for the HTML report.

## License

BSD 3-Clause Clear; some files keep the license of the project they come from. See the
[README](../README.md#license).
