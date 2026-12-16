# Using ffsplat

The map: which commands there are, what goes in and what comes out, and what to know about the install. The
[README](../README.md) has the quick start, and `ffsplat <command> --help` lists the options.

## Commands

| command           | what it does                                                          |
| ----------------- | --------------------------------------------------------------------- |
| `compact`         | Prune a trained scene to a primitive budget.                          |
| `convert`         | Convert a scene from one format to another.                           |
| `finetune`        | Fine-tune a scene into SOG-XT against its training images.            |
| `eval`            | Render the test views of a dataset and report quality and size.       |
| `view`            | Interactive viewer for a scene in any readable format.                |
| `html`            | Write a web viewer (WebGPU and WebGL2) for a SOG-XT scene.            |
| `live`            | Browser UI: change the parameters of a format, re-encode and compare. |
| `compare`         | Encode one scene with several formats and evaluate each.              |
| `sweep`           | Encode one scene over several values of an operation parameter.       |
| `ablate-format`   | Ablation ladder or leave-one-out of a format.                         |
| `ablate-codebook` | Lower the codebook size of one attribute at a time.                   |
| `analyze`         | Swap single attributes for their encoded versions.                    |

This is the list `ffsplat` prints. `compact` to `html` are the pipeline in its order: they take a trained scene to a
small file you can measure and look at. The [tutorial](tutorial.md) runs them step by step, and
[HTML_VIEWER.md](../HTML_VIEWER.md) describes the page that `html` writes.

The rest are for working on a format. Start with `live`: change a parameter in the browser, re-encode, look. `compare`
and `sweep` do that for several formats or several values of a parameter and measure each result. `ablate-format`
shows what each part of a format buys, by building it up step by step or leaving out one part at a time; it makes
[the paper's ablation table](../scripts/kiss_gs/README.md#the-ablation-table).

`analyze` shows which attribute costs the quality: it evaluates the original scene with one attribute at a time
replaced by its encoded version. For that the decoded Gaussians have to come back in the order of the input, which
its default format `SOG-codebook-align` does. That format keeps a square number of Gaussians: of 64,000 it keeps the
63,504 most opaque ones (252 x 252), and `analyze` measures everything on those and says how many it left out.

## Formats, inputs and reports

A format is a YAML file that lists the operations of an encoding. `--output-format` takes the name of a bundled one
(the files in `src/ffsplat/conf/format/` without `.yaml`, for example `SOG-XT`, `3DGS-INRIA.ply` or `SOG-web-png`) or
the path to [your own YAML](../CONTAINER_FORMAT.md#writing-your-own-format).
[CONTAINER_FORMAT.md](../CONTAINER_FORMAT.md#bundled-formats) describes the bundled ones. The SOG
formats need SH degree 3; plys of degree 0 to 2 are read, written and evaluated as plys.

Inputs are recognized by what they are: a `.ply` is read as an INRIA ply, a ZIP or a folder with a `meta.json` as
SOG-XT, a folder with a `container_meta.yaml` as ffsplat's YAML container. `--input-format` says it explicitly. SOG-XT is written as one ZIP, or with
`--folder` as a folder.

Everything that measures quality takes `--dataset-path`: the COLMAP or Blender folder the scene was trained on. Its
test views are rendered and compared to the photos, which gives PSNR, SSIM, LPIPS and size. In a COLMAP folder every
8th photo is a test view; if you trained with another `--test-every`, pass the same value here. Add
`--report-html DIR` to `convert`, `eval`, `compare` or `sweep` for a report to open in a browser.

Where each command leaves its result:

| command            | result                                                                                       |
| ------------------ | -------------------------------------------------------------------------------------------- |
| `compact`          | `<output>/point_cloud.ply`, next to the settings (`cfg.yml`) and the metrics (`stats/`)      |
| `convert`          | the file or folder given as `--output`; with `--dataset-path` also `<output name>_report/`   |
| `finetune`         | `<output>/scene.sog-xt` and `<output>/finetune_summary.html`                                 |
| `eval`             | a table on the terminal; `--output DIR` adds `eval_metrics.csv` and `eval_metrics.json`      |
| `html`             | `scene.html` next to the input, or `--output`; without `--bundled` also `index.js` beside it |
| `compare`, `sweep` | a folder `run_<time>/` under `--output`                                                      |
| `ablate-format`    | `<output>/run_<id>/ablation.csv`                                                             |
| `ablate-codebook`  | `<output>/SUMMARY.jsonl`                                                                     |
| `analyze`          | `<output>/results.csv`, `results.md` and `results.jsonl`                                     |
| `live`             | what you save in the browser, under `--output` (default `./results`)                         |

A wrong option or an unusable input ends a command with one line, `ffsplat <command>: error: ...`, before any work
is done. For example, `compact` and `finetune` stop if the photos are larger than 1600 px and no
`--train-data-factor` was given.

## Install options

`uv sync` installs exactly the extras you give it:

| extra           | what it adds                                                                                                |
| --------------- | ----------------------------------------------------------------------------------------------------------- |
| `cu12` / `cu13` | required: torch and cupy for the major version of your CUDA toolkit                                         |
| `reconstruct`   | what gsplat's MCMC example trainer needs (tutorial step 1, the KISS-GS reproduction)                        |
| `heif`          | AVIF, for the format `SOG-grid-covsym`; Python 3.13 or older; its binary wheels include GPL-licensed codecs |

Run ffsplat in the activated environment, or pass the same `--extra` flags to every `uv run`: a plain `uv run` syncs
the environment without the CUDA extra, which replaces torch by the build from PyPI.

gsplat is installed from a fork, [fraunhoferhhi/gsplat](https://github.com/fraunhoferhhi/gsplat). It adds one CUDA
kernel to upstream gsplat: the per-Gaussian importance score of GaussianPOP, which `compact` prunes by.

The first `ffsplat view` or `ffsplat live` downloads Node.js and builds the web client of the viewer: once per
environment, under a minute, and it needs network access.

Rendering and training need the GPU, and so does encoding with most formats (k-means). On the CPU, `convert` still
reads SOG-XT and plys and writes the ply formats and `SOG-lossless`.

## Determinism

An encode is deterministic: the same input, format, seed (`convert --seed`, default 0) and software give the same
bytes. Training is not: `compact` and `finetune` take `--seed` (default 42), but gsplat's backward pass sums gradients
with atomic additions, so two runs differ slightly. The same goes for the MCMC reconstruction.
