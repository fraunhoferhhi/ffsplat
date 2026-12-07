# Contributing to ffsplat

Bug reports and pull requests are welcome at https://github.com/fraunhoferhhi/ffsplat/issues.

## How the code is meant

ffsplat is research code: readable and minimal beats defensive. Write for the happy path. Do not check against
misconfiguration or invalid input and do not recover from it; a crash with a clear exception is fine, and we fix it
when it matters.

The paper's settings are the defaults of `ffsplat compact`, `convert` and `finetune`, and stay so.

## Setup

`make install` (or `make install CUDA=13.4`) checks `nvcc`, syncs uv's project environment with the matching CUDA
extra, and installs the pre-commit hook. The environment is `.venv`, unless `UV_PROJECT_ENVIRONMENT`
names another. `make` runs everything through `uv run` with the CUDA extra; a `uv run` of your own without that extra
swaps torch for another build.

## Where things are

- `src/ffsplat/conf/format/`: the formats, each a YAML list of operations. `--output-format` is the file name
  without `.yaml`.
- `src/ffsplat/models/transformations/`: the operations. `src/ffsplat/coding/` runs a list of them to encode or
  decode a scene.
- `src/ffsplat/containers/`: reading and writing SOG-XT. The format is specified in [docs/sog-xt.md](docs/sog-xt.md)
  and decoded without ffsplat by `scripts/decode_sog_xt_reference.py`; keep the three in step.
- `src/ffsplat/compaction/` is `ffsplat compact`, `src/ffsplat/finetuning/` is `ffsplat finetune` (its differentiable
  SOG-XT codec is in `src/ffsplat/sogxt/`). Both use the trainer in `src/ffsplat/training/`.
- `src/ffsplat/cli/`: one module per command.
- `src/ffsplat/reports/`: the HTML reports and their templates.
- `html_viewer_gpu/`: the web viewer (TypeScript). `src/ffsplat/html_viewer_gpu_assets/` is generated from it: edit
  the source, then `make build-html-viewers` ([how to build it](HTML_VIEWER.md#build-the-viewer-from-source)).
- `scripts/kiss_gs/`: the paper's pipeline and its numbers.
- `tests/`, with a published scene in `tests/data/` ([what it is](tests/data/README.md)).

## Checking a change

- Before a commit: `make check` (pre-commit with ruff and prettier, then ty and deptry).
- Tests: `make test-quiet` skips the tests marked `slow` and takes about a minute on a GPU; `make test` runs all.
  A change to the viewer: `make test-viewer` (npm, Playwright on the GPU, about 5 minutes).
- **CI has no GPU.** It skips the tests marked `gpu` (k-means, PLAS, the lossy formats, compaction, fine-tuning,
  rendering), which is most of the method. So someone runs `make test` on a CUDA machine before a change is merged:
  you, or a maintainer if you write in the pull request that you could not.
- A fix or a feature comes with a test in `tests/`; a test for a fix fails without the fix.
- **Refactoring the encoder, a format or the container writer: the bytes must not change.** Encoding is
  deterministic (every operation runs under `seeded(seed)` from `utils/seed.py`; `convert --seed`, default 0), so
  encode a scene before and after and compare the files.
- **Changing the training (`compact`, `finetune`): compare metrics over several seeds**, never hashes. Training is
  not bit-reproducible on the GPU, and one run against one run shows the seed, not the change.
- Report templates fail only when rendered: check a change to them with a real `ffsplat convert ... --report-html DIR`.

## Worth knowing

- A new parameter of an operation also goes into that operation's `get_dynamic_params`, which feeds the UI of
  `ffsplat live`.
- The encoder caches operation results per process (128 entries), keyed by operation, inputs, seed and device. A
  second encode in the same process can come from the cache; a test that counts or times operations calls
  `process_operation.cache_clear()` first.
- Formats without an active mask (`SOG-web-png`, `SOG-codebook*`) keep the largest square number of Gaussians and
  drop the rest by opacity, with a message. SOG-XT and the grid formats pad and keep all.
- Sizes: store bytes (CSV, JSON), display 1 MB = 1,000,000 bytes, never MiB. Take the size of a container from the
  byte statistics of `convert` or `eval`, not from `du`.
- ty ignores `# type: ignore`; suppress with `# ty: ignore[<rule>]`.
- A jaxtyping shape with a single dimension starts with a space (`Float[np.ndarray, " N"]`), or linters take the
  string for a forward reference to a name `N`.
- Files have no license header; `LICENSE` covers them. Only a file with code adapted from another project gets
  one, and a row in `THIRD_PARTY_NOTICES.md`.
