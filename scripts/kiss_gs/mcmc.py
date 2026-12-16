"""gsplat's example MCMC trainer (`examples/simple_trainer.py mcmc`), unchanged, with the fixes the KISS-GS runs need.

    python scripts/kiss_gs/mcmc.py [--gsplat-examples DIR] [--seed N] mcmc <simple_trainer.py flags>

`reproduce.py` builds the flags (paper settings per dataset); this file only patches the trainer's data loading:
- COLMAP scenes: exact intrinsics. gsplat's parser divides K by the data factor and rescales it by actual size /
  (COLMAP size // factor), which is off when the COLMAP size is not divisible by the factor (Garden 5187 // 4 = 1296,
  but `images_4` is 1297 px wide: renders misregister by up to ~0.9 px at 1600 px evaluation). K is replaced by
  K_colmap * actual / COLMAP size, as in ffsplat's parser. No-op at factor 1.
- Synthetic NeRF (Blender, `transforms_train.json` in the data dir): cameras, images (RGBA composited onto white)
  and the train/test split come from ffsplat's `BlenderParser`/`Dataset`; the scene scale from the train cameras
  only; the rasterizer gets a white background. No SfM points: use `--init-type random`.
`--seed N` (default 42) makes the trainer seed its random generators with N where it uses a fixed 42.

gsplat's example trainer is not part of the gsplat package. It is taken from `--gsplat-examples DIR`, which must be
at the commit of the installed gsplat.
"""

import argparse
import json
import multiprocessing
import os
import runpy
import subprocess
import sys
from importlib import metadata
from pathlib import Path

SEED = 42  # simple_trainer.py: set_random_seed(42 + local_rank)


def git_head(path: Path) -> str:
    cmd = ["git", "-C", str(path), "rev-parse", "HEAD"]
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()  # noqa: S603


def installed_gsplat() -> tuple[str, str | None]:
    """(repository URL, commit) of the installed gsplat."""
    info = json.loads(metadata.distribution("gsplat").read_text("direct_url.json") or "{}")
    return info.get("url", "https://github.com/fraunhoferhhi/gsplat"), info.get("vcs_info", {}).get("commit_id")


def examples_dir(path: str | Path | None) -> Path:
    """gsplat's `examples` dir at the installed gsplat's commit; exits with instructions otherwise."""
    url, commit = installed_gsplat()
    if not path:
        sys.exit(
            "gsplat's example trainer is not in the gsplat package. Check out the installed commit and pass its\n"
            f"examples dir:\n  git clone {url} gsplat && git -C gsplat checkout {commit}\n"
            "  ... --gsplat-examples gsplat/examples"
        )
    examples = Path(path)
    head = git_head(examples)
    if head != commit:
        sys.exit(f"{examples} is at commit {head or '(not a git checkout)'}, but the installed gsplat is {commit}")
    return examples


def patch_exact_k(dc) -> None:
    """Replace the K of gsplat's `datasets.colmap.Parser` by K_colmap * actual size / COLMAP size (pinhole only)."""
    import numpy as np
    import pycolmap

    init = dc.Parser.__init__

    def exact_k_init(self, *args, **kwargs) -> None:
        init(self, *args, **kwargs)
        colmap_dir = os.path.join(self.data_dir, "sparse/0/")
        if not os.path.exists(colmap_dir):
            colmap_dir = os.path.join(self.data_dir, "sparse")
        cameras = dc._as_dict(pycolmap.Reconstruction(colmap_dir).cameras)
        for cid in self.Ks_dict:
            cam = cameras[cid]
            if len(self.params_dict[cid]):
                raise ValueError("exact K supports undistorted (pinhole) cameras only")
            w, h = self.imsize_dict[cid]
            k = np.asarray(cam.calibration_matrix(), dtype=np.float64)
            k[0, :] *= w / cam.width
            k[1, :] *= h / cam.height
            print(f"[exact-K] camera {cid} ({w}x{h}): K {self.Ks_dict[cid][[0, 1, 0, 1], [0, 1, 2, 2]]} -> "
                  f"{k[[0, 1, 0, 1], [0, 1, 2, 2]]}", flush=True)  # fmt: skip
            self.Ks_dict[cid] = k

    dc.Parser.__init__ = exact_k_init


def use_blender(dc) -> None:
    """Replace gsplat's COLMAP `Parser`/`Dataset` by ffsplat's Blender loading and render on white."""
    import gsplat.rendering
    import numpy as np
    import torch

    from ffsplat.datasets.blenderparser import BlenderParser
    from ffsplat.datasets.dataset import Dataset

    def parser(data_dir: str, factor: int = 1, normalize: bool = False, **_) -> BlenderParser:
        if factor != 1 or normalize:
            raise ValueError("Blender scenes: --data-factor 1 --no-normalize-world-space")
        p = BlenderParser(data_dir, quiet=True)
        train = p.camtoworlds[p.train_indices, :3, 3]
        p.scene_scale = float(np.linalg.norm(train - train.mean(0), axis=1).max())  # ffsplat's spans train + test
        p.num_cameras = len(p.camera_ids)  # one camera per image
        return p

    class BlenderDataset(Dataset):
        def __init__(self, parser: BlenderParser, split: str = "train", **_) -> None:
            super().__init__(parser, "train" if split == "train" else "test")

        def __getitem__(self, index: int) -> dict:
            data = super().__getitem__(index)
            data["image"] = data["image"] * 255.0  # gsplat's trainer expects 0-255
            data["camera_idx"] = self.parser.camera_ids[self.indices[index]]
            return data

    rasterization = gsplat.rendering.rasterization

    def white_rasterization(*args, **kwargs):  # simple_trainer.py imports it from gsplat.rendering at start
        if kwargs.get("render_mode", "RGB") == "RGB":
            viewmats = kwargs["viewmats"]
            kwargs["backgrounds"] = torch.ones(*viewmats.shape[:-2], 3, device=viewmats.device)
        return rasterization(*args, **kwargs)

    dc.Parser, dc.Dataset = parser, BlenderDataset
    gsplat.rendering.rasterization = white_rasterization


def patch_seed(utils, seed: int) -> None:
    """Make `set_random_seed` of gsplat's `examples/utils.py` (simple_trainer.py imports it from there) use seed where
    the trainer passes 42."""
    set_random_seed = utils.set_random_seed

    def shifted(value: int) -> None:
        print(f"[seed] set_random_seed({value}) -> {value - SEED + seed}", flush=True)
        set_random_seed(value - SEED + seed)

    utils.set_random_seed = shifted


def trainer_data_dir(trainer_args: list[str]) -> Path:
    """simple_trainer.py's --data-dir, also given as --data-dir=PATH or --data_dir; exits with a usage line without."""
    ap = argparse.ArgumentParser(prog="mcmc.py mcmc", add_help=False, allow_abbrev=False)
    ap.add_argument("--data-dir", "--data_dir", required=True)
    return Path(ap.parse_known_args(trainer_args)[0].data_dir)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gsplat-examples", help="gsplat's examples dir at the installed gsplat's commit")
    ap.add_argument("--seed", type=int, default=SEED, help="random seed of the training (default: 42, as in gsplat)")
    ap.add_argument("trainer_args", nargs=argparse.REMAINDER, help="simple_trainer.py arguments, starting with mcmc")
    args = ap.parse_args()
    examples = examples_dir(args.gsplat_examples)  # first: without arguments the script prints how to get gsplat
    data_dir = trainer_data_dir(args.trainer_args)
    sys.path.insert(0, str(examples))
    import datasets.colmap as dc  # gsplat's examples; simple_trainer.py imports the same module object

    if args.seed != SEED:
        import utils

        patch_seed(utils, args.seed)
    if (data_dir / "transforms_train.json").exists():
        use_blender(dc)
    else:
        patch_exact_k(dc)
    # The trainer's DataLoader workers get the patched dataset by fork, the default before Python 3.14. Its
    # forkserver would pickle the dataset, and the patched classes are local to this file's functions.
    multiprocessing.set_start_method("fork")
    sys.argv = [str(examples / "simple_trainer.py"), *args.trainer_args]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
