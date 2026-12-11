"""Re-run the KISS-GS paper experiments (ECCV 2026) on the four datasets.

    python scripts/kiss_gs/reproduce.py --data-root DATA --output OUT [--dataset P ..] [--scene P ..] [--level P ..]
        [--stage S ..] [--mcmc-ply TEMPLATE] [--seed 42] [--dry-run] [--gsplat-examples DIR]

Scenes are read from DATA/{360_v2, tandt_db/tandt, tandt_db/db, nerf_synthetic}/<scene> (lower-case scene names).
Filters are case-insensitive glob patterns on the names of the paper's tables (`MipNeRF360`, `Garden`); levels are
named by primitive budget (`256k`, `max`) or by paper point (`3`). By default all datasets, scenes and the seven paper
points are selected (`--level '*'` adds the extra lowest level, which is not in the paper).

Stages (default: all, in this order):
- reconstruct: gsplat's MCMC trainer (`mcmc.py`) with the paper's settings, one run per (scene, cap); levels that
  share a cap share the run. `--mcmc-ply` uses existing plys instead. OUT/<Dataset>/<Scene>/mcmc-<cap>k/
- compact: `ffsplat compact` to the level's budget (POP + GaussianSpa, 10k steps). .../<level>/compact/point_cloud.ply
- convert: `ffsplat convert` of the compacted ply to SOG-XT, without fine-tuning. .../<level>/convert/scene.sog-xt
- finetune: `ffsplat finetune` of the compacted ply (encoding-aware, 4000 steps). .../<level>/ft4000/scene.sog-xt
- eval: `ffsplat eval` of the three results on the test views; writes eval.json next to each and the tables of the
  last `ffsplat eval` to .../<level>/eval_metrics.{json,csv}.
Every run ends by writing OUT/results.csv (all evaluated results under OUT, next to the paper's numbers).
`--seed` sets the random seed of reconstruct, compact and finetune (the paper's: 42).

Resume: a stage dir with `done.json` whose `params` equal the planned ones is skipped if it was built from the present
result of its input stage, else rerun (e.g. convert and finetune after a rerun compact; when not run, it is neither
evaluated nor in results.csv). A dir without `done.json` is a failed attempt: deleted and rerun. If the params
differ, the run stops and lists the dirs (use another --output or delete them).
Logs: OUT/logs/<Dataset>/<Scene>/<stage>[-<level>].log.
"""

import argparse
import csv
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from fnmatch import fnmatchcase
from importlib import metadata
from pathlib import Path
from typing import NamedTuple

import mcmc

HERE = Path(__file__).resolve().parent
PAPER_CSV = HERE / "paper_metrics.csv"
STAGES = ["reconstruct", "compact", "convert", "finetune", "eval"]
MCMC_STEPS = 30_000
COMPACT_STEPS = 10_000
FINETUNE_STEPS = 4_000
ARTEFACT = {"compact": "point_cloud.ply", "convert": "scene.sog-xt", "finetune": "scene.sog-xt"}


class Dataset(NamedTuple):
    dir: str  # under --data-root
    scenes: tuple[str, ...]
    base: int  # budget of paper point 1; the budget doubles per point
    cap: int  # largest MCMC cap
    opacity_reg: float


# Paper Sec. 5 (budgets, caps) and the reconstruction launch script (opacity_reg 0.001 for Deep Blending).
DATASETS = {
    "MipNeRF360": Dataset(
        "360_v2", ("Bicycle", "Bonsai", "Counter", "Flowers", "Garden", "Kitchen", "Room", "Stump", "Treehill"),
        64_000, 3_000_000, 0.01,
    ),
    "TanksAndTemples": Dataset("tandt_db/tandt", ("Train", "Truck"), 64_000, 3_000_000, 0.01),
    "DeepBlending": Dataset("tandt_db/db", ("Drjohnson", "Playroom"), 64_000, 2_048_000, 0.001),
    "SyntheticNeRF": Dataset(
        "nerf_synthetic", ("Chair", "Drums", "Ficus", "Hotdog", "Lego", "Materials", "Mic", "Ship"),
        16_000, 640_000, 0.01,
    ),
}  # fmt: skip
SYNTHETIC = "SyntheticNeRF"  # Blender scenes: random init, white background
INDOOR = {"Bonsai", "Counter", "Kitchen", "Room"}  # MipNeRF360 indoor scenes train at factor 2, outdoor at 4
ALIASES = ("XXS", "XS", "S", "M", "L", "XL", "XXL", "XXXL")  # names of the paper's result folders


class Level(NamedTuple):
    name: str  # "64k", ..., "max"
    point: int | None  # paper point 1-7; None: the extra lowest level
    budget: int
    cap: int  # MCMC cap: min(5 x budget, dataset cap)
    alias: str


class Reconstruct(NamedTuple):
    dataset: str
    scene: str
    cap: int
    extra: bool  # cap of the extra level: SfM points may exceed it (Train, Bonsai, Kitchen at 160k)

    def dir(self, out: Path) -> Path:
        return out / self.dataset / self.scene / f"mcmc-{self.cap // 1000}k"


class Stage(NamedTuple):
    stage: str  # compact, convert or finetune
    dir: Path
    params: dict
    upstream: Path  # stage dir whose result is the input


def levels(dataset: str) -> list[Level]:
    d = DATASETS[dataset]
    out = []
    for point, alias in zip((None, 1, 2, 3, 4, 5, 6), ALIASES, strict=False):
        budget = d.base // 2 if point is None else d.base * 2 ** (point - 1)
        out.append(Level(f"{budget // 1000}k", point, budget, min(5 * budget, d.cap), alias))
    return [*out, Level("max", 7, d.cap, d.cap, ALIASES[-1])]


def train_factor(dataset: str, scene: str) -> int:
    """Data factor of the MCMC, compaction and fine-tuning training images."""
    if dataset == "MipNeRF360":
        return 2 if scene in INDOOR else 4
    return 1


def eval_factor(dataset: str) -> int:
    """Data factor of the test images: -1, longest side 1600 px (COLMAP); Blender requires 1."""
    return 1 if dataset == SYNTHETIC else -1


def scene_dir(data_root: Path, dataset: str, scene: str) -> Path:
    return data_root / DATASETS[dataset].dir / scene.lower()


def matches(name: str, patterns: list[str]) -> bool:
    return any(fnmatchcase(name.lower(), p.lower()) for p in patterns)


def level_selected(name: str, point: int | None, patterns: list[str] | None) -> bool:
    """By budget name or paper point; without patterns the seven paper points."""
    if not patterns:
        return point is not None
    return matches(name, patterns) or (point is not None and matches(str(point), patterns))


def select(datasets: list[str], scenes: list[str], level_patterns: list[str] | None) -> list:
    """(dataset, scene, Level) of the selected level jobs."""
    jobs = []
    for dataset, d in DATASETS.items():
        for scene in d.scenes:
            if not (matches(dataset, datasets) and matches(scene, scenes)):
                continue
            for level in levels(dataset):
                if level_selected(level.name, level.point, level_patterns):
                    jobs.append((dataset, scene, level))
    return jobs


def reconstruct_jobs(level_jobs: list) -> list[Reconstruct]:
    """One MCMC run per (dataset, scene, cap)."""
    jobs = {}
    for dataset, scene, level in level_jobs:
        jobs.setdefault((dataset, scene, level.cap), Reconstruct(dataset, scene, level.cap, level.point is None))
    return list(jobs.values())


def mcmc_params(job: Reconstruct, steps: int, mcmc_ply: str | None, seed: int) -> dict:
    if mcmc_ply:
        source = mcmc_ply.format(dataset=job.dataset, scene=job.scene, cap=f"{job.cap // 1000}k")
        return {"source": str(Path(source).resolve()), "cap": job.cap}
    synthetic = job.dataset == SYNTHETIC
    params = {
        "steps": steps,
        "cap": job.cap,
        "data_factor": train_factor(job.dataset, job.scene),
        "init": "random" if synthetic else "sfm",
        # not recorded for the paper run; gsplat's default 100k would exceed the caps 40k and 80k (MCMC never prunes)
        "init_points": min(100_000, job.cap) if synthetic else None,
        "opacity_reg": DATASETS[job.dataset].opacity_reg,
        "background": "white" if synthetic else "black",
    }
    if seed != mcmc.SEED:  # recorded only when not gsplat's fixed 42, so that runs of the paper's seed stay current
        params["seed"] = seed
    return params


def mcmc_command(job: Reconstruct, params: dict, data_root: Path, result_dir: Path, examples: Path | None) -> list:
    """gsplat's `simple_trainer.py mcmc`: its defaults plus the paper's flags (launch script; 30k steps, seed 42)."""
    steps = str(params["steps"])
    cmd = [
        sys.executable, str(HERE / "mcmc.py"), *(["--gsplat-examples", str(examples)] if examples else []),
        *(["--seed", str(params["seed"])] if "seed" in params else []), "mcmc",
        "--no-normalize-world-space",
        "--data-dir", str(scene_dir(data_root, job.dataset, job.scene)),
        "--data-factor", str(params["data_factor"]),
        "--result-dir", str(result_dir),
        "--strategy.cap-max", str(job.cap),
        "--init-type", params["init"],
        "--opacity-reg", str(params["opacity_reg"]),
        "--max-steps", steps,
        "--eval-steps", "-1",  # the runner evaluates the ply itself
        "--save-ply", "--ply-steps", steps,
        "--save-steps", steps,  # the trainer writes a checkpoint at the last step anyway; deleted afterwards
        # Evaluation-only, but building the LPIPS net draws from the CPU RNG and so sets the training batch order:
        # vgg = our Garden re-runs, which the README's expected differences come from (paper launch script: alex).
        "--lpips-net", "vgg",
        "--disable-viewer", "--disable-video",
    ]  # fmt: skip
    if params["init_points"]:
        cmd += ["--init-num-pts", str(params["init_points"])]
    return cmd


def level_stages(out: Path, dataset: str, scene: str, level: Level, seed: int) -> list[Stage]:
    """compact, convert and finetune of one level job; convert and finetune both start from the compacted ply."""
    base = out / dataset / scene / level.name
    mcmc_dir = Reconstruct(dataset, scene, level.cap, level.point is None).dir(out)
    factor, test_factor = train_factor(dataset, scene), eval_factor(dataset)
    compact = {
        "budget": level.budget,
        "prune": level.name != "max",  # max: the MCMC result trained for the same steps, nothing removed
        "steps": COMPACT_STEPS,
        "spa": [200, 5000],  # GaussianSpa start; its end, 2nd pruning, end of the erank loss
        "train_factor": factor, "eval_factor": test_factor, "seed": seed,
    }  # fmt: skip
    finetune = {"steps": FINETUNE_STEPS, "batch_size": 8, "global_step_offset": 40_000,
                "train_factor": factor, "eval_factor": test_factor, "seed": seed}  # fmt: skip
    return [
        Stage("compact", base / "compact", compact, mcmc_dir),
        # seed of the k-means of the format, not of the experiment
        Stage("convert", base / "convert", {"format": "SOG-XT", "seed": 0}, base / "compact"),
        Stage("finetune", base / "ft4000", finetune, base / "compact"),
    ]


def stage_command(stage: Stage, dataset_dir: Path) -> list:
    """`ffsplat compact | convert | finetune` with the paper's settings; the defaults are passed too."""
    p, ply = stage.params, str(stage.upstream / "point_cloud.ply")
    output = str(stage.dir / ARTEFACT["convert"]) if stage.stage == "convert" else str(stage.dir)
    module = [sys.executable, "-m", f"ffsplat.cli.{stage.stage}", "--input", ply, "--output", output]
    if stage.stage == "convert":
        return [*module, "--input-format", "3DGS-INRIA.ply", "--output-format", p["format"], "--seed", str(p["seed"]),
                "--quiet"]  # fmt: skip
    common = [
        "--dataset-path", str(dataset_dir),
        "--train-data-factor", str(p["train_factor"]), "--eval-data-factor", str(p["eval_factor"]),
        "--max-steps", str(p["steps"]), "--seed", str(p["seed"]), "--no-progress",
    ]  # fmt: skip
    if stage.stage == "finetune":
        # global step offset 40000: the means learning rate starts at 0.01 ** (40000 / 4000) = 1e-20 of its initial
        # value, i.e. the means are effectively frozen (as in the paper run)
        return [*module, *common, "--batch-size", str(p["batch_size"]),
                "--global-step-offset", str(p["global_step_offset"]), "--no-summary-html"]  # fmt: skip
    prune = ["--budget", str(p["budget"])] if p["prune"] else ["--total-prune-ratio", "0", "--spa-rho", "0"]
    return [*module, *common, "--eval-steps", str(p["steps"]),  # the default also evaluates at steps 0 and 5000
            "--spa-start-step", str(p["spa"][0]), "--spa-stop-step", str(p["spa"][1]),
            "--erank-stop-step", str(p["spa"][1]), *prune]  # fmt: skip


def ply_vertices(path: Path) -> int:
    with path.open("rb") as f:
        return next(int(line.split()[2]) for line in f if line.startswith(b"element vertex"))


def versions() -> dict:
    ffsplat = mcmc.git_head(HERE) or f"{metadata.version('ffsplat')} (not a git checkout)"
    return {"ffsplat": ffsplat, "gsplat": mcmc.installed_gsplat()[1]}


def write_done(stage_dir: Path, params: dict, metrics: dict, seconds: float, command: list | None,
               upstream: Path | None) -> None:  # fmt: skip
    built_from = {"dir": os.path.relpath(upstream, stage_dir), "finished": finished(upstream)} if upstream else None
    done = {"params": params, "metrics": metrics, "seconds": seconds, "versions": versions(),
            "command": shlex.join(command) if command else None, "input": built_from,
            "finished": time.time()}  # fmt: skip
    (stage_dir / "done.json").write_text(json.dumps(done, indent=1) + "\n")


def finished(stage_dir: Path) -> float:
    return json.loads((stage_dir / "done.json").read_text())["finished"]


def current(stage_dir: Path) -> bool:
    """Finished and built from the present result of its input stage, which is current too: done.json records the
    input dir (relative: a copied results tree stays current) and the input's finish time (a rerun changes it)."""
    if not (stage_dir / "done.json").exists():
        return False
    built_from = json.loads((stage_dir / "done.json").read_text())["input"]
    if built_from is None:
        return True
    upstream = stage_dir / built_from["dir"]
    return current(upstream) and finished(upstream) == built_from["finished"]


def stale_dirs(planned: list[tuple[Path, dict]]) -> list[Path]:
    """Stage dirs whose done.json holds other params than planned."""
    return [d for d, params in planned
            if (d / "done.json").exists()
            and json.loads((d / "done.json").read_text())["params"] != json.loads(json.dumps(params))]  # fmt: skip


def run(cmd: list, log: Path) -> float:
    """Run cmd, appending its output to log after a header line; returns the wall time."""
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"  log: {log}", flush=True)
    with log.open("a") as f:
        f.write(f"# {datetime.now().isoformat(timespec='seconds')} {shlex.join(cmd)}\n")
        f.flush()
        start = time.time()
        env = os.environ | {"PYTHONUNBUFFERED": "1"}
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, check=True, env=env)  # noqa: S603
    return time.time() - start


def run_stage(stage_dir: Path, params: dict, cmd: list | None, log: Path, upstream: Path | None, finish) -> None:
    """Skip a current stage, else (re)run it: cmd (may be None), then finish() -> metrics, then done.json."""
    if current(stage_dir):
        print(f"done: {stage_dir}", flush=True)
        return
    if upstream and not current(upstream):
        sys.exit(f"{stage_dir}: its input {upstream} is not finished or not current (run that stage first)")
    shutil.rmtree(stage_dir, ignore_errors=True)
    stage_dir.mkdir(parents=True)
    print(f"run: {stage_dir}", flush=True)
    seconds = run(cmd, log) if cmd else 0.0
    write_done(stage_dir, params, finish(), seconds, cmd, upstream)


def reconstruct(job: Reconstruct, params: dict, out: Path, data_root: Path, examples: Path | None) -> None:
    stage_dir = job.dir(out)
    supplied = "source" in params  # --mcmc-ply: the supplied ply serves as is
    cmd = None if supplied else mcmc_command(job, params, data_root, stage_dir / "gsplat", examples)

    def finish() -> dict:
        if supplied:
            (stage_dir / "point_cloud.ply").symlink_to(params["source"])
            return {"primitives": ply_vertices(Path(params["source"]))}
        ply = stage_dir / "gsplat" / "ply" / f"point_cloud_{params['steps'] - 1}.ply"  # named by the 0-based step
        (stage_dir / "point_cloud.ply").symlink_to(ply.relative_to(stage_dir))
        shutil.rmtree(stage_dir / "gsplat" / "ckpts")
        n = ply_vertices(ply)
        # MCMC never removes primitives: exactly the cap, unless the SfM points exceed it (extra level)
        if not (n >= job.cap if job.extra else n == job.cap):
            raise RuntimeError(f"{stage_dir}: {n} primitives, cap {job.cap}")
        return {"primitives": n}

    run_stage(stage_dir, params, cmd, out / "logs" / job.dataset / job.scene / f"{stage_dir.name}.log", None, finish)


def run_level_stage(stage: Stage, level: Level, dataset_dir: Path, log: Path) -> None:
    def finish() -> dict:
        if stage.stage != "compact":
            return {}
        n = ply_vertices(stage.dir / ARTEFACT["compact"])
        if n != level.budget:
            raise RuntimeError(f"{stage.dir}: {n} primitives, budget {level.budget}")
        return {"primitives": n}

    run_stage(stage.dir, stage.params, stage_command(stage, dataset_dir), log, stage.upstream, finish)


def ffsplat_eval(
    dataset_dir: Path, data_factor: int, inputs: dict[str, Path], output: Path, log: Path
) -> dict[str, dict]:
    """Evaluate several scenes of one dataset scene in one `ffsplat eval` call, which writes its tables to output:
    {label: metrics}."""
    cmd = [sys.executable, "-m", "ffsplat.cli.eval", "--dataset-path", str(dataset_dir),
           "--eval-data-factor", str(data_factor), "--quiet", "--no-progress", "--output", str(output)]  # fmt: skip
    for label, path in inputs.items():
        cmd += ["--input", str(path), "--label", label]
    run(cmd, log)
    rows = json.loads((output / "eval_metrics.json").read_text())["rows"]
    return {r["label"]: {**{k: r["metrics"][k] for k in ("psnr", "ssim", "lpips")}, "size_bytes": r["size_bytes"],
                         "primitives": r["num_gaussians"]} for r in rows}  # fmt: skip


def evaluate_level(stages: list[Stage], level: Level, dataset_dir: Path, data_factor: int, log: Path) -> None:
    """eval.json for every current stage of a level job that has none."""
    todo = {s.dir.name: s for s in stages if current(s.dir) and not (s.dir / "eval.json").exists()}
    if not todo:
        return
    print(f"eval: {', '.join(str(s.dir) for s in todo.values())}", flush=True)
    inputs = {name: s.dir / ARTEFACT[s.stage] for name, s in todo.items()}
    results = ffsplat_eval(dataset_dir, data_factor, inputs, stages[0].dir.parent, log)  # tables in the level dir
    for name, metrics in results.items():
        if metrics["primitives"] != level.budget:
            raise RuntimeError(f"{todo[name].dir}: {metrics['primitives']} primitives, budget {level.budget}")
        (todo[name].dir / "eval.json").write_text(json.dumps(metrics, indent=1) + "\n")


RESULT_FIELDS = ["dataset", "scene", "level", "paper_point", "alias", "stage", "psnr", "ssim", "lpips", "size_bytes",
                 "primitives", "seconds"]  # fmt: skip
COMPARED = {"psnr": 4, "ssim": 5, "lpips": 5, "size_bytes": 0}  # metric: decimals of the difference


def collect_results(out: Path) -> list[dict]:
    """One row per evaluated current stage dir under OUT: OUT/<Dataset>/<Scene>/<level>/<stage dir>/eval.json."""
    rows = []
    for path in out.glob("*/*/*/*/eval.json"):
        if not current(path.parent):  # its input was rerun or deleted
            continue
        dataset, scene, name, stage = path.parts[-5:-1]
        level = next(x for x in levels(dataset) if x.name == name)
        seconds = json.loads((path.parent / "done.json").read_text())["seconds"]
        rows.append({"dataset": dataset, "scene": scene, "level": name, "paper_point": level.point or "",
                     "alias": level.alias, "stage": stage, **json.loads(path.read_text()),
                     "seconds": round(seconds, 1)})  # fmt: skip
    order = {(d, x.name): i for d in DATASETS for i, x in enumerate(levels(d))}
    return sorted(rows, key=lambda r: (r["dataset"], r["scene"], order[r["dataset"], r["level"]], r["stage"]))


def write_results(rows: list[dict], path: Path) -> None:
    """rows (RESULT_FIELDS) plus the paper's numbers and the differences to them; prints dataset averages."""
    with PAPER_CSV.open() as f:
        paper = {(r["dataset"], r["scene"], r["level"], r["stage"]): r for r in csv.DictReader(f)}
    for row in rows:
        p = paper.get((row["dataset"], row["scene"], row["level"], row["stage"]))
        for key, decimals in COMPARED.items():
            row[f"paper_{key}"] = p[key] if p else ""
            row[f"d_{key}"] = round(float(row[key]) - float(p[key]), decimals or None) if p else ""
    fields = [*RESULT_FIELDS, *(f"paper_{k}" for k in COMPARED), *(f"d_{k}" for k in COMPARED)]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], row["level"], row["stage"]].append(row)
    print(f"{path} ({len(rows)} rows); mean over scenes, difference to the paper where it has the stage:")
    for (dataset, level, stage), group in groups.items():
        mean = {k: sum(float(r[k]) for r in group) / len(group) for k in ("psnr", "ssim", "lpips", "size_bytes")}
        line = (f"  {dataset:15} {level:>5} {stage:8} n={len(group)}  PSNR {mean['psnr']:.3f}  SSIM {mean['ssim']:.4f}"
                f"  LPIPS {mean['lpips']:.4f}  {mean['size_bytes'] / 1e6:.3f} MB")  # fmt: skip
        if all(r["d_psnr"] != "" for r in group):
            d = {k: sum(r[f"d_{k}"] for r in group) / len(group) for k in COMPARED}
            line += (f"  | d PSNR {d['psnr']:+.3f}  SSIM {d['ssim']:+.4f}  LPIPS {d['lpips']:+.4f}"
                     f"  size {d['size_bytes'] / 1e3:+.1f} kB")  # fmt: skip
        print(line, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, required=True, help="folder that holds the four datasets (see above)")
    ap.add_argument("--output", type=Path, required=True, help="folder for all runs, plan.json and results.csv")
    ap.add_argument("--dataset", nargs="+", default=["*"], help="dataset name patterns (MipNeRF360, ...); default: all")
    ap.add_argument("--scene", nargs="+", default=["*"], help="scene name patterns (Garden, ...); default: all")
    ap.add_argument("--level", nargs="+", help="budget (256k, max) or paper point (1-7); default: the paper points")
    ap.add_argument("--stage", nargs="+", default=STAGES, choices=STAGES, help="stages to run; default: all")
    ap.add_argument("--mcmc-ply", help="use these plys instead of training, e.g. 'DIR/{dataset}/{scene}/{cap}/x.ply'")
    ap.add_argument("--seed", type=int, default=mcmc.SEED, help="seed of reconstruct, compact, finetune; default: 42")
    ap.add_argument("--dry-run", action="store_true", help="write plan.json and check the inputs only")
    ap.add_argument("--gsplat-examples", type=Path, help="gsplat's examples dir at the installed gsplat's commit")
    args = ap.parse_args()
    out, data_root = args.output.resolve(), args.data_root.resolve()

    level_jobs = select(args.dataset, args.scene, args.level)
    jobs = reconstruct_jobs(level_jobs)
    missing = sorted({str(p) for d, s, _ in level_jobs if not (p := scene_dir(data_root, d, s)).is_dir()})
    if missing:
        sys.exit("missing scene dirs:\n  " + "\n  ".join(missing))
    train = "reconstruct" in args.stage and bool(jobs) and not args.dry_run and not args.mcmc_ply
    examples = mcmc.examples_dir(args.gsplat_examples) if train else args.gsplat_examples
    params = [mcmc_params(job, MCMC_STEPS, args.mcmc_ply, args.seed) for job in jobs]
    stages = [level_stages(out, d, s, level, args.seed) for d, s, level in level_jobs]

    out.mkdir(parents=True, exist_ok=True)
    plan = {
        "reconstruct": [
            {"dir": str(job.dir(out)), "params": p,
             "command": None if "source" in p else shlex.join(mcmc_command(job, p, data_root, job.dir(out) / "gsplat",
                                                                           examples))}
            for job, p in zip(jobs, params, strict=True)
        ],
        "levels": [
            {"dataset": d, "scene": s, **level._asdict(),
             "stages": [{"stage": x.stage, "dir": str(x.dir), "params": x.params,
                         "command": shlex.join(stage_command(x, scene_dir(data_root, d, s)))} for x in job_stages]}
            for (d, s, level), job_stages in zip(level_jobs, stages, strict=True)
        ],
    }  # fmt: skip
    (out / "plan.json").write_text(json.dumps(plan, indent=1) + "\n")
    print(f"{len(level_jobs)} level jobs, {len(jobs)} reconstruct jobs; plan: {out / 'plan.json'}", flush=True)
    planned = [(job.dir(out), p) for job, p in zip(jobs, params, strict=True)]
    stale = stale_dirs(planned + [(x.dir, x.params) for job_stages in stages for x in job_stages])
    if stale:
        sys.exit("finished with other params (use another --output, or delete these and the dirs built from them):\n  "
                 + "\n  ".join(map(str, stale)))  # fmt: skip
    if args.dry_run:
        return
    if "reconstruct" in args.stage or args.mcmc_ply:  # a supplied ply is linked whatever the stages
        for job, p in zip(jobs, params, strict=True):
            reconstruct(job, p, out, data_root, examples)
    for (dataset, scene, level), job_stages in zip(level_jobs, stages, strict=True):
        dataset_dir, logs = scene_dir(data_root, dataset, scene), out / "logs" / dataset / scene
        for stage in job_stages:
            if stage.stage in args.stage:
                run_level_stage(stage, level, dataset_dir, logs / f"{stage.dir.name}-{level.name}.log")
        if "eval" in args.stage:
            evaluate_level(job_stages, level, dataset_dir, eval_factor(dataset), logs / f"eval-{level.name}.log")
    write_results(collect_results(out), out / "results.csv")


if __name__ == "__main__":
    main()
