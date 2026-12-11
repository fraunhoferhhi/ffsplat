"""Plan, MCMC flags, resume and gsplat-checkout rules of the KISS-GS reproduction runner (CPU only)."""

import csv
import itertools
import json
import shlex
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "kiss_gs"))
import mcmc  # ty: ignore[unresolved-import]
import reproduce  # ty: ignore[unresolved-import]

# The paper's reconstruction launch script, as the co-author sent it (one command per dataset, shell variables kept).
LAUNCH = {
    "SyntheticNeRF": "python simple_trainer_synthetic.py mcmc --eval_steps -1 --disable_viewer --strategy.cap-max "
    "$CAP_MAX_SYN --data_factor 1 --init_type random --data_dir $SCENE_DIR/$SCENE/ --result_dir "
    "$RESULT_DIR/$DATASET/$SCENE/ --no-normalize-world-space --save_ply",
    "TanksAndTemples": "python simple_trainer.py mcmc --eval_steps -1 --disable_viewer --strategy.cap-max $CAP_MAX "
    "--data_factor -1 --init_type sfm --data_dir $SCENE_DIR/$SCENE/ --result_dir $RESULT_DIR/$DATASET/$SCENE/ "
    "--no-normalize-world-space --save_ply",
    "MipNeRF360": "python simple_trainer.py mcmc --eval_steps -1 --disable_viewer --strategy.cap-max $CAP_MAX "
    "--data_factor $DATA_FACTOR --init_type sfm --data_dir $SCENE_DIR/$SCENE/ --result_dir $RESULT_DIR/$DATASET/$SCENE/ "
    "--no-normalize-world-space --save_ply",
    "DeepBlending": "python simple_trainer.py mcmc --eval_steps -1 --disable_viewer --data_factor -1 "
    "--strategy.cap-max $CAP_MAX --init_type sfm --data_dir $SCENE_DIR/$SCENE/ --result_dir "
    "$RESULT_DIR/$DATASET/$SCENE/ --no-normalize-world-space --save_ply --opacity_reg 0.001",
}
# Flags the runner adds; all but the last two are gsplat MCMC defaults or do not change training.
RUNNER_EXTRA = {"max-steps": "30000", "ply-steps": "30000", "save-steps": "30000", "disable-video": None,
                "opacity-reg": "0.01", "lpips-net": "vgg", "init-num-pts": None}  # fmt: skip


def flags(args: list[str]) -> dict:
    out, key = {}, None
    for arg in args:
        if arg.startswith("--"):
            key = arg[2:].replace("_", "-")
            out[key] = None
        else:
            out[key] = arg
    return out


def all_jobs() -> tuple[list, list]:
    level_jobs = reproduce.select(["*"], ["*"], None)
    return level_jobs, reproduce.reconstruct_jobs(level_jobs)


def test_paper_plan_counts_and_caps() -> None:
    level_jobs, jobs = all_jobs()
    assert (len(level_jobs), len(jobs)) == (147, 95)
    caps = {(d, level.name): level.cap for d, s, level in level_jobs if s in {"Garden", "Playroom", "Lego"}}
    assert caps == {
        **{("MipNeRF360", f"{b}k"): 5000 * b for b in (64, 128, 256, 512)},
        ("MipNeRF360", "1024k"): 3_000_000, ("MipNeRF360", "2048k"): 3_000_000, ("MipNeRF360", "max"): 3_000_000,
        **{("DeepBlending", f"{b}k"): 5000 * b for b in (64, 128, 256)},
        **{("DeepBlending", n): 2_048_000 for n in ("512k", "1024k", "2048k", "max")},
        **{("SyntheticNeRF", f"{b}k"): 5000 * b for b in (16, 32, 64)},
        **{("SyntheticNeRF", n): 640_000 for n in ("128k", "256k", "512k", "max")},
    }  # fmt: skip
    assert [level.name for level in reproduce.levels("SyntheticNeRF")] == [
        "8k", "16k", "32k", "64k", "128k", "256k", "512k", "max"]  # fmt: skip
    assert [(level.point, level.budget) for level in reproduce.levels("DeepBlending")][-1] == (7, 2_048_000)
    garden = [job.cap for job in jobs if job.scene == "Garden"]
    assert garden == [320_000, 640_000, 1_280_000, 2_560_000, 3_000_000]


def test_filters_and_extra_level() -> None:
    points = reproduce.select(["*"], ["garden", "lego"], ["3", "MAX"])
    assert [(s, level.name) for _, s, level in points] == [("Garden", "256k"), ("Garden", "max"), ("Lego", "64k"),
                                                           ("Lego", "max")]  # fmt: skip
    extra = reproduce.select(["mip*"], ["TRAIN", "garden"], ["32K"])
    assert [(d, s, level.name) for d, s, level in extra] == [("MipNeRF360", "Garden", "32k")]  # Train is T&T
    extra = reproduce.select(["*"], ["train", "lego"], ["32k", "8k"])
    assert [(s, level.cap) for _, s, level in extra] == [("Train", 160_000), ("Lego", 40_000), ("Lego", 160_000)]
    assert [job.extra for job in reproduce.reconstruct_jobs(extra)] == [True, True, False]  # Lego 32k is point 2


def test_init_points_and_background() -> None:
    _, jobs = all_jobs()
    params = {(job.dataset, job.scene, job.cap): reproduce.mcmc_params(job, 30_000, None, 42) for job in jobs}
    lego = [params["SyntheticNeRF", "Lego", cap]["init_points"] for cap in (80_000, 160_000, 320_000, 640_000)]
    assert lego == [80_000, 100_000, 100_000, 100_000]
    extra = reproduce.Reconstruct("SyntheticNeRF", "Lego", 40_000, extra=True)
    assert reproduce.mcmc_params(extra, 30_000, None, 42)["init_points"] == 40_000
    for (dataset, _, _), p in params.items():
        synthetic = dataset == "SyntheticNeRF"
        assert (p["init"], p["background"]) == (("random", "white") if synthetic else ("sfm", "black"))
        assert (p["init_points"] is None) != synthetic


@pytest.mark.parametrize(("dataset", "scene", "factor"), [
    ("SyntheticNeRF", "Lego", "1"), ("TanksAndTemples", "Truck", "1"), ("MipNeRF360", "Garden", "4"),
    ("MipNeRF360", "Room", "2"), ("DeepBlending", "Drjohnson", "1"),
])  # fmt: skip
def test_mcmc_flags_match_launch_script(dataset: str, scene: str, factor: str) -> None:
    job = reproduce.Reconstruct(dataset, scene, 320_000, extra=False)
    params = reproduce.mcmc_params(job, 30_000, None, 42)
    cmd = reproduce.mcmc_command(job, params, Path("/data"), Path("/out/gsplat"), None)
    assert cmd[1].endswith("mcmc.py") and cmd[2] == "mcmc"
    runner, launch = flags(cmd[3:]), flags(LAUNCH[dataset].split()[3:])
    assert runner.pop("data-dir") == f"/data/{reproduce.DATASETS[dataset].dir}/{scene.lower()}"
    assert runner.pop("strategy.cap-max") == "320000"
    # T&T and Deep Blending: the paper text says factor 1 (native resolution); -1 is not a gsplat factor
    assert runner.pop("data-factor") == factor
    for key in ("data-dir", "result-dir", "strategy.cap-max", "data-factor"):
        launch.pop(key)
    runner.pop("result-dir")
    for key, value in launch.items():
        assert runner.pop(key) == value, key
    assert set(runner) <= set(RUNNER_EXTRA)
    assert runner.pop("init-num-pts", "absent") == ("100000" if dataset == "SyntheticNeRF" else "absent")
    assert runner == {k: v for k, v in RUNNER_EXTRA.items() if k in runner}


def test_stale_dirs(tmp_path: Path) -> None:
    job = reproduce.Reconstruct("MipNeRF360", "Garden", 320_000, extra=False)
    params = reproduce.mcmc_params(job, 30_000, None, 42)
    stage_dir = job.dir(tmp_path)
    stage_dir.mkdir(parents=True)
    assert reproduce.stale_dirs([(stage_dir, params)]) == []
    (stage_dir / "done.json").write_text(json.dumps({"params": params}))
    assert reproduce.stale_dirs([(stage_dir, params)]) == []
    assert reproduce.stale_dirs([(stage_dir, reproduce.mcmc_params(job, 600, None, 42))]) == [stage_dir]
    supplied = reproduce.mcmc_params(job, 30_000, str(tmp_path / "{dataset}/{scene}/{cap}/point_cloud.ply"), 42)
    assert supplied == {"source": str(tmp_path / "MipNeRF360/Garden/320k/point_cloud.ply"), "cap": 320_000}
    assert reproduce.stale_dirs([(stage_dir, supplied)]) == [stage_dir]


def runner(tmp_path: Path, *args: str) -> None:
    for d in ("360_v2/garden", "nerf_synthetic/lego"):
        (tmp_path / "data" / d).mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(reproduce.HERE / "reproduce.py"), "--data-root", str(tmp_path / "data"),
           "--output", str(tmp_path / "out"), *args]  # fmt: skip
    subprocess.run(cmd, check=True, capture_output=True)  # noqa: S603


def plan(tmp_path: Path, *args: str) -> dict:
    runner(tmp_path, "--dry-run", *args)
    return json.loads((tmp_path / "out" / "plan.json").read_text())


def test_plan_json_level_stages(tmp_path: Path) -> None:
    p = plan(tmp_path, "--scene", "garden", "lego", "--level", "3", "max")
    out, data = tmp_path / "out", tmp_path / "data"
    assert [Path(r["dir"]).relative_to(out).as_posix() for r in p["reconstruct"]] == [
        "MipNeRF360/Garden/mcmc-1280k", "MipNeRF360/Garden/mcmc-3000k", "SyntheticNeRF/Lego/mcmc-320k",
        "SyntheticNeRF/Lego/mcmc-640k"]  # fmt: skip
    jobs = {(x["scene"], x["name"]): x for x in p["levels"]}
    assert list(jobs) == [("Garden", "256k"), ("Garden", "max"), ("Lego", "64k"), ("Lego", "max")]
    assert (jobs["Lego", "64k"]["point"], jobs["Lego", "64k"]["alias"], jobs["Lego", "64k"]["cap"]) == (3, "M", 320_000)
    for job in p["levels"]:
        stages = [(x["stage"], Path(x["dir"]).relative_to(out).as_posix()) for x in job["stages"]]
        base = f"{'SyntheticNeRF' if job['scene'] == 'Lego' else 'MipNeRF360'}/{job['scene']}/{job['name']}"
        assert stages == [
            ("compact", f"{base}/compact"),
            ("convert", f"{base}/convert"),
            ("finetune", f"{base}/ft4000"),
        ]

    def command(scene: str, level: str, stage: int) -> tuple[list[str], dict]:
        cmd = shlex.split(jobs[scene, level]["stages"][stage]["command"])
        assert cmd[0] == sys.executable and cmd[1] == "-m"
        return cmd[2:3], flags(cmd[3:])

    garden, mcmc_dir = out / "MipNeRF360/Garden", out / "MipNeRF360/Garden/mcmc-1280k"
    common = {"dataset-path": str(data / "360_v2/garden"), "train-data-factor": "4", "eval-data-factor": "-1",
              "seed": "42", "no-progress": None}  # fmt: skip
    schedule = {"max-steps": "10000", "eval-steps": "10000", "spa-start-step": "200", "spa-stop-step": "5000",
                "erank-stop-step": "5000"}  # fmt: skip
    assert command("Garden", "256k", 0) == (["ffsplat.cli.compact"], {
        "input": f"{mcmc_dir}/point_cloud.ply", "output": f"{garden}/256k/compact", **common, **schedule,
        "budget": "256000"})  # fmt: skip
    assert command("Garden", "max", 0) == (["ffsplat.cli.compact"], {
        "input": f"{garden}/mcmc-3000k/point_cloud.ply", "output": f"{garden}/max/compact", **common, **schedule,
        "total-prune-ratio": "0", "spa-rho": "0"})  # fmt: skip
    assert command("Garden", "256k", 1) == (["ffsplat.cli.convert"], {
        "input": f"{garden}/256k/compact/point_cloud.ply", "output": f"{garden}/256k/convert/scene.sog-xt",
        "input-format": "3DGS-INRIA.ply", "output-format": "SOG-XT", "seed": "0", "quiet": None})  # fmt: skip
    lego = out / "SyntheticNeRF/Lego/64k"
    assert command("Lego", "64k", 2) == (["ffsplat.cli.finetune"], {
        "input": f"{lego}/compact/point_cloud.ply", "output": f"{lego}/ft4000",
        "dataset-path": str(data / "nerf_synthetic/lego"), "train-data-factor": "1", "eval-data-factor": "1",
        "max-steps": "4000", "seed": "42", "no-progress": None, "batch-size": "8", "global-step-offset": "40000",
        "no-summary-html": None})  # fmt: skip


def test_seed(tmp_path: Path) -> None:
    """--seed reaches mcmc.py, compact and finetune, not convert (the format's k-means); 42 changes nothing."""
    args = ("--scene", "garden", "--level", "3")
    default = plan(tmp_path, *args)
    assert plan(tmp_path, *args, "--seed", "42") == default
    assert "seed" not in default["reconstruct"][0]["params"]
    assert "--seed" not in shlex.split(default["reconstruct"][0]["command"])
    seeded = plan(tmp_path, *args, "--seed", "43")
    reconstruct = seeded["reconstruct"][0]
    assert reconstruct["params"] == {**default["reconstruct"][0]["params"], "seed": 43}
    cmd = shlex.split(reconstruct["command"])
    assert cmd[2:5] == ["--seed", "43", "mcmc"]
    assert cmd[5:] == shlex.split(default["reconstruct"][0]["command"])[3:]
    seeds = {x["stage"]: (x["params"]["seed"], flags(shlex.split(x["command"])[3:])["seed"])
             for x in seeded["levels"][0]["stages"]}  # fmt: skip
    assert seeds == {"compact": (43, "43"), "convert": (0, "0"), "finetune": (43, "43")}
    # a finished stage of another seed is not reused
    job = reproduce.Reconstruct("MipNeRF360", "Garden", 1_280_000, extra=False)
    stage_dir = job.dir(tmp_path)
    stage_dir.mkdir(parents=True)
    (stage_dir / "done.json").write_text(json.dumps({"params": default["reconstruct"][0]["params"]}))
    assert reproduce.stale_dirs([(stage_dir, reproduce.mcmc_params(job, 30_000, None, 42))]) == []
    assert reproduce.stale_dirs([(stage_dir, reproduce.mcmc_params(job, 30_000, None, 43))]) == [stage_dir]


def test_mcmc_patch_seed(capsys) -> None:
    calls = []
    utils = types.SimpleNamespace(set_random_seed=calls.append)  # stands in for gsplat's examples/utils.py
    mcmc.patch_seed(utils, 43)
    utils.set_random_seed(42)
    utils.set_random_seed(43)  # 42 + local_rank 1
    assert calls == [43, 44]
    assert "set_random_seed(42) -> 43" in capsys.readouterr().out


def test_supplied_ply(tmp_path: Path) -> None:
    args = ("--scene", "garden", "--level", "1", "--mcmc-ply", str(tmp_path / "{scene}-{cap}.ply"))
    p = plan(tmp_path, *args)
    mcmc_dir = tmp_path / "out/MipNeRF360/Garden/mcmc-320k"
    assert p["reconstruct"] == [{"dir": str(mcmc_dir), "command": None,
                                 "params": {"source": str(tmp_path / "Garden-320k.ply"), "cap": 320_000}}]  # fmt: skip
    # the supplied ply is linked also when reconstruct is not among the stages
    (tmp_path / "Garden-320k.ply").write_bytes(b"ply\nformat binary_little_endian 1.0\nelement vertex 7\nend_header\n")
    runner(tmp_path, *args, "--stage", "eval")
    assert (mcmc_dir / "point_cloud.ply").resolve() == tmp_path / "Garden-320k.ply"
    assert json.loads((mcmc_dir / "done.json").read_text())["metrics"] == {"primitives": 7}


def test_run_stage_skips_finished_and_reruns_failed(tmp_path: Path) -> None:
    stage_dir, log = tmp_path / "stage", tmp_path / "log.txt"
    (stage_dir / "partial").mkdir(parents=True)  # a failed attempt
    reproduce.run_stage(stage_dir, {"a": 1}, [sys.executable, "-c", "print('ran')"], log, None, lambda: {"m": 2})
    assert sorted(p.name for p in stage_dir.iterdir()) == ["done.json"]
    done = json.loads((stage_dir / "done.json").read_text())
    assert (done["params"], done["metrics"]) == ({"a": 1}, {"m": 2})
    reproduce.run_stage(stage_dir, {"a": 1}, [sys.executable, "-c", "raise SystemExit(1)"], log, None, dict)
    assert log.read_text().count("ran") == 2  # header line + output, once
    with pytest.raises(SystemExit, match="not finished"):
        reproduce.run_stage(tmp_path / "next", {}, None, log, tmp_path / "missing", dict)


def test_partial_rebuild_leaves_out_results_built_from_the_old_input(tmp_path: Path, monkeypatch) -> None:
    """A missing stage is rebuilt from the present input; when compact is rebuilt, the stages built from the old
    compacted ply are neither evaluated nor reported until they are rebuilt. The subprocesses are faked; psnr = the
    number of the build."""
    builds = itertools.count(1)

    def fake_run(cmd: list, log: Path) -> float:
        output = Path(cmd[cmd.index("--output") + 1])
        stage_dir = output.parent if output.suffix else output  # convert writes stage_dir/scene.sog-xt
        (stage_dir / "build").write_text(str(next(builds)))
        if "ffsplat.cli.compact" in cmd:
            (stage_dir / "point_cloud.ply").write_bytes(b"element vertex 256000\n")
        return 0.0

    def fake_eval(dataset_dir: Path, factor: int, inputs: dict[str, Path], output: Path, log: Path) -> dict[str, dict]:
        assert factor == -1  # Garden: longest side 1600 px, as in compact and finetune
        return {name: {"psnr": float((path.parent / "build").read_text()), "ssim": 0, "lpips": 0, "size_bytes": 0,
                       "primitives": 256_000} for name, path in inputs.items()}  # fmt: skip

    monkeypatch.setattr(reproduce, "run", fake_run)
    monkeypatch.setattr(reproduce, "ffsplat_eval", fake_eval)
    (tmp_path / "data/360_v2/garden").mkdir(parents=True)
    (tmp_path / "mcmc.ply").write_bytes(b"element vertex 1280000\n")
    out, level = tmp_path / "out", tmp_path / "out/MipNeRF360/Garden/256k"

    def main(*args: str) -> dict:
        monkeypatch.setattr(sys, "argv", ["reproduce.py", "--data-root", str(tmp_path / "data"), "--output", str(out),
                                          "--scene", "garden", "--level", "256k", "--mcmc-ply",
                                          str(tmp_path / "mcmc.ply"), *args])  # fmt: skip
        reproduce.main()
        with (out / "results.csv").open() as f:
            return {r["stage"]: float(r["psnr"]) for r in csv.DictReader(f)}

    assert main() == {"compact": 1, "convert": 2, "ft4000": 3}
    assert main() == {"compact": 1, "convert": 2, "ft4000": 3}  # all current: nothing rerun
    shutil.rmtree(level / "ft4000")
    assert main() == {"compact": 1, "convert": 2, "ft4000": 4}  # only the missing stage, from the same compact
    shutil.copytree(out, tmp_path / "copy", symlinks=True)  # a copied tree stays current (file times change)
    assert reproduce.current(tmp_path / "copy/MipNeRF360/Garden/256k/ft4000")
    shutil.rmtree(level / "compact")
    assert main("--stage", "compact") == {}  # not evaluated yet, and the old rows are gone
    assert main("--stage", "eval") == {"compact": 5}
    assert main() == {"compact": 5, "convert": 6, "ft4000": 7}


def test_mcmc_finds_the_data_dir() -> None:
    for args in (["--data-dir", "/d"], ["--data-dir=/d"], ["--data_dir", "/d"]):
        assert mcmc.trainer_data_dir(["mcmc", "--data-factor", "4", *args]) == Path("/d")
    with pytest.raises(SystemExit):
        mcmc.trainer_data_dir(["mcmc", "--data-factor", "4"])


def test_examples_dir_refuses_other_commit(tmp_path: Path) -> None:
    _, commit = mcmc.installed_gsplat()
    with pytest.raises(SystemExit, match="not a git checkout"):
        mcmc.examples_dir(tmp_path)
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run([*git, "init", "-q"], check=True)  # noqa: S603
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "x"], check=True)  # noqa: S603
    with pytest.raises(SystemExit, match=f"installed gsplat is {commit}"):
        mcmc.examples_dir(tmp_path / ".")


def test_finetune_and_compact_defaults_are_the_paper_setting() -> None:
    """The runner passes steps, batch size, step offset and the GaussianSpa/erank steps; everything else is the
    commands' defaults. The codec and loss settings are those of the paper's fine-tuning run, so a changed default must
    fail here instead of silently changing the paper run."""
    from dataclasses import asdict, fields

    from ffsplat.compaction.compact import CompactConfig
    from ffsplat.finetuning.fine_tune import FinetuneConfig
    from ffsplat.training.trainer import TrainConfig

    ft, cp = FinetuneConfig(), CompactConfig()
    shared = {"test_every": 8, "ssim_lambda": 0.2, "random_bkgd": False, "means_lr": 1.6e-4,
              "scales_lr": 5e-3, "opacities_lr": 5e-2, "quats_lr": 1e-3, "sh0_lr": 2.5e-3, "shN_lr": 2.5e-3 / 20}  # fmt: skip
    for cfg in (ft, cp):
        assert {k: getattr(cfg, k) for k in shared} == shared
    assert (ft.max_steps, ft.batch_size, ft.global_step_offset) == (4000, 8, 40_000)
    assert (cp.max_steps, cp.batch_size, cp.global_step_offset) == (10_000, 1, 0)
    assert asdict(ft.sog_xt) == {
        "image_codec": "webp", "webp_lossless": True, "webp_quality": 100, "webp_method": 4, "webp_exact": True,
        "webp_threads": 1, "align_multiple": 8, "plas_min_block_size": 8, "means_quant_max_u16": 65535,
        "opacities_quant_max": 255, "scales_quant_max": 255, "quat_quant_max": 99, "f_dc_quant_max": 255,
        "f_rest_centroids_quant_max": 99, "f_rest_centroids_range_mode": "coeff45", "sh_centroid_sort": "plas",
        "num_sh_clusters": 65536, "sh_cluster_divisor": 8, "min_sh_clusters": 64, "max_sh_clusters": 65536,
        "layout_feat_means_b0_weight": 0.2, "layout_feat_means_b1_weight": 1.0, "layout_feat_scales_weight": 0.0,
        "layout_feat_quats_weight": 0.0, "layout_feat_opacities_weight": 0.0,
    }  # fmt: skip
    assert asdict(ft.sog_xt_train) == {
        "train_roundtrip": True, "save_container_at_eval": True, "final_layout_refresh": False,
        "aux_warmup_start_frac": 0.35, "aux_warmup_frac": 0.25, "aux_post_layout_refresh_warmup_frac": 0.0,
        "quat_tv_lambda": 1e-2, "opacities_tv_lambda": 1e-4, "scales_tv_lambda": 1e-4, "means_bytes_tv_lambda": 1e-4,
        "f_dc_tv_lambda": 1e-4, "f_rest_centroids_tv_lambda": 0.0, "quat_jpeg_q": None, "quat_residual_l1_lambda": 0.0,
        "quat_jpeg_rate_lambda": 0.0, "quat_residual_rate_lambda": 0.0, "quat_residual_rate_tv_beta": 0.0,
        "structure_refresh_steps": [0], "layout_refresh_steps": [], "vq_refresh_steps": [], "range_refresh_steps": [],
        "covsym_on_layout_refresh": True, "covsym_step_fracs": [0.6, 0.8], "covsym_steps": [],
        "covsym_sign_mode": "optimize", "covsym_max_iters": 8, "covsym_driver": "plas", "covsym_min_blur_radius": 1,
    }  # fmt: skip
    compaction = {"budget": None, "total_prune_ratio": None, "prune_ratio1": None, "prune_ratio2": None,
                  "spa_interval": 50, "spa_start_step": 200, "spa_stop_step": 5000, "spa_rho": 5e-4,
                  "erank_start_step": 0, "erank_stop_step": 5000, "erank_thinning_weight": 1.0,
                  "erank_weight": 0.01}  # fmt: skip
    own = {k: v for k, v in asdict(cp).items() if k not in {f.name for f in fields(TrainConfig)}}
    assert own == compaction  # the fields CompactConfig adds to the training config: exactly these
