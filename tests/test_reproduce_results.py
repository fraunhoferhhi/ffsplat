"""The paper's reference numbers of the KISS-GS runner against its tables, and the results table (CPU only)."""

import csv
import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "kiss_gs"))
import reproduce  # ty: ignore[unresolved-import]


def test_paper_metrics_cover_the_tables() -> None:
    with reproduce.PAPER_CSV.open() as f:
        rows = list(csv.DictReader(f))
    keys = {(r["dataset"], r["scene"], r["level"], r["stage"]) for r in rows}
    expected = {(d, s, level.name, stage) for d, ds in reproduce.DATASETS.items() for s in ds.scenes
                for level in reproduce.levels(d) for stage in ("compact", "convert", "ft4000")}  # fmt: skip
    assert len(rows) == len(keys) == len(expected) == 21 * 8 * 3
    assert keys == expected
    for r in rows:
        level = next(x for x in reproduce.levels(r["dataset"]) if x.name == r["level"])
        assert (r["paper_point"], r["alias"], int(r["primitives"])) == (
            str(level.point or ""),
            level.alias,
            level.budget,
        )


def test_collect_and_write_results(tmp_path: Path) -> None:
    for stage, psnr in (("compact", 26.0), ("ft4000", 25.9), ("other", 26.1)):  # other: a dir the paper lacks
        d = tmp_path / "MipNeRF360/Garden/256k" / stage
        d.mkdir(parents=True)
        (d / "done.json").write_text(json.dumps({"seconds": 12.34, "input": None, "finished": 1.0}))
        metrics = {"psnr": psnr, "ssim": 0.78, "lpips": 0.27, "size_bytes": 4_000_000, "primitives": 256_000}
        (d / "eval.json").write_text(json.dumps(metrics))
    (tmp_path / "MipNeRF360/Garden/256k/convert").mkdir()  # not evaluated yet: no row
    rows = reproduce.collect_results(tmp_path)
    assert [(r["level"], r["paper_point"], r["alias"], r["stage"], r["seconds"]) for r in rows] == [
        ("256k", 3, "M", "compact", 12.3),
        ("256k", 3, "M", "ft4000", 12.3),
        ("256k", 3, "M", "other", 12.3),
    ]
    reproduce.write_results(rows, tmp_path / "results.csv")
    with (tmp_path / "results.csv").open() as f:
        out = {r["stage"]: r for r in csv.DictReader(f)}
    ft = out["ft4000"]  # paper: 25.7985 dB, 3944100 B
    assert (ft["paper_psnr"], ft["d_psnr"], ft["paper_size_bytes"], ft["d_size_bytes"]) == (
        "25.7985",
        "0.1015",
        "3944100",
        "55900",
    )
    assert out["compact"]["paper_psnr"] == "25.8440"
    assert (out["other"]["paper_psnr"], out["other"]["d_psnr"]) == ("", "")


def test_eval_published_download_only(tmp_path: Path) -> None:
    """Local asset dir and file:// base, sha256 check, default selection = the paper points, interrupted unpacking."""
    assets = tmp_path / "assets"
    assets.mkdir()
    entries = []
    for level in reproduce.levels("SyntheticNeRF"):  # 8k (not in the paper), 16k, ..., max
        name = f"SyntheticNeRF-Lego-{level.name}"
        with zipfile.ZipFile(assets / f"{name}.zip", "w") as z:
            z.writestr(f"{name}/meta.json", "{}")
        sha = hashlib.sha256((assets / f"{name}.zip").read_bytes()).hexdigest()
        entries.append({"dataset": "SyntheticNeRF", "scene": "Lego", "budget": level.name, "paper_point": level.point,
                        "alias": level.alias, "asset": f"{name}.zip", "sha256": sha})  # fmt: skip
    (assets / "scenes.json").write_text(json.dumps(entries))
    script = reproduce.HERE / "eval_published.py"
    for base, level in ((assets.as_uri(), []), (str(assets), ["--level", "*"])):
        cmd = [sys.executable, str(script), "--data-root", str(tmp_path), "--output", str(tmp_path / "out"),
               "--base-url", base, "--scene", "lego", "--download-only", *level]  # fmt: skip
        subprocess.run(cmd, check=True, capture_output=True)  # noqa: S603
        names = {p.name for p in (tmp_path / "out/scenes").iterdir()}
        assert names == {f"SyntheticNeRF-Lego-{x.name}" for x in reproduce.levels("SyntheticNeRF") if level or x.point}
    # a changed asset replaces the unpacked scene and its result
    with zipfile.ZipFile(assets / "SyntheticNeRF-Lego-16k.zip", "w") as z:
        z.writestr("SyntheticNeRF-Lego-16k/meta.json", "{}")
        z.writestr("SyntheticNeRF-Lego-16k/new.webp", "")
    entries[1]["sha256"] = hashlib.sha256((assets / "SyntheticNeRF-Lego-16k.zip").read_bytes()).hexdigest()
    (assets / "scenes.json").write_text(json.dumps(entries))
    (tmp_path / "out/results").mkdir()
    (tmp_path / "out/results/SyntheticNeRF-Lego-16k.json").write_text("{}")
    subprocess.run(cmd, check=True, capture_output=True)  # noqa: S603
    assert (tmp_path / "out/scenes/SyntheticNeRF-Lego-16k/new.webp").exists()
    assert not (tmp_path / "out/results/SyntheticNeRF-Lego-16k.json").exists()
    # an unpacking that was interrupted (left in <name>.part) is redone
    scene = tmp_path / "out/scenes/SyntheticNeRF-Lego-16k"
    scene.rename(scene.with_name(scene.name + ".part"))
    subprocess.run(cmd, check=True, capture_output=True)  # noqa: S603
    assert sorted(p.name for p in scene.iterdir()) == ["meta.json", "new.webp"]
    assert not scene.with_name(scene.name + ".part").exists()
    entries[0]["sha256"] = "0" * 64
    (assets / "scenes.json").write_text(json.dumps(entries))
    cmd[cmd.index("--output") + 1] = str(tmp_path / "out2")
    assert "checksum mismatch" in subprocess.run(cmd, capture_output=True, text=True).stderr  # noqa: S603
    assert not (tmp_path / "out2/assets/SyntheticNeRF-Lego-8k.zip").exists()  # checked before it is moved into place
