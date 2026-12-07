"""The MCMC trainer's cameras (gsplat's parser with exact K, or the Blender adapter) equal ffsplat's, all 21 scenes.

Needs the datasets (KISS_GS_DATA_ROOT, layout of scripts/kiss_gs/reproduce.py), pycolmap and gsplat's examples
(GSPLAT_EXAMPLES); skipped otherwise. CPU only.
"""

import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from ffsplat.datasets.blenderparser import BlenderParser
from ffsplat.datasets.colmapparser import ColmapParser
from ffsplat.datasets.dataset import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "kiss_gs"))
import mcmc  # ty: ignore[unresolved-import]
import reproduce  # ty: ignore[unresolved-import]

DATA_ROOT = os.environ.get("KISS_GS_DATA_ROOT")
pytestmark = pytest.mark.skipif(not DATA_ROOT, reason="KISS_GS_DATA_ROOT not set")
SCENES = [(dataset, scene) for dataset, d in reproduce.DATASETS.items() for scene in d.scenes]
SIZES = {"Garden": (1297, 840), "Counter": (1558, 1038), "Truck": (979, 546), "Playroom": (1264, 832),
         "Lego": (800, 800)}  # fmt: skip


@pytest.fixture(scope="module")
def gsplat_colmap() -> types.ModuleType:
    pytest.importorskip("pycolmap")
    try:
        examples = mcmc.examples_dir(os.environ.get("GSPLAT_EXAMPLES"))
    except SystemExit as e:
        pytest.skip(str(e))
    sys.path.insert(0, str(examples))
    import datasets.colmap as dc  # ty: ignore[unresolved-import]

    mcmc.patch_exact_k(dc)
    return dc


@pytest.mark.parametrize(("dataset", "scene"), SCENES)
def test_trainer_cameras_equal_ffsplat(gsplat_colmap: types.ModuleType, dataset: str, scene: str) -> None:
    data_dir = str(reproduce.scene_dir(Path(str(DATA_ROOT)), dataset, scene))
    if dataset == reproduce.SYNTHETIC:
        return check_blender(data_dir, scene)
    factor = reproduce.train_factor(dataset, scene)
    g = gsplat_colmap.Parser(data_dir=data_dir, factor=factor, normalize=False, test_every=8, load_exposure=False)
    f = ColmapParser(data_dir, factor=factor, test_every=8, quiet=True, disable_progress=True)
    assert g.image_names == f.image_names
    assert [Path(p).name for p in g.image_paths] == [Path(p).name for p in f.image_paths]
    assert [n for i, n in enumerate(g.image_names) if i % 8 == 0] == [f.image_names[i] for i in f.test_indices]
    for cg, cf in zip(g.camera_ids, f.camera_ids, strict=True):
        np.testing.assert_allclose(g.Ks_dict[cg], f.Ks_dict[cf], rtol=1e-12)
    np.testing.assert_allclose(g.camtoworlds, f.camtoworlds, atol=1e-6)
    # Both trainers render at the loaded image's size. ffsplat's imsize_dict (HTML viewer only) can be 1 px short:
    # int(3286 * (822 / 3286)) = 821 for Bicycle.
    assert set(g.imsize_dict.values()) == {Image.open(g.image_paths[0]).size}
    if scene in SIZES:
        assert set(g.imsize_dict.values()) == {SIZES[scene]}


def check_blender(data_dir: str, scene: str) -> None:
    import gsplat.rendering

    rasterization = gsplat.rendering.rasterization
    adapter = types.SimpleNamespace()
    try:
        mcmc.use_blender(adapter)
    finally:
        gsplat.rendering.rasterization = rasterization
    p = adapter.Parser(data_dir=data_dir, factor=1, normalize=False, test_every=8, load_exposure=True)
    f = BlenderParser(data_dir, quiet=True)
    train, test = adapter.Dataset(p, split="train"), adapter.Dataset(p, split="val")
    assert (len(train), len(test), p.num_cameras) == (100, 200, 300)
    assert [p.image_names[i] for i in test.indices] == [f"r_{i}" for i in range(200)]
    assert set(p.imsize_dict.values()) == {SIZES.get(scene, (800, 800))}
    train_positions = f.camtoworlds[f.train_indices, :3, 3]  # train cameras only (ffsplat's: train + test)
    assert p.scene_scale == pytest.approx(np.linalg.norm(train_positions - train_positions.mean(0), axis=1).max())
    item, ref = test[3], Dataset(f, "test")[3]
    assert item["camera_idx"] == 103
    np.testing.assert_array_equal(item["camtoworld"], ref["camtoworld"])
    np.testing.assert_array_equal(item["K"], ref["K"])
    np.testing.assert_allclose(item["image"], ref["image"] * 255, rtol=1e-6)
    assert item["image"].max() == 255  # white background
