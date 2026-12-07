import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from ffsplat.coding.scene_decoder import decode_gaussians
from ffsplat.models.gaussians import Gaussians

# Published KISS-GS scene, SOG-XT planes + meta.json; origin and licence: tests/data/README.md
CHAIR_SOG_XT = Path(__file__).parent / "data" / "SyntheticNeRF-Chair-8k"  # 8,000 Gaussians


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason="needs a CUDA device")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


def random_scene(count: int, *, sh_degree: int = 3, seed: int = 0) -> Gaussians:
    """A scene of `count` random Gaussians on the CPU: activated scales and opacities, unit quaternions."""
    gen = torch.Generator().manual_seed(seed)
    return Gaussians.from_tensor_components(
        means=torch.randn((count, 3), generator=gen),
        quaternions=torch.nn.functional.normalize(torch.randn((count, 4), generator=gen), dim=-1),
        scales=torch.exp(torch.randn((count, 3), generator=gen) - 3),
        opacities=torch.rand((count, 1), generator=gen),
        sh=torch.randn((count, (sh_degree + 1) ** 2, 3), generator=gen) * 0.3,
    )


@pytest.fixture(scope="session")
def device() -> torch.device:
    """CUDA if there is a GPU, else the CPU: for tests whose code runs on either."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="session")
def chair() -> Gaussians:
    """The Chair fixture decoded once per session (on the GPU if there is one); tests must not modify it."""
    return decode_gaussians(CHAIR_SOG_XT, "SOG-XT", verbose=False)


@pytest.fixture(scope="session")
def chair_ply(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The Chair fixture as a 3DGS-INRIA ply, decoded once per session (on the GPU if there is one)."""
    from ffsplat.cli import convert as convert_cli

    ply = tmp_path_factory.mktemp("chair") / "point_cloud.ply"
    cfg = convert_cli._build_parser().parse_args([
        "--input", str(CHAIR_SOG_XT), "--input-format", "SOG-XT",
        "--output", str(ply), "--output-format", "3DGS-INRIA.ply", "--quiet",
    ])  # fmt: skip
    convert_cli._run(cfg)
    return ply


@pytest.fixture(scope="session")
def chair_dataset(tmp_path_factory: pytest.TempPathFactory, chair_ply: Path) -> Path:
    """A Blender-layout dataset of the Chair fixture rendered by the trainer's own cameras: 8 train and 2 test views
    of 64x64 on a circle (GPU; use with the gpu marker)."""
    from ffsplat.training.trainer import TrainConfig, Trainer

    root = tmp_path_factory.mktemp("chair_dataset")
    for split, angles in (("train", range(0, 360, 45)), ("test", (20, 200))):
        (root / split).mkdir()
        frames = []
        for i, deg in enumerate(angles):
            eye = np.array([3 * math.cos(math.radians(deg)), 0.5, 3 * math.sin(math.radians(deg))])
            z = eye / np.linalg.norm(eye)  # Blender cameras look along -z
            x = np.cross([0.0, 1.0, 0.0], z) / np.linalg.norm(np.cross([0.0, 1.0, 0.0], z))
            c2w = np.eye(4)
            c2w[:3] = np.stack([x, np.cross(z, x), z, eye], 1)
            frames.append({"file_path": f"./{split}/r_{i}", "transform_matrix": c2w.tolist()})
            Image.new("RGBA", (64, 64)).save(root / split / f"r_{i}.png")
        (root / f"transforms_{split}.json").write_text(json.dumps({"camera_angle_x": 1.0, "frames": frames}))

    render_dir = tmp_path_factory.mktemp("chair_dataset_render")
    trainer = Trainer(
        TrainConfig(input=str(chair_ply), dataset_path=str(root), output=str(render_dir), eval_data_factor=1)
    )
    means, quats, scales, opacities, colors = trainer.training_splats(0)
    for dataset in (trainer.trainset, trainer.valset):
        for i in range(len(dataset)):
            cam = {"camtoworlds": dataset[i]["camtoworld"][None].cuda(), "Ks": dataset[i]["K"][None].cuda()}
            with torch.no_grad():
                rgb, alpha, _ = trainer.rasterize(
                    means=means, quats=quats, scales=scales, opacities=opacities, colors=colors, **cam,
                    width=64, height=64, sh_degree=3,
                )  # fmt: skip
            rgba = (torch.cat([rgb[0].clamp(0, 1), alpha[0]], -1) * 255).round().byte()
            Image.fromarray(rgba.cpu().numpy()).save(dataset.parser.image_paths[dataset.indices[i]])
    return root
