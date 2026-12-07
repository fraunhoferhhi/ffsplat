from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from zipfile import ZIP_STORED, ZipFile

import pytest
import torch

from ffsplat.cli import convert as convert_cli
from ffsplat.cli.format_discovery import discover_output_formats
from ffsplat.coding.scene_decoder import DecodingTemplate, SceneDecoder, decode_gaussians, infer_input_format
from ffsplat.coding.scene_encoder import encode_gaussians_to_memory, encode_gaussians_to_path
from ffsplat.containers import (
    read_sog_xt_metadata,
    sog_xt_plane_paths,
    write_archive_container,
    write_container,
    write_sog_xt_metadata,
)
from ffsplat.models.gaussians import Gaussians
from ffsplat.storage import SceneContainer, TensorByteStorage, ingest_container

EXPECTED_MEMBERS = [
    "active_mask.webp",
    "container_meta.yaml",
    "f_dc.webp",
    "f_rest_centroids.webp",
    "f_rest_labels.webp",
    "means_bytes_0.webp",
    "means_bytes_1.webp",
    "meta.json",
    "opacities.webp",
    "quaternions.webp",
    "scales.webp",
]
CONTAINER_METADATA = b"container_identifier: smurfx\n"
# What `convert --output-format SOG-XT` writes: the planes and meta.json, which describes the container.
ENCODED_MEMBERS = [name for name in EXPECTED_MEMBERS if name != "container_meta.yaml"]


def _metadata() -> dict[str, object]:
    return {
        "version": 1,
        "format": "sog-xt",
        "mask": {"files": ["active_mask.webp"]},
        "means": {"files": ["means_bytes_0.webp", "means_bytes_1.webp"]},
        "opacities": {"files": ["opacities.webp"]},
        "scales": {"files": ["scales.webp"]},
        "quats": {"files": ["quaternions.webp"]},
        "sh0": {"files": ["f_dc.webp"]},
        "shN": {"files": ["f_rest_centroids.webp", "f_rest_labels.webp"]},
    }


def _container() -> SceneContainer:
    container = SceneContainer(TensorByteStorage())
    container.set("container_meta.yaml", torch.tensor(list(CONTAINER_METADATA), dtype=torch.uint8))
    write_sog_xt_metadata(container, _metadata())
    for index, name in enumerate(sog_xt_plane_paths(_metadata()).values(), start=1):
        container.set(name, torch.arange(index, dtype=torch.uint8))
    return container


def _small_scene() -> Gaussians:
    torch.manual_seed(7)
    count = 64
    return Gaussians.from_tensor_components(
        means=torch.randn((count, 3)),
        quaternions=torch.nn.functional.normalize(torch.randn((count, 4)), dim=-1),
        scales=torch.exp(torch.randn((count, 3))),
        opacities=torch.rand((count, 1)),
        sh=torch.randn((count, 16, 3)),
    )


def test_sog_xt_archive_layout_metadata_plane_names_and_bytes(tmp_path: Path) -> None:
    container = _container()
    first_archive = tmp_path / "first.sog-xt"
    second_archive = tmp_path / "second.sog-xt"

    write_archive_container(container, first_archive)
    write_archive_container(container, second_archive)

    expected_sizes = {
        "active_mask.webp": 1,
        "container_meta.yaml": len(CONTAINER_METADATA),
        "means_bytes_0.webp": 3,
        "means_bytes_1.webp": 2,
        "meta.json": len(json.dumps(_metadata(), indent=2).encode("utf-8")),
        "opacities.webp": 5,
        "quaternions.webp": 7,
        "scales.webp": 6,
        "f_dc.webp": 4,
        "f_rest_centroids.webp": 8,
        "f_rest_labels.webp": 9,
    }
    with ZipFile(first_archive) as archive:
        assert archive.namelist() == EXPECTED_MEMBERS
        assert {member.filename: member.file_size for member in archive.infolist()} == expected_sizes
        assert all(member.compress_type == ZIP_STORED for member in archive.infolist())
    assert first_archive.read_bytes() == second_archive.read_bytes()

    loaded = ingest_container(first_archive)
    assert read_sog_xt_metadata(loaded) == _metadata()
    assert sog_xt_plane_paths(_metadata()) == {
        "mask": "active_mask.webp",
        "positionCoarse": "means_bytes_1.webp",
        "positionDetail": "means_bytes_0.webp",
        "baseColor": "f_dc.webp",
        "opacity": "opacities.webp",
        "scales": "scales.webp",
        "rotations": "quaternions.webp",
        "shCentroids": "f_rest_centroids.webp",
        "shLabels": "f_rest_labels.webp",
    }


def test_output_format_selects_container_layout(tmp_path: Path) -> None:
    archive_path = tmp_path / "archive-without-suffix"
    directory_path = tmp_path / "directory.sog-xt"

    write_container(_container(), archive_path, output_format="SOG-XT")
    write_container(_container(), directory_path, output_format="SOG-web-png")
    write_container(_container(), tmp_path / "folder", output_format="SOG-XT", folder=True)

    assert archive_path.is_file()
    assert directory_path.is_dir()
    assert (tmp_path / "folder" / "meta.json").is_file()


@pytest.mark.gpu
def test_generated_sog_xt_archives_are_deterministic(tmp_path: Path) -> None:
    first_archive = tmp_path / "first.sog-xt"
    second_archive = tmp_path / "second-without-suffix"

    for archive_path in (first_archive, second_archive):
        encode_gaussians_to_path(
            _small_scene(),
            destination=archive_path,
            output_format="SOG-XT",
            verbose=False,
        )

    assert first_archive.read_bytes() == second_archive.read_bytes()
    with ZipFile(first_archive) as archive:
        assert archive.namelist() == ENCODED_MEMBERS

    assert infer_input_format(first_archive) == "SOG-XT"
    assert discover_output_formats()[0] == "SOG-XT"


@pytest.mark.gpu
def test_cli_converts_sog_xt_and_reads_suffixless_archive(monkeypatch, tmp_path: Path) -> None:
    input_archive = tmp_path / "input.sog-xt"
    output_archive = tmp_path / "converted"
    encode_gaussians_to_path(
        _small_scene(),
        destination=input_archive,
        output_format="SOG-XT",
        verbose=False,
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "ffsplat convert",
            "--input",
            str(input_archive),
            "--output",
            str(output_archive),
            "--output-format",
            "SOG-XT",
            "--device",
            "cpu",
            "--quiet",
        ],
    )
    convert_cli.main()

    assert output_archive.is_file()
    with ZipFile(output_archive) as archive:
        assert archive.namelist() == ENCODED_MEMBERS
    container = ingest_container(output_archive)
    metadata = read_sog_xt_metadata(container)
    assert metadata["profile"] == "SOG-XT"

    decoded = decode_gaussians(output_archive, "SOG-XT", verbose=False)
    assert decoded.means.data.shape == (64, 3)


@pytest.mark.gpu
def test_cli_convert_copies_no_input_files_into_the_output(monkeypatch, tmp_path: Path) -> None:
    """Converting a container folder writes the output format's files only, none of the input container's."""
    source = tmp_path / "source"  # point_cloud.ply + container_meta.yaml
    encode_gaussians_to_path(_small_scene(), destination=source, output_format="3DGS-INRIA.ply", verbose=False)
    output = tmp_path / "converted.sog-xt"
    monkeypatch.setattr(sys, "argv", [
        "ffsplat convert", "--input", str(source), "--output", str(output), "--output-format", "SOG-XT",
        "--device", "cpu", "--quiet",
    ])  # fmt: skip
    convert_cli.main()

    with ZipFile(output) as archive:
        assert archive.namelist() == ENCODED_MEMBERS


@pytest.mark.gpu
def test_cli_convert_folder_writes_the_archive_members(monkeypatch, tmp_path: Path) -> None:
    """`--folder` writes the same files as the default ZIP, as a folder."""
    source = tmp_path / "input.sog-xt"
    encode_gaussians_to_path(_small_scene(), destination=source, output_format="SOG-XT", verbose=False)
    for output, extra in ((tmp_path / "scene.sog-xt", []), (tmp_path / "scene", ["--folder"])):
        monkeypatch.setattr(sys, "argv", [
            "ffsplat convert", "--input", str(source), "--output", str(output), "--output-format", "SOG-XT",
            "--device", "cpu", "--quiet", *extra,
        ])  # fmt: skip
        convert_cli.main()

    with ZipFile(tmp_path / "scene.sog-xt") as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    assert sorted(members) == ENCODED_MEMBERS
    assert {path.name: path.read_bytes() for path in (tmp_path / "scene").iterdir()} == members


@pytest.mark.gpu
def test_meta_json_folder_decodes_like_the_encoders_decoding_ops(tmp_path: Path) -> None:
    """A folder of planes + meta.json (the published layout) decodes bit-identically to the encoder's own ops."""
    encoded = encode_gaussians_to_memory(_small_scene(), output_format="SOG-XT")
    params = encoded.decoding_params
    reference = SceneDecoder(
        DecodingTemplate(files=[], ops=copy.deepcopy(params.ops), scene=params.scene), container=encoded.container
    )
    reference.decode(verbose=False)

    assert encoded.container.list() == ENCODED_MEMBERS
    folder = tmp_path / "scene"
    folder.mkdir()
    for key in encoded.container.list():
        (folder / key).write_bytes(encoded.container.get(key, device="cpu").numpy().tobytes())
    assert infer_input_format(folder) == "SOG-XT"

    decoded = decode_gaussians(folder)
    for key, expected in reference.scene.to_tensor_components().items():
        assert torch.equal(decoded.to_tensor_components()[key].cpu(), expected.cpu()), key


@pytest.mark.gpu
def test_sog_xt_encodes_a_scene_with_fewer_distinct_sh_vectors_than_clusters() -> None:
    """Fewer distinct SH vectors than k-means clusters (a re-encoded SOG-XT scene, a tiny scene) leaves clusters
    empty, also the last one of the sorted codebook; the scene still encodes and every splat decodes to its vector."""
    torch.manual_seed(7)
    count, palette = 256, torch.randn((5, 15, 3)) * 0.1  # 5 distinct vectors, 64 clusters
    source = palette.repeat(count // 5 + 1, 1, 1)[:count]
    scene = Gaussians.from_tensor_components(
        means=torch.randn((count, 3)),
        quaternions=torch.nn.functional.normalize(torch.randn((count, 4)), dim=-1),
        scales=torch.exp(torch.randn((count, 3))),
        opacities=torch.rand((count, 1)),
        sh=torch.cat([torch.randn((count, 1, 3)), source], dim=1),
    )
    encoded = encode_gaussians_to_memory(scene, output_format="SOG-XT")
    decoded = decode_gaussians(encoded.container, "SOG-XT", verbose=False).sh.data[:, 1:]

    distance, nearest = (decoded.cpu().reshape(count, 1, 45) - palette.reshape(1, 5, 45)).abs().amax(-1).min(-1)
    assert distance.max() < 0.01  # centroid quantization only
    assert torch.equal(torch.bincount(nearest, minlength=5), torch.tensor([52, 51, 51, 51, 51]))
