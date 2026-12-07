from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import torch

from ffsplat.containers import sog_xt_plane_paths, write_archive_container, write_sog_xt_metadata
from ffsplat.html_camera_path import prepare_authored_camera_tour
from ffsplat.html_viewer import ViewerScene, write_html_viewer
from ffsplat.html_viewer_settings import default_viewer_settings_payload
from ffsplat.storage import SceneContainer, TensorByteStorage


def _metadata() -> dict[str, Any]:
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


def _archive(tmp_path: Path) -> tuple[Path, dict[str, bytes]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    metadata = _metadata()
    container = SceneContainer(TensorByteStorage())
    container.set("container_meta.yaml", torch.tensor([1], dtype=torch.uint8))
    write_sog_xt_metadata(container, metadata)
    payloads = {"meta.json": container.get("meta.json").numpy().tobytes()}
    for index, path in enumerate(sog_xt_plane_paths(metadata).values(), start=1):
        payload = bytes(range(index))
        container.set(path, torch.tensor(list(payload), dtype=torch.uint8))
        payloads[path] = payload
    archive_path = tmp_path / "scene.sog-xt"
    write_archive_container(container, archive_path)
    return archive_path, payloads


def _source(document: str) -> dict[str, Any]:
    prefix = "source: "
    start = document.index(prefix) + len(prefix)
    end = document.index(",\n          features:", start)
    return json.loads(document[start:end])


def _scenes(
    archives: list[tuple[str, Path]], settings_by_name: dict[str, dict[str, Any]] | None = None
) -> list[ViewerScene]:
    return [
        ViewerScene(name, path, {**default_viewer_settings_payload(), **(settings_by_name or {}).get(name, {})})
        for name, path in archives
    ]


def _template_value(document: str, prefix: str, suffix: str) -> Any:
    start = document.index(prefix) + len(prefix)
    end = document.index(suffix, start)
    return json.loads(document[start:end])


def test_write_html_viewer_extracts_portable_semantic_scene_assets(tmp_path: Path) -> None:
    archive_path, payloads = _archive(tmp_path)
    destination = tmp_path / "viewer" / "truck.html"

    write_html_viewer(destination=destination, scenes=_scenes([("scene", archive_path)]))

    assets = destination.parent / "truck.sog-xt.assets"
    expected_paths = {destination, destination.parent / "index.js", assets / "scene.json", assets / "meta.json"}
    expected_paths.update(assets / path for path in payloads if path != "meta.json")
    assert {path for path in destination.parent.rglob("*") if path.is_file()} == expected_paths

    manifest = json.loads((assets / "scene.json").read_text(encoding="utf-8"))
    assert manifest["version"] == 1
    assert manifest["metadata"] == {"url": "meta.json", "bytes": len(payloads["meta.json"])}
    assert manifest["planes"] == {
        "mask": {"url": "active_mask.webp", "bytes": 1},
        "positionCoarse": {"url": "means_bytes_1.webp", "bytes": 2},
        "positionDetail": {"url": "means_bytes_0.webp", "bytes": 3},
        "baseColor": {"url": "f_dc.webp", "bytes": 4},
        "opacity": {"url": "opacities.webp", "bytes": 5},
        "scales": {"url": "scales.webp", "bytes": 6},
        "rotations": {"url": "quaternions.webp", "bytes": 7},
        "shCentroids": {"url": "f_rest_centroids.webp", "bytes": 8},
        "shLabels": {"url": "f_rest_labels.webp", "bytes": 9},
    }
    assert all((assets / path).read_bytes() == payload for path, payload in payloads.items())

    document = destination.read_text(encoding="utf-8")
    assert _source(document)["manifestUrl"] == "truck.sog-xt.assets/scene.json"
    assert 'await import("./index.js");' in document
    assert "Upload the index.js generated alongside this HTML file." in document
    assert "contentUrl" not in document
    assert "viewerVariant" not in document


def test_write_html_viewer_bundles_the_same_manifest_with_data_urls(tmp_path: Path) -> None:
    archive_path, payloads = _archive(tmp_path)
    destination = tmp_path / "truck.html"
    extracted_destination = tmp_path / "extracted" / "truck.html"

    write_html_viewer(destination=destination, scenes=_scenes([("scene", archive_path)]), bundled=True)
    write_html_viewer(destination=extracted_destination, scenes=_scenes([("scene", archive_path)]))

    assert not (destination.parent / "index.js").exists()
    assert not (destination.parent / "truck.sog-xt.assets").exists()
    source = _source(destination.read_text(encoding="utf-8"))
    assert source["kind"] == "embedded"
    manifest = source["manifest"]
    assert isinstance(manifest, dict)
    assert manifest["version"] == 1
    extracted_manifest = json.loads(
        (extracted_destination.parent / "truck.sog-xt.assets" / "scene.json").read_text(encoding="utf-8")
    )
    assert manifest["metadata"]["bytes"] == extracted_manifest["metadata"]["bytes"]
    assert {name: asset["bytes"] for name, asset in manifest["planes"].items()} == {
        name: asset["bytes"] for name, asset in extracted_manifest["planes"].items()
    }
    assert manifest["metadata"]["bytes"] == len(payloads["meta.json"])
    assert manifest["metadata"]["url"] == "data:application/json;base64," + base64.b64encode(
        payloads["meta.json"]
    ).decode("ascii")
    for semantic_name, asset in manifest["planes"].items():
        assert asset["url"].startswith("data:image/webp;base64,")
        encoded = asset["url"].removeprefix("data:image/webp;base64,")
        plane_path = sog_xt_plane_paths(_metadata())[semantic_name]
        assert base64.b64decode(encoded) == payloads[plane_path]


def test_write_html_viewer_accepts_a_directory_container(tmp_path: Path) -> None:
    archive_path, _ = _archive(tmp_path / "source")
    directory_path = tmp_path / "scene-directory"
    with ZipFile(archive_path) as archive:
        archive.extractall(directory_path)

    archive_destination = tmp_path / "archive" / "scene.html"
    directory_destination = tmp_path / "directory" / "scene.html"
    write_html_viewer(destination=archive_destination, scenes=_scenes([("scene", archive_path)]))
    write_html_viewer(destination=directory_destination, scenes=_scenes([("scene", directory_path)]))

    archive_assets = archive_destination.parent / "scene.sog-xt.assets"
    directory_assets = directory_destination.parent / "scene.sog-xt.assets"
    archive_files = {
        path.relative_to(archive_assets): path.read_bytes() for path in archive_assets.rglob("*") if path.is_file()
    }
    directory_files = {
        path.relative_to(directory_assets): path.read_bytes() for path in directory_assets.rglob("*") if path.is_file()
    }
    assert directory_files == archive_files


def test_write_html_viewer_injects_settings_and_features(tmp_path: Path) -> None:
    archive_path, _ = _archive(tmp_path)
    destination = tmp_path / "scene.html"
    settings = {"scene": {"position": [1, 2, 3], "rotation": [0, 0, 0, 1]}}

    write_html_viewer(
        destination=destination,
        scenes=_scenes([("scene", archive_path)], {"scene": settings}),
        features_payload={"attributeToggles": False},
    )

    document = destination.read_text(encoding="utf-8")
    assert _source(document)["scene"] == settings["scene"]
    assert 'settings: {"camera":' in document
    assert 'features: {"attributeToggles":false}' in document


def test_write_html_viewer_injects_optional_branding(tmp_path: Path) -> None:
    archive_path, _ = _archive(tmp_path)
    branded_destination = tmp_path / "branded.html"
    unbranded_destination = tmp_path / "unbranded.html"

    write_html_viewer(
        destination=branded_destination,
        scenes=_scenes([("scene", archive_path)]),
        branding_payload={
            "mark": "KISS-GS",
            "href": "https://example.com",
            "subtitle": "Research viewer",
        },
    )
    write_html_viewer(destination=unbranded_destination, scenes=_scenes([("scene", archive_path)]))

    branded_document = branded_destination.read_text(encoding="utf-8")
    unbranded_document = unbranded_destination.read_text(encoding="utf-8")
    assert 'branding: {"mark":"KISS-GS","href":"https://example.com","subtitle":"Research viewer"}' in branded_document
    assert "branding: undefined" in unbranded_document


def test_write_multi_scene_html_viewer_uses_unique_extracted_semantic_sources(tmp_path: Path) -> None:
    first_archive, _ = _archive(tmp_path / "first")
    second_archive, _ = _archive(tmp_path / "second")
    destination = tmp_path / "viewer" / "collection.html"
    settings = {
        "XXS/MipNeRF360-Truck": {"scene": {"position": [1, 0, 0], "rotation": [0, 0, 0, 1]}},
        "XS/MipNeRF360-Garden": {"scene": {"position": [2, 0, 0], "rotation": [0, 0, 0, 1]}},
    }

    write_html_viewer(
        destination=destination,
        scenes=_scenes([("XXS/MipNeRF360-Truck", first_archive), ("XS/MipNeRF360-Garden", second_archive)], settings),
        multi_scene=True,
    )

    document = destination.read_text(encoding="utf-8")
    scenes = _template_value(document, "scenes: ", ",\n          source:")
    assert isinstance(scenes, list)
    assert [scene["name"] for scene in scenes] == ["XXS/MipNeRF360-Truck", "XS/MipNeRF360-Garden"]
    assert [scene["source"]["manifestUrl"] for scene in scenes] == [
        "collection.sog-xt.assets/XXS/MipNeRF360-Truck/scene.json",
        "collection.sog-xt.assets/XS/MipNeRF360-Garden/scene.json",
    ]
    assert [scene["settings"]["scene"] for scene in scenes] == [
        settings["XXS/MipNeRF360-Truck"]["scene"],
        settings["XS/MipNeRF360-Garden"]["scene"],
    ]
    for scene_path in ("XXS/MipNeRF360-Truck", "XS/MipNeRF360-Garden"):
        manifest_path = destination.parent / "collection.sog-xt.assets" / scene_path / "scene.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["version"] == 1
        assert manifest["planes"]["positionCoarse"]["bytes"] == 2
    assert (destination.parent / "index.js").exists()
    assert "window.sse" in document


def test_multi_scene_authored_tour_sidecars_deduplicate_identical_tracks(tmp_path: Path) -> None:
    first_archive, _ = _archive(tmp_path / "first")
    second_archive, _ = _archive(tmp_path / "second")
    destination = tmp_path / "viewer" / "collection.html"
    track = {
        "name": "dataset-views",
        "duration": 1.2,
        "turnaroundTime": 0.6,
        "loopMode": "loop",
        "views": {
            "position": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 1.0, 0.0]],
            "rotation": [[0.0, 0.0, 0.0, 1.0]] * 3,
            "fov": [50.0, 50.0, 50.0],
        },
    }
    reset_camera = {
        "position": [0.0, 0.0, 0.0],
        "target": [1.0, 0.0, 0.0],
        "fov": 50.0,
    }
    tour = prepare_authored_camera_tour(track, reset_pose=reset_camera)
    settings = {
        "XXS/Dataset-Scene": {"camera": reset_camera, "authoredTour": tour},
        "XXL/Dataset-Scene": {"camera": reset_camera, "authoredTour": tour},
    }

    write_html_viewer(
        destination=destination,
        scenes=_scenes(
            [
                ("XXS/Dataset-Scene", first_archive),
                ("XXL/Dataset-Scene", second_archive),
            ],
            settings,
        ),
        multi_scene=True,
        authored_tour_sidecars=True,
    )

    document = destination.read_text(encoding="utf-8")
    scenes = _template_value(document, "scenes: ", ",\n          source:")
    references = [scene["settings"]["authoredTour"] for scene in scenes]
    assert references[0] == references[1]
    sidecars = list((destination.parent / "collection.sog-xt.assets" / "tours").glob("*.json"))
    assert len(sidecars) == 1
    payload = json.loads(sidecars[0].read_text(encoding="utf-8"))
    assert references[0] == {
        "url": sidecars[0].relative_to(destination.parent).as_posix(),
        "bytes": sidecars[0].stat().st_size,
    }
    assert payload == tour


def test_bundled_viewer_inlines_the_tour_even_when_sidecars_are_requested(tmp_path: Path) -> None:
    archive_path, _ = _archive(tmp_path)
    destination = tmp_path / "out" / "scene.html"
    tour = {"version": 1, "playback": "ping-pong", "waypoints": {"position": [[0, 0, 0], [1, 0, 0]]}}

    write_html_viewer(
        destination=destination,
        scenes=_scenes([("scene", archive_path)], {"scene": {"authoredTour": tour}}),
        bundled=True,
        authored_tour_sidecars=True,
    )

    settings = _template_value(destination.read_text(encoding="utf-8"), "\n        settings: ", ",\n")
    assert settings["authoredTour"] == tour
    assert sorted(path.name for path in destination.parent.iterdir()) == ["scene.html"]


def test_write_multi_scene_html_viewer_embeds_each_scene_from_the_same_manifest_path(tmp_path: Path) -> None:
    first_archive, payloads = _archive(tmp_path / "first")
    second_archive, _ = _archive(tmp_path / "second")
    destination = tmp_path / "collection.html"

    write_html_viewer(
        destination=destination,
        scenes=_scenes([("first", first_archive), ("second", second_archive)]),
        multi_scene=True,
        bundled=True,
    )

    document = destination.read_text(encoding="utf-8")
    scenes = _template_value(document, "scenes: ", ",\n          source:")
    assert isinstance(scenes, list)
    for scene in scenes:
        source = scene["source"]
        assert source["kind"] == "embedded"
        assert source["manifest"]["metadata"]["url"] == "data:application/json;base64," + base64.b64encode(
            payloads["meta.json"]
        ).decode("ascii")
    assert not (destination.parent / "index.js").exists()
    assert not (destination.parent / "collection.sog-xt.assets").exists()


def test_write_html_viewer_injects_container_explorer_feature(tmp_path: Path) -> None:
    archive_path, _ = _archive(tmp_path)
    destination = tmp_path / "scene.html"

    write_html_viewer(
        destination=destination,
        scenes=_scenes([("scene", archive_path)]),
        features_payload={"explorer": False},
    )

    # Overrides merge onto the defaults rather than replacing them.
    assert 'features: {"attributeToggles":true,"explorer":false}' in destination.read_text(encoding="utf-8")


def test_write_multi_scene_html_viewer_keeps_per_scene_settings_in_bundled_output(tmp_path: Path) -> None:
    first_archive, _ = _archive(tmp_path / "first")
    second_archive, _ = _archive(tmp_path / "second")
    destination = tmp_path / "collection.html"
    settings = {
        "truck": {"scene": {"position": [1, 0, 0], "rotation": [0, 0, 0, 1]}},
        "garden": {"scene": {"position": [2, 0, 0], "rotation": [0, 0, 0, 1]}},
    }

    write_html_viewer(
        destination=destination,
        scenes=_scenes([("truck", first_archive), ("garden", second_archive)], settings),
        multi_scene=True,
        bundled=True,
    )

    document = destination.read_text(encoding="utf-8")
    scenes = _template_value(document, "scenes: ", ",\n          source:")
    assert isinstance(scenes, list)
    assert [scene["source"]["kind"] for scene in scenes] == ["embedded", "embedded"]
    assert [scene["settings"]["scene"] for scene in scenes] == [settings["truck"]["scene"], settings["garden"]["scene"]]


def test_write_multi_scene_html_viewer_omits_camera_tours_when_disabled(tmp_path: Path) -> None:
    first_archive, _ = _archive(tmp_path / "first")
    second_archive, _ = _archive(tmp_path / "second")
    settings = {
        "truck": {"authoredTour": {"version": 1}},
        "garden": {"authoredTour": {"version": 1}},
    }

    enabled_destination = tmp_path / "enabled.html"
    disabled_destination = tmp_path / "disabled.html"
    scene_archives = [("truck", first_archive), ("garden", second_archive)]
    write_html_viewer(
        destination=enabled_destination,
        scenes=_scenes(scene_archives, settings),
        multi_scene=True,
    )
    write_html_viewer(
        destination=disabled_destination,
        scenes=_scenes(scene_archives, settings),
        multi_scene=True,
        features_payload={"cameraTour": False},
    )

    assert "authoredTour" in enabled_destination.read_text(encoding="utf-8")
    assert "authoredTour" not in disabled_destination.read_text(encoding="utf-8")


def test_feature_overrides_merge_onto_defaults(tmp_path: Path) -> None:
    """A single ``--no-*`` flag must not discard the other feature defaults.

    Without ``attributeToggles`` the viewer builds no attribute controller and
    every scene transition fails.
    """
    archive_path, _ = _archive(tmp_path)
    destination = tmp_path / "viewer" / "truck.html"

    write_html_viewer(
        destination=destination,
        scenes=_scenes([("scene", archive_path)]),
        bundled=True,
        features_payload={"showcase": False},
    )

    document = destination.read_text(encoding="utf-8")
    features = _template_value(document, "features: ", ",\n          branding:")
    assert features == {"attributeToggles": True, "showcase": False}
