from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from ffsplat import html_viewer_settings


def _pose(position: tuple[float, float, float], rotation: np.ndarray | None = None) -> np.ndarray:
    pose = np.eye(4)
    pose[:3, 3] = position
    if rotation is not None:
        pose[:3, :3] = rotation
    return pose


def _parser(datatype: str, rotations: list[np.ndarray]) -> SimpleNamespace:
    pose_count = len(rotations)
    return SimpleNamespace(
        datatype=datatype,
        train_indices=np.array([0]),
        test_indices=np.arange(1, pose_count),
        camtoworlds=np.stack([_pose((float(index), 0.0, 0.0), rotation) for index, rotation in enumerate(rotations)]),
        camera_ids=list(range(pose_count)),
        Ks_dict={camera_id: np.eye(3) for camera_id in range(pose_count)},
        imsize_dict=dict.fromkeys(range(pose_count), (2, 2)),
    )


def _axis_angle_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    return html_viewer_settings._axis_angle_rotation(axis, angle)


def _scene_rotation_matrix(settings: dict[str, Any]) -> np.ndarray:
    x, y, z, w = settings["scene"]["rotation"]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def test_dataset_settings_anchor_the_camera_tour_at_the_first_test_pose(monkeypatch) -> None:
    parser = SimpleNamespace(
        datatype="colmap",
        train_indices=np.array([0, 1]),
        test_indices=np.array([1, 2]),
        camtoworlds=np.stack([_pose((1.0, 0.0, 0.0)), _pose((2.00006, 0.0, 0.0)), _pose((4.0, 0.0, 0.0))]),
        camera_ids=[0, 1, 2],
        Ks_dict={
            camera_id: np.array([[500.0, 0.0, 256.0], [0.0, 500.0, 256.0], [0.0, 0.0, 1.0]]) for camera_id in range(3)
        },
        imsize_dict=dict.fromkeys(range(3), (512, 512)),
    )
    monkeypatch.setattr(html_viewer_settings, "_load_dataset_parser", lambda _: parser)
    monkeypatch.setattr(html_viewer_settings, "focus_point_fn", lambda _: np.zeros(3))

    settings = html_viewer_settings.build_dataset_viewer_settings_payload(Path("/dataset"))

    assert settings == html_viewer_settings.build_dataset_viewer_settings_payload(Path("/dataset"))
    camera = settings["camera"]
    assert isinstance(camera, dict)
    assert np.isclose(camera["fov"], 54.22489285591149)
    assert camera["position"] == [-2.00006, 0.0, 0.0]
    assert camera["target"] == [0.0, 0.0, 0.0]
    assert settings["scene"] == {"position": [0.0, 0.0, 0.0], "rotation": [0.0, 0.0, 1.0, 0.0]}
    tour = settings["authoredTour"]
    assert "animTracks" not in settings
    assert tour["playback"] == "ping-pong"
    assert tour["duration"] == 0.8
    assert tour["legDuration"] == 0.4
    # The tour starts exactly at the reset view, aimed at the scene focus.
    assert tour["waypoints"]["position"][0] == camera["position"]
    assert tour["waypoints"]["forward"][0] == [1.0, 0.0, 0.0]
    assert tour["waypoints"]["fov"][0] == camera["fov"]
    assert len(tour["waypoints"]["position"]) == 3


def test_dataset_settings_omit_a_camera_tour_for_one_pose(monkeypatch) -> None:
    parser = SimpleNamespace(
        datatype="colmap",
        train_indices=np.array([0]),
        test_indices=np.array([0]),
        camtoworlds=np.stack([_pose((1.0, 0.0, 0.0))]),
        camera_ids=[0],
        Ks_dict={0: np.eye(3)},
        imsize_dict={0: (2, 2)},
    )
    monkeypatch.setattr(html_viewer_settings, "_load_dataset_parser", lambda _: parser)
    monkeypatch.setattr(html_viewer_settings, "focus_point_fn", lambda _: np.zeros(3))

    settings = html_viewer_settings.build_dataset_viewer_settings_payload(Path("/dataset"))

    assert "authoredTour" not in settings


def test_gravity_alignment_rights_a_rolled_capture(monkeypatch) -> None:
    rolled_rotation = _axis_angle_rotation(np.array([0.0, 0.0, 1.0]), np.pi / 2)
    parser = _parser("colmap", [rolled_rotation, rolled_rotation])
    monkeypatch.setattr(html_viewer_settings, "_load_dataset_parser", lambda _: parser)
    monkeypatch.setattr(html_viewer_settings, "focus_point_fn", lambda _: np.zeros(3))

    settings = html_viewer_settings.build_dataset_viewer_settings_payload(Path("/dataset"))
    camera_up = rolled_rotation @ html_viewer_settings._VIEWER_CAMERA_TRACK_ROTATION @ html_viewer_settings._VIEWER_UP
    assert np.allclose(_scene_rotation_matrix(settings) @ camera_up, html_viewer_settings._VIEWER_UP, atol=0.03)

    monkeypatch.setattr(
        html_viewer_settings,
        "_refine_scene_rotation_with_gravity",
        lambda base_scene_rotation, _: base_scene_rotation,
    )
    unrefined_settings = html_viewer_settings.build_dataset_viewer_settings_payload(Path("/dataset"))
    assert not np.allclose(
        _scene_rotation_matrix(unrefined_settings) @ camera_up,
        html_viewer_settings._VIEWER_UP,
        atol=0.03,
    )


def test_blender_datasets_skip_gravity_alignment(monkeypatch) -> None:
    rolled_rotation = _axis_angle_rotation(np.array([0.0, 0.0, 1.0]), np.pi / 2)
    parser = _parser("blender", [rolled_rotation, rolled_rotation])
    monkeypatch.setattr(html_viewer_settings, "_load_dataset_parser", lambda _: parser)
    monkeypatch.setattr(html_viewer_settings, "focus_point_fn", lambda _: np.zeros(3))

    settings = html_viewer_settings.build_dataset_viewer_settings_payload(Path("/dataset"))
    base_scene_rotation = (
        html_viewer_settings._scene_alignment_rotation("blender") @ html_viewer_settings._BASE_SCENE_ROTATION
    )
    expected_rotation = html_viewer_settings._quaternion_list(
        html_viewer_settings._rotation_matrix_to_quaternion(base_scene_rotation)
    )

    assert settings["scene"]["rotation"] == expected_rotation


def test_low_gravity_coherence_falls_back_to_base_rotation(monkeypatch) -> None:
    flipped_rotation = _axis_angle_rotation(np.array([1.0, 0.0, 0.0]), np.pi)
    parser = _parser("colmap", [np.eye(3), flipped_rotation])
    monkeypatch.setattr(html_viewer_settings, "_load_dataset_parser", lambda _: parser)
    monkeypatch.setattr(html_viewer_settings, "focus_point_fn", lambda _: np.zeros(3))

    settings = html_viewer_settings.build_dataset_viewer_settings_payload(Path("/dataset"))
    expected_rotation = html_viewer_settings._quaternion_list(
        html_viewer_settings._rotation_matrix_to_quaternion(html_viewer_settings._BASE_SCENE_ROTATION)
    )

    assert settings["scene"]["rotation"] == expected_rotation


def test_resolve_multi_scene_dataset_path_matches_case_insensitively(tmp_path) -> None:
    truck = tmp_path / "datasets" / "Truck"
    truck.mkdir(parents=True)

    assert (
        html_viewer_settings.resolve_multi_scene_dataset_path(
            "TanksAndTemples-truck", {"TanksAndTemples": truck.parent}
        )
        == truck
    )


def test_resolve_multi_scene_dataset_path_uses_nested_archive_basename(tmp_path) -> None:
    truck = tmp_path / "datasets" / "Truck"
    truck.mkdir(parents=True)

    assert (
        html_viewer_settings.resolve_multi_scene_dataset_path(
            "nested/TanksAndTemples-Truck.sog-xt", {"TanksAndTemples": truck.parent}
        )
        == truck
    )
