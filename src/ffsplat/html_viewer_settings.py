"""Derive HTML viewer settings from an explicit scene dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .datasets.blenderparser import BlenderParser
from .datasets.colmapparser import ColmapParser
from .datasets.traj import focus_point_fn
from .html_camera_path import prepare_authored_camera_tour

# 3DGS scenes come in the COLMAP convention (y down); turning them 180 degrees about z stands them upright
# in the y-up viewer. _BASE_SCENE_QUATERNION is the same rotation.
_BASE_SCENE_ROTATION = np.diag([-1.0, -1.0, 1.0])
_BASE_SCENE_QUATERNION = [0.0, 0.0, 1.0, 0.0]
_BLENDER_SCENE_UP = np.array([0.0, 0.0, 1.0])
_VIEWER_UP = np.array([0.0, 1.0, 0.0])
_VIEWER_CAMERA_TRACK_ROTATION = np.diag([1.0, -1.0, -1.0])
_DATASET_ANIMATION_FRAME_RATE = 30
_DATASET_ANIMATION_SAMPLES_PER_TRANSITION = 6
_DATASET_ANIMATION_DECIMALS = 4
_GRAVITY_COHERENCE_MINIMUM = 0.3


def default_viewer_settings_payload(background_color: list[float] | None = None) -> dict[str, Any]:
    return {
        "camera": {
            "fov": 50.0,
            "position": [2.0, 2.0, -2.0],
            "target": [0.0, 0.0, 0.0],
        },
        "background": {"color": background_color or [0.0, 0.0, 0.0]},
        "scene": {"position": [0.0, 0.0, 0.0], "rotation": _BASE_SCENE_QUATERNION},
    }


def build_dataset_viewer_settings_payload(
    dataset_path: Path,
    background_color: list[float] | None = None,
) -> dict[str, Any]:
    """Center and orient a dataset, anchor its camera at the first test pose and tour its capture poses."""
    parser = _load_dataset_parser(dataset_path)
    focus = focus_point_fn(parser.camtoworlds[parser.train_indices, :3, :4])
    # Start at the first test pose and wrap around through every capture pose.
    anchor_index = int(parser.test_indices[0])
    camera_indices = [*range(anchor_index, len(parser.camtoworlds)), *range(anchor_index)]
    scene_alignment = _scene_alignment_rotation(parser.datatype)
    base_scene_rotation = scene_alignment @ _BASE_SCENE_ROTATION
    scene_rotation = base_scene_rotation
    if parser.datatype == "colmap":
        scene_rotation = _refine_scene_rotation_with_gravity(base_scene_rotation, parser.camtoworlds)
    camera_index = camera_indices[0]
    camera_pose = parser.camtoworlds[camera_index]
    camera_id = parser.camera_ids[camera_index]
    scene_translation = -(scene_rotation @ focus)
    camera_position = scene_rotation @ camera_pose[:3, 3] + scene_translation

    camera_settings = {
        "fov": _camera_fov_degrees(parser.Ks_dict[camera_id], parser.imsize_dict[camera_id]),
        "position": _vector_list(camera_position),
        "target": [0.0, 0.0, 0.0],
    }
    settings = default_viewer_settings_payload(background_color)
    settings["camera"] = camera_settings
    settings["scene"] = {
        "position": _vector_list(scene_translation),
        "rotation": _quaternion_list(_rotation_matrix_to_quaternion(scene_rotation)),
    }
    animation_track = _build_dataset_animation_track(
        parser,
        scene_rotation=scene_rotation,
        scene_translation=scene_translation,
        camera_indices=camera_indices,
    )
    if animation_track is not None:
        settings["authoredTour"] = prepare_authored_camera_tour(animation_track, reset_pose=camera_settings)
    return settings


def resolve_multi_scene_dataset_path(scene_name: str, dataset_roots: dict[str, Path]) -> Path | None:
    """Resolve a Dataset-Scene archive name below a configured dataset root."""
    scene_name = Path(scene_name).name.removesuffix(".sog-xt")
    if "-" not in scene_name:
        return None
    dataset_name, scene_suffix = scene_name.split("-", 1)
    root = dataset_roots.get(dataset_name)
    if root is None:
        return None
    for child in root.iterdir():
        if child.is_dir() and child.name.lower() == scene_suffix.lower():
            return child
    return None


def _load_dataset_parser(dataset_path: Path) -> BlenderParser | ColmapParser:
    if (dataset_path / "transforms_train.json").exists():
        return BlenderParser(str(dataset_path), quiet=True)
    return ColmapParser(str(dataset_path), disable_progress=True, quiet=True)


def _scene_alignment_rotation(datatype: str) -> np.ndarray:
    if datatype == "blender":
        return _rotation_between(_BLENDER_SCENE_UP, _VIEWER_UP)
    return np.eye(3)


def _refine_scene_rotation_with_gravity(base_scene_rotation: np.ndarray, camtoworlds: np.ndarray) -> np.ndarray:
    camera_up_vectors = base_scene_rotation @ camtoworlds[:, :3, :3] @ _VIEWER_CAMERA_TRACK_ROTATION @ _VIEWER_UP
    estimated_gravity = camera_up_vectors.mean(axis=0)
    coherence = float(np.linalg.norm(estimated_gravity))
    if coherence < _GRAVITY_COHERENCE_MINIMUM:
        return base_scene_rotation

    estimated_gravity /= coherence
    gravity_rotation = _rotation_between(estimated_gravity, _VIEWER_UP)
    return np.asarray(gravity_rotation @ base_scene_rotation, dtype=float)


def _build_dataset_animation_track(
    parser: BlenderParser | ColmapParser,
    *,
    scene_rotation: np.ndarray,
    scene_translation: np.ndarray,
    camera_indices: list[int],
) -> dict[str, Any] | None:
    if len(camera_indices) < 2:
        return None

    segment_duration = _DATASET_ANIMATION_SAMPLES_PER_TRANSITION / _DATASET_ANIMATION_FRAME_RATE
    turnaround_time = (len(camera_indices) - 1) * segment_duration
    positions: list[list[float]] = []
    rotations: list[list[float]] = []
    fovs: list[float] = []
    for camera_index in camera_indices:
        pose = parser.camtoworlds[camera_index, :3, :4]
        camera_id = parser.camera_ids[camera_index]
        position = scene_rotation @ pose[:3, 3] + scene_translation
        rotation = _rotation_matrix_to_quaternion(scene_rotation @ pose[:3, :3] @ _VIEWER_CAMERA_TRACK_ROTATION)
        fov = _camera_fov_degrees(parser.Ks_dict[camera_id], parser.imsize_dict[camera_id])
        if not positions:
            positions.append(_vector_list(position))
            rotations.append(_quaternion_list(rotation))
            fovs.append(fov)
        else:
            positions.append(_rounded_vector_list(position, digits=_DATASET_ANIMATION_DECIMALS))
            rotations.append(_rounded_quaternion_list(rotation, digits=_DATASET_ANIMATION_DECIMALS))
            fovs.append(_rounded_float(fov, digits=_DATASET_ANIMATION_DECIMALS))

    return {
        "duration": _rounded_float(turnaround_time * 2.0, digits=_DATASET_ANIMATION_DECIMALS),
        "loopMode": "loop",
        "turnaroundTime": _rounded_float(turnaround_time, digits=_DATASET_ANIMATION_DECIMALS),
        "views": {"position": positions, "rotation": rotations, "fov": fovs},
    }


def _rotation_between(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source = source / np.linalg.norm(source)
    target = target / np.linalg.norm(target)
    dot = float(np.clip(np.dot(source, target), -1.0, 1.0))
    if dot > 1 - 1e-8:
        return np.eye(3)
    if dot < -1 + 1e-8:
        axis = np.cross(source, np.array([1.0, 0.0, 0.0]))
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(source, np.array([0.0, 0.0, 1.0]))
        axis /= np.linalg.norm(axis)
        return _axis_angle_rotation(axis, np.pi)
    axis = np.cross(source, target)
    axis /= np.linalg.norm(axis)
    angle = float(np.arccos(dot))
    return _axis_angle_rotation(axis, angle)


def _axis_angle_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    x, y, z = axis
    c = np.cos(angle)
    s = np.sin(angle)
    one_c = 1 - c
    return np.array([
        [c + x * x * one_c, x * y * one_c - z * s, x * z * one_c + y * s],
        [y * x * one_c + z * s, c + y * y * one_c, y * z * one_c - x * s],
        [z * x * one_c - y * s, z * y * one_c + x * s, c + z * z * one_c],
    ])


def _camera_fov_degrees(intrinsics: np.ndarray, image_size: tuple[int, int]) -> float:
    return float(np.degrees(2 * np.arctan(image_size[1] / (2 * intrinsics[1, 1]))))


def _rotation_matrix_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    trace = np.trace(rotation)
    if trace > 0:
        scale = np.sqrt(trace + 1.0) * 2
        quaternion = np.array([
            (rotation[2, 1] - rotation[1, 2]) / scale,
            (rotation[0, 2] - rotation[2, 0]) / scale,
            (rotation[1, 0] - rotation[0, 1]) / scale,
            0.25 * scale,
        ])
    elif rotation[0, 0] > rotation[1, 1] and rotation[0, 0] > rotation[2, 2]:
        scale = np.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2
        quaternion = np.array([
            0.25 * scale,
            (rotation[0, 1] + rotation[1, 0]) / scale,
            (rotation[0, 2] + rotation[2, 0]) / scale,
            (rotation[2, 1] - rotation[1, 2]) / scale,
        ])
    elif rotation[1, 1] > rotation[2, 2]:
        scale = np.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2
        quaternion = np.array([
            (rotation[0, 1] + rotation[1, 0]) / scale,
            0.25 * scale,
            (rotation[1, 2] + rotation[2, 1]) / scale,
            (rotation[0, 2] - rotation[2, 0]) / scale,
        ])
    else:
        scale = np.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2
        quaternion = np.array([
            (rotation[0, 2] + rotation[2, 0]) / scale,
            (rotation[1, 2] + rotation[2, 1]) / scale,
            0.25 * scale,
            (rotation[1, 0] - rotation[0, 1]) / scale,
        ])
    return np.asarray(quaternion / np.linalg.norm(quaternion), dtype=float)


def _vector_list(vector: np.ndarray) -> list[float]:
    return [float(value) for value in vector]


def _quaternion_list(quaternion: np.ndarray) -> list[float]:
    return [float(value) for value in quaternion]


def _rounded_float(value: float, *, digits: int) -> float:
    return round(float(value), digits)


def _rounded_vector_list(vector: np.ndarray, *, digits: int) -> list[float]:
    return [_rounded_float(value, digits=digits) for value in vector]


def _rounded_quaternion_list(quaternion: np.ndarray, *, digits: int) -> list[float]:
    return [_rounded_float(value, digits=digits) for value in quaternion]
