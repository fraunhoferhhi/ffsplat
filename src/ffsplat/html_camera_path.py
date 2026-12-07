"""Prepare compact authored camera paths before HTML publication.

The browser still evaluates the spline and its arc-length clock, but capture
order repair and Gaussian smoothing belong here: they are deterministic export
work and their result is shared by every compression tier of a logical scene.
"""

from __future__ import annotations

import math
from statistics import median
from typing import Any

DEFAULT_SMOOTHING_SIGMA = 3.0
OUTPUT_DECIMALS = 4
_CLOSED_PATH_SEAM_STEPS = 4.0
_JUMPY_MEDIAN_TURN_DEGREES = 45.0
_REQUIRED_IMPROVEMENT = 0.75
_DEINTERLEAVE_STRIDES = (2, 3, 4)
_GREEDY_TURN_WEIGHT = 8.0
_MIN_WAYPOINTS = 8
_TURNAROUND_SECONDS = 0.6

Vec3 = list[float]


def _distance(a: list[float], b: list[float]) -> float:
    return math.dist(a[:3], b[:3])


def _unit_step(a: list[float], b: list[float]) -> Vec3 | None:
    step = [b[index] - a[index] for index in range(3)]
    length = math.hypot(*step)
    return [value / length for value in step] if length > 0 else None


def _median_turn_degrees(points: list[Vec3], order: list[int]) -> float:
    if len(order) < 3:
        return 0.0
    headings = [
        _unit_step(points[order[index]], points[order[(index + 1) % len(order)]]) for index in range(len(order))
    ]
    angles: list[float] = []
    for index, first in enumerate(headings):
        second = headings[(index + 1) % len(headings)]
        if first is None or second is None:
            continue
        dot = max(-1.0, min(1.0, sum(a * b for a, b in zip(first, second, strict=True))))
        angles.append(math.degrees(math.acos(dot)))
    return float(median(angles)) if angles else 0.0


def _nearest_neighbour_scale(points: list[Vec3]) -> float:
    distances = [
        min(_distance(point, other) for other_index, other in enumerate(points) if other_index != index)
        for index, point in enumerate(points)
    ]
    return float(median(distances)) or 1.0


def _turn_penalized_order(points: list[Vec3]) -> list[int]:
    centroid = [sum(point[axis] for point in points) / len(points) for axis in range(3)]
    start = max(range(len(points)), key=lambda index: _distance(points[index], centroid))
    scale = _nearest_neighbour_scale(points) * _GREEDY_TURN_WEIGHT
    order = [start]
    remaining = set(range(len(points))) - {start}
    heading: Vec3 | None = None
    while remaining:
        current = points[order[-1]]

        costs: list[tuple[float, int]] = []
        for candidate in remaining:
            step = _unit_step(current, points[candidate])
            turn = (
                0.0
                if heading is None
                else scale * (1.0 - sum(a * b for a, b in zip(step or [0, 0, 0], heading, strict=True)))
            )
            costs.append((_distance(current, points[candidate]) + turn, candidate))
        chosen = min(costs)[1]
        heading = _unit_step(current, points[chosen]) or heading
        order.append(chosen)
        remaining.remove(chosen)
    return order


def _rotate_to_anchor(order: list[int]) -> list[int]:
    at = order.index(0)
    return order[at:] + order[:at]


def _smoothest_order(points: list[Vec3]) -> tuple[list[int], str]:
    original = list(range(len(points)))
    original_score = _median_turn_degrees(points, original)
    if len(points) < _MIN_WAYPOINTS or original_score <= _JUMPY_MEDIAN_TURN_DEGREES:
        return original, "original"
    candidates = [
        (
            [index for phase in range(stride) for index in range(phase, len(points), stride)],
            f"deinterleave{stride}",
        )
        for stride in _DEINTERLEAVE_STRIDES
    ]
    candidates.append((_turn_penalized_order(points), "turn-penalized"))
    best_order, best_strategy, best_score = original, "original", original_score
    for candidate, strategy in candidates:
        score = _median_turn_degrees(points, candidate)
        if score < best_score:
            best_order, best_strategy, best_score = _rotate_to_anchor(candidate), strategy, score
    if best_score <= original_score * _REQUIRED_IMPROVEMENT:
        return best_order, best_strategy
    return original, "original"


def _path_closes(positions: list[Vec3]) -> bool:
    if len(positions) < 3:
        return True
    median_step = float(median(_distance(positions[index - 1], positions[index]) for index in range(1, len(positions))))
    return median_step == 0 or _distance(positions[-1], positions[0]) <= _CLOSED_PATH_SEAM_STEPS * median_step


def _smooth_series(values: list[list[float]], sigma: float, loop: bool) -> list[list[float]]:
    if sigma <= 0 or len(values) < 3:
        return [list(value) for value in values]
    radius = math.ceil(3 * sigma)
    weights = [math.exp(-(offset * offset) / (2 * sigma * sigma)) for offset in range(-radius, radius + 1)]
    weight_total = sum(weights)
    result: list[list[float]] = []
    for value_index, value in enumerate(values):
        components: list[float] = []
        for component_index in range(len(value)):
            total = 0.0
            for offset, weight in zip(range(-radius, radius + 1), weights, strict=True):
                source = (
                    (value_index + offset) % len(values) if loop else min(len(values) - 1, max(0, value_index + offset))
                )
                total += values[source][component_index] * weight
            components.append(total / weight_total)
        result.append(components)
    return result


def _normalize(value: list[float]) -> Vec3:
    length = math.hypot(*value) or 1.0
    return [component / length for component in value]


def _forward_from_quaternion(quaternion: list[float]) -> Vec3:
    length = math.hypot(*quaternion) or 1.0
    x, y, z, w = (component / length for component in quaternion)
    # Rotate camera-local -Z by an xyzw quaternion, matching camera-tour.ts.
    uv = [-y, x, 0.0]
    uuv = [-z * x, -z * y, x * x + y * y]
    return [2 * (w * uv[0] + uuv[0]), 2 * (w * uv[1] + uuv[1]), -1 + 2 * uuv[2]]


def _rounded(values: list[list[float]], *, preserve_first: bool = True) -> list[list[float]]:
    return [
        list(value) if preserve_first and index == 0 else [round(component, OUTPUT_DECIMALS) for component in value]
        for index, value in enumerate(values)
    ]


def prepare_authored_camera_tour(
    track: dict[str, Any],
    *,
    reset_pose: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return a finalized, compact path from a procedural animation track."""
    views = track.get("views") or {}
    raw_positions = [list(map(float, value)) for value in views.get("position", [])]
    raw_rotations = [list(map(float, value)) for value in views.get("rotation", [])]
    raw_fovs = [float(value) for value in views.get("fov", [])]
    if len(raw_positions) < 2 or len(raw_positions) != len(raw_rotations):
        raise ValueError("Authored camera tours require at least two matching positions and rotations.")
    if raw_fovs and len(raw_fovs) != len(raw_positions):
        raise ValueError("Authored camera tour fovs must match the waypoint count.")

    order, strategy = _smoothest_order(raw_positions)
    positions = [raw_positions[index] for index in order]
    forwards = [_forward_from_quaternion(raw_rotations[index]) for index in order]
    fovs = [[raw_fovs[index]] for index in order] if raw_fovs else []
    wrap = track.get("loopMode") == "loop" and _path_closes(positions)
    positions = _smooth_series(positions, DEFAULT_SMOOTHING_SIGMA, wrap)
    forwards = [_normalize(value) for value in _smooth_series(forwards, DEFAULT_SMOOTHING_SIGMA, wrap)]
    if fovs:
        fovs = _smooth_series(fovs, DEFAULT_SMOOTHING_SIGMA, wrap)

    # Reset and sample zero are one authored view. Dataset export traditionally
    # aims Reset at the fitted scene focus rather than retaining the first test
    # camera's exact optical axis, so anchor the prepared path to that complete
    # pose when it is available. This stays build-time work and adds no point.
    reset_position = reset_pose.get("position") if reset_pose else None
    reset_target = reset_pose.get("target") if reset_pose else None
    positions[0] = list(map(float, reset_position or raw_positions[0]))
    if reset_position and reset_target and len(reset_position) >= 3 and len(reset_target) >= 3:
        forwards[0] = _normalize([float(reset_target[index]) - float(reset_position[index]) for index in range(3)])
    else:
        forwards[0] = _normalize(_forward_from_quaternion(raw_rotations[0]))
    if fovs:
        fovs[0] = [float(reset_pose.get("fov", raw_fovs[0])) if reset_pose else raw_fovs[0]]

    leg_duration = float(track.get("turnaroundTime") or float(track["duration"]) / 2.0)
    duration = float(track.get("duration") or leg_duration * 2.0)
    return {
        "version": 1,
        "playback": "ping-pong",
        "duration": duration,
        "legDuration": leg_duration,
        "turnaroundSeconds": min(_TURNAROUND_SECONDS, leg_duration * 0.15),
        "waypoints": {
            "position": _rounded(positions),
            "forward": _rounded(forwards),
            **(
                {
                    "fov": [
                        value[0] if index == 0 else round(value[0], OUTPUT_DECIMALS) for index, value in enumerate(fovs)
                    ]
                }
                if fovs
                else {}
            ),
        },
        "preparation": {"order": strategy, "smoothingSigma": DEFAULT_SMOOTHING_SIGMA},
    }
