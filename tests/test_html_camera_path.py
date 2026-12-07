from __future__ import annotations

import math

from ffsplat.html_camera_path import prepare_authored_camera_tour


def _identity_quaternions(count: int) -> list[list[float]]:
    return [[0.0, 0.0, 0.0, 1.0] for _ in range(count)]


def test_preparation_repairs_an_interleaved_capture_and_preserves_the_anchor() -> None:
    # Two half-height passes stored round-robin. The authored order jumps by
    # roughly a diameter on every step; build-time preparation must undo that
    # ordering before smoothing it.
    ring = [[math.cos(index * math.tau / 8), 0.2 * (index % 2), math.sin(index * math.tau / 8)] for index in range(8)]
    interleaved = [ring[index] for index in (0, 4, 1, 5, 2, 6, 3, 7)]
    track = {
        "name": "dataset-views",
        "duration": 2.8,
        "turnaroundTime": 1.4,
        "loopMode": "loop",
        "views": {
            "position": interleaved,
            "rotation": _identity_quaternions(len(interleaved)),
            "fov": [50.0] * len(interleaved),
        },
    }

    prepared = prepare_authored_camera_tour(track)

    assert prepared["version"] == 1
    assert prepared["playback"] == "ping-pong"
    assert prepared["duration"] == 2.8
    assert len(prepared["waypoints"]["position"]) == len(interleaved)
    assert prepared["waypoints"]["position"][0] == interleaved[0]
    assert prepared["waypoints"]["forward"][0] == [0.0, 0.0, -1.0]
    assert prepared["waypoints"]["fov"][0] == 50.0
    assert prepared["preparation"]["order"] != "original"


def test_preparation_does_not_wrap_smoothing_across_an_open_seam() -> None:
    track = {
        "duration": 2.0,
        "turnaroundTime": 1.0,
        "loopMode": "loop",
        "views": {
            "position": [[float(index), 0.0, 0.0] for index in range(6)],
            "rotation": _identity_quaternions(6),
            "fov": [40.0, 41.0, 42.0, 43.0, 44.0, 90.0],
        },
    }

    prepared = prepare_authored_camera_tour(track)

    # The first pose is exact by contract. The second point must not be pulled
    # towards the remote final camera as loop-wrapped smoothing would do.
    assert prepared["waypoints"]["position"][0] == [0.0, 0.0, 0.0]
    assert prepared["waypoints"]["position"][1][0] < 2.0
    assert prepared["waypoints"]["fov"][1] < 50.0


def test_preparation_anchors_sample_zero_to_the_authored_reset_view() -> None:
    track = {
        "duration": 2.0,
        "turnaroundTime": 1.0,
        "loopMode": "loop",
        "views": {
            "position": [[2.0, 1.0, -2.0], [0.0, 1.0, -2.0], [-2.0, 1.0, -2.0]],
            "rotation": _identity_quaternions(3),
            "fov": [47.0, 48.0, 49.0],
        },
    }
    reset = {"position": [2.0, 1.0, -2.0], "target": [0.0, 0.0, 0.0], "fov": 47.0}

    prepared = prepare_authored_camera_tour(track, reset_pose=reset)

    expected = [-2.0, -1.0, 2.0]
    length = math.hypot(*expected)
    assert prepared["waypoints"]["position"][0] == reset["position"]
    assert prepared["waypoints"]["forward"][0] == [value / length for value in expected]
    assert prepared["waypoints"]["fov"][0] == reset["fov"]
