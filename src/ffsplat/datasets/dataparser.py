from abc import ABC
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from jaxtyping import Float


@dataclass
class DataParser(ABC):
    """Abstract data parser class"""

    data_dir: str
    datatype: str
    image_names: list[str] = field(default_factory=list)
    image_paths: list[str] = field(default_factory=list)
    camera_ids: list[int] = field(default_factory=list)
    Ks_dict: dict[int, Float[np.ndarray, "3 3"]] = field(default_factory=dict)
    params_dict: dict[int, Float[np.ndarray, " 4"] | Float[np.ndarray, " 0"]] = field(default_factory=dict)
    imsize_dict: dict[int, tuple[int, int]] = field(default_factory=dict)
    mask_dict: dict[int, Float[np.ndarray, "N M"] | None] = field(default_factory=dict)
    # undistortion maps and crop, only for cameras with distortion params
    mapx_dict: dict[int, Float[np.ndarray, "N M"]] = field(default_factory=dict)
    mapy_dict: dict[int, Float[np.ndarray, "N M"]] = field(default_factory=dict)
    roi_undist_dict: dict[int, Sequence[int]] = field(default_factory=dict)
    camtoworlds: Float[np.ndarray, "N 4 4"] = field(default_factory=lambda: np.empty((0, 4, 4)))
    scene_scale: float = 0.0
    train_indices: Float[np.ndarray, " N"] = field(default_factory=lambda: np.empty(0, dtype=int))
    test_indices: Float[np.ndarray, " N"] = field(default_factory=lambda: np.empty(0, dtype=int))
