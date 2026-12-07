from __future__ import annotations

import math


def resolve_square_cluster_count_from_divisor(
    *,
    num_primitives: int,
    cluster_divisor: int,
    min_clusters: int | None = None,
    max_clusters: int | None = None,
    side_multiple: int = 8,
) -> int:
    uncapped_target = int(num_primitives // cluster_divisor)
    raw_side = math.isqrt(int(uncapped_target))
    side = raw_side - (raw_side % int(side_multiple))

    if min_clusters is not None:
        min_side = math.isqrt(int(min_clusters))
        if min_side * min_side < int(min_clusters):
            min_side += 1
        min_side = min_side + (-min_side % int(side_multiple))
        side = max(side, int(min_side))

    if max_clusters is not None:
        max_side = (math.isqrt(int(max_clusters)) // int(side_multiple)) * int(side_multiple)
        side = min(side, int(max_side))

    resolved = int(side * side)
    if min_clusters is not None and resolved < int(min_clusters):
        raise ValueError(
            "cluster_divisor could not satisfy min/max cluster constraints: "
            f"min_clusters={min_clusters}, max_clusters={max_clusters}, resolved={resolved}"
        )
    if resolved == 0:
        raise ValueError(
            "cluster_divisor produced 0 clusters: "
            f"num_primitives={num_primitives}, cluster_divisor={cluster_divisor}, "
            f"num_primitives//cluster_divisor={uncapped_target}, min_clusters={min_clusters}, max_clusters={max_clusters}, "
            f"grid_side={side}"
        )
    return resolved
