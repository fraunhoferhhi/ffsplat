from __future__ import annotations

import time


def optimize_png_bytes_job(args: tuple[bytes, int, int]) -> bytes:
    payload, level, zopfli_iterations = args
    import oxipng

    optimized = oxipng.optimize_from_memory(
        payload,
        level=int(level),
        strip=oxipng.StripChunks.all(),
        deflate=oxipng.Deflaters.zopfli(iterations=int(zopfli_iterations)),
        filter=[oxipng.RowFilter.Brute],
        fast_evaluation=False,
        force=True,
        bit_depth_reduction=False,
        color_type_reduction=False,
        palette_reduction=False,
        grayscale_reduction=False,
    )
    return optimized


def optimize_png_bytes_job_timed(args: tuple[bytes, int, int]) -> tuple[bytes, float]:
    start = time.perf_counter()
    optimized = optimize_png_bytes_job(args)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return optimized, elapsed_ms
