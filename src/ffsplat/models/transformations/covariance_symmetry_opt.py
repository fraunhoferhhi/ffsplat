from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast, override

import torch

from ..covariance_symmetry_opt import (
    SignMode,
    optimize_covariance_symmetry_grid,
    plas_like_covariance_symmetry_opt,
)
from ..fields import Field
from .base import Transformation

if TYPE_CHECKING:
    from ..fields import Operation


class CovarianceSymmetryOptimize(Transformation):
    @staticmethod
    @override
    def apply(
        params: dict[str, Any], parentOp: Operation, verbose: bool = False, **kwargs: Any
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        input_fields = parentOp.input_fields

        quats = input_fields["quaternions"].data
        scales = input_fields["scales"].data
        active_mask = input_fields["active_mask"].data

        sign_mode = params.get("sign_mode")
        if sign_mode is None:
            raise ValueError("covariance_symmetry_optimize requires sign_mode")
        sign_mode_t = str(sign_mode)
        # cast to the literal SignMode type for the callee
        sign_mode_t = cast(SignMode, sign_mode_t)
        if sign_mode_t not in {"canonical_w", "optimize"}:
            raise ValueError(f"Unsupported sign_mode: {sign_mode_t}")

        max_iters = int(params.get("max_iters", 8))
        driver = str(params.get("driver", "local"))
        min_blur_radius = int(params.get("min_blur_radius", 1))
        round_to_int = bool(params.get("round_to_int", True))
        proxy_quantize_max = float(params.get("proxy_quantize_max", 255.0))

        if driver == "plas":
            quats_opt, scales_opt, stats = plas_like_covariance_symmetry_opt(
                quats,
                scales,
                active_mask,
                max_inner_iters=max_iters,
                min_blur_radius=min_blur_radius,
                sign_mode=sign_mode_t,
                round_to_int=round_to_int,
                proxy_quantize_max=proxy_quantize_max,
                verbose=verbose,
            )
        else:
            quats_opt, scales_opt, stats = optimize_covariance_symmetry_grid(
                quats,
                scales,
                active_mask,
                max_iters=max_iters,
                sign_mode=sign_mode_t,
                round_to_int=round_to_int,
                proxy_quantize_max=proxy_quantize_max,
                verbose=verbose,
            )

        new_fields: dict[str, Field] = {
            "quaternions": Field(quats_opt, parentOp),
            "scales": Field(scales_opt, parentOp),
            "covsym_tv_per_iter": Field(torch.tensor(stats.tv_per_iter, dtype=torch.float32), parentOp),
            "covsym_flips_per_iter": Field(torch.tensor(stats.flips_per_iter, dtype=torch.int32), parentOp),
            "covsym_iter_ms": Field(torch.tensor(stats.iter_ms, dtype=torch.float32), parentOp),
        }
        return new_fields, []

    @staticmethod
    def describe(
        params: dict[str, Any],
        inputs: dict[str, Field] | None = None,
        outputs: dict[str, Field] | None = None,
    ) -> str | None:
        mode = params.get("sign_mode", "?")
        driver = params.get("driver", "local")
        if driver == "plas":
            return (
                f"PLAS-like multi-scale covariance symmetry optimization (mode={mode}). "
                "Optimizes against blurred targets at decreasing blur radii, "
                f"then refines against the unblurred target."
            )
        iters = params.get("max_iters", 8)
        return (
            f"Optimize per-primitive (scales, quaternions) symmetry (mode={mode}). "
            f"`max_iters`={iters} specifies the maximum number of full iterations; "
            "each full iteration performs both parity updates (two parity passes)."
        )

    @staticmethod
    def get_dynamic_params(params: dict[str, Any]) -> list[dict[str, Any]]:
        params.setdefault("max_iters", 8)
        params.setdefault("min_blur_radius", 1)
        params.setdefault("driver", "local")
        params.setdefault("round_to_int", True)
        params.setdefault("proxy_quantize_max", 255.0)
        out: list[dict[str, Any]] = [
            {
                "label": "sign_mode",
                "type": "dropdown",
                "values": ["canonical_w", "optimize"],
            },
            {
                "label": "round_to_int",
                "type": "bool",
            },
            {
                "label": "proxy_quantize_max",
                "type": "number",
                "min": 1.0,
                "max": 255.0,
                "step": 1.0,
                "dtype": float,
            },
            {
                "label": "driver",
                "type": "dropdown",
                "values": ["local", "plas"],
            },
        ]

        # Append PLAS-specific knobs only when driver==plas to keep UI minimal.
        if str(params.get("driver", "local")) == "plas":
            out.append({
                "label": "min_blur_radius",
                "type": "number",
                "min": 1,
                "max": 256,
                "step": 1,
                "dtype": int,
            })

        out.append({
            "label": "max_iters",
            "type": "number",
            "min": 1,
            "max": 32,
            "step": 1,
            "dtype": int,
        })
        return out

    @staticmethod
    def emit_stats(
        *,
        params: dict[str, Any],
        inputs: dict[str, Field],
        outputs: dict[str, Field],
        level: str,
    ) -> dict[str, Any] | None:
        _ = inputs
        if level == "off":
            return None
        tv = outputs.get("covsym_tv_per_iter")
        flips = outputs.get("covsym_flips_per_iter")
        iter_ms = outputs.get("covsym_iter_ms")
        if tv is None or flips is None or iter_ms is None:
            return None
        tv_list = tv.data.detach().cpu().tolist()
        flips_list = flips.data.detach().cpu().tolist()
        ms_list = iter_ms.data.detach().cpu().tolist()
        return {
            "sign_mode": params.get("sign_mode"),
            "max_iters": params.get("max_iters"),
            "round_to_int": params.get("round_to_int", True),
            "proxy_quantize_max": params.get("proxy_quantize_max", 255.0),
            "tv_initial": tv_list[0] if tv_list else None,
            "tv_final": tv_list[-1] if tv_list else None,
            "tv_per_iter": tv_list,
            "flips_per_iter": flips_list,
            "iter_ms": ms_list,
        }
