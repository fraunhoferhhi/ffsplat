from __future__ import annotations

import json
import os
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast, override

import numpy as np
import torch
import torchvision.io
from PIL import Image

from ...io.images import CodecName, decode_image_bytes, encode_image_bytes, register_avif
from ...io.oxipng_opt import optimize_png_bytes_job, optimize_png_bytes_job_timed
from ...io.ply import decode_ply, decode_ply_bytes, encode_ply, encode_ply_bytes
from ...storage import SceneContainer, tensor_to_bytes
from ...utils.device import default_device
from ..fields import Field
from .base import Transformation
from .metadata_profiles import build_sog_xt_metadata

if TYPE_CHECKING:
    from ...reports.context import ReportContext
    from ..fields import Operation


def _bytes_to_tensor(payload: bytes) -> torch.Tensor:
    return torch.tensor(np.frombuffer(payload, dtype=np.uint8), dtype=torch.uint8)


def _hash_tensor(tensor: torch.Tensor) -> str:
    device_tensor = tensor.detach()
    device_tensor = device_tensor.to("cpu", copy=True) if device_tensor.device.type != "cpu" else device_tensor.clone()
    if not device_tensor.is_contiguous():
        device_tensor = device_tensor.contiguous()
    return sha256(device_tensor.numpy().tobytes()).hexdigest()


def _fingerprint_payload(kind: str, parts: Iterable[str]) -> str:
    hasher = sha256()
    hasher.update(kind.encode("utf-8"))
    for part in parts:
        hasher.update(b"\x00")
        hasher.update(part.encode("utf-8"))
    return hasher.hexdigest()


def _encode_npy_bytes(tensor: torch.Tensor) -> torch.Tensor:
    cpu = tensor.detach().to("cpu")
    if not cpu.is_contiguous():
        cpu = cpu.contiguous()
    buffer = BytesIO()
    np.save(buffer, cpu.numpy(), allow_pickle=False)
    return _bytes_to_tensor(buffer.getvalue())


def _decode_npy_bytes(payload: torch.Tensor) -> torch.Tensor:
    buffer = payload.detach().to("cpu").contiguous().numpy().tobytes()
    array = np.load(BytesIO(buffer), allow_pickle=False)
    return torch.from_numpy(array).to(default_device())


class WriteFile(Transformation):
    @staticmethod
    @override
    def apply(
        params: dict[str, Any],
        parentOp: Operation,
        verbose: bool = False,
        **kwargs: Any,
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        decoding_ops: list[dict[str, Any]] = kwargs.get("decoding_ops", [])
        report_context: ReportContext | None = kwargs.get("report_context")
        container: SceneContainer | None = kwargs.get("container")
        collect_artifacts = report_context is not None and report_context.allow_basic
        decoding_update: list[dict[str, Any]] = []

        def _record_artifact(path_hint: str, *, field: str | None, kind: str | None, size_bytes: int) -> None:
            if collect_artifacts and report_context is not None:
                report_context.add_artifact(path=Path(path_hint), bytes_size=size_bytes, field=field, kind=kind)

        def _write_optional_file(base: str | None, relative: str, data: torch.Tensor) -> Path | None:
            if base is None:
                return None
            target = Path(base) / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(tensor_to_bytes(data))
            return target

        match params:
            case {"type": "ply", "file_path": file_path, "base_path": base_path, "field_prefix": field_prefix}:
                fields_to_write: dict[str, Field] = {}
                read_file_params = {
                    "file_path": file_path,
                    "type": "ply",
                    "field_prefix": field_prefix,
                }
                decoding_update.append({
                    "input_fields": [],
                    "transforms": [{"read_file": read_file_params}],
                })

                for name, field in parentOp.input_fields.items():
                    if field.data.shape[-1] == 1:
                        field.data = field.data.squeeze(-1)
                    fields_to_write[name[len(field_prefix) :]] = field

                ply_fingerprint: str | None = None
                should_skip = False
                if container is not None:
                    fingerprint_parts: list[str] = []
                    params_for_fingerprint = {k: v for k, v in params.items() if k != "base_path"}
                    fingerprint_parts.append(json.dumps(params_for_fingerprint, sort_keys=True))
                    for key in sorted(fields_to_write):
                        tensor = fields_to_write[key].data
                        fingerprint_parts.append(key)
                        fingerprint_parts.append(str(tuple(tensor.shape)))
                        fingerprint_parts.append(str(tensor.dtype))
                        fingerprint_parts.append(_hash_tensor(tensor))
                    ply_fingerprint = _fingerprint_payload("ply", fingerprint_parts)
                    should_skip = container.manifest_should_skip(file_path, ply_fingerprint)

                payload: torch.Tensor | None = None
                if should_skip and container is not None:
                    ply_bytes = container.size_bytes(file_path)
                    cached_payload = container.get(file_path, device="cpu")
                    if base_path is not None:
                        _write_optional_file(base_path, file_path, cached_payload)
                else:
                    payload = encode_ply_bytes(fields=fields_to_write)
                    if container is not None:
                        container.set(file_path, payload)
                        container.update_manifest(file_path, ply_fingerprint, int(payload.numel()))
                        ply_bytes = container.size_bytes(file_path)
                        if base_path is not None:
                            _write_optional_file(base_path, file_path, payload)
                    else:
                        output_file_path = Path(base_path) / Path(file_path)
                        encode_ply(fields=fields_to_write, path=output_file_path)
                        ply_bytes = output_file_path.stat().st_size
                if container is not None and ply_fingerprint is not None:
                    read_file_params["content_sig"] = _content_signature(ply_fingerprint, ply_bytes)
                _record_artifact(
                    file_path if container is not None else str(Path(base_path) / file_path),
                    field=None,
                    kind="ply",
                    size_bytes=ply_bytes,
                )
            case {"type": "npy", "base_path": base_path}:
                for field_name, field_obj in parentOp.input_fields.items():
                    file_path = f"{field_name}.npy"
                    tensor = field_obj.data

                    npy_fingerprint: str | None = None
                    should_skip = False
                    if container is not None:
                        fingerprint_parts = [
                            field_name,
                            str(tuple(tensor.shape)),
                            str(tensor.dtype),
                            _hash_tensor(tensor),
                        ]
                        npy_fingerprint = _fingerprint_payload("npy", fingerprint_parts)
                        should_skip = container.manifest_should_skip(file_path, npy_fingerprint)

                    if should_skip and container is not None:
                        npy_bytes = container.size_bytes(file_path)
                        if base_path is not None:
                            cached_payload = container.get(file_path, device="cpu")
                            _write_optional_file(base_path, file_path, cached_payload)
                    else:
                        payload = _encode_npy_bytes(tensor)
                        npy_bytes = int(payload.numel())
                        if container is not None:
                            container.set(file_path, payload)
                            container.update_manifest(file_path, npy_fingerprint, npy_bytes)
                            if base_path is not None:
                                _write_optional_file(base_path, file_path, payload)
                        else:
                            target = _write_optional_file(base_path, file_path, payload)
                            npy_bytes = len(tensor_to_bytes(payload)) if target is None else target.stat().st_size

                    read_file_params = {
                        "file_path": file_path,
                        "type": "npy",
                        "field_name": field_name,
                    }
                    if container is not None and npy_fingerprint is not None:
                        read_file_params["content_sig"] = _content_signature(npy_fingerprint, int(npy_bytes))

                    _record_artifact(
                        file_path if container is not None else str(Path(base_path) / file_path),
                        field=field_name,
                        kind="npy",
                        size_bytes=int(npy_bytes),
                    )
                    decoding_update.append({
                        "input_fields": [],
                        "transforms": [{"read_file": read_file_params}],
                    })
            case {"type": "image", "candidates": raw_candidates, "base_path": base_path}:
                candidates = list(raw_candidates)
                candidates_config = json.dumps(candidates, sort_keys=True)

                candidate_specs: list[dict[str, Any]] = []
                for candidate in candidates:
                    candidate_specs.append({
                        "image_codec": candidate["image_codec"],
                        "coding_params": candidate.get("coding_params") or {},
                        "oxipng": candidate.get("oxipng") if candidate["image_codec"] == "png" else None,
                    })

                def _candidate_label(spec: dict[str, Any]) -> str:
                    codec = str(spec["image_codec"])
                    if codec == "png" and spec.get("oxipng") is not None:
                        return "png+oxipng"
                    return codec

                best_of_rows: list[dict[str, Any]] = []
                bestof_jobs: list[dict[str, Any]] = []

                for field_name, field_obj in parentOp.input_fields.items():
                    field_data = field_obj.data
                    if field_data.shape[-1] == 1:
                        field_data = field_data.squeeze(-1)
                    image_tensor = field_data.to(torch.uint8)
                    channels = 1 if image_tensor.ndim == 2 else int(image_tensor.shape[-1])

                    selection_fingerprint: str | None = None
                    if container is not None:
                        fingerprint_parts = [
                            field_name,
                            candidates_config,
                            str(tuple(image_tensor.shape)),
                            str(image_tensor.dtype),
                            _hash_tensor(image_tensor),
                        ]
                        selection_fingerprint = _fingerprint_payload("image_best_of", fingerprint_parts)

                    winner_spec: dict[str, Any] | None = None
                    winner_path: str | None = None
                    if container is not None and selection_fingerprint is not None:
                        for spec in candidate_specs:
                            codec = str(spec["image_codec"])
                            path = f"{field_name}.{codec}"
                            if container.manifest_should_skip(path, selection_fingerprint):
                                winner_spec = spec
                                winner_path = path
                                break

                    if (
                        winner_spec is not None
                        and winner_path is not None
                        and container is not None
                        and selection_fingerprint is not None
                    ):
                        image_bytes = container.size_bytes(winner_path)
                        if base_path is not None:
                            cached_tensor = container.get(winner_path, device="cpu")
                            _write_optional_file(base_path, winner_path, cached_tensor)

                        winner_codec = str(winner_spec["image_codec"])
                        read_file_params = {
                            "file_path": winner_path,
                            "type": "image",
                            "image_codec": winner_codec,
                            "field_name": field_name,
                            "channels": channels,
                            "content_sig": _content_signature(selection_fingerprint, image_bytes),
                        }
                        _record_artifact(
                            winner_path,
                            field=field_name,
                            kind=f"image/{winner_codec}",
                            size_bytes=image_bytes,
                        )
                        decoding_update.append({
                            "input_fields": [],
                            "transforms": [{"read_file": read_file_params}],
                        })
                        best_of_rows.append({
                            "field": field_name,
                            "winner": _candidate_label(winner_spec),
                            "sizes_bytes": {_candidate_label(winner_spec): int(image_bytes)},
                            "times_ms": {},
                            "cache_hit": True,
                        })
                        continue

                    for candidate_index, spec in enumerate(candidate_specs):
                        codec = str(spec["image_codec"])
                        file_path = f"{field_name}.{codec}"
                        bestof_jobs.append({
                            "field_name": field_name,
                            "file_path": file_path,
                            "channels": channels,
                            "codec": codec,
                            "coding_params": dict(spec.get("coding_params") or {}),
                            "oxipng": spec.get("oxipng"),
                            "label": _candidate_label(spec),
                            "candidate_index": int(candidate_index),
                            "selection_fingerprint": selection_fingerprint,
                            "image_tensor": image_tensor,
                        })

                def _encode_bestof_one(job: dict[str, Any]) -> dict[str, Any]:
                    start = time.perf_counter()
                    codec = cast(CodecName, job["codec"])
                    payload_tensor = encode_image_bytes(job["image_tensor"], codec, **job["coding_params"])
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                    return {
                        **job,
                        "payload": payload_tensor,
                        "encode_ms": float(elapsed_ms),
                        "optimize_ms": 0.0,
                    }

                encoded_jobs: list[dict[str, Any]]
                if len(bestof_jobs) <= 1:
                    encoded_jobs = [_encode_bestof_one(job) for job in bestof_jobs]
                else:
                    max_workers = min(len(bestof_jobs), os.cpu_count() or 4)
                    with ThreadPoolExecutor(max_workers=max_workers) as encode_pool:
                        encoded_jobs = list(encode_pool.map(_encode_bestof_one, bestof_jobs))

                png_opt_jobs: list[tuple[bytes, int, int]] = []
                png_opt_indices: list[int] = []
                for idx, job in enumerate(encoded_jobs):
                    if job["codec"] != "png" or job["oxipng"] is None:
                        continue
                    oxi = dict(job["oxipng"])
                    level = int(oxi.get("level", 6))
                    zopfli_iterations = int(oxi.get("zopfli_iterations", 15))
                    png_payload_tensor = cast(torch.Tensor, job["payload"])
                    png_opt_jobs.append((
                        png_payload_tensor.cpu().contiguous().numpy().tobytes(),
                        level,
                        zopfli_iterations,
                    ))
                    png_opt_indices.append(idx)

                # one after the other: pyoxipng holds the GIL, a process pool would re-import the caller's script
                for i, job in zip(png_opt_indices, png_opt_jobs, strict=True):
                    optimized, optimize_ms = optimize_png_bytes_job_timed(job)
                    encoded_jobs[i]["payload"] = torch.frombuffer(bytearray(optimized), dtype=torch.uint8)
                    encoded_jobs[i]["optimize_ms"] = float(optimize_ms)

                by_field: dict[str, list[dict[str, Any]]] = {}
                for job in encoded_jobs:
                    by_field.setdefault(str(job["field_name"]), []).append(job)

                for field_name, results in by_field.items():
                    winner = min(
                        results,
                        key=lambda item: (int(item["payload"].numel()), int(item["candidate_index"])),
                    )
                    winner_payload: torch.Tensor = winner["payload"]
                    winner_path = str(winner["file_path"])
                    winner_codec = str(winner["codec"])
                    winner_label = str(winner["label"])

                    winner_size = int(winner_payload.numel())
                    if container is not None:
                        selection_fingerprint = winner["selection_fingerprint"]
                        container.set(winner_path, winner_payload)
                        container.update_manifest(winner_path, selection_fingerprint, winner_size)
                        if base_path is not None:
                            _write_optional_file(base_path, winner_path, winner_payload)
                    else:
                        target = _write_optional_file(base_path, winner_path, winner_payload)
                        winner_size = len(tensor_to_bytes(winner_payload)) if target is None else target.stat().st_size

                    read_file_params = {
                        "file_path": winner_path,
                        "type": "image",
                        "image_codec": winner_codec,
                        "field_name": field_name,
                        "channels": int(winner["channels"]),
                    }
                    selection_fingerprint = winner.get("selection_fingerprint")
                    if container is not None and selection_fingerprint is not None:
                        read_file_params["content_sig"] = _content_signature(selection_fingerprint, winner_size)

                    _record_artifact(
                        winner_path if container is not None else str(Path(base_path) / winner_path),
                        field=field_name,
                        kind=f"image/{winner_codec}",
                        size_bytes=int(winner_size),
                    )
                    decoding_update.append({
                        "input_fields": [],
                        "transforms": [{"read_file": read_file_params}],
                    })

                    sizes_bytes = {str(job["label"]): int(job["payload"].numel()) for job in results}
                    times_ms = {
                        str(job["label"]): float(job["encode_ms"]) + float(job.get("optimize_ms", 0.0))
                        for job in results
                    }
                    best_of_rows.append({
                        "field": field_name,
                        "winner": winner_label,
                        "sizes_bytes": sizes_bytes,
                        "times_ms": times_ms,
                        "cache_hit": False,
                    })

                if report_context is not None and report_context.allow_basic:
                    report_context.add_best_of_image_group({
                        "candidates": [
                            {"label": _candidate_label(spec), "codec": spec["image_codec"]} for spec in candidate_specs
                        ],
                        "rows": best_of_rows,
                    })
            case {"type": "image", "image_codec": codec, "coding_params": coding_params, "base_path": base_path}:
                coding_params_dict = coding_params if isinstance(coding_params, dict) else {}
                oxipng_dict: dict[str, Any] | None = None
                raw_oxipng = params.get("oxipng")
                if codec == "png" and isinstance(raw_oxipng, dict):
                    oxipng_dict = raw_oxipng
                should_oxipng = oxipng_dict is not None
                oxipng_level = 0
                oxipng_zopfli_iterations = 0
                if oxipng_dict is not None:
                    oxipng_level = int(oxipng_dict.get("level", 6))
                    oxipng_zopfli_iterations = int(oxipng_dict.get("zopfli_iterations", 15))
                fingerprint_params = {
                    "coding_params": coding_params_dict,
                    "oxipng": oxipng_dict if should_oxipng else None,
                }
                jobs: list[tuple[torch.Tensor, dict[str, object]]] = []
                job_fields: list[dict[str, Any]] = []

                for field_name, field_obj in parentOp.input_fields.items():
                    field_data = field_obj.data
                    if field_data.shape[-1] == 1:
                        field_data = field_data.squeeze(-1)
                    file_path = f"{field_name}.{codec}"
                    image_tensor = field_data.to(torch.uint8)
                    channels = 1 if image_tensor.ndim == 2 else int(image_tensor.shape[-1])

                    image_fingerprint: str | None = None
                    should_skip = False
                    read_file_params = {
                        "file_path": file_path,
                        "type": "image",
                        "image_codec": codec,
                        "field_name": field_name,
                        "channels": channels,
                    }
                    if container is not None:
                        fingerprint_parts = [
                            field_name,
                            codec,
                            json.dumps(fingerprint_params, sort_keys=True),
                            str(tuple(image_tensor.shape)),
                            str(image_tensor.dtype),
                            _hash_tensor(image_tensor),
                        ]
                        image_fingerprint = _fingerprint_payload("image", fingerprint_parts)
                        should_skip = container.manifest_should_skip(file_path, image_fingerprint)

                    if should_skip and container is not None:
                        image_bytes = container.size_bytes(file_path)
                        if base_path is not None:
                            cached_tensor = container.get(file_path, device="cpu")
                            _write_optional_file(base_path, file_path, cached_tensor)
                    else:
                        jobs.append((image_tensor, dict(coding_params_dict)))
                        job_fields.append({
                            "field_name": field_name,
                            "file_path": file_path,
                            "image_fingerprint": image_fingerprint,
                            "read_file_params": read_file_params,
                        })
                        continue

                    if container is not None and image_fingerprint is not None:
                        read_file_params["content_sig"] = _content_signature(image_fingerprint, image_bytes)
                    _record_artifact(
                        file_path if container is not None else str(Path(base_path) / file_path),
                        field=field_name,
                        kind=f"image/{codec}",
                        size_bytes=image_bytes,
                    )

                    decoding_update.append({
                        "input_fields": [],
                        "transforms": [{"read_file": read_file_params}],
                    })

                def _encode_one(job: tuple[torch.Tensor, dict[str, object]]) -> torch.Tensor:
                    image_tensor, codec_kwargs = job
                    return encode_image_bytes(image_tensor, cast(CodecName, codec), **codec_kwargs)

                encoded_payloads: list[torch.Tensor]
                if len(jobs) <= 1:
                    encoded_payloads = [_encode_one(job) for job in jobs]
                else:
                    max_workers = min(len(jobs), 8, os.cpu_count() or 4)
                    with ThreadPoolExecutor(max_workers=max_workers) as encode_pool:
                        encoded_payloads = list(encode_pool.map(_encode_one, jobs))

                if should_oxipng:
                    optimize_jobs = [
                        (encoded.cpu().contiguous().numpy().tobytes(), oxipng_level, oxipng_zopfli_iterations)
                        for encoded in encoded_payloads
                    ]
                    # one after the other: pyoxipng holds the GIL, a process pool would re-import the caller's script
                    optimized_payloads = [optimize_png_bytes_job(job) for job in optimize_jobs]
                    encoded_payloads = [
                        torch.frombuffer(bytearray(payload), dtype=torch.uint8) for payload in optimized_payloads
                    ]

                for job_info, encoded in zip(job_fields, encoded_payloads, strict=False):
                    file_path = str(job_info["file_path"])
                    read_file_params = dict(job_info["read_file_params"])
                    image_fingerprint = job_info["image_fingerprint"]
                    field_name = str(job_info["field_name"])

                    if container is not None:
                        container.set(file_path, encoded)
                        container.update_manifest(file_path, image_fingerprint, int(encoded.numel()))
                        image_bytes = container.size_bytes(file_path)
                        if base_path is not None:
                            _write_optional_file(base_path, file_path, encoded)
                    else:
                        target = _write_optional_file(base_path, file_path, encoded)
                        image_bytes = len(tensor_to_bytes(encoded)) if target is None else target.stat().st_size

                    if container is not None and image_fingerprint is not None:
                        read_file_params["content_sig"] = _content_signature(image_fingerprint, image_bytes)
                    _record_artifact(
                        file_path if container is not None else str(Path(base_path) / file_path),
                        field=field_name,
                        kind=f"image/{codec}",
                        size_bytes=image_bytes,
                    )

                    decoding_update.append({
                        "input_fields": [],
                        "transforms": [{"read_file": read_file_params}],
                    })
            case {"type": "metadata", "profile": profile, "base_path": base_path, **rest}:
                if profile != "playcanvas-sog-xt":
                    raise ValueError(f"Unknown metadata profile: {profile}")
                file_path = str(rest.get("file_path", "meta.json"))
                meta_bytes = build_sog_xt_metadata(parentOp.input_fields, decoding_ops)
                meta_fingerprint: str | None = None
                should_skip = False
                if container is not None:
                    meta_fingerprint = _fingerprint_payload(
                        "meta",
                        [str(profile), file_path, meta_bytes.decode("utf-8")],
                    )
                    should_skip = container.manifest_should_skip(file_path, meta_fingerprint)

                if should_skip and container is not None:
                    meta_size = container.size_bytes(file_path)
                    if base_path is not None:
                        cached_tensor = container.get(file_path, device="cpu")
                        _write_optional_file(base_path, file_path, cached_tensor)
                else:
                    meta_tensor = _bytes_to_tensor(meta_bytes)
                    if container is not None:
                        container.set(file_path, meta_tensor)
                        container.update_manifest(file_path, meta_fingerprint, int(meta_tensor.numel()))
                        meta_size = container.size_bytes(file_path)
                        if base_path is not None:
                            _write_optional_file(base_path, file_path, meta_tensor)
                    else:
                        target = _write_optional_file(base_path, file_path, meta_tensor)
                        meta_size = len(meta_bytes) if target is None else target.stat().st_size
                _record_artifact(
                    file_path if container is not None else str(Path(base_path) / file_path),
                    field=None,
                    kind="meta",
                    size_bytes=meta_size,
                )
            case _:
                raise ValueError(f"Unknown WriteFile parameters: {params}")

        return {}, decoding_update

    @staticmethod
    def get_dynamic_params(params: dict[str, Any]) -> list[dict[str, Any]]:
        """Get the dynamic parameters for a given transformation type. This might modify the values in params."""
        file_type = params.get("type")

        dynamic_params_config: list[dict[str, Any]] = []

        if file_type == "image":
            if "candidates" in params:
                return []
            dynamic_params_config.append({
                "label": "image_codec",
                "type": "dropdown",
                "values": ["avif", "jpeg", "png", "webp"],
            })
            # coding_params for image file
            dynamic_coding_params: list[dict[str, Any]] = []
            coding_params: dict[str, Any] = params.get("coding_params", {})
            match params["image_codec"]:
                case "avif":
                    # check whether we need to update the coding params default:
                    if not all(key in coding_params for key in ["quality", "chroma", "matrix_coefficients"]):
                        coding_params.clear()
                        coding_params["quality"] = -1
                        coding_params["chroma"] = 444
                        coding_params["matrix_coefficients"] = 0

                    dynamic_coding_params.append({
                        "label": "chroma",
                        "type": "dropdown",
                        "values": ["0", "420", "444"],
                        "data_type": int,
                    })
                    dynamic_coding_params.append({
                        "label": "matrix_coefficients",
                        "type": "dropdown",
                        "values": ["0", "1"],
                        "data_type": int,
                    })
                    dynamic_coding_params.append({
                        "label": "lossless",
                        "type": "bool",
                        "set": "quality",
                        "to": [0, -1],
                    })
                    if params["coding_params"]["quality"] != -1:
                        dynamic_coding_params.append({
                            "label": "quality",
                            "type": "number",
                            "min": 0,
                            "max": 100,
                            "step": 1,
                            "dtype": int,
                        })
                    dynamic_params_config.append({
                        "label": "coding_params",
                        "type": "heading",
                        "params": dynamic_coding_params,
                    })
                case "jpeg":
                    if "quality" not in coding_params:
                        coding_params.clear()
                        coding_params["quality"] = 100
                    dynamic_coding_params.append({
                        "label": "quality",
                        "set": "quality",
                        "type": "number",
                        "min": 0,
                        "max": 100,
                        "step": 1,
                        "dtype": int,
                    })
                    dynamic_params_config.append({
                        "label": "coding_params",
                        "type": "heading",
                        "params": dynamic_coding_params,
                    })
                case "png":
                    if "compression_level" not in coding_params:
                        coding_params.clear()
                        coding_params["compression_level"] = 3
                    dynamic_coding_params.append({
                        "label": "compression",
                        "set": "compression_level",
                        "type": "number",
                        "min": 0,
                        "max": 9,
                        "step": 1,
                        "dtype": int,
                    })
                    dynamic_params_config.append({
                        "label": "coding_params",
                        "type": "heading",
                        "params": dynamic_coding_params,
                    })
                    oxipng_params = params.get("oxipng")
                    if isinstance(oxipng_params, dict):
                        if "level" not in oxipng_params:
                            oxipng_params["level"] = 6
                        if "zopfli_iterations" not in oxipng_params:
                            oxipng_params["zopfli_iterations"] = 15
                        dynamic_params_config.append({
                            "label": "oxipng",
                            "type": "heading",
                            "params": [
                                {
                                    "label": "level",
                                    "type": "number",
                                    "min": 0,
                                    "max": 6,
                                    "step": 1,
                                    "dtype": int,
                                },
                                {
                                    "label": "zopfli_iterations",
                                    "type": "number",
                                    "min": 1,
                                    "max": 50,
                                    "step": 1,
                                    "dtype": int,
                                },
                            ],
                        })
                case "webp":
                    if not all(key in coding_params for key in ["quality", "method", "exact", "lossless"]):
                        coding_params.clear()
                        coding_params["quality"] = 100
                        coding_params["method"] = 6
                        coding_params["exact"] = True
                        coding_params["lossless"] = True
                    dynamic_coding_params.append({
                        "label": "exact",
                        "type": "bool",
                        "values": ["True", "False"],
                    })
                    dynamic_coding_params.append({
                        "label": "lossless",
                        "type": "bool",
                        "values": ["True", "False"],
                    })
                    # filesize-speed tradeoff when lossless
                    dynamic_coding_params.append({
                        "label": "quality",
                        "type": "number",
                        "min": 0,
                        "max": 100,
                        "step": 1,
                        "dtype": int,
                    })
                    # also filesize-speed tradeoff, all compatible with lossless
                    dynamic_coding_params.append({
                        "label": "method",
                        "type": "number",
                        "dtype": int,
                        "min": 0,
                        "max": 6,
                        "step": 1,
                    })
                    dynamic_params_config.append({
                        "label": "coding_params",
                        "type": "heading",
                        "params": dynamic_coding_params,
                    })

                case _:
                    raise ValueError(f"unknown image codec: {params['image_codec']}")
        elif file_type == "metadata":
            if "file_path" not in params:
                params["file_path"] = "meta.json"
            dynamic_params_config.append({
                "label": "file_path",
                "type": "text",
            })

        return dynamic_params_config

    @staticmethod
    def describe(
        params: dict[str, Any],
        inputs: dict[str, Field] | None = None,
        outputs: dict[str, Field] | None = None,
    ) -> str | None:
        file_type = params.get("type")
        file_path = params.get("file_path") or params.get("base_path")
        if file_type == "ply":
            prefix = params.get("field_prefix", "")
            return f"Write tensors with prefix {prefix} to PLY at {file_path}."
        if file_type == "image":
            if "candidates" in params:
                base = params.get("base_path")
                return f"Write input images choosing smallest lossless candidate under {base}."
            codec_val = params.get("image_codec")
            codec = str(codec_val).upper() if codec_val is not None else "IMAGE"
            base = params.get("base_path")
            return f"Write input images as {codec} files under {base}."
        if file_type == "metadata":
            profile = params.get("profile", "playcanvas-sog-xt")
            return f"Emit {profile} metadata JSON at {file_path}."
        return f"Write {file_type} payload to {file_path}."


def _content_signature(fingerprint: str, size_bytes: int) -> str:
    return f"{fingerprint}:{size_bytes}"


def _coerce_image_channels(image: torch.Tensor, channels: int) -> torch.Tensor:
    if channels == 1:
        if image.ndim == 3 and image.shape[-1] in (3, 4):
            return image[..., 0]
        if image.ndim == 3 and image.shape[-1] == 1:
            return image.squeeze(-1)
    return image


class ReadFile(Transformation):
    @staticmethod
    @override
    def apply(
        params: dict[str, Any],
        parentOp: Operation,
        verbose: bool = False,
        **kwargs: Any,
    ) -> tuple[dict[str, Field], list[dict[str, Any]]]:
        new_fields: dict[str, Field] = {}
        decoding_update: list[dict[str, Any]] = []
        container: SceneContainer | None = kwargs.get("container")
        match params:
            case {"file_path": file_path, "type": "ply", "field_prefix": field_prefix}:
                if container is not None:
                    bytes_tensor, fingerprint, size_bytes = container.get_with_signature(file_path, device="cpu")
                    content_sig = _content_signature(fingerprint, size_bytes)
                    ply_fields = decode_ply_bytes(
                        bytes_tensor,
                        field_prefix=field_prefix,
                        storage_key=file_path,
                        size_bytes=size_bytes,
                        content_sig=content_sig,
                    )
                else:
                    ply_fields = decode_ply(file_path=Path(file_path), field_prefix=field_prefix)
                new_fields.update(ply_fields)
            case {"file_path": file_path, "type": "npy", "field_name": field_name}:
                if container is not None:
                    bytes_tensor, fingerprint, size_bytes = container.get_with_signature(file_path, device="cpu")
                    decoded = _decode_npy_bytes(bytes_tensor)
                    content_sig = _content_signature(fingerprint, size_bytes)
                    new_fields[field_name] = Field.from_storage(
                        decoded,
                        key=file_path,
                        size_bytes=size_bytes,
                        content_sig=content_sig,
                        field_name=field_name,
                    )
                else:
                    array = np.load(Path(file_path), allow_pickle=False)
                    new_fields[field_name] = Field.from_file(
                        torch.from_numpy(array).to(default_device()), file_path, field_name
                    )
            case {"file_path": file_path, "type": "image", "image_codec": codec, "field_name": field_name}:
                channels_val = params.get("channels")
                channels = int(channels_val) if channels_val is not None else None
                if container is not None:
                    bytes_tensor, fingerprint, size_bytes = container.get_with_signature(file_path, device="cpu")
                    decoded = decode_image_bytes(bytes_tensor, codec)
                    if channels is not None:
                        decoded = _coerce_image_channels(decoded, channels)
                    content_sig = _content_signature(fingerprint, size_bytes)
                    new_fields[field_name] = Field.from_storage(
                        decoded, key=file_path, size_bytes=size_bytes, content_sig=content_sig, field_name=field_name
                    )
                else:
                    match codec:
                        case "jpeg" | "png":
                            # squeeze away extra dim of gray images, otherwise conflict with transformations expecting 2D images
                            img_field_data = torchvision.io.decode_image(file_path).permute(1, 2, 0).squeeze(-1)
                        case "avif":
                            register_avif()
                            img_field_data = torch.tensor(np.array(Image.open(file_path)))
                        case "webp":
                            img_field_data = torch.tensor(np.array(Image.open(file_path)))
                        case _:
                            raise ValueError(f"Unsupported image codec: {codec}")

                    if channels is not None:
                        img_field_data = _coerce_image_channels(img_field_data, channels)
                    new_fields[field_name] = Field.from_file(img_field_data, file_path, field_name)
            case _:
                raise ValueError(f"Unknown ReadFile parameters: {params}")

        return new_fields, decoding_update

    @staticmethod
    def describe(
        params: dict[str, Any],
        inputs: dict[str, Field] | None = None,
        outputs: dict[str, Field] | None = None,
    ) -> str | None:
        file_type = params.get("type")
        file_path = params.get("file_path")
        if file_type == "ply":
            prefix = params.get("field_prefix")
            return f"Load PLY {file_path} into fields prefixed {prefix}."
        if file_type == "npy":
            field_name = params.get("field_name")
            return f"Load NPY array {file_path} into field {field_name}."
        if file_type == "image":
            codec_val = params.get("image_codec")
            codec = str(codec_val).upper() if codec_val is not None else "IMAGE"
            field_name = params.get("field_name")
            return f"Load {codec} image {file_path} into field {field_name}."
        return f"Load {file_type} asset {file_path}."
