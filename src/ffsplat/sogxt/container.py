"""Fine-tuning container I/O: encode SogXtQuantizedImages to a SOG-XT SceneContainer (planes + meta.json).

The ranges are patched into a decoding template (container_meta.yaml) first; meta.json is derived from it, as
for the published scenes. The quaternion JPEG+residual variant and centroid ranges in image space store the
template itself.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor

import torch
import yaml

from ..containers.sog_xt import SOG_XT_METADATA_FILE, sog_xt_metadata_from_template, write_sog_xt_metadata
from ..io.images import encode_image_bytes
from ..storage import SceneContainer, TensorByteStorage
from ..utils.tiling import tile_channels_tensor, untile_channels_tensor
from .core import SogXtImageCodec, SogXtQuantizedImages, SogXtQuantRanges, SogXtTensorStorage


class SogXtContainerWriter:
    def __init__(
        self,
        *,
        image_codec: SogXtImageCodec,
        optimize_png: bool = True,
        png_zopfli_iterations: int = 15,
        image_codec_params: dict[str, object] | None = None,
    ) -> None:
        self.image_codec = image_codec
        self.optimize_png = optimize_png
        self.png_zopfli_iterations = png_zopfli_iterations
        self.image_codec_params = image_codec_params

    def encode_image_container(
        self,
        storage: SogXtTensorStorage,
        *,
        quat_jpeg_quality: int | None,
    ) -> tuple[SceneContainer, float, dict[str, float] | None]:
        """The container of these planes and ranges, the seconds spent encoding images, the quaternion JPEG stats."""
        images = storage.images
        container = SceneContainer(TensorByteStorage())
        codec_params = self._default_image_codec_params()
        items: list[tuple[str, torch.Tensor]] = [
            ("active_mask", images.active_mask),
            ("opacities", images.opacities),
            ("scales", images.scales),
            ("means_bytes_0", images.means_bytes_0),
            ("means_bytes_1", images.means_bytes_1),
            ("f_dc", images.f_dc),
            ("f_rest_labels", images.f_rest_labels),
            ("f_rest_centroids", images.f_rest_centroids),
        ]
        if quat_jpeg_quality is None:
            items.append(("quaternions", images.quaternions))

        def to_u8_cpu(img: torch.Tensor) -> torch.Tensor:
            u8 = img if img.dtype is torch.uint8 else torch.round(img).clamp(0.0, 255.0).to(torch.uint8)
            return u8.detach().to("cpu")

        cpu_items = [(name, to_u8_cpu(img)) for name, img in items]

        def encode_one(item: tuple[str, torch.Tensor]) -> tuple[str, torch.Tensor]:
            name, img_u8 = item
            img_bytes = encode_image_bytes(img_u8, self.image_codec, **codec_params)
            if self.image_codec == "png" and self.optimize_png:
                img_bytes = self._optimize_png_bytes(img_bytes)
            key = f"{name}.{self.image_codec}"
            return key, img_bytes

        def encode_quaternions_jpeg_with_residual(
            quats_u8: torch.Tensor,
            *,
            jpeg_quality: int,
        ) -> tuple[list[tuple[str, torch.Tensor]], dict[str, float]]:
            import torchvision.io

            from ..codecs.jpeg_gray import DEFAULT_LUMA_QUANT_TABLE_8X8, jpeg_gray_encode
            from ..io.jpeg_dct import encode_jpeg_gray_from_quantized_dct

            _h, _w, c = quats_u8.shape

            jpeg_entries: list[tuple[str, torch.Tensor]] = []
            quats_tiled = tile_channels_tensor(
                quats_u8,
                channel_dim=2,
                tile_dim=0,
                append_channel_dim=False,
            )  # (4H, W)

            jpeg_q = torch.tensor([float(jpeg_quality)], device=quats_tiled.device, dtype=torch.float32)
            encoded = jpeg_gray_encode(quats_tiled.to(torch.float32), jpeg_q, DEFAULT_LUMA_QUANT_TABLE_8X8)
            qt_u8 = encoded.qt_scaled[0].detach().round().clamp(1.0, 255.0).to(torch.uint8)
            jpeg_bytes = encode_jpeg_gray_from_quantized_dct(encoded.coeffs_q[0], qt_u8=qt_u8)
            jpeg_entries.append(("quaternions_tiled.jpeg", jpeg_bytes))

            decoded = torchvision.io.decode_image(jpeg_bytes).permute(1, 2, 0)
            if decoded.ndim == 3 and decoded.shape[-1] in (3, 4):
                decoded = decoded[..., 0]
            elif decoded.ndim == 3 and decoded.shape[-1] == 1:
                decoded = decoded.squeeze(-1)
            decoded = decoded.to(torch.uint8)  # (4H, W)

            jpeg_u8 = untile_channels_tensor(
                decoded,
                channels=int(c),
                channel_dim=2,
                tile_dim=0,
                append_channel_dim=False,
            ).to(torch.uint8)  # (H, W, 4)

            res_s16 = quats_u8.to(torch.int16) - jpeg_u8.to(torch.int16)
            res_u8 = torch.remainder(res_s16 + 128, 256).to(torch.uint8)

            residual_bytes = encode_image_bytes(res_u8, self.image_codec, **codec_params)
            if self.image_codec == "png" and self.optimize_png:
                residual_bytes = self._optimize_png_bytes(residual_bytes)
            jpeg_entries.append((f"quaternions_residual.{self.image_codec}", residual_bytes))

            abs_res = res_s16.abs().to(torch.float32).reshape(-1)
            stats: dict[str, float] = {
                "quat_jpeg_quality": float(jpeg_quality),
                "quat_residual_abs_mean": float(abs_res.mean().item()),
                "quat_residual_abs_p50": float(torch.quantile(abs_res, 0.50).item()),
                "quat_residual_abs_p90": float(torch.quantile(abs_res, 0.90).item()),
                "quat_residual_abs_p99": float(torch.quantile(abs_res, 0.99).item()),
                "quat_residual_size_bytes": float(residual_bytes.numel()),
            }
            jpeg_size = sum(int(payload.numel()) for key, payload in jpeg_entries if key.endswith(".jpeg"))
            stats["quat_jpeg_size_bytes_total"] = float(jpeg_size)
            return jpeg_entries, stats

        max_workers = min(len(cpu_items), 8, os.cpu_count() or 4)
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            encoded_items = list(pool.map(encode_one, cpu_items))

        quat_stats: dict[str, float] | None = None
        if quat_jpeg_quality is not None:
            quats_u8 = to_u8_cpu(images.quaternions)
            quat_entries, quat_stats = encode_quaternions_jpeg_with_residual(
                quats_u8, jpeg_quality=int(quat_jpeg_quality)
            )
            encoded_items.extend(quat_entries)
        image_encode_seconds = time.perf_counter() - t0

        for key, img_bytes in encoded_items:
            container.set(key, img_bytes)
            container.update_manifest(key, "", img_bytes.numel())
        self.write_container_meta(
            container, images=images, ranges=storage.ranges, use_quat_jpeg_residual=quat_jpeg_quality is not None
        )
        return container, image_encode_seconds, quat_stats

    def write_container_meta(
        self,
        container: SceneContainer,
        *,
        images: SogXtQuantizedImages,
        ranges: SogXtQuantRanges,
        use_quat_jpeg_residual: bool = False,
    ) -> None:
        """Describe the container by a SOG-XT meta.json (the published layout). Settings that meta.json cannot
        describe (quaternion JPEG+residual, centroid ranges in image space) store a container_meta.yaml instead."""
        meta_yaml = self.container_meta_yaml(
            images=images, ranges=ranges, use_quat_jpeg_residual=use_quat_jpeg_residual
        )
        if not use_quat_jpeg_residual and ranges.centroids_min_per_ch.numel() == 45:
            ops = yaml.safe_load(meta_yaml)["ops"]
            write_sog_xt_metadata(
                container, sog_xt_metadata_from_template(ops, images.active_mask.cpu(), images.f_rest_centroids.cpu())
            )
            container.update_manifest(SOG_XT_METADATA_FILE, "", container.size_bytes(SOG_XT_METADATA_FILE))
            return
        meta_bytes = meta_yaml.encode("utf-8")
        meta_tensor = torch.frombuffer(bytearray(meta_bytes), dtype=torch.uint8)
        container.set("container_meta.yaml", meta_tensor)
        container.update_manifest("container_meta.yaml", "", len(meta_bytes))

    def container_meta_yaml(
        self, *, images: SogXtQuantizedImages, ranges: SogXtQuantRanges, use_quat_jpeg_residual: bool = False
    ) -> str:
        """The decoding template (container_meta.yaml) of these images and ranges."""
        return self._build_container_meta(
            side=images.grid_side,
            f_rest_centroids_side=images.f_rest_centroids_side,
            image_codec=self.image_codec,
            means_quant_range=(float(ranges.means_min.item()), float(ranges.means_max.item())),
            scales_quant_range=(
                ranges.scales_min_per_ch.reshape(-1).tolist(),
                ranges.scales_max_per_ch.reshape(-1).tolist(),
            ),
            quaternions_quant_range=(
                ranges.quaternions_min_per_ch.reshape(-1).tolist(),
                ranges.quaternions_max_per_ch.reshape(-1).tolist(),
            ),
            f_dc_quant_range=(
                ranges.f_dc_min_per_ch.reshape(-1).tolist(),
                ranges.f_dc_max_per_ch.reshape(-1).tolist(),
            ),
            centroids_quant_range=(
                ranges.centroids_min_per_ch.reshape(-1).tolist(),
                ranges.centroids_max_per_ch.reshape(-1).tolist(),
            ),
            opacities_quant_range=(float(ranges.opacities_min.item()), float(ranges.opacities_max.item())),
            use_quat_jpeg_residual=use_quat_jpeg_residual,
        )

    def _default_image_codec_params(self) -> dict[str, object]:
        if self.image_codec_params is not None:
            return dict(self.image_codec_params)
        match self.image_codec:
            case "png":
                return {"compress_level": 9, "optimize": True}
            case "webp":
                return {"lossless": True, "quality": 100, "method": 4, "exact": True, "threads": 1}
            case "avif":
                return {
                    "quality": -1,
                    "chroma": 444,
                    "matrix_coefficients": 0,
                    "speed": 0,
                    "effort": 10,
                    "threads": 1,
                }

    def _optimize_png_bytes(self, payload: torch.Tensor) -> torch.Tensor:
        import oxipng

        optimized = oxipng.optimize_from_memory(
            payload.detach().cpu().contiguous().numpy().tobytes(),
            level=6,
            strip=oxipng.StripChunks.all(),
            deflate=oxipng.Deflaters.zopfli(iterations=self.png_zopfli_iterations),
            filter=[oxipng.RowFilter.Brute],
            fast_evaluation=False,
            force=True,
            bit_depth_reduction=False,
            color_type_reduction=False,
            palette_reduction=False,
            grayscale_reduction=False,
        )
        return torch.frombuffer(bytearray(optimized), dtype=torch.uint8)

    def _build_container_meta(
        self,
        *,
        side: int,
        f_rest_centroids_side: int,
        image_codec: SogXtImageCodec,
        means_quant_range: tuple[float, float],
        scales_quant_range: tuple[list[float], list[float]],
        quaternions_quant_range: tuple[list[float], list[float]],
        f_dc_quant_range: tuple[list[float], list[float]],
        centroids_quant_range: tuple[list[float], list[float]],
        opacities_quant_range: tuple[float, float],
        use_quat_jpeg_residual: bool = False,
    ) -> str:
        import copy
        import importlib.resources

        import yaml

        template_name = "sogxt_decoding_template.yaml"
        if len(centroids_quant_range[0]) == 45:
            template_name = "sogxt_decoding_template_coeff45.yaml"
        template_path = importlib.resources.files("ffsplat.sogxt.templates").joinpath(template_name)
        with template_path.open("r") as f:
            meta = yaml.safe_load(f)

        meta = copy.deepcopy(meta)
        meta["packer"] = "mSOG"  # the published scenes carry this value: keep it, new containers stay byte-compatible

        meta_meta = meta.get("meta") or {}
        meta_meta["grid_side"] = side
        meta_meta["f_rest_centroids_side"] = f_rest_centroids_side
        meta_meta["f_rest_centroids_channels"] = len(centroids_quant_range[0])
        meta_meta["image_codec"] = image_codec
        meta["meta"] = meta_meta

        sogxt_channels: dict[str, int] = {
            "active_mask": 1,
            "opacities": 1,
            "scales": 3,
            "means_bytes_0": 3,
            "means_bytes_1": 3,
            "quaternions": 4,
            "quaternions_tiled": 1,
            "quaternions_residual": 4,
            "f_dc": 3,
            "f_rest_labels": 3,
            "f_rest_centroids": 3,
        }
        for transform in meta["ops"][0]["transforms"]:
            read_file = transform.get("read_file")
            if read_file is None or read_file.get("type") != "image":
                continue
            field_name = read_file.get("field_name")
            read_file["image_codec"] = image_codec
            read_file["file_path"] = f"{field_name}.{image_codec}"
            if field_name in sogxt_channels:
                read_file["channels"] = sogxt_channels[field_name]

        if use_quat_jpeg_residual:
            read_transforms = meta["ops"][0]["transforms"]
            insert_at = None
            for idx, transform in enumerate(read_transforms):
                read_file = transform.get("read_file")
                if read_file is not None and read_file.get("field_name") == "quaternions":
                    insert_at = idx
                    break
            if insert_at is None:
                raise ValueError("Failed to locate quaternions read_file transform in template")
            read_transforms.pop(insert_at)

            jpeg_reads: list[dict[str, object]] = [
                {
                    "read_file": {
                        "file_path": "quaternions_tiled.jpeg",
                        "type": "image",
                        "image_codec": "jpeg",
                        "field_name": "quaternions_tiled",
                        "channels": 1,
                    }
                }
            ]

            residual_field = "quaternions_residual"
            jpeg_reads.append({
                "read_file": {
                    "file_path": f"{residual_field}.{image_codec}",
                    "type": "image",
                    "image_codec": image_codec,
                    "field_name": residual_field,
                    "channels": 4,
                }
            })
            read_transforms[insert_at:insert_at] = jpeg_reads

            quat_op_index = None
            for idx, op in enumerate(meta["ops"]):
                if op.get("input_fields") == ["quaternions"]:
                    quat_op_index = idx
                    break
            if quat_op_index is None:
                raise ValueError("Failed to locate quaternions decode op in template")

            meta["ops"][quat_op_index:quat_op_index] = [
                {
                    "input_fields": ["quaternions_tiled"],
                    "transforms": [
                        {
                            "untile_channels": {
                                "channels": 4,
                                "channel_dim": 2,
                                "tile_dim": 0,
                                "append_channel_dim": False,
                            }
                        }
                    ],
                },
                {
                    "input_fields": ["quaternions_tiled", "quaternions_residual"],
                    "transforms": [{"add_residual_mod256": {"to_field": "quaternions"}}],
                },
            ]

            meta_meta = meta.get("meta") or {}
            meta_meta["quaternions_codec"] = "jpeg+residual"
            meta["meta"] = meta_meta

        for op in meta["ops"]:
            input_fields = op.get("input_fields", [])
            transforms = op.get("transforms", [])

            for transform in transforms:
                if input_fields == ["f_rest_centroids"] and "reshape" in transform:
                    shape = transform["reshape"].get("shape")
                    if shape == [256, 256, 45]:
                        transform["reshape"]["shape"] = [f_rest_centroids_side, f_rest_centroids_side, 45]

                if "simple_quantize" not in transform:
                    continue
                quant = transform["simple_quantize"]
                if input_fields == ["means"]:
                    quant["min_values"] = means_quant_range[0]
                    quant["max_values"] = means_quant_range[1]
                elif input_fields == ["scales"]:
                    quant["min_values"] = scales_quant_range[0]
                    quant["max_values"] = scales_quant_range[1]
                elif input_fields == ["quaternions"]:
                    quant["min_values"] = quaternions_quant_range[0]
                    quant["max_values"] = quaternions_quant_range[1]
                elif input_fields == ["f_dc"]:
                    quant["min_values"] = f_dc_quant_range[0]
                    quant["max_values"] = f_dc_quant_range[1]
                elif input_fields == ["f_rest_centroids"]:
                    quant["min_values"] = centroids_quant_range[0]
                    quant["max_values"] = centroids_quant_range[1]
                elif input_fields == ["opacities"]:
                    quant["min_values"] = opacities_quant_range[0]
                    quant["max_values"] = opacities_quant_range[1]

        return yaml.safe_dump(meta, sort_keys=False)
