from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..models.fields import Field


def parse_ply_header(header_bytes: bytes) -> tuple[int, list[str], int]:
    """Parse PLY header and return (vertex_count, property_names, header_end_offset)."""
    header_text = header_bytes.decode("ascii", errors="replace")
    lines = header_text.split("\n")

    vertex_count = 0
    properties: list[str] = []
    in_vertex_element = False

    for _i, line in enumerate(lines):
        line = line.strip()
        if line == "end_header":
            header_end = header_text.index("end_header") + len("end_header") + 1
            return vertex_count, properties, header_end

        words = line.split()  # the fields of a header line may be separated by several spaces
        if words[:2] == ["element", "vertex"]:
            vertex_count = int(words[-1])
            in_vertex_element = True
        elif words[:1] == ["element"]:
            in_vertex_element = False
        elif in_vertex_element and words[:2] in (["property", "float"], ["property", "float32"]):
            properties.append(words[-1])

    raise ValueError("Invalid PLY header: missing end_header")


def _decode_ply_fast(data: bytes, field_prefix: str) -> tuple[dict[str, torch.Tensor], list[str]]:
    """Fast PLY decode using numpy. Returns (tensors_dict, property_names)."""
    header_chunk = data[:8192]
    vertex_count, properties, header_offset = parse_ply_header(header_chunk)

    num_props = len(properties)
    expected_bytes = vertex_count * num_props * 4
    binary_data = data[header_offset : header_offset + expected_bytes]

    flat = np.frombuffer(binary_data, dtype="<f4")
    matrix = flat.reshape(vertex_count, num_props)

    tensors: dict[str, torch.Tensor] = {}
    for i, prop in enumerate(properties):
        tensors[f"{field_prefix}{prop}"] = torch.from_numpy(matrix[:, i].copy())

    return tensors, properties


def decode_ply(file_path: Path, field_prefix: str) -> dict[str, Field]:
    data = file_path.read_bytes()
    tensors, _ = _decode_ply_fast(data, field_prefix)

    fields: dict[str, Field] = {}
    for name, tensor in tensors.items():
        fields[name] = Field.from_file(tensor, file_path, name)
    return fields


def decode_ply_bytes(
    payload: torch.Tensor,
    *,
    field_prefix: str,
    storage_key: str,
    size_bytes: int,
    content_sig: str,
) -> dict[str, Field]:
    """Decode a PLY payload stored in a SceneContainer."""
    cpu = payload.detach().to("cpu", copy=True)
    if not cpu.is_contiguous():
        cpu = cpu.contiguous()
    data = cpu.numpy().tobytes()
    tensors, _ = _decode_ply_fast(data, field_prefix)

    fields: dict[str, Field] = {}
    for name, tensor in tensors.items():
        fields[name] = Field.from_storage(
            tensor,
            key=storage_key,
            size_bytes=size_bytes,
            content_sig=content_sig,
            field_name=name,
        )
    return fields


def encode_ply(fields: dict[str, Field], path: Path) -> None:
    payload = encode_ply_bytes(fields)
    path.write_bytes(payload.numpy().tobytes())


def encode_ply_bytes(fields: dict[str, Field]) -> torch.Tensor:
    """Fast PLY encode using numpy."""
    field_names = list(fields.keys())
    num_props = len(field_names)
    num_primitives = len(next(iter(fields.values())).data)

    # Build header
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {num_primitives}",
    ]
    for name in field_names:
        header_lines.append(f"property float {name}")
    header_lines.append("end_header")
    header = "\n".join(header_lines) + "\n"
    header_bytes = header.encode("ascii")

    # Build binary data matrix
    matrix = np.empty((num_primitives, num_props), dtype="<f4")
    for i, name in enumerate(field_names):
        arr = fields[name].data.cpu().numpy()
        if arr.ndim == 2 and arr.shape[1] == 1:
            arr = arr.squeeze(1)
        matrix[:, i] = arr

    # Concatenate
    result = header_bytes + matrix.tobytes()
    return torch.from_numpy(np.frombuffer(result, dtype=np.uint8).copy())
