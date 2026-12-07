"""Derive browser-facing SOG-XT metadata for containers written without it.

SOG-XT containers without ``meta.json`` (``SOG-XT-container-meta-yaml``, the codebook ablation, older
SOG-XT variants and fine-tuning outputs) hold the same image planes. Their
``container_meta.yaml`` decoding template carries every value the viewer needs, so the metadata is derived from that
template instead of requiring a re-conversion.
"""

from __future__ import annotations

from typing import Any

from .coding.scene_decoder import DecodingTemplate
from .containers import SOG_XT_METADATA_FILE, write_sog_xt_metadata
from .containers.sog_xt import sog_xt_metadata_from_template
from .models.fields import Field
from .models.operations import Operation
from .storage import SceneContainer

# The only planes the metadata builder inspects.
_METADATA_INPUT_FIELDS = ("active_mask", "f_rest_centroids")


def ensure_sog_xt_metadata(container: SceneContainer) -> None:
    """Add the viewer metadata to a container that predates ``meta.json``."""
    if SOG_XT_METADATA_FILE in container.list():
        return
    write_sog_xt_metadata(container, _derive_sog_xt_metadata(container))


def _derive_sog_xt_metadata(container: SceneContainer) -> dict[str, Any]:
    template = DecodingTemplate.from_container_bytes(container)
    planes = _read_metadata_input_fields(template, container)
    return sog_xt_metadata_from_template(template.ops, planes["active_mask"].data, planes["f_rest_centroids"].data)


def _read_metadata_input_fields(template: DecodingTemplate, container: SceneContainer) -> dict[str, Field]:
    """Decode only the planes whose shapes the metadata builder reads."""
    fields: dict[str, Field] = {}
    for op_params in template.ops:
        for transform in op_params.get("transforms", []):
            read_file = transform.get("read_file")
            if read_file is None or read_file.get("field_name") not in _METADATA_INPUT_FIELDS:
                continue
            operation = Operation.from_json(op_params.get("input_fields", []), transform, fields)
            decoded, _ = operation.apply(verbose=False, decoding_params_hashable="", container=container)
            fields.update(decoded)
    return fields
