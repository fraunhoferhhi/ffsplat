import copy
import importlib.metadata
import importlib.resources
import time
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field, is_dataclass
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any

import torch
import yaml

from ..containers.sog_xt import SOG_XT_FORMAT
from ..io.images import register_avif
from ..models.fields import Field, FieldDict
from ..models.gaussians import Gaussians
from ..models.operations import Operation
from ..models.transformations import transformation_map
from ..reports import ReportContext, collect_transform_stats
from ..reports.size_breakdown import DEFAULT_BASE_FIELDS
from ..storage import SceneContainer, TensorByteStorage
from ..utils.seed import seeded

CONTAINER_IDENTIFIER = "smurfx"
CONTAINER_VERSION = "0.1"

_TRACE_PRIMITIVE_HINTS = (
    "mean",
    "opacity",
    "scale",
    "rotation",
    "quat",
    "color",
    "feature",
    "covariance",
    "sigma",
)


def _tensor_shape_list(tensor: torch.Tensor) -> list[int]:
    return [int(dim) for dim in tensor.shape]


def _dtype_name(tensor: torch.Tensor) -> str:
    dtype_str = str(tensor.dtype)
    return dtype_str.split(".", 1)[1] if dtype_str.startswith("torch.") else dtype_str


def _looks_like_primitive_field(name: str) -> bool:
    lower = name.lower()
    return any(token in lower for token in _TRACE_PRIMITIVE_HINTS)


def _infer_dim_semantics(field_name: str, shape: Sequence[int]) -> str | None:
    if not shape:
        return None
    lower = field_name.lower()
    rank = len(shape)

    if "bytes" in lower:
        dims = ["B", *["N" for _ in range(rank - 1)]]
        return ",".join(dims)
    if any(token in lower for token in ("codebook", "centroid", "embedding")):
        dims = ["K", *["C" for _ in range(rank - 1)]]
        return ",".join(dims)
    if "label" in lower:
        dims = ["N", *["S" for _ in range(rank - 1)]]
        return ",".join(dims)
    if "sh" in lower or "spherical" in lower:
        dims = ["N"]
        if rank >= 2:
            dims.append("S")
        dims.extend("C" for _ in range(rank - len(dims)))
        return ",".join(dims[:rank])

    if rank == 1:
        return "N"

    if rank == 2:
        if _looks_like_primitive_field(lower) or int(shape[-1]) <= 4:
            return "N,C"
        return "H,W"

    if rank == 3:
        if int(shape[-1]) <= 4:
            return "H,W,C"
        return "N,H,W"

    if rank == 4:
        return "N,H,W,C"

    return None


def _encoding_params_to_yaml(params: "EncodingParams") -> str:
    payload = {
        "profile": params.profile,
        "profile_version": params.profile_version,
        "scene": params.scene,
        "ops": params.ops,
    }
    return yaml.safe_dump(payload, sort_keys=False)


def _serialize_trace_fields(fields: dict[str, Field], *, include_semantics: bool) -> dict[str, Any]:
    serialized: dict[str, Any] = {}
    for name, field_value in fields.items():
        if not isinstance(field_value, Field):
            continue
        tensor = field_value.data
        entry: dict[str, Any] = {
            "shape": _tensor_shape_list(tensor),
            "dtype": _dtype_name(tensor),
        }
        if include_semantics:
            semantics = _infer_dim_semantics(name, entry["shape"])
            if semantics:
                entry["dim_semantics"] = semantics
        serialized[str(name)] = entry
    return serialized


def _build_trace_payload(
    *,
    inputs: dict[str, Field],
    outputs: dict[str, Field],
    include_semantics: bool,
) -> dict[str, Any]:
    return {
        "inputs": _serialize_trace_fields(inputs, include_semantics=include_semantics),
        "outputs": _serialize_trace_fields(outputs, include_semantics=include_semantics),
    }


def _attach_transform_annotations(
    *,
    trace_payload: dict[str, Any],
    transform_type: str,
    params: dict[str, Any],
    inputs: dict[str, Field],
    outputs: dict[str, Field],
    include_pseudocode: bool,
) -> None:
    transformation = transformation_map.get(transform_type)
    if transformation is None:
        return
    try:
        description = transformation.describe(params, inputs, outputs)
    except Exception:
        description = None
    if description:
        trace_payload["description"] = description
    if not include_pseudocode:
        return
    try:
        pseudo = transformation.pseudocode(params)
    except Exception:
        pseudo = None
    if pseudo:
        trace_payload["pseudocode"] = pseudo.strip()


def _split_transform_timing_metadata(transform_param: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    timing_label = transform_param.get("timing_label")
    transform_items = [(key, value) for key, value in transform_param.items() if key != "timing_label"]
    transform_name, transform_config = transform_items[0]
    return {transform_name: copy.deepcopy(transform_config)}, str(timing_label) if timing_label is not None else None


class SerializableDumper(yaml.SafeDumper):
    """Custom YAML Dumper with enhanced indentation and type handling.

    Handles special Python types for serialization:
    - defaultdicts
    - torch.Size
    - tuples
    - dataclass instances

    Removes Python-specific type tags from the output.
    """

    def increase_indent(self, flow: bool = False, indentless: bool = False) -> None:
        return super().increase_indent(flow, False)

    def represent_defaultdict(self, data: defaultdict) -> yaml.nodes.MappingNode:
        return self.represent_mapping("tag:yaml.org,2002:map", dict(data).items())

    def represent_torch_size(self, data: torch.Size) -> yaml.nodes.SequenceNode:
        # Always use flow style for torch.Size
        sequence = self.represent_sequence("tag:yaml.org,2002:seq", list(data))
        sequence.flow_style = True
        return sequence

    def represent_tuple(self, data: tuple) -> yaml.nodes.SequenceNode:
        # Always use flow style for tuples
        sequence = self.represent_sequence("tag:yaml.org,2002:seq", list(data))
        sequence.flow_style = True
        return sequence

    def represent_list(self, data: Iterable[Any]) -> yaml.nodes.SequenceNode:
        """Special representation for lists based on content."""
        sequence = self.represent_sequence("tag:yaml.org,2002:seq", data)
        # Use flow style for lists that contain only numbers
        if all(isinstance(item, int | float) for item in data):
            sequence.flow_style = True
        # Use flow style for lists that contain only strings
        if all(isinstance(item, str) for item in data):
            sequence.flow_style = True
        return sequence

    def represent_general(self, data: Any) -> Any:
        """General representer that handles dataclasses specially."""
        if is_dataclass(data) and not isinstance(data, type):
            return self.represent_mapping("tag:yaml.org,2002:map", asdict(data).items())
        return self.represent_data(data)


@dataclass
class ContainerMeta:
    """Container metadata written to container_meta.yaml during encoding.

    This describes the decoding pipeline needed to reconstruct the scene.
    Distinct from scene_decoder.DecodingTemplate which is used on the decode side.
    """

    container_identifier: str
    container_version: str

    packer: str

    profile: str
    profile_version: str

    meta: dict[str, Any] = field(default_factory=dict)

    ops: list[dict[str, Any]] = field(default_factory=list)
    scene: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def default_ffsplat_packer(
        cls,
        profile: str,
        profile_version: str,
        meta: dict[str, Any] | None = None,
        ops: list[dict[str, Any]] | None = None,
        scene: dict[str, Any] | None = None,
    ) -> "ContainerMeta":
        """Create a default ContainerMeta instance for the ffsplat packer."""
        try:
            version = importlib.metadata.version("ffsplat")
        except importlib.metadata.PackageNotFoundError:
            version = "unknown"
        packer = f"ffsplat-{version}"
        return cls(
            container_identifier=CONTAINER_IDENTIFIER,
            container_version=CONTAINER_VERSION,
            packer=packer,
            profile=profile,
            profile_version=profile_version,
            meta=meta or {},
            ops=ops or [],
            scene=scene or {},
        )

    def reverse_ops(self) -> None:
        """The operations we're accumulation during encoding need to be reversed for decoding."""
        prev_ops = self.ops.copy()
        self.ops = []
        for op in reversed(prev_ops):
            self.ops.append(op)
            # don't reverse the file reading operations
            if op["input_fields"] == []:
                continue
            self.ops[-1]["transforms"].reverse()

    def to_yaml(self) -> str:
        """Convert the container metadata to a YAML string."""
        return yaml.dump(
            asdict(self),
            Dumper=SerializableDumper,
            default_flow_style=False,
            sort_keys=False,
        )


@dataclass
class EncodingParams:
    profile: str
    profile_version: str

    scene: dict[str, Any]

    ops: list[dict[str, Any]]

    @classmethod
    def from_template_yaml(cls, template_name: str) -> "EncodingParams":
        """A bundled format by name, or a format YAML file by its path (a name ending in .yaml)."""
        if template_name.endswith(".yaml"):
            return cls.from_yaml_file(Path(template_name))
        try:
            with importlib.resources.as_file(
                importlib.resources.files("ffsplat.conf.format").joinpath(f"{template_name}.yaml")
            ) as yaml_path:
                return cls.from_yaml_file(yaml_path)
        except FileNotFoundError as exc:
            raise ValueError(f"No template for {template_name} found!") from exc

    @classmethod
    def from_yaml_file(cls, yaml_path: Path) -> "EncodingParams":
        with open(yaml_path) as f:
            data = yaml.safe_load(f)
        return cls(
            profile=data["profile"],
            profile_version=data["profile_version"],
            scene=data["scene"],
            ops=data["ops"],
        )

    def to_yaml_file(self, yaml_path: Path) -> None:
        # Write the YAML directly using our custom dumper
        with open(yaml_path / f"custom_{self.profile}.yaml", "w") as f:
            yaml.dump(self, f, Dumper=SerializableDumper, default_flow_style=False, sort_keys=False)


# Register representers for types outside the class definition
SerializableDumper.add_representer(defaultdict, SerializableDumper.represent_defaultdict)
SerializableDumper.add_representer(torch.Size, SerializableDumper.represent_torch_size)
SerializableDumper.add_representer(tuple, SerializableDumper.represent_tuple)
SerializableDumper.add_representer(list, SerializableDumper.represent_list)
SerializableDumper.add_multi_representer(object, SerializableDumper.represent_general)


_IO_TRANSFORMS = {"write_file", "read_file"}


def _classify_transform(transform_type: str) -> str:
    if transform_type in _IO_TRANSFORMS:
        return "io"
    return "compute"


def _prepare_op_instrumentation(
    *,
    context: ReportContext | None,
    transform_type: str,
) -> tuple[str | None, int | None, bool | None]:
    if context is None:
        return None, None, None
    category = _classify_transform(transform_type)
    if transform_type == "write_file":
        return category, None, False
    return category, process_operation.cache_info().hits, None


def _determine_cache_hit(cache_hits_before: int | None) -> bool | None:
    if cache_hits_before is None:
        return None
    cache_hits_after = process_operation.cache_info().hits
    return cache_hits_after > cache_hits_before


@lru_cache(maxsize=128)
def process_operation(
    op: Operation, verbose: bool, seed: int, devices: tuple[str, ...]
) -> tuple[dict[str, Field], list[dict[str, Any]]]:
    """Apply *op* with the generators seeded with the encode's *seed* (PLAS and the k-means initialization draw from
    them), so its result does not depend on the operations before it or on whether they came from the cache.
    *devices* (of the input fields) is only part of the cache key: CPU and CUDA give different results."""
    if verbose:
        print(f"Encoding {op}...")
    with seeded(seed):
        return op.apply(verbose=verbose)


class TransformationExecutionError(RuntimeError):
    """Augments transformation failures with additional execution context."""

    def __init__(
        self,
        *,
        transform_type: str,
        input_fields: list[str],
        params: dict[str, Any],
    ) -> None:
        detail = f"Transformation '{transform_type}' failed for inputs {input_fields} with params {params}"
        super().__init__(detail)
        self.transform_type = transform_type
        self.input_fields = input_fields
        self.transform_params = params


@dataclass
class EncodedScene:
    container: SceneContainer
    report: ReportContext | None
    decoding_params: ContainerMeta


@dataclass
class SceneEncoder:
    encoding_params: EncodingParams
    container: SceneContainer
    decoding_params: ContainerMeta
    fields: FieldDict
    report_context: ReportContext | None = None
    seed: int = 0

    def _encode_fields(self, verbose: bool) -> float | None:
        """Process the fields according to the operations defined in the encoding parameters."""
        # this loops over every block in the encoding config
        last_op_end: float | None = None
        for config_op_index, op_params in enumerate(self.encoding_params.ops):
            # build each operation and process it
            input_fields_params = op_params["input_fields"]
            for config_transform_index, raw_transform_param in enumerate(op_params["transforms"]):
                transform_param, timing_label = _split_transform_timing_metadata(raw_transform_param)
                op = Operation.from_json(input_fields_params, transform_param, self.fields, None)
                params_snapshot: dict[str, Any] | None = None
                if self.report_context is not None:
                    params_snapshot = copy.deepcopy(op.params.get(op.transform_type, {}))
                op_start = time.perf_counter()
                stats_payload: dict[str, Any] | None = None
                trace_payload: dict[str, Any] | None = None
                context = self.report_context
                category, cache_hits_before, cache_hit = _prepare_op_instrumentation(
                    context=context,
                    transform_type=op.transform_type,
                )
                try:
                    if op.transform_type == "write_file":
                        new_fields, decoding_updates = op.apply(
                            verbose=verbose,
                            decoding_params_hashable=self.decoding_params.to_yaml(),
                            report_context=self.report_context,
                            container=self.container,
                        )
                    elif op.transform_type == "read_file":
                        new_fields, decoding_updates = op.apply(
                            verbose=verbose,
                            container=self.container,
                        )
                    else:
                        devices = tuple(str(value.data.device) for value in op.input_fields.values())
                        new_fields, decoding_updates = process_operation(op, verbose, self.seed, devices)
                except Exception as exc:
                    raise TransformationExecutionError(
                        transform_type=op.transform_type,
                        input_fields=list(op.input_fields.keys()),
                        params=copy.deepcopy(op.params.get(op.transform_type, {})),
                    ) from exc
                finally:
                    op_end = time.perf_counter()
                    last_op_end = op_end
                if context is not None and not context.is_off:
                    stats_payload = collect_transform_stats(
                        transform=op.transform_type,
                        params=params_snapshot or {},
                        inputs=op.input_fields,
                        outputs=new_fields,
                        level=context.level,
                    )
                if context is not None:
                    if context.allow_basic:
                        trace_payload = _build_trace_payload(
                            inputs=op.input_fields,
                            outputs=new_fields,
                            include_semantics=context.allow_full,
                        )
                        _attach_transform_annotations(
                            trace_payload=trace_payload,
                            transform_type=op.transform_type,
                            params=params_snapshot or {},
                            inputs=op.input_fields,
                            outputs=new_fields,
                            include_pseudocode=context.allow_full,
                        )
                    if cache_hit is None:
                        cache_hit = _determine_cache_hit(cache_hits_before)
                    input_field_names = list(op.input_fields.keys())
                    output_field_names = list(new_fields.keys())
                    context.add_op_event(
                        op_type=op.transform_type,
                        params=params_snapshot or {},
                        start_perf=op_start,
                        end_perf=op_end,
                        stats=stats_payload,
                        trace=trace_payload,
                        category=category,
                        cache_hit=cache_hit,
                        input_fields=input_field_names,
                        output_fields=output_field_names,
                        config_op_index=config_op_index,
                        config_transform_index=config_transform_index,
                        timing_label=timing_label,
                    )
                #  if the coding_updates are not a copy the cache will be wrong
                for decoding_update in copy.deepcopy(decoding_updates):
                    # if the last decoding update has the same input fields we can combine the transforms into one list
                    if (
                        self.decoding_params.ops
                        and self.decoding_params.ops[-1]["input_fields"] == decoding_update["input_fields"]
                    ):
                        self.decoding_params.ops[-1]["transforms"] += decoding_update["transforms"]
                    else:
                        self.decoding_params.ops.append(decoding_update)
                self.fields.update(new_fields)
        return last_op_end

    def _write_container_meta(self) -> None:
        meta_yaml = yaml.dump(
            self.decoding_params,
            Dumper=SerializableDumper,
            default_flow_style=False,
            sort_keys=False,
        )
        meta_bytes = meta_yaml.encode("utf-8")
        meta_tensor = torch.tensor(list(meta_bytes), dtype=torch.uint8)
        self.container.set("container_meta.yaml", meta_tensor)
        meta_size = int(meta_tensor.numel())
        meta_fingerprint = sha256(meta_bytes).hexdigest()
        self.container.update_manifest("container_meta.yaml", meta_fingerprint, meta_size)

        if self.report_context is not None and self.report_context.allow_basic:
            self.report_context.add_artifact(
                path=Path("container_meta.yaml"),
                bytes_size=meta_size,
                kind="meta",
            )

    def encode(self, verbose: bool) -> EncodedScene:
        if "avif" in str(self.encoding_params.ops):  # also as one of several best-of candidates
            register_avif()  # without the optional extra this fails now, naming it, not after minutes of encoding
        last_op_end = self._encode_fields(verbose=verbose)

        # revert the order of the operations in self.decoding_params to enable straightforward decoding
        self.decoding_params.reverse_ops()

        # A SOG-XT container is described by the meta.json its format writes; every other format stores its
        # decoding template.
        if self.decoding_params.profile != SOG_XT_FORMAT:
            self._write_container_meta()

        if self.report_context is not None:
            self.report_context.finish(final_perf=last_op_end)

        return EncodedScene(
            container=self.container,
            report=self.report_context,
            decoding_params=self.decoding_params,
        )


def encode_gaussians_to_memory(
    gaussians: Gaussians,
    *,
    encoding_params: EncodingParams | None = None,
    output_format: str | None = None,
    verbose: bool = False,
    container: SceneContainer | None = None,
    report: str = "off",
    report_output_path: Path | None = None,
    config_name: str | None = None,
    seed: int = 0,
) -> EncodedScene:
    """Encode a scene into an in-memory :class:`SceneContainer`.

    Example:
        >>> encoded = encode_gaussians_to_memory(
        ...     gaussians,
        ...     output_format="SOG-web-png",
        ... )
        >>> encoded.container.total_size_bytes()

    The returned :class:`EncodedScene` includes the container and, with *report* "stats" or "full", a
    :class:`ReportContext` with the timing, statistics and input/output trace of each operation and artifact metadata;
    "full" adds dimension names to the traces, pseudocode and a few more statistics. Persisting to
    disk is optional—call :func:`ffsplat.containers.write_container` when you
    need on-disk assets. The encode runs on the device the scene's tensors are on.

    Each stochastic step (PLAS sort, k-means) runs with random, numpy and torch seeded with *seed* and restores their
    states afterwards (:func:`ffsplat.utils.seed.seeded`), so the same scene, format and seed give the same bytes
    whatever the process encoded before, and the caller's generators are left as they were.
    """
    params = encoding_params
    if params is not None and output_format is not None:
        raise ValueError("Specify either encoding_params or output_format, not both.")
    if params is None:
        if output_format is None:
            raise ValueError("Either encoding_params or output_format must be provided.")
        params = EncodingParams.from_template_yaml(output_format)
    report_root = Path(report_output_path) if report_output_path is not None else Path("in-memory-container")
    active_container = SceneContainer(TensorByteStorage()) if container is None else container
    report_context: ReportContext | None = None
    if report != "off":
        scene_params = params.scene.get("params") if isinstance(params.scene, dict) else None
        if isinstance(scene_params, list):
            base_fields = tuple(str(item).lower() for item in scene_params if item)
        else:
            base_fields = DEFAULT_BASE_FIELDS
        report_context = ReportContext(
            profile=params.profile,
            profile_version=params.profile_version,
            output_path=str(report_root),
            level=report,
            base_fields=base_fields,
        )
        name_hint = config_name or output_format or params.profile
        report_context.set_encoding_config(
            name=name_hint,
            yaml_text=_encoding_params_to_yaml(params),
        )

    encoder = SceneEncoder(
        encoding_params=params,
        container=active_container,
        fields=gaussians.to_field_dict(),
        seed=seed,
        decoding_params=ContainerMeta.default_ffsplat_packer(
            profile=params.profile,
            profile_version=params.profile_version,
            scene=params.scene,
        ),
        report_context=report_context,
    )
    return encoder.encode(verbose=verbose)


def encode_gaussians_to_path(
    gaussians: Gaussians,
    *,
    destination: Path,
    encoding_params: EncodingParams | None = None,
    output_format: str | None = None,
    verbose: bool = False,
    container: SceneContainer | None = None,
    report: str = "off",
    report_output_path: Path | None = None,
    config_name: str | None = None,
    seed: int = 0,
) -> ReportContext | None:
    """Encode a scene and write the resulting container directly to *destination*.

    This is a convenience wrapper around :func:`encode_gaussians_to_memory`. It
    preserves the same reporting options while selecting the container layout
    from the resolved output format.
    """
    resolved_report_root = report_output_path if report_output_path is not None else destination
    encoded = encode_gaussians_to_memory(
        gaussians=gaussians,
        encoding_params=encoding_params,
        output_format=output_format,
        verbose=verbose,
        container=container,
        report=report,
        report_output_path=resolved_report_root,
        config_name=config_name,
        seed=seed,
    )
    from ..containers import write_container

    resolved_output_format = output_format or encoded.decoding_params.profile
    write_container(encoded.container, destination, output_format=resolved_output_format)
    return encoded.report
