import copy
import importlib.resources
import zipfile
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from ..containers.sog_xt import SOG_XT_SCENE, read_sog_xt_metadata, sog_xt_decoding_ops
from ..io.ply import parse_ply_header
from ..models.fields import Field, FieldDict
from ..models.gaussians import Gaussians
from ..models.operations import Operation
from ..storage import SceneContainer, ingest_container
from ..utils.device import default_device

# Input formats that name an ffsplat container (decoded from its own metadata): "SOG-XT" for scenes described by
# meta.json, "smurfx" for containers with a container_meta.yaml; both accept either.
CONTAINER_INPUT_FORMATS = ("smurfx", "SOG-XT")


@dataclass
class DecodingTemplate:
    """Template for the decoding pipeline.

    This describes a sequence of operations to decode a container or file
    back to a Gaussians scene. Distinct from scene_encoder.ContainerMeta
    which is the container metadata produced during encoding.
    """

    files: list[dict[str, str]]
    ops: list[dict[str, Any]]
    scene: dict[str, Any]

    @classmethod
    def from_yaml_file(cls, yaml_path: Path) -> "DecodingTemplate":
        with open(yaml_path) as f:
            data = yaml.safe_load(f)
        return cls(files=data.get("files", []), ops=data.get("ops", {}), scene=data.get("scene", {}))

    @classmethod
    def from_container_bytes(cls, container: SceneContainer) -> "DecodingTemplate":
        """Decoding template of a container: its stored ``container_meta.yaml`` (legacy SOG-XT containers and all
        other formats), else the SOG-XT ``meta.json`` (published scenes, ``convert``/``finetune`` SOG-XT outputs)."""
        if "container_meta.yaml" not in container.list():
            ops = sog_xt_decoding_ops(read_sog_xt_metadata(container))
            cls._inject_content_signatures(container, ops)
            return cls(files=[], ops=ops, scene=copy.deepcopy(SOG_XT_SCENE))
        meta_tensor = container.get("container_meta.yaml", device="cpu")
        meta_bytes = meta_tensor.detach().cpu().numpy().tobytes()
        meta = yaml.safe_load(meta_bytes.decode("utf-8"))
        files = meta.get("files", []) or []
        ops = meta.get("ops", []) or []
        cls._inject_content_signatures(container, ops)
        scene = meta.get("scene", {}) or {}
        return cls(files=files, ops=ops, scene=scene)

    @staticmethod
    def _inject_content_signatures(container: SceneContainer, ops: list[dict[str, Any]]) -> None:
        for op_params in ops:
            transforms = op_params.get("transforms", [])
            for transform in transforms:
                read_params = transform.get("read_file")
                if read_params is None:
                    continue
                file_path = read_params.get("file_path")
                if file_path is None:
                    continue
                _, fingerprint, size_bytes = container.get_with_signature(file_path, device="cpu")
                read_params["content_sig"] = f"{fingerprint}:{size_bytes}"

    def with_input_path(self, input_path: Path) -> "DecodingTemplate":
        read_file_params = self.ops[0]["transforms"][0]["read_file"]
        file_type = read_file_params.get("type", None)
        if file_type is None or file_type != "ply":
            raise ValueError("Expected a ply file read as first operation")

        self.ops[0]["transforms"][0]["read_file"]["file_path"] = str(input_path)
        return self


@lru_cache
def process_operation(
    op: Operation,
    verbose: bool = False,
) -> dict[str, Field]:
    """Process the operation and return the new fields and decoding updates."""
    if verbose:
        print(f"Decoding {op}...")
    return op.apply(verbose=verbose, decoding_params_hashable="")[0]


@dataclass
class SceneDecoder:
    decoding_params: DecodingTemplate
    container: SceneContainer | None = None
    fields: FieldDict = field(default_factory=FieldDict)
    scene: Gaussians = field(init=False)

    def _process_fields(self, verbose: bool = False) -> None:
        for op_params in self.decoding_params.ops:
            # build each operation and process it
            input_fields_params = op_params["input_fields"]
            for transform_param in op_params["transforms"]:
                op = Operation.from_json(input_fields_params, transform_param, self.fields)
                if op.transform_type == "read_file":
                    kwargs: dict[str, Any] = {}
                    if self.container is not None:
                        kwargs["container"] = self.container
                    new_fields, _ = op.apply(verbose=verbose, decoding_params_hashable="", **kwargs)
                else:
                    new_fields = process_operation(op, verbose=verbose)
                self.fields.update(new_fields)

    def _create_scene(self) -> None:
        match self.decoding_params.scene.get("primitives"):
            case "3DGS-INRIA":
                opacities_field = self.fields["opacities"]
                opacities_data = opacities_field.data
                if opacities_data.ndim == 1:
                    opacities_data = opacities_data.unsqueeze(-1)
                elif opacities_data.ndim != 2 or opacities_data.shape[-1] != 1:
                    raise ValueError(
                        f"Expected opacities to have shape [N, 1] or [N], got {tuple(opacities_data.shape)}."
                    )
                self.scene = Gaussians(
                    means=self.fields["means"],
                    quaternions=self.fields["quaternions"],
                    scales=self.fields["scales"],
                    opacities=Field(opacities_data, opacities_field.op),
                    sh=self.fields["sh"],
                )
            case _:
                raise ValueError("Unsupported scene format")

    def decode(self, verbose: bool) -> None:
        self._process_fields(verbose=verbose)
        if verbose:
            self.fields.print_field_stats()
        self._create_scene()


def _normalize_decode_inputs(
    input_path: Path | str | SceneContainer,
) -> tuple[SceneContainer | None, Path | None, str]:
    if isinstance(input_path, SceneContainer):
        return input_path, None, ""
    path_obj = Path(input_path)
    return None, path_obj, path_obj.suffix


_DECODING_TEMPLATE_PACKAGE = "ffsplat.conf.decoding_templates"


def _decoding_template_from_resource(resource_name: str) -> DecodingTemplate:
    with importlib.resources.as_file(
        importlib.resources.files(_DECODING_TEMPLATE_PACKAGE).joinpath(resource_name)
    ) as yaml_path:
        return DecodingTemplate.from_yaml_file(yaml_path)


def _require_path(path_obj: Path | None, context: str) -> Path:
    if path_obj is None:
        raise ValueError(f"Path input required for {context} decoding")
    return path_obj


def _ensure_container(
    container: SceneContainer | None,
    path_obj: Path | None,
) -> SceneContainer:
    if container is not None:
        return container
    if path_obj is None:
        raise ValueError("Input path required when container is not provided")
    return ingest_container(path_obj)


def _resolve_decoding_template(
    input_format: str,
    *,
    container: SceneContainer | None,
    path_obj: Path | None,
    suffix: str,
) -> tuple[DecodingTemplate, SceneContainer | None]:
    match input_format:
        case "3DGS-INRIA.ply" | "3DGS-INRIA-nosh.ply":
            resolved_path = _require_path(path_obj, input_format)
            if suffix.lower() != ".ply":
                raise ValueError("Input file must be a .ply file for 3DGS-INRIA format")
            with resolved_path.open("rb") as fh:  # a ply without f_rest (SH degree 0) decodes as nosh
                _, properties, _ = parse_ply_header(fh.read(8192))
            name = input_format if "f_rest_0" in properties else "3DGS-INRIA-nosh.ply"
            template = _decoding_template_from_resource(f"{name}_decoding_template.yaml").with_input_path(resolved_path)
            return template, container
        case "smurfx" | "SOG-XT":
            resolved_container = _ensure_container(container, path_obj)
            template = DecodingTemplate.from_container_bytes(resolved_container)
            return template, resolved_container
        case _:
            raise ValueError(
                f"Unknown input format {input_format!r}: ffsplat decodes a ply (3DGS-INRIA.ply, 3DGS-INRIA-nosh.ply), "
                f"a SOG-XT scene or a container with its own container_meta.yaml ({' or '.join(CONTAINER_INPUT_FORMATS)})"
            )


def infer_input_format(path: Path) -> str | None:
    """The input format of a .ply file, a SOG-XT archive or folder, or a folder with a container_meta.yaml."""
    if not path.exists():
        raise FileNotFoundError(f"No such file or directory: {path}")
    if path.is_file() and path.suffix.lower() == ".ply":
        return "3DGS-INRIA.ply"
    if path.is_file() and zipfile.is_zipfile(path):
        return "SOG-XT"
    if (path / "container_meta.yaml").is_file():
        return "smurfx"
    return "SOG-XT" if (path / "meta.json").is_file() else None


def decode_gaussians(
    path: Path | str | SceneContainer, input_format: str | None = None, verbose: bool = False
) -> Gaussians:
    """Decode a container or file to a Gaussians scene, on the GPU if torch finds one, else on the CPU.

    Without *input_format*, a path is decoded in the format `infer_input_format` finds and a container in memory as
    an ffsplat container.
    """
    container, path_obj, suffix = _normalize_decode_inputs(path)
    if input_format is None:
        input_format = "SOG-XT" if path_obj is None else infer_input_format(path_obj)
        if input_format is None:
            raise ValueError(
                f"Cannot infer the input format of {path}: not a .ply file, a ZIP archive or a folder with "
                "container_meta.yaml or meta.json"
            )
    decoding_template, container = _resolve_decoding_template(
        input_format,
        container=container,
        path_obj=path_obj,
        suffix=suffix,
    )

    decoder = SceneDecoder(decoding_template, container=container)
    decoder.decode(verbose=verbose)
    return decoder.scene.to(default_device())
