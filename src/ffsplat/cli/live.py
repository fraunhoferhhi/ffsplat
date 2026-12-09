import atexit
import copy
import io
import math
import os
import shutil
import sys
import threading
import time
import traceback
from argparse import ArgumentParser
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import partial
from html import escape
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, TextIO, cast, override

import numpy as np
import torch
import viser
import yaml
from gsplat.rendering import rasterization
from jaxtyping import Float, Float32, UInt8
from numpy.typing import NDArray
from torch import Tensor

from ..cli import convert as convert_cli
from ..cli.eval import get_directory_size
from ..cli.format_discovery import INPUT_FORMAT_HELP, discover_output_formats
from ..coding.scene_decoder import CONTAINER_INPUT_FORMATS, decode_gaussians
from ..coding.scene_encoder import (
    EncodingParams,
    TransformationExecutionError,
    encode_gaussians_to_memory,
    process_operation,
)
from ..datasets.dataset import Dataset
from ..models.transformations import get_dynamic_params
from ..render.viewer import CameraState, Viewer
from ..reports import EvaluationConfig, EvaluationRun, ViewSample, evaluate_gaussians, load_dataset, write_html_report
from ..reports.attribute_stats import compute_attribute_stats, compute_raw_field_bytes
from ..reports.html import _format_field_summary
from ..storage import SceneContainer, ingest_container, write_container_to_path
from ..utils import shared_temp_store
from ..utils.units import bytes_to_megabytes
from .dataset_args import DATASET_KINDS, add_dataset_args
from .input_format_infer import resolve_input_format

_REPORT_LEVEL_LABELS = {
    "stats": "Stats (skip saving rendered views)",
    "full": "Full (save rendered views)",
}
_REPORT_LEVEL_LABEL_TO_VALUE = {label: value for value, label in _REPORT_LEVEL_LABELS.items()}


def _get_report_level_label(level: str) -> str:
    return _REPORT_LEVEL_LABELS.get(level, level.title())


def get_table_row(scene: str, scene_metrics: dict[str, float | int], include_dreamsim: bool) -> str:
    table_row = f"<tr><td>{scene}</td>"
    table_row += f"<td>{_format_metric(scene_metrics.get('psnr'), '.3f')}</td>"
    table_row += f"<td>{_format_metric(scene_metrics.get('ssim'), '.4f')}</td>"
    table_row += f"<td>{_format_metric(scene_metrics.get('lpips'), '.3f')}</td>"
    if include_dreamsim:
        table_row += f"<td>{_format_metric(scene_metrics.get('dreamsim'), '.3f')}</td>"
    table_row += f"<td>{bytes_to_megabytes(scene_metrics['size']):.3f}</td>"
    table_row += f"<td>{scene_metrics['num_GS']}</td>"
    table_row += "</tr>"
    return table_row


def _format_metric(value: float | int | None, fmt: str) -> str:
    if value is None:
        return "n/a"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if math.isnan(number):
        return "n/a"
    return format(number, fmt)


def _normalize_input_fields_for_summary(input_fields: Sequence[str] | dict[str, str]) -> tuple[str, ...]:
    if isinstance(input_fields, Sequence):
        return tuple(str(name) for name in input_fields)
    if isinstance(input_fields, dict):
        prefix = input_fields.get("from_fields_with_prefix")
        if prefix:
            return (f"{prefix}*",)
    return ()


def _outputs_split(params: dict[str, Any], _: tuple[str, ...]) -> list[str]:
    return [str(name) for name in params.get("to_field_list", []) if isinstance(name, str)]


def _outputs_split_bytes(params: dict[str, Any], _: tuple[str, ...]) -> list[str]:
    prefix = params.get("to_fields_with_prefix")
    into_dim = params.get("into_dim")
    num_bytes = int(params.get("num_bytes", 0))
    if prefix is not None:
        if not isinstance(prefix, str) or not prefix:
            return []
        if num_bytes <= 0:
            return [f"{prefix}*"]
        return [f"{prefix}{idx}" for idx in range(num_bytes)]
    if into_dim is not None:
        # Dimension mode preserves the original field name; the caller already
        # knows which field that is, so we simply echo the input marker.
        return list(_)
    return []


def _outputs_cluster(params: dict[str, Any], _: tuple[str, ...]) -> list[str]:
    prefix = params.get("to_fields_with_prefix")
    if not isinstance(prefix, str) or not prefix:
        return []
    return [f"{prefix}labels", f"{prefix}centroids"]


def _outputs_codebook(params: dict[str, Any], inputs: tuple[str, ...]) -> list[str]:
    outputs: list[str] = []
    primary = inputs[0] if inputs else ""
    base = primary or params.get("residual_field") or ""
    if isinstance(base, str) and base.endswith("_residual"):
        base = base[: -len("_residual")]

    def add(name: Any) -> None:
        if isinstance(name, str) and name and name not in outputs:
            outputs.append(name)

    add(primary)
    add(params.get("labels_field") or (f"{base}_labels" if base else None))
    add(params.get("codebook_field") or (f"{base}_codebook" if base else None))
    if params.get("emit_residual"):
        add(params.get("residual_field") or (f"{base}_residual" if base else None))
    add(params.get("accumulate_to_field"))
    return outputs


def _outputs_sort(params: dict[str, Any], _: tuple[str, ...]) -> list[str]:
    outputs: list[str] = []
    to_field = params.get("to_field")
    if isinstance(to_field, str):
        outputs.append(to_field)
    labels = params.get("labels")
    if isinstance(labels, str):
        outputs.append(labels)
    weights = params.get("weights")
    if isinstance(weights, dict):
        for name in weights:
            if isinstance(name, str):
                outputs.append(name)
    return outputs


def _outputs_reindex(params: dict[str, Any], _: tuple[str, ...]) -> list[str]:
    value = params.get("src_field")
    return [value] if isinstance(value, str) else []


def _outputs_write_file(params: dict[str, Any], _: tuple[str, ...]) -> list[str]:
    value = params.get("type")
    return [value] if isinstance(value, str) else []


def _outputs_lookup(params: dict[str, Any], _: tuple[str, ...]) -> list[str]:
    value = params.get("to_field")
    return [value] if isinstance(value, str) else []


def _outputs_combine(params: dict[str, Any], _: tuple[str, ...]) -> list[str]:
    value = params.get("to_field")
    return [value] if isinstance(value, str) else []


_TRANSFORM_OUTPUT_HELPERS: dict[str, Callable[[dict[str, Any], tuple[str, ...]], list[str]]] = {
    "split": _outputs_split,
    "split_bytes": _outputs_split_bytes,
    "cluster": _outputs_cluster,
    "codebook_quantize": _outputs_codebook,
    "sort": _outputs_sort,
    "reindex": _outputs_reindex,
    "write_file": _outputs_write_file,
    "lookup": _outputs_lookup,
    "combine": _outputs_combine,
}

_INPUT_PASSTHROUGH_EXCLUDES = {"split", "split_bytes", "cluster", "write_file", "read_file"}


def _infer_transform_outputs_for_summary(
    transform_type: str, params: dict[str, Any], inputs: tuple[str, ...]
) -> tuple[str, ...]:
    helper = _TRANSFORM_OUTPUT_HELPERS.get(transform_type)
    outputs = helper(params, inputs) if helper else []

    if transform_type not in _INPUT_PASSTHROUGH_EXCLUDES:
        for name in inputs:
            if isinstance(name, str) and name not in outputs:
                outputs.append(name)

    if not outputs:
        outputs = list(inputs)

    return tuple(outputs)


def _summarize_transform_flow(operation: dict[str, Any], transformation: dict[str, Any]) -> str:
    transform_type = next(iter(transformation.keys()))
    params = transformation[transform_type]
    input_fields = operation["input_fields"]
    input_names = _normalize_input_fields_for_summary(input_fields)
    output_names = _infer_transform_outputs_for_summary(transform_type, params, input_names)
    return _format_field_summary(input_names, output_names)["summary"]


def _render_cuda_memory_html(
    *,
    allocated_bytes: int | None,
    reserved_bytes: int | None,
    total_bytes: int | None,
) -> str:
    if allocated_bytes is None or reserved_bytes is None or total_bytes is None or total_bytes <= 0:
        return "<div style='font-style:italic;'>CUDA memory: unavailable</div>"

    used_bytes = max(float(reserved_bytes), float(allocated_bytes))
    total_float = float(total_bytes)
    percent = max(0.0, min(100.0, (used_bytes / total_float) * 100.0))

    gb_factor = 1_000_000_000.0
    allocated_gb = float(allocated_bytes) / gb_factor
    reserved_gb = float(reserved_bytes) / gb_factor
    used_gb = used_bytes / gb_factor
    total_gb = total_float / gb_factor

    label = f"{used_gb:.2f} / {total_gb:.2f} GB"
    tooltip = escape(f"allocated {allocated_gb:.2f} GB • reserved {reserved_gb:.2f} GB • total {total_gb:.2f} GB")
    bar_html = f"""
<div style="padding:6px 8px;">
  <div style="display:flex;align-items:center;gap:12px;">
    <div style="flex:1;min-width:0;height:10px;background:rgba(255,255,255,0.12);border-radius:6px;overflow:hidden;">
      <div style="height:100%;width:{percent:.1f}%;background:linear-gradient(90deg,#38bdf8,#2563eb);"></div>
    </div>
    <div style="font-family:var(--viser-font-mono,monospace);font-size:0.85rem;" title="{tooltip}">{label}</div>
  </div>
</div>
""".strip()
    return bar_html


@dataclass
class SceneReport:
    path: Path
    url: str


@dataclass
class SceneAttributeStats:
    rows: list[dict[str, Any]]
    total: int


@dataclass
class SceneData:
    id: int
    description: str
    input_format: str
    label: str = "scene"
    output_format: str | None = None
    encoding_params: EncodingParams | None = None
    container: SceneContainer | None = None
    source_path: Path | None = None
    materialized_path: Path | None = None
    scene_metrics: dict[str, float | int] | None = None
    evaluation_run: EvaluationRun | None = None
    evaluation_assets_dir: Path | None = None
    reports: list[SceneReport] = field(default_factory=list)
    report_button: Any | None = None
    report_status: Any | None = None
    description_handle: Any | None = None
    load_button: Any | None = None
    eval_dirty: bool = True
    container_digest: str | None = None
    folder_title: str | None = None
    folder_handle: Any | None = None
    variant_tag: str | None = None
    attribute_stats: SceneAttributeStats | None = None
    # gaussians: Tensor


class InteractiveConversionViewer(Viewer):
    """This class is an extension of the nerfview viewer for the InteractiveConversionTool."""

    def __init__(
        self,
        server: viser.ViserServer,
        render_fn: Callable[
            [CameraState, tuple[int, int]],
            UInt8[np.ndarray, "H W 3"] | tuple[UInt8[np.ndarray, "H W 3"], Float32[np.ndarray, "H W"] | None],
        ],
        mode: Literal["rendering", "training"] = "rendering",
    ) -> None:
        super().__init__(server, render_fn, mode)
        self.convert_gui_handles: list = []
        self.load_buttons: list = []
        self.cache_stats_button = None
        self.cache_cuda_html = None
        self.cache_clear_button = None
        self.report_level_dropdown_convert = None
        self.report_level_dropdown_scenes = None

    @override
    def _define_guis(self) -> None:
        self.server.gui.configure_theme(control_width="large", control_layout="fixed", dark_mode=True)
        self.scene_label = self.server.gui.add_markdown("Showing scene: None")
        self.tab_group = self.server.gui.add_tab_group()
        super()._define_guis()

        # ------------------------------------------------------------------
        # Stdout viewer - collapsible folder showing recent console output.
        # ------------------------------------------------------------------
        with self.server.gui.add_folder("Stdout Logs", expand_by_default=True) as self._stdout_folder:
            # Use a <pre> block inside a scrollable container. Keep a
            # reference so we can update it from the stdout redirector.
            self._stdout_html = self.server.gui.add_html(
                "<pre style='white-space:pre-wrap;font-family:monospace;margin:0;padding:8px;'></pre>"
            )

        # Hook Python stdout/stderr so new prints appear in the GUI.
        # We keep the original streams so behaviour in the terminal is
        # unchanged.
        class _GuiStdout(io.TextIOBase):
            """Wraps an underlying stream and mirrors the last few lines to a
            viser HTML handle."""

            def __init__(self, orig: TextIO, html_handle: viser.GuiHtmlHandle) -> None:
                self._orig = orig
                self._html_handle = html_handle
                self._buf: deque[str] = deque(maxlen=5)
                # Access to GUI API for sending JS scroll command.
                self._gui_api = html_handle._impl.gui_api

            # Required TextIOBase overrides ---------------------------------
            def write(self, text: str) -> int:
                self._orig.write(text)

                # If tqdm or similar writes carriage-return updates, update
                # the last line instead of appending.
                if "\r" in text and "\n" not in text:
                    last = text.split("\r")[-1].rstrip()
                    if self._buf:
                        self._buf[-1] = last
                    else:
                        self._buf.append(last)
                else:
                    for part in text.split("\n"):
                        if part == "":
                            continue
                        self._buf.append(part)

                self._refresh_html()
                return len(text)

            def flush(self) -> None:
                self._orig.flush()

            # Internal ------------------------------------------------------
            def _refresh_html(self) -> None:
                content = (
                    "<pre style='white-space:pre-wrap;font-family:monospace;margin:0;padding:8px;'>"
                    + "\n".join(self._buf)
                    + "</pre>"
                )
                self._html_handle.content = content

        # Redirect once.
        if not isinstance(sys.stdout, _GuiStdout):
            gui_stream = _GuiStdout(sys.stdout, self._stdout_html)
            sys.stdout = gui_stream
            sys.stderr = gui_stream  # mirror stderr as well.

    @override
    def _connect_client(self, client: viser.ClientHandle) -> None:
        super()._connect_client(client)
        client.camera.up_direction = np.array([0, -1, 0])

    def add_scenes(
        self,
        results_path: Path,
        report_level: str,
        report_level_change_fn: Callable[[str, str], None],
    ) -> None:
        self.scenes_tab = self.tab_group.add_tab("Scenes")
        with self.scenes_tab:
            self.results_path_input = self.server.gui.add_text("store at:", results_path.as_posix())
            report_level_labels = list(_REPORT_LEVEL_LABELS.values())
            default_report_label = _get_report_level_label(report_level)
            self.report_level_dropdown_scenes = self.server.gui.add_dropdown(
                "Report detail",
                report_level_labels,
                initial_value=default_report_label,
            )
            self.report_level_dropdown_scenes.on_update(
                lambda event: report_level_change_fn(
                    _REPORT_LEVEL_LABEL_TO_VALUE.get(event.target.value, report_level),
                    "scenes",
                )
            )

    def add_eval(self, eval_fn: Callable) -> None:
        with self.tab_group.add_tab("Evaluation") as self.eval_tab:
            self.eval_button = self.server.gui.add_button("Run evaluation")
            self.eval_button.on_click(eval_fn)
            self.eval_info = self.server.gui.add_markdown("")
            self.eval_info.visible = False
            self.eval_progress = self.server.gui.add_progress_bar(0.0)
            self.eval_progress.visible = False
            self.eval_table = self.server.gui.add_html("")

    def add_convert(
        self,
        output_formats: list[str],
        report_toggle_fn: Callable[[bool], None],
        reset_dynamic_params_gui_fn: Callable,
        convert_button_fn: Callable,
        live_preview_fn: Callable,
        report_level: str,
        report_level_change_fn: Callable[[str, str], None],
    ) -> None:
        with self.tab_group.add_tab("Convert") as self.convert_tab:
            if not output_formats:
                raise ValueError("No encoding formats were found under ffsplat.conf.format")
            self._output_dropdown = self.server.gui.add_dropdown(
                "Output format", output_formats, initial_value="SOG-XT"
            )
            self._output_dropdown.on_update(reset_dynamic_params_gui_fn)
            self._report_checkbox = self.server.gui.add_checkbox("Generate HTML report", True)
            self._report_checkbox.on_update(lambda event: report_toggle_fn(bool(event.target.value)))
            report_level_labels = list(_REPORT_LEVEL_LABELS.values())
            default_report_label = _get_report_level_label(report_level)
            self.report_level_dropdown_convert = self.server.gui.add_dropdown(
                "Report detail",
                report_level_labels,
                initial_value=default_report_label,
            )
            self.report_level_dropdown_convert.on_update(
                lambda event: report_level_change_fn(
                    _REPORT_LEVEL_LABEL_TO_VALUE.get(event.target.value, report_level),
                    "convert",
                )
            )
            self.report_level_dropdown_convert.disabled = False
            self._convert_button = self.server.gui.add_button("Convert")
            self._convert_button.on_click(convert_button_fn)
            self._live_preview_checkbox = self.server.gui.add_checkbox("Live preview", False)
            self._live_preview_checkbox.on_update(live_preview_fn)
            with self.server.gui.add_folder("Cache Controls", expand_by_default=False) as self._cache_controls_folder:
                self.cache_stats_button = self.server.gui.add_button("Cache stats")
                self.cache_cuda_html = self.server.gui.add_html(
                    _render_cuda_memory_html(
                        allocated_bytes=None,
                        reserved_bytes=None,
                        total_bytes=None,
                    )
                )
                self.cache_clear_button = self.server.gui.add_button("Empty cache")
        reset_dynamic_params_gui_fn(None)

    def add_to_scene_tab(
        self,
        scene_id: int,
        description: str,
        folder_title: str,
        load_fn: Callable[[int], None],
        save_fn: Callable[[int], None],
        save_params_fn: Callable[[int], None],
        report_fn: Callable[[int], None],
    ) -> tuple[Any, Any, Any, Any, Any]:
        with self.scenes_tab, self.server.gui.add_folder(folder_title) as folder_handle:
            self.last_scene_folder = folder_handle
            description_handle = self.server.gui.add_markdown(description)
            self.last_scene_description = description_handle
            load_button = self.server.gui.add_button("Load scene")
            load_button.on_click(lambda _: load_fn(scene_id))
            save_button = self.server.gui.add_button("Save scene")
            save_button.on_click(lambda _: save_fn(scene_id))
            save_button = self.server.gui.add_button("Save encoding parameters")
            save_button.on_click(lambda _: save_params_fn(scene_id))
            report_button = self.server.gui.add_button("Create report")
            report_button.on_click(lambda _: report_fn(scene_id))
            report_status = self.server.gui.add_html("")
            self.load_buttons.append(load_button)
        return report_button, report_status, description_handle, load_button, folder_handle

    def add_test_functionality(self, test_fn: Callable) -> None:
        """This function is for development only. Adds a button to run a new function."""
        with self.server.gui.add_folder("Test") as self.test_folder:
            self._test_button = self.server.gui.add_button("Run test")
            self._test_button.on_click(test_fn)
            self._test_button.on_click(self.rerender)


class InteractiveConversionTool:
    """This class manages the data needed for the interactive tool.
    It defines the functionality of GUI elements of the InteractiveConversionViewer and manages
    the interactions between the Runner and the InteractiveConversionViewer.
    Dynamically build GUI elements are also added by this class.
    """

    table_base = """
<div style="overflow-x:auto;display: flex; justify-content: center;">
  <style>
    table {
      width: 90%;
      border-collapse: collapse;
      table-layout: auto;
    }

    th, td {
      padding: 8px;
      text-align: left;
      border: 1px solid grey;
      word-wrap: break-word; /* Ensures long words are broken onto the next line */
      white-space: normal; /* Prevents text from overflowing horizontally */
    }

  </style>

  <table>
"""
    table_end = """
  </table>
</div>
"""
    # set from the template of the selected output format when the Convert tab is built
    encoding_params: EncodingParams

    enable_scene_loading: bool = True

    live_preview_active: bool = False
    compute_lpips: bool = True
    compute_dreamsim: bool = True

    def __init__(
        self,
        input_path: Path,
        input_format: str,
        dataset_path: Path,
        eval_data_factor: int,
        test_every: int,
        results_path: Path,
        port: int = 8080,
        verbose: bool = False,
    ) -> None:
        self.input_path = input_path
        self.input_format = input_format
        self.dataset_path = dataset_path
        self.eval_data_factor = eval_data_factor
        self.test_every = test_every
        self.dataset: Dataset | None = None
        self.verbose = verbose
        self.scenes: list[SceneData] = []
        self.preview_scene_id: int | None = None
        self.temp_store = shared_temp_store()
        self.report_generation_enabled = True
        self._report_checkbox_previous = True
        self._template_cache: dict[str, EncodingParams] = {}
        self._scene_variant_counters: dict[str, int] = {}
        self.viewer_static_root = Path(viser.__file__).resolve().parent / "client" / "build"
        self.report_session_root = (
            self.viewer_static_root / "reports" / datetime.now().replace(microsecond=0).isoformat().replace(":", "-")
        )
        self.report_session_root.mkdir(parents=True, exist_ok=True)
        atexit.register(self._cleanup_reports)
        self.report_level = "stats"

        # Load gaussians
        self.input_gaussians = decode_gaussians(
            path=input_path,
            input_format=input_format,
            verbose=self.verbose,
        )
        self.input_gaussians = self.input_gaussians.to("cuda")
        if input_format in CONTAINER_INPUT_FORMATS:
            try:
                self.input_container = ingest_container(input_path)
            except Exception:
                self.input_container = None
        else:
            self.input_container = None

        # set the current gaussians to the input gaussians
        self.current_scene = 0
        self.gaussians = self.input_gaussians

        self.runner: Runner = Runner(self)

        # start viewer
        self.server = viser.ViserServer(port=port, verbose=False)

        self.viewer = InteractiveConversionViewer(server=self.server, render_fn=self.bound_render_fn, mode="rendering")

        # first tab: conversion controls
        self.available_output_formats = discover_output_formats()
        self.viewer.add_convert(
            self.available_output_formats,
            self._on_report_checkbox_changed,
            self.reset_dynamic_params_gui,
            self.convert_button_callback,
            self.live_preview_callback,
            self.report_level,
            self._handle_report_level_change,
        )
        self._setup_cache_controls()

        # second tab: scenes listing
        results_path = results_path / Path(datetime.now().replace(microsecond=0).isoformat())
        self.viewer.add_scenes(results_path, self.report_level, self._handle_report_level_change)

        # third tab: evaluation
        if dataset_path is not None:
            self.dataset = load_dataset(dataset_path, factor=eval_data_factor, test_every=test_every)
        self.viewer.add_eval(self.full_evaluation)

        # input gaussians are added to the scenes
        self.add_scene(
            description="input",
            input_format=input_format,
            encoding_params=None,
            label="input",
            source_path=input_path,
        )

        # self.viewer.add_test_functionality(self.change_scene)

    def _setup_cache_controls(self) -> None:
        viewer = self.viewer
        cache_button = getattr(viewer, "cache_stats_button", None)
        cache_clear = getattr(viewer, "cache_clear_button", None)
        if cache_button is None or cache_clear is None:
            return

        cache_button.on_click(lambda _: self._refresh_cache_controls())
        cache_clear.on_click(self._on_cache_clear_clicked)
        self._refresh_cache_controls()

    def _on_cache_clear_clicked(self, _event: viser.GuiEvent) -> None:
        process_operation.cache_clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._refresh_cache_controls()

    def _refresh_cache_controls(self) -> None:
        viewer = self.viewer
        cache_button = getattr(viewer, "cache_stats_button", None)
        cache_html = getattr(viewer, "cache_cuda_html", None)

        info = process_operation.cache_info()
        label = f"Cache hits {info.hits} · misses {info.misses} · size {info.currsize}/{info.maxsize}"
        if cache_button is not None:
            cache_button.label = label

        if cache_html is not None:
            if torch.cuda.is_available():
                device = torch.cuda.current_device()
                allocated = torch.cuda.memory_allocated(device)
                reserved = torch.cuda.memory_reserved(device)
                total = torch.cuda.get_device_properties(device).total_memory
                mem_html = _render_cuda_memory_html(
                    allocated_bytes=allocated,
                    reserved_bytes=reserved,
                    total_bytes=total,
                )
            else:
                mem_html = _render_cuda_memory_html(
                    allocated_bytes=None,
                    reserved_bytes=None,
                    total_bytes=None,
                )
            cache_html.content = mem_html

    def _on_report_checkbox_changed(self, value: bool) -> None:
        self.report_generation_enabled = value
        dropdown = getattr(self.viewer, "report_level_dropdown_convert", None)
        if dropdown is not None:
            dropdown.disabled = not value

    def _handle_report_level_change(self, level: str, source: str) -> None:
        normalized = level if level in _REPORT_LEVEL_LABELS else "stats"
        if normalized != self.report_level:
            self.report_level = normalized
            for scene in self.scenes:
                scene.eval_dirty = True
                scene.evaluation_run = None
                scene.evaluation_assets_dir = None
                scene.attribute_stats = None
        label = _get_report_level_label(self.report_level)
        dropdown = self.viewer.report_level_dropdown_convert
        if source != "convert" and dropdown is not None and dropdown.value != label:
            dropdown.value = label
        dropdown = self.viewer.report_level_dropdown_scenes
        if source != "scenes" and dropdown is not None and dropdown.value != label:
            dropdown.value = label

    def remove_last_scene(self) -> None:
        if not self.scenes:
            return
        removed_scene = self.scenes.pop()
        if self.viewer.load_buttons:
            self.viewer.load_buttons.pop()
        if getattr(self.viewer, "last_scene_folder", None) is not None:
            self.viewer.last_scene_folder.remove()
        if self.preview_scene_id == removed_scene.id:
            self.preview_scene_id = None
        self.update_eval_table()

    def add_scene(
        self,
        *,
        description: str,
        input_format: str,
        encoding_params: EncodingParams | None,
        label: str | None = None,
        output_format: str | None = None,
        container: SceneContainer | None = None,
        source_path: Path | None = None,
        materialized_path: Path | None = None,
        auto_load: bool = True,
    ) -> int:
        scene_id = len(self.scenes)
        scene_label = label or self._derive_scene_label(description, input_format, encoding_params)
        scene_container = container
        scene_encoding = copy.deepcopy(encoding_params) if encoding_params is not None else None
        container_digest = scene_container.manifest_digest() if scene_container is not None else None
        scene = SceneData(
            id=scene_id,
            description=description,
            input_format=input_format,
            label=scene_label,
            output_format=output_format,
            encoding_params=scene_encoding,
            container=scene_container,
            source_path=source_path,
            materialized_path=materialized_path,
            container_digest=container_digest,
        )
        folder_title = self._compute_scene_folder_title(scene)
        scene.folder_title = folder_title
        self.scenes.append(scene)
        report_button, report_status, description_handle, load_button, folder_handle = self.viewer.add_to_scene_tab(
            scene_id,
            description,
            folder_title,
            self.load_scene,
            self._save_scene,
            self._save_encoding_params,
            self.handle_report_button,
        )
        scene.report_button = report_button
        scene.report_status = report_status
        scene.description_handle = description_handle
        scene.load_button = load_button
        scene.folder_handle = folder_handle
        self.update_scene_report_ui(scene_id)
        if auto_load:
            self.load_scene(scene_id)
        return scene_id

    def _derive_scene_label(self, description: str, input_format: str, encoding_params: EncodingParams | None) -> str:
        if encoding_params is not None and getattr(encoding_params, "profile", None):
            return str(encoding_params.profile)
        candidate = (description or "").strip()
        if candidate:
            first_line = candidate.splitlines()[0]
            return first_line.strip("* ") or first_line
        return input_format

    def handle_report_button(self, scene_id: int) -> None:
        scene = self.scenes[scene_id]
        if scene.encoding_params is None:
            return
        if scene.reports:
            # Report exists but button was clicked - shouldn't happen as button should be disabled
            # But just in case, print the URL
            latest = scene.reports[-1]
            print(f"Report available at {latest.url}")
            return
        # No report - create one
        self.runner.create_report(scene_id)

    def register_report(self, scene_id: int, html_path: Path) -> None:
        scene = self.scenes[scene_id]
        url = self._relative_report_url(html_path)
        scene.reports.append(SceneReport(path=html_path, url=url))
        self.update_scene_report_ui(scene_id)

    def update_scene_report_ui(self, scene_id: int) -> None:
        scene = self.scenes[scene_id]
        button = scene.report_button
        status = scene.report_status
        if button is None or status is None:
            return
        if scene.encoding_params is None:
            button.label = "Report N/A"
            button.disabled = True
            status.content = (
                "<div style='margin-left: 8px;'><em>Reports are not available for the input scene.</em></div>"
            )
            return
        if scene.reports:
            # Gray out button and show link
            button.label = "Report available"
            button.disabled = True
            latest = scene.reports[-1]
            status.content = (
                f"<div style='margin-left: 8px;'>"
                f"<a href='{escape(latest.url)}' target='_blank' rel='noopener noreferrer' "
                f"style='color: #4CAF50; text-decoration: none;'>→ Open report</a>"
                f"</div>"
            )
        else:
            # No report yet
            button.label = "Create report"
            button.disabled = False
            status.content = ""

    def _relative_report_url(self, path: Path) -> str:
        try:
            rel = path.relative_to(self.viewer_static_root)
            return f"/{rel.as_posix()}"
        except ValueError:
            return path.as_uri()

    def _cleanup_reports(self) -> None:
        try:
            if self.report_session_root.exists():
                shutil.rmtree(self.report_session_root, ignore_errors=True)
        except Exception as e:
            print(f"Warning: Failed to clean up reports: {e}")

    def scene_size_bytes(self, scene: SceneData) -> int | None:
        if scene.container is not None:
            return scene.container.total_size_bytes()
        candidate = scene.materialized_path or scene.source_path
        if candidate is None:
            return None
        return get_directory_size(candidate)

    def ensure_baseline_evaluated(self) -> None:
        if self.dataset is None or not self.scenes:
            return

        baseline = self.scenes[0]
        if not baseline.eval_dirty and baseline.evaluation_run is not None:
            return

        previous_scene = getattr(self, "current_scene", 0)
        self.load_scene(0)
        self.runner._eval(0)
        baseline.eval_dirty = False

        if previous_scene != 0:
            self.load_scene(previous_scene)

    def _get_template_params(self, template_name: str) -> EncodingParams | None:
        if template_name in self._template_cache:
            return self._template_cache[template_name]
        try:
            template = EncodingParams.from_template_yaml(template_name)
        except ValueError:
            return None
        self._template_cache[template_name] = template
        return template

    def _encoding_matches_template(self, encoding_params: EncodingParams, template_name: str) -> bool:
        template = self._get_template_params(template_name)
        if template is None:
            return False
        return encoding_params.ops == template.ops and encoding_params.scene == template.scene

    def _ensure_unique_folder_title(self, proposed: str, existing_titles: set[str]) -> str:
        if proposed not in existing_titles:
            return proposed
        counter = 2
        base = proposed
        while True:
            candidate = f"{base}-c{counter}"
            if candidate not in existing_titles:
                return candidate
            counter += 1

    def _compute_scene_folder_title(self, scene: SceneData) -> str:
        existing_titles = {s.folder_title for s in self.scenes if s is not scene and s.folder_title}
        template_name = scene.output_format or (scene.encoding_params.profile if scene.encoding_params else None)
        proposed = scene.label or f"scene-{scene.id}"

        if scene.encoding_params is not None and template_name:
            if self._encoding_matches_template(scene.encoding_params, template_name):
                scene.variant_tag = None
                proposed = template_name
            else:
                if scene.variant_tag is None:
                    next_idx = self._scene_variant_counters.get(template_name, 0) + 1
                    self._scene_variant_counters[template_name] = next_idx
                    scene.variant_tag = f"v{next_idx}"
                proposed = f"{template_name}-{scene.variant_tag}"
        else:
            scene.variant_tag = None

        return self._ensure_unique_folder_title(proposed, existing_titles)

    def _refresh_scene_folder_title(self, scene_id: int) -> None:
        scene = self.scenes[scene_id]
        new_title = self._compute_scene_folder_title(scene)
        scene.folder_title = new_title
        if scene.folder_handle is not None:
            scene.folder_handle.label = new_title

    def _update_scene_description(self, scene: SceneData, description: str) -> None:
        scene.description = description
        if scene.description_handle is not None:
            scene.description_handle.content = description

    def _assign_scene_container(
        self,
        scene: SceneData,
        container: SceneContainer,
        *,
        materialized_path: Path | None = None,
    ) -> None:
        scene.container = container
        scene.materialized_path = materialized_path
        scene.container_digest = container.manifest_digest()
        scene.scene_metrics = None
        scene.evaluation_run = None
        scene.evaluation_assets_dir = None
        scene.eval_dirty = True

    def _save_scene(self, scene_id: int) -> None:
        print(f"Saving scene {scene_id}...")
        scene_path = Path(self.viewer.results_path_input.value) / Path(f"scene_{scene_id}/data")
        shutil.rmtree(scene_path, ignore_errors=True)  # saving a scene again replaces it
        scene_path.mkdir(parents=True, exist_ok=True)

        scene = self.scenes[scene_id]
        if scene.container is not None:
            write_container_to_path(scene.container, scene_path)
            scene.materialized_path = scene_path
            return

        source = scene.materialized_path or scene.source_path
        if source is None:
            print(f"Scene {scene_id} has no container or source path; nothing to save.")
            return
        if source.is_dir():
            shutil.copytree(source, scene_path, dirs_exist_ok=True)
        else:
            target_file = scene_path / source.name
            shutil.copy2(source, target_file)

    def _save_encoding_params(self, scene_id: int) -> None:
        print(f"Saving encoding parameters from scene {scene_id}...")
        params_path = Path(self.viewer.results_path_input.value) / Path(f"scene_{scene_id}/encoding_params")
        if not os.path.exists(params_path):
            os.makedirs(params_path)
        encoding_params = self.scenes[scene_id].encoding_params
        if encoding_params:
            encoding_params.to_yaml_file(params_path)

    def load_scene(self, scene_id: int) -> None:
        print(f"Loading scene {scene_id}...")

        # update the load buttons
        if self.enable_scene_loading:
            self.viewer.load_buttons[self.current_scene].disabled = False
            self.current_scene = scene_id
            self.viewer.load_buttons[self.current_scene].disabled = True

        scene = self.scenes[scene_id]
        scene_name = scene.folder_title or scene.label or f"scene-{scene_id}"
        if self.viewer._live_preview_checkbox.value and self.preview_scene_id == scene_id:
            self.viewer.scene_label.content = f"Showing live preview: {scene_name}"
        else:
            self.viewer.scene_label.content = f"Showing scene: {scene_name}"

        # load scene
        if scene.container is not None:
            decoded = decode_gaussians(
                path=scene.container,
                input_format="smurfx",
                verbose=self.verbose,
            )
        else:
            source = scene.materialized_path or scene.source_path
            if source is None:
                raise FileNotFoundError(f"Scene {scene_id} has no associated data to load.")
            decoded = decode_gaussians(
                source,
                input_format=scene.input_format,
                verbose=self.verbose,
            )
        self.gaussians = decoded.to("cuda")

        self.viewer.rerender(None)

    def update_eval_table(self) -> None:
        include_dreamsim = any(
            scene.scene_metrics is not None and "dreamsim" in scene.scene_metrics for scene in self.scenes
        )
        rows: list[str] = []
        for idx, scene in enumerate(self.scenes):
            if scene.scene_metrics is not None:
                base_label = scene.folder_title or scene.label or f"scene-{scene.id}"
                if self.live_preview_active and idx == self.preview_scene_id:
                    row_label = f"{base_label} (preview)"
                else:
                    row_label = base_label
                rows.append(get_table_row(row_label, scene.scene_metrics, include_dreamsim))

        header_cells = [
            "<th>Configuration</th>",
            "<th>PSNR</th>",
            "<th>SSIM</th>",
            "<th>LPIPS</th>",
        ]
        if include_dreamsim:
            header_cells.append("<th>DreamSim</th>")
        header_cells.extend(["<th>Size (MB)</th>", "<th>Number of GS</th>"])

        header_html = "<thead><tr>" + "".join(header_cells) + "</tr></thead>"
        body_html = "<tbody>" + "".join(rows) + "</tbody>"
        self.viewer.eval_table.content = self.table_base + header_html + body_html + self.table_end

    def full_evaluation(self, _: viser.GuiEvent) -> None:
        self.viewer.eval_button.disabled = True
        self.viewer.eval_info.visible = True
        self.viewer.eval_info.content = "Waiting for other jobs to finish..."

        self.runner.run_evaluation()

    def _build_transform_folder(
        self,
        transform_folder: viser.GuiFolderHandle,
        operation: dict[str, Any],
        transformation: dict[str, dict[str, Any]],
        transform_type: str,
    ) -> None:
        # clear transform folder for rebuild
        for child in tuple(transform_folder._children.values()):
            child.remove()

        if isinstance(operation["input_fields"], list):
            input_field = operation["input_fields"]
        else:
            input_field = operation["input_fields"]["from_fields_with_prefix"]
        dynamic_params_conf = get_dynamic_params(transformation, input_field)
        initial_values = transformation[transform_type]

        with transform_folder:
            summary = _summarize_transform_flow(operation, transformation)
            if summary:
                self.viewer.server.gui.add_markdown(summary)
            rebuild_fn = partial(
                self._build_transform_folder, transform_folder, operation, transformation, transform_type
            )
            self._build_options_for_transformation(dynamic_params_conf, initial_values, rebuild_fn)

    def _build_options_for_transformation(
        self,
        dynamic_params_conf: list[dict[str, Any]],
        initial_values: dict[str, Any],
        rebuild_fn: Callable[[], None],
    ) -> None:
        for item in dynamic_params_conf:
            match item:
                case {
                    "label": label,
                    "type": "number",
                    "min": minimum_value,
                    "max": maximum_value,
                    "step": stepsize,
                    "dtype": to_type,
                    **params,
                }:
                    key = params.get("set", label)

                    default_value = initial_values[key]

                    mapping = params.get("mapping")
                    inverse_mapping = params.get("inverse_mapping")
                    if inverse_mapping:
                        default_value = inverse_mapping(float(default_value))

                    number_handle = self.viewer.server.gui.add_slider(
                        label,
                        to_type(minimum_value),
                        to_type(maximum_value),
                        to_type(stepsize),
                        to_type(default_value),
                    )
                    number_handle.on_update(self.create_update_field(initial_values, key, mapping=mapping))

                case {"label": label, "type": "bool", **params}:
                    key = params.get("set", label)
                    to_values = params.get("to", None)

                    if to_values:
                        checkbox_handle = self.viewer.server.gui.add_checkbox(
                            label, to_values[1] == initial_values[key]
                        )
                    else:
                        checkbox_handle = self.viewer.server.gui.add_checkbox(label, initial_values[key])

                    checkbox_handle.on_update(
                        self.create_update_field_from_bool(initial_values, key, rebuild_fn, to_values)
                    )

                case {"label": label, "type": "dropdown", "values": values, **params}:
                    dropdown_handle = self.viewer.server.gui.add_dropdown(
                        label, values, initial_value=str(initial_values[label])
                    )
                    data_type = params.get("data_type", str)

                    dropdown_handle.on_update(
                        self.create_update_field(initial_values, label, rebuild_fn, to_type=data_type)
                    )

                case {
                    "label": label,
                    "type": "heading",
                    "params": params_conf,
                }:
                    self.viewer.server.gui.add_markdown(f"{label}:")
                    self._build_options_for_transformation(params_conf, initial_values[label], rebuild_fn)

    def reset_dynamic_params_gui(self, _: viser.GuiEvent | None) -> None:
        self._load_encoding_params()
        self._build_convert_options()
        output_format = self.viewer._output_dropdown.value
        self.runner.update_live_preview(copy.deepcopy(self.encoding_params), output_format)

    def _load_encoding_params(self) -> None:
        self.encoding_params = EncodingParams.from_template_yaml(self.viewer._output_dropdown.value)

    def _build_convert_options(self) -> None:
        for handle in self.viewer.convert_gui_handles:
            handle.remove()

        self.viewer.convert_gui_handles = []

        with self.viewer.convert_tab:
            for operation in self.encoding_params.ops:
                # list input fields
                for transformation in operation["transforms"]:
                    # get list with customizable options

                    dynamic_transform_conf = get_dynamic_params(transformation, operation["input_fields"])
                    if len(dynamic_transform_conf) == 0:
                        continue
                    transform_type = next(iter(transformation.keys()))
                    transform_folder = self.viewer.server.gui.add_folder(transform_type)
                    self.viewer.convert_gui_handles.append(transform_folder)

                    self._build_transform_folder(transform_folder, operation, transformation, transform_type)

    @torch.no_grad()
    def render_fn(
        self,
        means_t: Tensor,
        quats_t: Tensor,
        scales_t: Tensor,
        opacities_t: Tensor,
        colors: Tensor,
        sh_degree: int,
        camera_state: CameraState,
        img_wh: tuple[int, int],
    ) -> NDArray:
        width, height = img_wh
        camera_c2w = camera_state.c2w
        camera_K = camera_state.get_K(img_wh)
        c2w: Float[Tensor, "4 4"] = torch.from_numpy(camera_c2w).float().to("cuda")
        K: Float[Tensor, "3 3"] = torch.from_numpy(camera_K).float().to("cuda")
        viewmat: Float[Tensor, "4 4"] = torch.linalg.inv(c2w)
        # We need to separate the type annotation from the unpacking
        raster_out: tuple[Float[Tensor, "1 H W 4"], Tensor, dict] = rasterization(
            means_t,  # [N, 3]
            quats_t,  # [N, 4]
            scales_t,  # [N, 3]
            opacities_t.squeeze(),  # [N]
            colors,  # [N, S, 3]
            viewmat[None],  # [1, 4, 4]
            K[None],  # [1, 3, 3]
            width,
            height,
            sh_degree=sh_degree,
            render_mode="RGB",
            # this is to speedup large-scale rendering by skipping far-away Gaussians.
            radius_clip=3,
        )
        render_colors, _, _ = raster_out
        render_rgbs: Float[np.ndarray, "H W 3"] = render_colors[0, ..., 0:3].cpu().numpy()
        return render_rgbs

    def disable_load_buttons(self) -> None:
        self.enable_scene_loading = False
        for button in self.viewer.load_buttons:
            button.disabled = True

    def enable_load_buttons(self) -> None:
        self.enable_scene_loading = True
        for button in self.viewer.load_buttons:
            button.disabled = False
        self.viewer.load_buttons[self.current_scene].disabled = True

    def disable_convert_ui(self) -> None:
        self.viewer._convert_button.disabled = True
        self.viewer._live_preview_checkbox.disabled = True

    def enable_convert_ui(self) -> None:
        self.viewer._convert_button.disabled = False
        self.viewer._live_preview_checkbox.disabled = False

    def show_eval_ui(self) -> None:
        self.viewer.eval_info.visible = True
        self.viewer.eval_info.content = "Running evaluation..."
        self.update_eval_progress(0)
        self.viewer.eval_progress.visible = True
        self.viewer.eval_button.disabled = True
        self.disable_load_buttons()
        self.disable_convert_ui()

    def hide_eval_ui(self) -> None:
        self.viewer.eval_info.visible = False
        self.viewer.eval_progress.visible = False
        self.viewer.eval_button.disabled = False
        self.enable_convert_ui()
        self.enable_load_buttons()

    # Create render function with bound parameters
    def bound_render_fn(self, camera_state: CameraState, img_wh: tuple[int, int]) -> NDArray:
        return self.render_fn(
            self.gaussians.means.data,
            self.gaussians.quaternions.data,
            self.gaussians.scales.data,
            self.gaussians.opacities.data,
            self.gaussians.sh.data,
            self.gaussians.sh_degree,
            camera_state,
            img_wh,
        )

    def create_update_field(
        self,
        dict_to_update: dict[str, Any],
        key: str,
        rebuild_fn: Callable | None = None,
        to_type: type | None = None,
        mapping: Callable | None = None,
    ) -> Callable[[viser.GuiEvent], None]:
        def update_field(gui_event: viser.GuiEvent) -> None:
            if to_type:
                dict_to_update[key] = to_type(gui_event.target.value)
            else:
                dict_to_update[key] = gui_event.target.value
            if mapping:
                dict_to_update[key] = mapping(dict_to_update[key])

            if rebuild_fn:
                rebuild_fn()
            output_format = self.viewer._output_dropdown.value
            self.runner.update_live_preview(copy.deepcopy(self.encoding_params), output_format)

        return update_field

    def create_update_field_from_bool(
        self,
        dict_to_update: dict[str, Any],
        key: str,
        rebuild_fn: Callable | None = None,
        to_values: list[Any] | None = None,
    ) -> Callable[[viser.GuiEvent], None]:
        def update_field(gui_event: viser.GuiEvent) -> None:
            if to_values:
                dict_to_update[key] = to_values[gui_event.target.value]
            else:
                dict_to_update[key] = gui_event.target.value
            if rebuild_fn:
                rebuild_fn()
            output_format = self.viewer._output_dropdown.value
            self.runner.update_live_preview(copy.deepcopy(self.encoding_params), output_format)

        return update_field

    def live_preview_callback(self, _: viser.GuiEvent) -> None:
        """callback for live preview checkbox"""
        self.live_preview_active = self.viewer._live_preview_checkbox.value
        if not self.live_preview_active:
            self.viewer._convert_button.label = "Convert"
            self.viewer._report_checkbox.disabled = False
            if not self.report_generation_enabled and self._report_checkbox_previous:
                self.viewer._report_checkbox.value = True
                self._on_report_checkbox_changed(True)
        else:
            self.viewer._convert_button.label = "Save to scene list"
            self._report_checkbox_previous = self.report_generation_enabled
            if self.report_generation_enabled:
                self.viewer._report_checkbox.value = False
                self._on_report_checkbox_changed(False)
            self.viewer._report_checkbox.disabled = True
        output_format = self.viewer._output_dropdown.value
        self.runner.update_live_preview(copy.deepcopy(self.encoding_params), output_format)

    def convert_button_callback(self, _: viser.GuiEvent) -> None:
        if self.live_preview_active:
            self.runner.save_live_preview(self.viewer._output_dropdown.value)
        else:
            output_format = self.viewer._output_dropdown.value
            self.runner.run_conversion(
                copy.deepcopy(self.encoding_params),
                output_format,
                generate_report=self.report_generation_enabled,
                scene_label=self.encoding_params.profile or output_format,
            )

    def update_eval_progress(self, value: int) -> None:
        self.viewer.eval_progress.value = 0


class Runner:
    """
    This class handles all evaluations and conversions from the InteractiveConversionTool.
    It exposes three main functionalities: update_live_preview, save_live_preview, run_conversion and run_evaluation.
    These functions are executed in a thread pool.
    """

    def __init__(self, conv_tool: InteractiveConversionTool) -> None:
        self.conv_tool: InteractiveConversionTool = conv_tool
        self.conversion_queue: list[tuple[EncodingParams, str]] = []
        self.live_conversion_running: bool = False
        self.preview_scene_id: int | None = None

        # locks access to the conversion_queue
        self.queue_lock = threading.Lock()

        # ensures that only one process is currently running
        self.process_lock = threading.Lock()

    def _log_conversion_exception(
        self,
        exc: Exception,
        *,
        encoding_params: EncodingParams,
        context: str,
    ) -> None:
        profile = encoding_params.profile or "<unknown profile>"
        scene_name = encoding_params.scene.get("name") if encoding_params.scene else None
        descriptor = f"profile '{profile}'"
        if scene_name:
            descriptor += f", scene '{scene_name}'"
        print(f"[{context}] Conversion failed for {descriptor}.")
        transform_exc = self._find_transformation_error(exc)
        if transform_exc is not None:
            print(
                f"[{context}] Last transformation '{transform_exc.transform_type}' "
                f"(inputs={transform_exc.input_fields}, params={transform_exc.transform_params})"
            )
        traceback.print_exception(type(exc), exc, exc.__traceback__)

    @staticmethod
    def _find_transformation_error(exc: BaseException) -> TransformationExecutionError | None:
        seen: set[int] = set()
        current: BaseException | None = exc
        while current is not None and id(current) not in seen:
            if isinstance(current, TransformationExecutionError):
                return current
            seen.add(id(current))
            current = current.__cause__ or current.__context__
        return None

    def _clear_preview_scene(self) -> None:
        preview_id = self.preview_scene_id
        if preview_id is None:
            return
        if preview_id == len(self.conv_tool.scenes) - 1:
            self.conv_tool.remove_last_scene()
        else:
            # Fallback: remove and rebuild scenes list while preserving order.
            removed = self.conv_tool.scenes.pop(preview_id)
            if removed.load_button in self.conv_tool.viewer.load_buttons:
                index = self.conv_tool.viewer.load_buttons.index(removed.load_button)
                self.conv_tool.viewer.load_buttons.pop(index)
            for idx, scene in enumerate(self.conv_tool.scenes):
                scene.id = idx
            self.conv_tool.update_eval_table()
        self.preview_scene_id = None
        self.conv_tool.preview_scene_id = None
        if self.conv_tool.scenes:
            self.conv_tool.current_scene = len(self.conv_tool.scenes) - 1
            self.conv_tool.load_scene(self.conv_tool.current_scene)

    def save_live_preview(self, output_format: str) -> None:
        """Save live preview to scenes."""

        if not self.conv_tool.live_preview_active or self.preview_scene_id is None:
            return

        with self.process_lock:
            preview_id = self.preview_scene_id
            preview_scene = self.conv_tool.scenes[preview_id]
            container = preview_scene.container
            if container is None:
                raise RuntimeError("Live preview container missing; run conversion before saving.")

            stored_container = container.clone()
            description, stored_label = self._build_description(self.conv_tool.encoding_params, output_format)
            previous_metrics = copy.deepcopy(preview_scene.scene_metrics)
            previous_run = preview_scene.evaluation_run

            preview_scene.encoding_params = copy.deepcopy(self.conv_tool.encoding_params)
            self.conv_tool._update_scene_description(preview_scene, description)
            preview_scene.label = stored_label
            preview_scene.output_format = output_format
            preview_scene.container = stored_container
            preview_scene.materialized_path = None
            preview_scene.container_digest = stored_container.manifest_digest()
            preview_scene.scene_metrics = previous_metrics
            preview_scene.evaluation_run = previous_run
            preview_scene.eval_dirty = previous_metrics is None
            self.conv_tool._refresh_scene_folder_title(preview_id)

            live_label = self.conv_tool.encoding_params.profile or "live-preview"
            new_preview_id = self.conv_tool.add_scene(
                description="Live preview",
                input_format="smurfx",
                encoding_params=self.conv_tool.encoding_params,
                label=live_label,
                output_format=output_format,
                container=container,
                auto_load=False,
            )
            new_preview_scene = self.conv_tool.scenes[new_preview_id]
            new_preview_scene.scene_metrics = copy.deepcopy(previous_metrics)
            new_preview_scene.evaluation_run = previous_run
            new_preview_scene.eval_dirty = previous_metrics is None

            self.preview_scene_id = new_preview_id
            self.conv_tool.preview_scene_id = new_preview_id
            self.conv_tool.load_scene(new_preview_id)
            self.conv_tool.update_scene_report_ui(preview_id)
            self.conv_tool.update_scene_report_ui(new_preview_id)
            self.conv_tool.update_eval_table()

    def update_live_preview(self, new_encoding_params: EncodingParams, output_format: str) -> None:
        """Adds task to the conversion_queue. If no live preview update is running, it starts updating the preview, otherwise it returns."""

        if not self.conv_tool.live_preview_active:
            self._clear_preview_scene()
            return

        with self.queue_lock:
            self.conversion_queue.append((new_encoding_params, output_format))

            # we only want to work on one conversion simultaneously
            if self.live_conversion_running:
                return
            self.live_conversion_running = True
            self.conv_tool.disable_convert_ui()

        with self.process_lock:
            while True:
                with self.queue_lock:
                    if not self.conversion_queue:
                        self.conv_tool.enable_convert_ui()
                        self.live_conversion_running = False
                        break
                    encoding_params, queued_output_format = self.conversion_queue.pop()
                    self.conversion_queue.clear()
                self.conv_tool.viewer.scene_label.content = "Running conversion for live preview..."
                output_path = self.conv_tool.temp_store.subdir("livepreview", clean=True)
                register_scene = self.preview_scene_id is None
                existing_scene_id = self.preview_scene_id if not register_scene else None

                try:
                    self._convert(
                        encoding_params,
                        output_path,
                        queued_output_format,
                        generate_report=False,
                        register_scene=register_scene,
                        scene_label=self.conv_tool.encoding_params.profile or "live-preview",
                        existing_scene_id=existing_scene_id,
                        live_preview=True,
                    )
                    self.preview_scene_id = self.conv_tool.preview_scene_id
                except Exception as exc:
                    self._log_conversion_exception(
                        exc,
                        encoding_params=encoding_params,
                        context="LivePreview",
                    )
                    self.conv_tool.viewer.scene_label.content = (
                        "Conversion for live preview failed; see console for details."
                    )
                    self.conv_tool.enable_convert_ui()
                    self.live_conversion_running = False
                    break

    def run_conversion(
        self,
        new_encoding_params: EncodingParams,
        output_format: str,
        *,
        generate_report: bool,
        scene_label: str | None,
    ) -> None:
        with self.process_lock:
            self.conv_tool.disable_convert_ui()
            output_path = self.conv_tool.temp_store.subdir("gaussians", str(len(self.conv_tool.scenes)), clean=True)
            try:
                self._convert(
                    new_encoding_params,
                    output_path,
                    output_format,
                    generate_report=generate_report,
                    register_scene=True,
                    scene_label=scene_label,
                )
            except Exception as exc:
                self.conv_tool.enable_convert_ui()
                self._log_conversion_exception(
                    exc,
                    encoding_params=new_encoding_params,
                    context="Conversion",
                )
                self.conv_tool.viewer.scene_label.content = "Conversion failed; see console for details."
                return
            self.conv_tool.enable_convert_ui()
            self.conv_tool.update_scene_report_ui(len(self.conv_tool.scenes) - 1)

    # Do we want to modify this, so that the evaluation runs in the background and does not load every scene?
    def run_evaluation(self) -> None:
        with self.process_lock:
            self.conv_tool.show_eval_ui()
            for scene in self.conv_tool.scenes:
                if not scene.eval_dirty and scene.scene_metrics is not None:
                    continue
                self.conv_tool.viewer.eval_info.content = f"Running evaluation for scene {scene.id}..."
                self.conv_tool.update_eval_progress(0)
                self.conv_tool.load_scene(scene.id)
                self._eval(scene.id)
                scene.eval_dirty = False
                self.conv_tool.update_eval_table()
                self.conv_tool._refresh_cache_controls()
            self.conv_tool.hide_eval_ui()
        self.conv_tool._refresh_cache_controls()

    @staticmethod
    def _clone_sample(sample: ViewSample) -> ViewSample:
        dataset_path = Path(sample.dataset_path) if isinstance(sample.dataset_path, str) else sample.dataset_path
        return ViewSample(
            index=sample.index,
            name=sample.name,
            dataset_path=dataset_path,
            metrics=dict(sample.metrics),
            render_path=sample.render_path,
            elapsed_seconds=sample.elapsed_seconds,
        )

    @classmethod
    def _clone_run_with_variant(cls, run: EvaluationRun, variant: str) -> EvaluationRun:
        samples = [cls._clone_sample(sample) for sample in run.per_view]
        return EvaluationRun(
            variant=variant,
            per_view=samples,
            mean_metrics=dict(run.mean_metrics),
            mean_elapsed_seconds=run.mean_elapsed_seconds,
            assets_dir=run.assets_dir,
        )

    def _build_precomputed_payload(self, scene_id: int) -> convert_cli.EvaluationPayload | None:
        if not self.conv_tool.scenes:
            return None
        if scene_id <= 0 or scene_id >= len(self.conv_tool.scenes):
            return None

        baseline_scene = self.conv_tool.scenes[0]
        target_scene = self.conv_tool.scenes[scene_id]
        if baseline_scene.evaluation_run is None or target_scene.evaluation_run is None:
            return None

        baseline_run = self._clone_run_with_variant(baseline_scene.evaluation_run, "uncompressed")
        compressed_run = self._clone_run_with_variant(target_scene.evaluation_run, "compressed")

        assets_root = baseline_scene.evaluation_assets_dir
        if assets_root is None:
            assets_root = target_scene.evaluation_assets_dir
        if assets_root is None:
            assets_root = Path(self.conv_tool.viewer.results_path_input.value) / f"scene_{scene_id}"

        if self.conv_tool.report_level != "full":
            for run in (baseline_run, compressed_run):
                run.assets_dir = None
                for sample in run.per_view:
                    sample.render_path = None

        return convert_cli.EvaluationPayload(
            runs=[baseline_run, compressed_run], assets_root=assets_root, metrics_csv=None
        )

    def _convert(
        self,
        encoding_params: EncodingParams,
        output_path: Path,
        output_format: str | None,
        *,
        generate_report: bool = False,
        register_scene: bool = True,
        scene_label: str | None = None,
        existing_scene_id: int | None = None,
        live_preview: bool = False,
    ) -> None:
        print("Converting scene...")

        report_level = self.conv_tool.report_level if generate_report and output_format is not None else "off"

        label = scene_label or encoding_params.profile or output_format or "scene"
        description = ""
        if output_format is not None:
            description, derived_label = self._build_description(encoding_params, output_format)
            if not scene_label:
                label = derived_label

        # A new container: the previous encode's container would keep the files this encode no longer writes.
        encoded = encode_gaussians_to_memory(
            gaussians=self.conv_tool.input_gaussians,
            encoding_params=encoding_params,
            verbose=self.conv_tool.verbose,
            report=report_level,
            config_name=label,
        )
        container = encoded.container
        report_context = encoded.report

        materialized_path: Path | None = None
        if generate_report and report_context is not None:
            if output_path.exists():
                shutil.rmtree(output_path, ignore_errors=True)
            write_container_to_path(container, output_path)
            materialized_path = output_path

        if (
            generate_report
            and report_context is not None
            and (self.conv_tool.dataset_path is None or self.conv_tool.dataset is None)
        ):
            device_str = str(self.conv_tool.input_gaussians.device)
            convert_cli._collect_attribute_stats_from_output(
                report=report_context,
                baseline_gaussians=self.conv_tool.input_gaussians,
                output_path=materialized_path or output_path,
                device=device_str,
                verbose=self.conv_tool.verbose,
                output_container=container,
            )

        scene_id = existing_scene_id
        if register_scene:
            scene_id = self.conv_tool.add_scene(
                description=description or "",
                input_format="smurfx",
                encoding_params=encoding_params,
                label=label,
                output_format=output_format,
                container=container,
                materialized_path=materialized_path,
            )
            # If generating report, show status immediately
            if generate_report and scene_id is not None:
                scene = self.conv_tool.scenes[scene_id]
                if scene.report_button is not None:
                    scene.report_button.disabled = True
                if scene.report_status is not None:
                    scene.report_status.content = "<div style='margin-left: 8px;'><em>Generating report...</em></div>"
        elif scene_id is not None:
            scene = self.conv_tool.scenes[scene_id]
            if description:
                self.conv_tool._update_scene_description(scene, description)
            if label:
                scene.label = label
            if output_format is not None:
                scene.output_format = output_format
            scene.encoding_params = copy.deepcopy(encoding_params)
            self.conv_tool._assign_scene_container(scene, container, materialized_path=materialized_path)
            self.conv_tool._refresh_scene_folder_title(scene_id)
        else:
            raise ValueError("existing_scene_id required when register_scene is False")

        if scene_id is None:
            self.conv_tool._refresh_cache_controls()
            return

        scene = self.conv_tool.scenes[scene_id]
        scene.input_format = "smurfx"
        scene.eval_dirty = True
        if report_context is not None:
            preferred_name = scene.folder_title or scene.label or label or f"scene_{scene_id}"
            report_context.set_encoding_config(name=preferred_name, yaml_text=None)

        if (
            generate_report
            and report_context is not None
            and self.conv_tool.dataset_path is not None
            and self.conv_tool.dataset is not None
        ):
            self.conv_tool.ensure_baseline_evaluated()
            if scene.evaluation_run is None or scene.eval_dirty:
                self.conv_tool.load_scene(scene_id)
                self._eval(scene_id)

            precomputed_payload = self._build_precomputed_payload(scene_id)
            cfg = SimpleNamespace(
                dataset_path=self.conv_tool.dataset_path,
                eval_data_factor=self.conv_tool.eval_data_factor,
                test_every=self.conv_tool.test_every,
                report_assets_dir=None,
                output=materialized_path or output_path,
                input=self.conv_tool.input_path,
                output_format=output_format,
                device="cuda" if torch.cuda.is_available() else "cpu",
                verbose=self.conv_tool.verbose,
                no_lpips=not self.conv_tool.compute_lpips,
                dreamsim=self.conv_tool.compute_dreamsim,
            )
            convert_cli._maybe_run_dataset_evaluation(
                cfg=cfg,
                gaussians=self.conv_tool.input_gaussians,
                report=report_context,
                input_container=self.conv_tool.input_container,
                output_container=container,
                precomputed=precomputed_payload,
            )
            if report_context is not None and scene.attribute_stats:
                report_context.set_attribute_stats(
                    scene.attribute_stats.rows,
                    total=scene.attribute_stats.total,
                )
                report_context.set_raw_field_bytes(compute_raw_field_bytes(self.conv_tool.input_gaussians))
            if (
                report_context is not None
                and not report_context.attribute_stats
                and (materialized_path or output_path) is not None
            ):
                convert_cli._collect_attribute_stats_from_output(
                    report=report_context,
                    baseline_gaussians=self.conv_tool.input_gaussians,
                    output_path=materialized_path or output_path,
                    device=str(self.conv_tool.input_gaussians.device),
                    verbose=self.conv_tool.verbose,
                    output_container=container,
                )
            description_for_report = scene.folder_title or scene.label or f"scene_{scene_id}"
            html_path = write_html_report(
                report=report_context,
                destination=self.conv_tool.report_session_root / f"scene_{scene_id}",
                input_path=self.conv_tool.input_path,
                output_path=materialized_path,
                description=description_for_report,
                container=container,
            )
            if html_path is not None:
                self.conv_tool.register_report(scene_id, html_path)

        self.conv_tool.load_scene(scene_id)
        self.conv_tool.update_scene_report_ui(scene_id)
        self.conv_tool.update_eval_table()
        if live_preview:
            self.conv_tool.preview_scene_id = scene_id
        self.conv_tool._refresh_cache_controls()

    def create_report(self, scene_id: int) -> None:
        """Create an HTML report for an existing scene by re-converting it with report generation enabled."""
        scene = self.conv_tool.scenes[scene_id]
        if scene.encoding_params is None or scene.output_format is None:
            print(f"Cannot create report for scene {scene_id}: it is not a conversion.")
            return

        with self.process_lock:
            print(f"Creating report for scene {scene_id}...")
            if scene.report_button is not None:
                scene.report_button.disabled = True
            if scene.report_status is not None:
                scene.report_status.content = "<em>Generating report...</em>"

            try:
                output_path = self.conv_tool.temp_store.subdir("gaussians", str(scene_id), clean=True)
                self._convert(
                    scene.encoding_params,
                    output_path,
                    scene.output_format,
                    generate_report=True,
                    register_scene=False,
                    scene_label=scene.label,
                    existing_scene_id=scene_id,
                )
            except Exception as exc:
                self._log_conversion_exception(
                    exc,
                    encoding_params=scene.encoding_params,
                    context=f"Report(scene_id={scene_id})",
                )
                if scene.report_status is not None:
                    scene.report_status.content = f"<em>Report generation failed: {escape(str(exc))}</em>"
            finally:
                if scene.report_button is not None:
                    scene.report_button.disabled = False
                self.conv_tool.update_scene_report_ui(scene_id)

    def _eval(self, scene_id: int) -> None:
        print(f"Running evaluation for scene {scene_id}")
        device = "cuda" if torch.cuda.is_available() else "cpu"

        imgs_path = Path(self.conv_tool.viewer.results_path_input.value) / Path(f"scene_{scene_id}/imgs")
        if self.conv_tool.live_preview_active and scene_id == len(self.conv_tool.scenes) - 1:
            imgs_path = None

        save_renders = self.conv_tool.report_level == "full"
        image_dir = imgs_path if save_renders else None
        if image_dir is not None:
            image_dir.mkdir(parents=True, exist_ok=True)

        config = EvaluationConfig(
            device=device,
            compute_lpips=self.conv_tool.compute_lpips,
            compute_dreamsim=self.conv_tool.compute_dreamsim,
            save_images=save_renders,
            image_dir=image_dir,
            image_name_prefix=f"scene_{scene_id}_",
            image_layout="render",
            quiet=True,
        )

        try:
            run = evaluate_gaussians(
                gaussians=self.conv_tool.gaussians,
                # the evaluation tab only exists when a dataset was loaded
                dataset=cast(Dataset, self.conv_tool.dataset),
                config=config,
            )
        except Exception as exc:  # pragma: no cover - defensive
            self.conv_tool.viewer.eval_info.content = f"Evaluation failed: {exc}"
            print(f"Evaluation failed for scene {scene_id}: {exc}")
            self.conv_tool.viewer.eval_progress.value = 0
            return

        num_gaussians = getattr(self.conv_tool.gaussians, "num_gaussians", None)
        if num_gaussians is None:
            num_gaussians = len(self.conv_tool.gaussians.means.data)

        stats: dict[str, float | int] = dict(run.mean_metrics)
        scene = self.conv_tool.scenes[scene_id]
        size_bytes = self.conv_tool.scene_size_bytes(scene) or 0
        stats.update({
            "elapsed_time": run.mean_elapsed_seconds,
            "num_GS": num_gaussians,
            "size": size_bytes,
        })

        self.conv_tool.viewer.eval_progress.value = 100.0
        scene.scene_metrics = stats
        scene.evaluation_run = run
        scene.evaluation_assets_dir = run.assets_dir
        scene.eval_dirty = False
        try:
            rows = compute_attribute_stats(
                self.conv_tool.input_gaussians,
                self.conv_tool.gaussians,
            )
            total = getattr(self.conv_tool.input_gaussians, "num_gaussians", None)
            if total is None:
                total = int(self.conv_tool.input_gaussians.means.data.shape[0])
            scene.attribute_stats = SceneAttributeStats(rows=rows, total=int(total))
        except Exception as exc:  # pragma: no cover - defensive
            scene.attribute_stats = None
            if self.conv_tool.verbose:
                print(f"Warning: failed to compute attribute stats for scene {scene_id}: {exc}")

    @staticmethod
    def _build_description(encoding_params: EncodingParams, output_format: str) -> tuple[str, str]:
        description = "**Format**  \n"
        description += f"{output_format}  \n"

        try:
            initial_params = EncodingParams.from_template_yaml(output_format)
        except ValueError:
            initial_params = None

        if initial_params is None:
            return description, encoding_params.profile or output_format

        # the Convert tab filled in its defaults (get_dynamic_params) when it built the options
        for op in initial_params.ops:
            for transform in op["transforms"]:
                get_dynamic_params(transform, op["input_fields"])

        changed_params_desc = ""
        for op_id, op in enumerate(encoding_params.ops):
            for transform_id, transform in enumerate(op["transforms"]):
                if transform != initial_params.ops[op_id]["transforms"][transform_id]:
                    if isinstance(op["input_fields"], list):
                        changed_params_desc += "```\ninput fields:\n" + yaml.dump(op["input_fields"])
                    else:
                        changed_params_desc += (
                            f"```\ninput fields from prefix: {op['input_fields']['from_fields_with_prefix']}\n"
                        )
                    changed_params_desc += yaml.dump(transform, default_flow_style=False) + "```  \n"

        if changed_params_desc:
            description += "**Customized Transformations**  \n"
            description += changed_params_desc

        label = encoding_params.profile or output_format
        return description, label


def main() -> None:
    parser = ArgumentParser(
        description="Browser UI: pick a format, change the parameters of its operations, re-encode and compare"
    )
    parser.add_argument("--input", type=Path, required=True, help="Input file or directory path")
    parser.add_argument(
        "--input-format",
        type=str,
        default=None,
        help=INPUT_FORMAT_HELP,
    )

    add_dataset_args(
        parser, required=False, dataset_path_help=f"Optional dataset for the evaluation tab: {DATASET_KINDS}"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results"),
        help=(
            "Folder for what you save in the UI, inside a subfolder named after the start time: scene_<id>/data "
            "(scenes), scene_<id>/encoding_params (format YAML), scene_<id>/imgs (evaluation renders). The Scenes tab "
            "can change it ('store at'). Default: ./results"
        ),
    )
    parser.add_argument("--port", type=int, default=8080, help="Port for the viewer server (default: 8080)")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")

    cfg = parser.parse_args()
    cfg.input_format = resolve_input_format(
        input_path=cfg.input,
        input_format=cfg.input_format,
        verbose=cfg.verbose,
    )
    if cfg.input_format is None:
        parser.error("--input-format is required when it cannot be inferred from --input.")
    InteractiveConversionTool(
        input_path=cfg.input,
        input_format=cfg.input_format,
        dataset_path=cfg.dataset_path,
        eval_data_factor=cfg.eval_data_factor,
        test_every=cfg.test_every,
        results_path=cfg.output,
        port=cfg.port,
        verbose=cfg.verbose,
    )

    print("Viewer running... Ctrl+C to exit.")
    while True:
        try:
            time.sleep(1)
        except KeyboardInterrupt:
            print("Exiting viewer...")
            break


if __name__ == "__main__":
    main()
