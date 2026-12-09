"""Write HTML viewers for existing SOG-XT archives."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path
from typing import Any

from ..html_viewer import ViewerScene, write_html_viewer
from ..html_viewer_settings import (
    build_dataset_viewer_settings_payload,
    default_viewer_settings_payload,
    resolve_multi_scene_dataset_path,
)


def _build_parser() -> ArgumentParser:
    parser = ArgumentParser(
        prog="ffsplat html",
        description="Write an HTML viewer for existing SOG-XT archives.",
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help=(
            "SOG-XT scene: a .sog-xt file or a folder with meta.json; with --multi-scene a folder searched for them. "
            "html reads SOG-XT only: convert other formats first (ffsplat convert --output-format SOG-XT)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "Output HTML page (default: next to --input, named after it: scene.sog-xt gives scene.html). Without "
            "--bundled, index.js and <page name>.sog-xt.assets/ are written beside the page; pages in one folder "
            "share that index.js."
        ),
    )
    parser.add_argument("--bundled", action="store_true", help="Embed scene data in one HTML file.")
    parser.add_argument(
        "--dataset-path",
        type=Path,
        help=(
            "Dataset of the scene, used to derive centering, orientation and the start camera "
            "(not with --multi-scene: use --dataset-path-lookup there)."
        ),
    )
    parser.add_argument(
        "--dataset-path-lookup",
        action="append",
        default=[],
        metavar="DATASET=PATH",
        help="Dataset-root lookup for --multi-scene names such as Dataset-Scene.",
    )
    parser.add_argument(
        "--background-color",
        type=float,
        nargs=3,
        metavar=("R", "G", "B"),
        help="Page background color as three floats from 0 to 1.",
    )
    parser.add_argument(
        "--dataset-background-lookup",
        action="append",
        default=[],
        metavar="DATASET=R,G,B",
        help="Per-dataset background override for --multi-scene archive names.",
    )
    parser.add_argument(
        "--scene-order",
        action="append",
        default=[],
        metavar="SCENE",
        help="Explicit scene order for --multi-scene; unspecified scenes follow alphabetically.",
    )
    parser.add_argument(
        "--no-attribute-toggles",
        action="store_true",
        help="Hide the splat attribute-toggle panel.",
    )
    parser.add_argument(
        "--brand",
        help="Identity mark shown in the viewer chrome.",
    )
    parser.add_argument(
        "--brand-href",
        help="Link target of the --brand mark.",
    )
    parser.add_argument(
        "--brand-subtitle",
        help="Second line under the --brand mark.",
    )
    parser.add_argument(
        "--no-showcase",
        action="store_true",
        help="Hide the Play all scenes showcase control.",
    )
    parser.add_argument(
        "--no-camera-tour",
        action="store_true",
        help="Hide the per-scene camera tour controls and data.",
    )
    parser.add_argument(
        "--authored-tour-sidecars",
        action="store_true",
        help="Write camera tours to lazily fetched, content-addressed files instead of inlining them (extracted pages).",
    )
    parser.add_argument(
        "--no-loading-indicator",
        action="store_true",
        help="Leave scene-loading progress and failure messages to the host page.",
    )
    parser.add_argument(
        "--no-container-explorer",
        action="store_true",
        help="Hide the container explorer toggle.",
    )
    ui = parser.add_mutually_exclusive_group()
    ui.add_argument(
        "--ui-mode",
        choices=("standalone", "free-explore", "tour-step"),
        help="Initial semantic viewer chrome mode.",
    )
    ui.add_argument(
        "--ui-regions",
        type=lambda value: value.split(","),
        metavar="REGION,...",
        help="Initial comma-separated semantic viewer regions.",
    )
    parser.add_argument("--multi-scene", action="store_true", help="Write a viewer for all archives below --input.")
    parser.add_argument("--quiet", action="store_true", help="Do not print the path of the written page.")
    return parser


def _default_output_path(input_path: Path, *, multi_scene: bool) -> Path:
    if multi_scene:
        return input_path.parent / f"{input_path.name}.html"
    return input_path.with_suffix(".html")


_CONTAINER_METADATA_NAMES = ("meta.json", "container_meta.yaml")


def _is_scene_container(path: Path) -> bool:
    """Recognize a scene either by its .sog-xt name or by its container metadata.

    Result trees produced by the experiment pipeline hold one plain directory per
    scene, so matching on the suffix alone silently discovers nothing there.
    """
    if path.name.endswith(".sog-xt"):
        return True
    return path.is_dir() and any((path / name).exists() for name in _CONTAINER_METADATA_NAMES)


def _discover_multi_scene_archives(input_root: Path) -> list[tuple[str, Path]]:
    if _is_scene_container(input_root):
        return [(_scene_name_from_input_path(input_root), input_root)]
    containers: set[Path] = set()
    for candidate in sorted(input_root.rglob("*"), key=lambda path: path.as_posix()):
        # Never descend into a scene: its own plane files are not scenes.
        if containers.isdisjoint(candidate.parents) and _is_scene_container(candidate):
            containers.add(candidate)
    return [
        (path.relative_to(input_root).as_posix().removesuffix(".sog-xt"), path)
        for path in sorted(containers, key=lambda path: path.as_posix())
    ]


def _scene_name_from_input_path(path: Path) -> str:
    return path.name.removesuffix(".sog-xt")


def _dataset_name_from_scene_name(scene_name: str) -> str:
    archive_name = Path(scene_name).name.removesuffix(".sog-xt")
    return archive_name.split("-", 1)[0]


def _order_multi_scene_archives(
    scene_archives: list[tuple[str, Path]],
    requested_order: list[str],
) -> list[tuple[str, Path]]:
    if not requested_order:
        return scene_archives
    order = {name: index for index, name in enumerate(requested_order)}
    return sorted(
        scene_archives,
        key=lambda item: (order.get(item[0], len(order)), item[0]),
    )


def _scene_settings(
    scene_name: str,
    dataset_path: Path | None,
    dataset_roots: dict[str, Path],
    background_color: list[float] | None,
    dataset_backgrounds: dict[str, list[float]],
) -> dict[str, Any]:
    background_color = dataset_backgrounds.get(_dataset_name_from_scene_name(scene_name), background_color)
    dataset_path = dataset_path or resolve_multi_scene_dataset_path(scene_name, dataset_roots)
    if dataset_path is None:
        return default_viewer_settings_payload(background_color)
    return build_dataset_viewer_settings_payload(dataset_path, background_color=background_color)


def main() -> None:
    parser = _build_parser()
    cfg = parser.parse_args()
    if cfg.multi_scene and cfg.dataset_path is not None:
        parser.error("--dataset-path describes one scene; with --multi-scene use --dataset-path-lookup")
    if cfg.brand is None and (cfg.brand_href is not None or cfg.brand_subtitle is not None):
        parser.error("--brand-href and --brand-subtitle need --brand")
    if cfg.scene_order and not cfg.multi_scene:
        parser.error("--scene-order needs --multi-scene")
    if cfg.multi_scene:
        scene_archives = _order_multi_scene_archives(_discover_multi_scene_archives(cfg.input), cfg.scene_order)
    else:
        scene_archives = [(_scene_name_from_input_path(cfg.input), cfg.input)]
    dataset_roots = {name: Path(path) for name, path in (entry.split("=", 1) for entry in cfg.dataset_path_lookup)}
    dataset_backgrounds = {
        name: [float(component) for component in color.split(",")]
        for name, color in (entry.split("=", 1) for entry in cfg.dataset_background_lookup)
    }
    scenes = [
        ViewerScene(
            name,
            archive_path,
            _scene_settings(name, cfg.dataset_path, dataset_roots, cfg.background_color, dataset_backgrounds),
        )
        for name, archive_path in scene_archives
    ]
    disabled_features = (
        ("attributeToggles", cfg.no_attribute_toggles),
        ("showcase", cfg.no_showcase),
        ("cameraTour", cfg.no_camera_tour),
        ("loadingIndicator", cfg.no_loading_indicator),
        ("explorer", cfg.no_container_explorer),
    )
    branding = (("mark", cfg.brand), ("href", cfg.brand_href), ("subtitle", cfg.brand_subtitle))
    ui_payload = {"mode": cfg.ui_mode} if cfg.ui_mode is not None else None
    if cfg.ui_regions is not None:
        ui_payload = {"regions": cfg.ui_regions}

    written = write_html_viewer(
        destination=cfg.output or _default_output_path(cfg.input, multi_scene=cfg.multi_scene),
        scenes=scenes,
        multi_scene=cfg.multi_scene,
        bundled=cfg.bundled,
        features_payload={name: False for name, disabled in disabled_features if disabled},
        branding_payload=None if cfg.brand is None else {key: value for key, value in branding if value is not None},
        ui_payload=ui_payload,
        authored_tour_sidecars=cfg.authored_tour_sidecars,
    )
    if not cfg.quiet:
        print(f"Wrote HTML viewer: {written}")
