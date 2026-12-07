"""Write portable HTML viewers for SOG-XT archives."""

from __future__ import annotations

import base64
import hashlib
import json
from importlib import resources
from pathlib import Path
from typing import Any, NamedTuple

from .containers import SOG_XT_METADATA_FILE, sog_xt_plane_paths
from .containers.sog_xt import read_sog_xt_metadata
from .html_viewer_metadata import ensure_sog_xt_metadata
from .storage import SceneContainer, ingest_container, tensor_to_bytes

_ASSET_PACKAGE = "ffsplat.html_viewer_gpu_assets"
_EXTRACTED_SCRIPT = """try {
  await import("./index.js");
  if (!window.__gpuViewer) {
    throw new Error("Loaded index.js is not compatible with this viewer page.");
  }
} catch (error) {
  console.error("Failed to load ffsplat viewer:", error);
  if (!document.getElementById("gpu-unavailable")) {
    const message = document.createElement("div");
    message.id = "ffsplat-load-error";
    message.style.cssText = "position:fixed;inset:0;display:grid;place-items:center;background:#11151b;color:#f4f6f8;padding:32px;text-align:center;font:600 18px/1.5 system-ui,sans-serif;z-index:10000;";
    message.textContent = "Failed to load the ffsplat viewer. Upload the index.js generated alongside this HTML file.";
    document.body.appendChild(message);
  }
}"""
_DEFAULT_FEATURES: dict[str, Any] = {"attributeToggles": True}


class ViewerScene(NamedTuple):
    name: str
    archive_path: Path
    settings: dict[str, Any]


def write_html_viewer(
    *,
    destination: Path,
    scenes: list[ViewerScene],
    multi_scene: bool = False,
    bundled: bool = False,
    features_payload: dict[str, Any] | None = None,
    branding_payload: dict[str, Any] | None = None,
    ui_payload: dict[str, Any] | None = None,
    authored_tour_sidecars: bool = False,
) -> Path:
    """Write an extracted viewer by default or one explicitly bundled HTML file.

    A multi-scene page lists every scene in a selector and extracts each one into
    its own folder, named after the scene, below the assets directory. Each
    scene's prepared camera tour is inlined in its settings; with
    ``authored_tour_sidecars`` an extracted viewer writes it to a lazily fetched,
    content-addressed file instead, while a bundled page always stays one file.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    assets_directory = destination.parent / f"{destination.stem}.sog-xt.assets"
    features = {**_DEFAULT_FEATURES, **(features_payload or {})}
    entries: list[dict[str, Any]] = []
    for scene in scenes:
        settings = scene.settings
        if not features.get("cameraTour", True):
            settings = {key: value for key, value in settings.items() if key != "authoredTour"}
        if authored_tour_sidecars and not bundled:
            settings = _settings_with_authored_tour_sidecar(settings, assets_directory, destination.parent)
        scene_directory = assets_directory / scene.name if multi_scene else assets_directory
        source = _scene_source(scene.archive_path, None if bundled else scene_directory, destination.parent)
        source["scene"] = settings["scene"]
        entries.append({"name": scene.name, "source": source, "settings": settings})

    if not bundled:
        (destination.parent / "index.js").write_text(_read_asset_text("index.js"), encoding="utf-8")
    replacements = {
        "__FFSPLAT_SCRIPT_IMPORT__": _read_asset_text("index.js") if bundled else _EXTRACTED_SCRIPT,
        "__FFSPLAT_SOURCE__": _json_compact(None if multi_scene else entries[0]["source"]),
        "__FFSPLAT_SETTINGS_FETCH__": f"settings: {_json_compact(entries[0]['settings'])}",
        "__FFSPLAT_BRANDING__": "undefined" if branding_payload is None else _json_compact(branding_payload),
        "__FFSPLAT_UI_CONFIG__,": "" if ui_payload is None else f"ui: {_json_compact(ui_payload)},",
        "__FFSPLAT_FEATURES__": _json_compact(features),
        "__FFSPLAT_SCENES__": _json_compact(entries if multi_scene else None),
    }
    document = _read_asset_text("index.html")
    for marker, value in replacements.items():
        document = document.replace(marker, value)
    destination.write_text(document, encoding="utf-8")
    return destination


def _settings_with_authored_tour_sidecar(
    settings: dict[str, Any],
    assets_directory: Path,
    output_directory: Path,
) -> dict[str, Any]:
    if "authoredTour" not in settings:
        return settings
    encoded = _json_compact(settings["authoredTour"]).encode("utf-8")
    # Content-addressed, so scenes sharing a dataset path share one sidecar.
    sidecar = assets_directory / "tours" / f"{hashlib.sha256(encoded).hexdigest()}.json"
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    if not sidecar.exists():
        sidecar.write_bytes(encoded)
    return {
        **settings,
        "authoredTour": {"url": sidecar.relative_to(output_directory).as_posix(), "bytes": len(encoded)},
    }


def _scene_source(archive_path: Path, assets_directory: Path | None, output_directory: Path) -> dict[str, Any]:
    """Embed the scene's manifest in the page, or extract it with its files into ``assets_directory``."""
    container = ingest_container(archive_path)  # a folder or a ZIP
    ensure_sog_xt_metadata(container)
    metadata = _payload(container, SOG_XT_METADATA_FILE)
    planes = {
        name: (path, _payload(container, path))
        for name, path in sog_xt_plane_paths(read_sog_xt_metadata(container)).items()
    }
    embed = assets_directory is None

    def asset(path: str, payload: bytes, media_type: str) -> dict[str, Any]:
        return {"url": _data_url(media_type, payload) if embed else path, "bytes": len(payload)}

    manifest = {
        "version": 1,
        "metadata": asset(SOG_XT_METADATA_FILE, metadata, "application/json"),
        "planes": {name: asset(path, payload, "image/webp") for name, (path, payload) in planes.items()},
    }
    if assets_directory is None:
        return {"kind": "embedded", "manifest": manifest}

    assets_directory.mkdir(parents=True, exist_ok=True)
    (assets_directory / "scene.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (assets_directory / SOG_XT_METADATA_FILE).write_bytes(metadata)
    for path, payload in planes.values():
        (assets_directory / path).write_bytes(payload)
    return {"kind": "plane", "manifestUrl": (assets_directory.relative_to(output_directory) / "scene.json").as_posix()}


def _payload(container: SceneContainer, path: str) -> bytes:
    return tensor_to_bytes(container.get(path))


def _read_asset_text(name: str) -> str:
    return resources.files(_ASSET_PACKAGE).joinpath(name).read_text(encoding="utf-8")


def _data_url(media_type: str, payload: bytes) -> str:
    return f"data:{media_type};base64,{base64.b64encode(payload).decode('ascii')}"


def _json_compact(value: object) -> str:
    return json.dumps(value, separators=(",", ":"))
