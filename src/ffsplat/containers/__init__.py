"""Container layouts used by ffsplat."""

from pathlib import Path

from ..storage import SceneContainer, write_container_to_path
from .archive import load_archive_container, write_archive_container
from .sog_xt import (
    SOG_XT_FORMAT,
    SOG_XT_METADATA_FILE,
    read_sog_xt_metadata,
    sog_xt_plane_paths,
    write_sog_xt_metadata,
)


def write_container(
    container: SceneContainer,
    destination: Path,
    *,
    output_format: str,
    folder: bool = False,
) -> Path:
    """Write a container as a folder of its files; SOG-XT is one stored ZIP unless folder is set."""
    if output_format == SOG_XT_FORMAT and not folder:
        return write_archive_container(container, destination)
    write_container_to_path(container, destination)
    return destination


__all__ = [
    "SOG_XT_FORMAT",
    "SOG_XT_METADATA_FILE",
    "load_archive_container",
    "read_sog_xt_metadata",
    "sog_xt_plane_paths",
    "write_archive_container",
    "write_container",
    "write_sog_xt_metadata",
]
