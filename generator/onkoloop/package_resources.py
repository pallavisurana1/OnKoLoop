"""List and export tutorials and project guides bundled with OnKoLoop."""
from __future__ import annotations

from importlib.resources import files
from pathlib import Path
from typing import Any, Iterable


_RESOURCE_KINDS = {"all", "notebooks", "engine", "cluster", "human-review"}
_ALLOWED_SUFFIXES = {".ipynb", ".md", ".pbs", ".slurm", ".json", ".csv"}


def _walk_resources(node: Any, prefix: str = "") -> Iterable[tuple[str, Any]]:
    for child in sorted(node.iterdir(), key=lambda item: item.name):
        relative = f"{prefix}/{child.name}".strip("/")
        if child.is_dir():
            yield from _walk_resources(child, relative)
        elif Path(child.name).suffix in _ALLOWED_SUFFIXES:
            yield relative, child


def _resource_files(kind: str) -> Iterable[tuple[str, Any]]:
    if kind not in _RESOURCE_KINDS:
        raise ValueError(f"kind must be one of {sorted(_RESOURCE_KINDS)}.")
    root = files("onkoloop").joinpath("resources")
    for relative, path in _walk_resources(root):
        if kind != "all" and relative.split("/", 1)[0] != kind:
            continue
        yield relative, path


def list_resources(kind: str = "all") -> list[str]:
    """Return paths of included notebooks, cluster files and engine guides."""
    return [relative for relative, _ in _resource_files(kind)]


def export_resources(
    destination: str | Path,
    *,
    kind: str = "all",
) -> list[str]:
    """Copy bundled resources to a directory without overwriting user files."""
    root = Path(destination).expanduser()
    written = []
    for relative, resource in _resource_files(kind):
        target = root / relative
        content = resource.read_bytes()
        if target.exists():
            if not target.is_file() or target.read_bytes() != content:
                raise FileExistsError(f"Refusing to overwrite existing file: {target}")
            written.append(str(target))
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        written.append(str(target))
    return written
