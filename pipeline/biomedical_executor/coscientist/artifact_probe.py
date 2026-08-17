"""Bounded, format-aware inspection of staged artifacts.

The probe reports structure only: format, columns, row count when cheaply available, and a
bounded text sample for deterministic verification.  It never prints raw binary bytes and never
unpickles a file merely to discover its schema (pickle deserialisation can execute code).
"""
from __future__ import annotations

import gzip
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


MAX_PROBE_BYTES = 4 * 1024 * 1024


@dataclass
class ArtifactProbe:
    path: str
    format: str = "unknown"
    bytes: int = 0
    columns: list[str] = field(default_factory=list)
    n_rows: Optional[int] = None
    text_sample: str = ""
    truncated: bool = False
    inspected: bool = True
    member: str = ""
    error: str = ""

    @property
    def tabular(self) -> bool:
        return len(self.columns) >= 2


def _table_shape(text: str) -> tuple[list[str], Optional[int]]:
    lines = [line for line in text.splitlines() if line and not line.startswith("##")]
    if not lines:
        return [], 0
    header_i = 2 if lines[0].startswith("#1.2") and len(lines) > 2 else 0
    header = lines[header_i]
    delim = "\t" if "\t" in header else ("," if "," in header else None)
    if not delim:
        return [], None
    columns = [part.strip() for part in header.split(delim)]
    if len(columns) < 2:
        return [], None
    return columns, max(0, len(lines) - header_i - 1)


def _json_columns(text: str) -> list[str]:
    try:
        value = json.loads(text)
    except Exception:
        return []
    if isinstance(value, dict):
        return [str(k) for k in value.keys()]
    if isinstance(value, list) and value and isinstance(value[0], dict):
        return [str(k) for k in value[0].keys()]
    return []


def _from_text(result: ArtifactProbe, raw: bytes, *, total: Optional[int] = None) -> ArtifactProbe:
    text = raw.decode("utf-8", errors="replace")
    result.text_sample = text
    result.truncated = total is not None and total > len(raw)
    columns, rows = _table_shape(text)
    result.columns = columns
    result.n_rows = None if result.truncated else rows
    stripped = text.lstrip()
    if stripped.startswith(("{", "[")):
        result.format = "json"
        result.columns = _json_columns(text) or result.columns
    elif columns:
        result.format = "gct" if stripped.startswith("#1.2") else "delimited_text"
    else:
        result.format = "text"
    return result


def probe_artifact(path: str | Path, *, max_bytes: int = MAX_PROBE_BYTES) -> ArtifactProbe:
    """Inspect ``path`` without network access or unbounded reads; never raises."""
    p = Path(path)
    result = ArtifactProbe(path=str(p))
    try:
        result.bytes = p.stat().st_size
        with p.open("rb") as handle:
            magic = handle.read(8)
    except Exception as exc:
        result.inspected = False
        result.error = f"{type(exc).__name__}: {exc}"
        return result

    try:
        if magic.startswith(b"PAR1") or p.suffix.lower() in {".parquet", ".pq"}:
            result.format = "parquet"
            try:
                import pyarrow.parquet as pq
                pf = pq.ParquetFile(str(p))
                result.columns = list(pf.schema.names)
                result.n_rows = pf.metadata.num_rows
                result.text_sample = "\t".join(result.columns)
            except Exception as exc:
                result.inspected = False
                result.error = f"parquet metadata unavailable: {type(exc).__name__}: {exc}"
            return result

        if magic.startswith(b"PK\x03\x04"):
            result.format = "zip"
            with zipfile.ZipFile(p) as archive:
                members = [m for m in archive.infolist() if not m.is_dir()]
                candidates = [m for m in members if re.search(
                    r"\.(?:tsv|csv|txt|gct|json)(?:\.gz)?$", m.filename, re.I)]
                if not candidates:
                    result.inspected = False
                    result.error = f"archive contains {len(members)} member(s), none tabular"
                    return result
                member = candidates[0]
                result.member = member.filename
                if member.filename.lower().endswith(".gz"):
                    with archive.open(member) as compressed:
                        with gzip.GzipFile(fileobj=compressed) as handle:
                            raw = handle.read(max_bytes + 1)
                    inner = raw[:max_bytes]
                    total = max_bytes + 1 if len(raw) > max_bytes else len(inner)
                else:
                    with archive.open(member) as handle:
                        raw = handle.read(max_bytes + 1)
                    inner = raw[:max_bytes]
                    total = member.file_size
                _from_text(result, inner, total=total)
                result.format = f"zip/{result.format}"
                return result

        if magic.startswith(b"\x1f\x8b"):
            with gzip.open(p, "rb") as handle:
                raw = handle.read(max_bytes + 1)
            _from_text(result, raw[:max_bytes], total=len(raw) if len(raw) <= max_bytes else max_bytes + 1)
            result.format = f"gzip/{result.format}"
            return result

        # Pickle is intentionally not deserialised.  A schema probe must not execute code.
        if magic[:1] == b"\x80" or p.suffix.lower() in {".pkl", ".pickle"}:
            result.format = "pickle"
            result.inspected = False
            result.error = "pickle schema not inspected safely; use a trusted format adapter"
            return result

        with p.open("rb") as handle:
            raw = handle.read(max_bytes + 1)
        return _from_text(result, raw[:max_bytes], total=result.bytes)
    except Exception as exc:
        result.inspected = False
        result.error = f"{type(exc).__name__}: {exc}"
        return result
