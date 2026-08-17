"""What a user's data file IS, without ever reading what it SAYS.

Two callers need this and they need exactly the same thing:

  * the CLI wizard echoes it back at entry (`✓ tabular · 20,530 × 475`) so a mis-parsed file
    fails in one second rather than after a twenty-minute pipeline;
  * the Requirements agent is given it — and ONLY it — to judge whether the provided data can
    decide a claim (§5 of the build plan).

The second use is why this module is careful about a line the first would not care about:
**schema and metadata only, never values.** Column names, dtypes, row counts and file sizes
are what you need to decide "could this answer the question?"; the measurements themselves
are not, and shipping them into a prompt would put the user's data inside a model — the exact
thing the sovereignty boundary exists to prevent. So `Inventory` has no field that can hold a
cell value, and `test_inventory.py` asserts a known value from a fixture never appears in the
rendered text.

Column NAMES are metadata and do cross the line. That is a deliberate, narrow exception: a
plan cannot be written against columns you may not name. Sample barcodes in a header row are
identifiers of the same kind as a dataset id, not measurements.

Stdlib only — this runs before anything heavier is imported, and on a login node.
"""
from __future__ import annotations

import csv
import gzip
import io
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

#: Extensions we can describe structurally. Anything else is reported by size alone.
_TABULAR = {".tsv", ".csv", ".tab", ".gct", ".matrix"}
_VCF = {".vcf"}
_DOC = {".pdf", ".md", ".rst"}

#: `.txt` is genuinely ambiguous — GTEx ships matrices as `.txt` and papers arrive as `.txt`
#: too — so it is decided by CONTENT rather than by extension. Guessing from the suffix
#: describes a paper as a 1-column table, which is precisely the mis-parse the wizard's
#: inventory echo exists to surface.
_AMBIGUOUS = {".txt"}

#: How many lines to look at to infer shape. Bounded so a 70 GB matrix costs the same as a
#: small one — the wizard must feel instant, and the answer does not improve past a header
#: plus a few rows.
_PROBE_LINES = 5

#: Files bigger than this are not opened for a row count; the count is reported as unknown.
#: Counting rows in a multi-gigabyte file to print a number in a wizard is not worth the wait.
_MAX_COUNT_BYTES = 200 * 1024 * 1024


@dataclass
class Inventory:
    """Structural description of one input. Deliberately has no field for cell values."""
    path: str
    name: str
    kind: str                      # tabular | vcf | document | archive | unknown | missing
    size_bytes: int = 0
    rows: Optional[int] = None     # data rows, excluding the header
    columns: Optional[int] = None
    column_names: list[str] = field(default_factory=list)
    delimiter: str = ""
    compressed: bool = False
    pages: Optional[int] = None    # documents
    note: str = ""

    # -- rendering -------------------------------------------------------------------
    def one_line(self) -> str:
        """The wizard's confirmation line: `tabular · 20,530 × 475`."""
        if self.kind == "missing":
            return "not found"
        bits = [self.kind]
        if self.rows is not None and self.columns is not None:
            bits.append(f"{self.rows:,} × {self.columns:,}")
        elif self.columns is not None:
            bits.append(f"{self.columns:,} columns")
        if self.pages is not None:
            bits.append(f"{self.pages} pages")
        if self.size_bytes:
            bits.append(_human_size(self.size_bytes))
        if self.note:
            bits.append(self.note)
        return " · ".join(bits)

    def schema_block(self, max_columns: int = 40) -> str:
        """The multi-line form handed to the Requirements agent. Names and shape; no values."""
        lines = [f"{self.name}  ({self.kind}, {_human_size(self.size_bytes)})"]
        if self.rows is not None:
            lines.append(f"  rows    : {self.rows:,}")
        if self.columns is not None:
            lines.append(f"  columns : {self.columns:,}")
        if self.pages is not None:
            lines.append(f"  pages   : {self.pages}")
        if self.column_names:
            shown = self.column_names[:max_columns]
            more = len(self.column_names) - len(shown)
            lines.append("  column names: " + ", ".join(shown)
                         + (f", … (+{more} more)" if more > 0 else ""))
        if self.note:
            lines.append(f"  note    : {self.note}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "name": self.name, "kind": self.kind,
                "size_bytes": self.size_bytes, "rows": self.rows, "columns": self.columns,
                "column_names": self.column_names, "delimiter": self.delimiter,
                "compressed": self.compressed, "pages": self.pages, "note": self.note}


def _human_size(n: int) -> str:
    step = 1024.0
    val = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < step or unit == "TB":
            return f"{val:.0f} {unit}" if unit == "B" else f"{val:.1f} {unit}"
        val /= step
    return f"{val:.1f} TB"


def _open_text(path: Path):
    """Open plain or gzipped text, tolerating the encoding noise real data files carry."""
    if path.suffix == ".gz":
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def _sniff_delimiter(header: str) -> str:
    """Pick the delimiter by which one actually splits the header into the most fields."""
    best, best_n = "\t", 1
    for delim in ("\t", ",", ";", "|"):
        n = len(header.split(delim))
        if n > best_n:
            best, best_n = delim, n
    return best


def _count_rows(path: Path, compressed: bool) -> Optional[int]:
    """Data rows, excluding the header. `None` when the file is too big to be worth counting."""
    try:
        if not compressed and path.stat().st_size > _MAX_COUNT_BYTES:
            return None
        with _open_text(path) as fh:
            n = sum(1 for _ in fh)
        return max(0, n - 1)
    except Exception:
        return None


def _describe_tabular(path: Path, compressed: bool) -> Inventory:
    inv = Inventory(path=str(path), name=path.name, kind="tabular",
                    size_bytes=path.stat().st_size, compressed=compressed)
    try:
        with _open_text(path) as fh:
            probe = [fh.readline() for _ in range(_PROBE_LINES)]
    except Exception as e:
        inv.kind, inv.note = "unknown", f"unreadable: {e}"
        return inv
    lines = [ln.rstrip("\n") for ln in probe if ln]
    if not lines:
        inv.note = "empty file"
        return inv

    # GCT (GTEx) carries two metadata lines before the real header; treating line 1 as the
    # header reports a 1-column file, which is exactly the mis-parse the wizard exists to catch.
    header_idx = 0
    if lines and lines[0].startswith("#1.2"):
        header_idx = 2
        inv.note = "GCT"
    if header_idx >= len(lines):
        inv.note = (inv.note + "; truncated").strip("; ")
        return inv

    header = lines[header_idx]
    inv.delimiter = _sniff_delimiter(header)
    try:
        names = next(csv.reader([header], delimiter=inv.delimiter))
    except Exception:
        names = header.split(inv.delimiter)
    inv.column_names = [n.strip() for n in names]
    inv.columns = len(inv.column_names)
    rows = _count_rows(path, compressed)
    inv.rows = None if rows is None else max(0, rows - header_idx)
    if inv.rows is None:
        inv.note = (inv.note + "; too large to count rows").strip("; ")
    return inv


def _describe_vcf(path: Path, compressed: bool) -> Inventory:
    inv = Inventory(path=str(path), name=path.name, kind="vcf",
                    size_bytes=path.stat().st_size, compressed=compressed, delimiter="\t")
    variants = 0
    try:
        with _open_text(path) as fh:
            for line in fh:
                if line.startswith("##"):
                    continue
                if line.startswith("#CHROM"):
                    inv.column_names = line.rstrip("\n").lstrip("#").split("\t")
                    inv.columns = len(inv.column_names)
                    continue
                if line.strip():
                    variants += 1
    except Exception as e:
        inv.note = f"unreadable: {e}"
        return inv
    inv.rows = variants
    inv.note = f"{variants:,} variants"
    return inv


def _looks_tabular(path: Path, compressed: bool) -> bool:
    """Decide an ambiguous `.txt` by shape: consistent multi-field rows mean a table.

    Requires the first two lines to split into the SAME number of fields, and more than two
    of them. Prose splits on commas too, but not into a stable column count — which is the
    difference that actually distinguishes a matrix from a paragraph.
    """
    try:
        with _open_text(path) as fh:
            lines = [fh.readline().rstrip("\n") for _ in range(3)]
    except Exception:
        return False
    lines = [ln for ln in lines if ln.strip()]
    if len(lines) < 2:
        return False
    delim = _sniff_delimiter(lines[0])
    counts = [len(ln.split(delim)) for ln in lines[:2]]
    return counts[0] > 2 and counts[0] == counts[1]


def _describe_document(path: Path) -> Inventory:
    inv = Inventory(path=str(path), name=path.name, kind="document",
                    size_bytes=path.stat().st_size)
    if path.suffix.lower() != ".pdf":
        try:
            inv.rows = sum(1 for _ in _open_text(path))
            inv.note = f"{inv.rows:,} lines"
            inv.rows = None       # a document's "rows" are not a table's; keep the display honest
        except Exception:
            pass
        return inv
    # Count pages without a PDF library: `/Type /Page` markers are a good enough estimate for
    # a confirmation line, and adding a dependency for one number is not worth it.
    try:
        blob = path.read_bytes()
        inv.pages = blob.count(b"/Type /Page") - blob.count(b"/Type /Pages") or None
    except Exception:
        pass
    return inv


def describe(path: str | Path) -> Inventory:
    """Structurally describe one file. Never raises — a bad path is a reportable state."""
    p = Path(path).expanduser()
    if not p.exists():
        return Inventory(path=str(p), name=p.name, kind="missing", note="file not found")
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.is_file())
        inv = Inventory(path=str(p), name=p.name, kind="folder",
                        size_bytes=sum(f.stat().st_size for f in files),
                        note=f"{len(files)} files")
        inv.column_names = [f.name for f in files[:40]]
        return inv
    if not os.access(p, os.R_OK):
        return Inventory(path=str(p), name=p.name, kind="unknown", note="not readable")

    compressed = p.suffix == ".gz"
    stem = Path(p.stem) if compressed else p
    ext = stem.suffix.lower()
    if ext in _VCF:
        return _describe_vcf(p, compressed)
    if ext in _TABULAR:
        return _describe_tabular(p, compressed)
    if ext in _AMBIGUOUS:
        return (_describe_tabular(p, compressed) if _looks_tabular(p, compressed)
                else _describe_document(p))
    if ext in _DOC:
        return _describe_document(p)
    if ext in (".zip", ".tar", ".gz"):
        return Inventory(path=str(p), name=p.name, kind="archive",
                         size_bytes=p.stat().st_size, compressed=True)
    return Inventory(path=str(p), name=p.name, kind="unknown", size_bytes=p.stat().st_size)


def describe_all(paths: list[str] | list[Path]) -> list[Inventory]:
    return [describe(p) for p in paths]


def schema_only_block(invs: list[Inventory]) -> str:
    """The whole provided-data inventory as the Requirements agent sees it (§5).

    This is the string that must never contain a measurement. It is built ONLY from
    `Inventory` fields, which is the structural guarantee — there is no code path from a
    cell to here, because nothing ever reads a cell.
    """
    if not invs:
        return "(no data provided)"
    return "\n".join(inv.schema_block() for inv in invs)
