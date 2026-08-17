"""Verify-staged-data contract (Provider v3, part 1) — the deterministic anti-fabrication floor.

Before the Provider declares data *staged*, this checks the fetched artifact is actually real
usable data and not a failure disguised as success (the 679-byte cBioPortal `{"error":...}` stub,
an empty API response, an `n=0`-producing blank). An item that fails is NOT counted as satisfied;
it falls through to the next fetch tier / the acquisition loop, or is reported honestly as unmet.

**Format-agnostic by design.** This used to enumerate formats — a tabular-matrix column check,
then a FASTA/BED suffix list, then a JSON branch — which is the "hardcoded capability" treadmill
the project explicitly avoids: every new data type needed another special case, and each one
false-rejected the others (a 15.8 MB GWAS-Catalog JSON has no "gene column", a genome FASTA has no
tabular rows). So verify is now ONE general rule that works for TSV / JSON / FASTA / BED / gz /
parquet alike:

    non-empty  AND  not an explicit error/empty response  AND
    ( the target entities appear in the content  →  PASS (exact)
      | substantial content, entities not in the scanned window  →  PASS (structural)
      | tiny with no target entities  →  FAIL (stub) )

"Fail only on positive evidence of wrongness" — never throw away real fetched data just because
it is not the *shape* we happened to expect. Actually *parsing and using* any format is the
**agent's** job (the acquisition loop and the executor write code to read whatever it is); verify's
only job is the dumb, deterministic floor that a fabricating model can't reason its way past.

No network, no heavy deps; a bounded read (`MAX_SCAN_BYTES`) so a multi-GB matrix costs a fixed
small scan.
"""
from __future__ import annotations

import gzip
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from .artifact_probe import ArtifactProbe, probe_artifact

MAX_SCAN_BYTES = 4 * 1024 * 1024          # 4 MB bounded read (of uncompressed text)
# A file at/below this size with NO target entity is almost certainly an error stub, not data.
STUB_BYTES = 2048

_ENST_ANY = re.compile(r"ENST\d{6,}", re.IGNORECASE)
_ENSG_ANY = re.compile(r"ENSG\d{6,}", re.IGNORECASE)
# Tokens the requirement text uses when it needs survival/clinical data (kept for extract_targets).
_CLINICAL_TRIGGER_RE = re.compile(
    r"\b(survival|overall survival|prognos|vital[_ ]?status|days[_ ]to[_ ](death|last)|"
    r"os[_. ]?time|clinical outcome|kaplan|hazard|cox)\b", re.IGNORECASE)
_GENOTYPE_REQUIREMENT_RE = re.compile(
    r"\b(genotype(?:s| calls?)?|dosage|donor genotype|germline (?:variant )?calls?|vcf)\b",
    re.IGNORECASE)
# Explicit failure markers — an error/empty API response, at any size.
_ERROR_MARKERS = ('"success":false', '"error":', '"errors":', '"message":"no', '"count":0',
                  '"total":0', '"numresults":0')

# Non-tabular bioinformatics suffixes — used ONLY by nontabular_by_suffix() below (to keep the
# acquisition codegen loop off files it cannot shape into a table). NOT used for pass/fail here.
_NONTABULAR_SUFFIXES = {
    "fa", "fasta", "fna", "ffn", "faa", "2bit", "bed", "narrowpeak", "broadpeak", "gappedpeak",
    "gtf", "gff", "gff3", "gp", "vcf", "bcf", "maf", "bam", "sam", "cram", "bw", "bigwig", "wig",
    "bedgraph", "bg", "pwm", "meme", "jaspar", "transfac", "pfm", "nwk", "newick", "nex", "nexus",
    "phy", "fastq", "fq",
}


def nontabular_by_suffix(path) -> bool:
    """Path-only non-tabular test (peels one .gz/.zip wrapper). Used to keep the acquisition
    codegen loop off files it cannot shape into an analysis-ready table — a genome FASTA / interval
    BED / motif PWM. This is a *routing* helper, not a verify pass/fail rule."""
    parts = Path(path).name.lower().split(".")
    sufs = [s for s in parts[1:] if s not in ("gz", "bgz", "zip", "bz2", "xz")]
    return bool(sufs) and sufs[-1] in _NONTABULAR_SUFFIXES


def _strip_version(tok: str) -> str:
    return tok.split(".", 1)[0].strip()


@dataclass
class Targets:
    """What the requirement asked for — the entities verify searches the fetched content for."""
    transcripts: set[str] = field(default_factory=set)    # versionless ENST ids
    genes: set[str] = field(default_factory=set)          # HUGO symbols
    ensembl_genes: set[str] = field(default_factory=set)  # versionless ENSG ids
    clinical: bool = False

    def empty(self) -> bool:
        return not (self.transcripts or self.genes or self.ensembl_genes or self.clinical)

    def tokens(self) -> set[str]:
        """All identifier tokens to search for, uppercased + versionless (format-agnostic)."""
        return ({g.upper() for g in self.genes if g}
                | {t.upper() for t in self.transcripts if t}
                | {e.upper() for e in self.ensembl_genes if e})


@dataclass
class VerifyResult:
    ok: bool
    reason: str
    n_rows: int = 0
    matched: list[str] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    kind: str = ""             # exact | structural | ""
    exact: bool = False
    truncated: bool = False
    inspected: bool = True

    @property
    def summary(self) -> str:
        bits = []
        if self.kind:
            bits.append(self.kind)
        if self.matched:
            bits.append("matched " + ", ".join(self.matched[:3]))
        return "; ".join(bits) or self.reason[:60]


def extract_targets(req, man=None) -> Targets:
    """Read the requirement (+ resolved genes) for the entities a staged file must contain to be
    usable. Pure text/field extraction — no network, no model."""
    t = Targets()
    texts: list[str] = []
    for attr in ("statement", "testable_claim", "rationale", "data_gap"):
        v = getattr(req, attr, "") or ""
        if v:
            texts.append(str(v))
    for step in (getattr(req, "analysis_plan", None) or []):
        texts.append(str(step))
    for it in (getattr(req, "items", None) or []):
        texts.append(str(getattr(it, "id", "")))
        texts.append(str(getattr(it, "why", "")))
    blob = "\n".join(texts)

    for m in _ENST_ANY.findall(blob):
        t.transcripts.add(_strip_version(m).upper())
    for m in _ENSG_ANY.findall(blob):
        t.ensembl_genes.add(_strip_version(m).upper())
    for g in (getattr(req, "genes", None) or []):
        if g:
            t.genes.add(str(g).strip())
    if man is not None:
        for sym, ens in (getattr(man, "genes_resolved", None) or {}).items():
            if sym:
                t.genes.add(str(sym).strip())
            if ens:
                t.ensembl_genes.add(_strip_version(str(ens)).upper())
    if _CLINICAL_TRIGGER_RE.search(blob):
        t.clinical = True
    return t


def _open_text(path: Path):
    """Text handle, transparently gunzipping by magic bytes (not just by suffix)."""
    with open(path, "rb") as fh:
        magic = fh.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "rt", encoding="utf-8", errors="replace")


def _read_sample(path: Path) -> tuple[str, bool]:
    """Read a bounded text sample (gz-aware). Returns (text, truncated)."""
    truncated = False
    with _open_text(path) as fh:
        text = fh.read(MAX_SCAN_BYTES)
        if fh.read(1):
            truncated = True
    return text, truncated


def _parquet_text(path: Path) -> Optional[str]:
    """Column names (+ a small head) as searchable text, iff pyarrow is importable."""
    try:
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(str(path))
        return " ".join(str(c) for c in pf.schema.names)
    except Exception:
        return None


def _schema_tokens(path: Path, text: str) -> set[str]:
    """Conservative schema/capability tokens, not arbitrary values from the dataset."""
    if path.suffix.lower() in (".parquet", ".pq"):
        schema = text
    else:
        lines = [line for line in text.splitlines() if line and not line.startswith("##")]
        schema = lines[0] if lines else ""
    return set(re.findall(r"[A-Za-z0-9]+", schema.lower()))


def _semantic_mismatch(path: Path, text: str, requirement: str) -> Optional[str]:
    """Reject a positive, high-impact modality mismatch before entity/size checks.

    This is intentionally conservative: it does not try to recognize every biomedical format.
    It only rejects when a request explicitly requires individual genotype/dosage data and the
    artifact exposes no genotype capability. This prevents aggregate tissue expression from
    satisfying a genotype-stratified analysis merely because it contains the requested gene.
    """
    if not _GENOTYPE_REQUIREMENT_RE.search(requirement or ""):
        return None
    suffixes = {s.lower().lstrip(".") for s in path.suffixes}
    schema = _schema_tokens(path, text)
    genotype_columns = {"genotype", "genotypes", "dosage", "gt", "allele1", "allele2"}
    if suffixes & {"vcf", "bcf"} or schema & genotype_columns:
        return None
    return ("semantic mismatch: requirement needs individual genotype/dosage data, but the "
            "artifact schema exposes no genotype field (aggregate expression is insufficient)")


_MISSING = {"", ".", "na", "n/a", "nan", "none", "null", "missing"}


def _analysis_table_problem(probe: ArtifactProbe, targets: Targets) -> Optional[str]:
    """Return positive evidence that an agent-created analysis table is unusable.

    This stricter contract is intentionally separate from raw-artifact verification.  An unusual
    scientific archive should not be discarded merely because the floor cannot parse it, while a
    table created by our own acquisition agent must satisfy the TSV contract it was given.
    """
    if not probe.tabular:
        return "analysis-ready output is not a parseable delimited table"
    if len(set(probe.columns)) != len(probe.columns):
        return "analysis-ready output has duplicate column names"
    if not probe.text_sample:
        return "analysis-ready output has no inspectable rows"
    lines = [line for line in probe.text_sample.splitlines()
             if line and not line.startswith("##")]
    header_i = 2 if lines and lines[0].startswith("#1.2") else 0
    if len(lines) <= header_i + 1:
        return "analysis-ready output contains a header but zero data rows"
    header = lines[header_i]
    delim = "\t" if "\t" in header else ("," if "," in header else None)
    if delim is None:
        return "analysis-ready output has no recognized delimiter"
    rows = [line.split(delim) for line in lines[header_i + 1:]]
    rows = [row for row in rows if len(row) == len(probe.columns)]
    if not rows:
        return "analysis-ready output has no well-formed data rows"

    # The first field is normally a feature/sample identifier.  Require at least one actual
    # observation elsewhere; this rejects fabricated `TIPARP\tNA` placeholder rows without
    # imposing a domain-specific schema on legitimate tables.
    observed = [cell.strip().lower() for row in rows for cell in row[1:]]
    if not any(cell not in _MISSING for cell in observed):
        return "analysis-ready output contains identifiers but all measurement fields are missing"

    target_tokens = targets.tokens()
    target_rows = [row for row in rows
                   if set(re.findall(r"[A-Za-z0-9]+", row[0].upper())) & target_tokens]
    if target_rows:
        target_values = [cell.strip().lower() for row in target_rows for cell in row[1:]]
        if not any(cell not in _MISSING for cell in target_values):
            return "target rows are present but every target measurement is missing"
    return None


def verify_staged(path, targets: Targets, *, requirement: str = "", analysis_ready: bool = False,
                  log: Optional[Callable] = None) -> VerifyResult:
    """One general, format-agnostic check (see module docstring). Works for TSV/JSON/FASTA/BED/gz/
    parquet: non-empty + not an error/empty response + (target entities present → exact | else
    substantial → structural | tiny+no-entities → stub-fail)."""
    log = log or (lambda m: None)
    p = Path(path)
    if not p.exists():
        return VerifyResult(False, "file does not exist")
    try:
        size = p.stat().st_size
    except OSError as e:
        return VerifyResult(False, f"cannot stat file: {e}")
    if size == 0:
        return VerifyResult(False, "file is empty (0 bytes)")

    inspected = probe_artifact(p, max_bytes=MAX_SCAN_BYTES)
    text = inspected.text_sample
    truncated = inspected.truncated

    if analysis_ready:
        problem = _analysis_table_problem(inspected, targets)
        if problem:
            return VerifyResult(False, problem, n_rows=inspected.n_rows or 0,
                                columns=inspected.columns, inspected=inspected.inspected)

    mismatch = _semantic_mismatch(p, text, requirement)
    if mismatch:
        return VerifyResult(False, mismatch)

    # Tokenize the content into whole alphanumeric tokens and match against those — NOT a raw
    # substring search (which false-matches "MYC" inside "MYCN", or "AR" everywhere, and would let
    # a stub containing a gene-like substring pass). A versioned id "ENST00000456328.5" splits to
    # the token "ENST00000456328", so the versionless target still matches exactly.
    content_tokens = set(re.findall(r"[A-Za-z0-9]+", text.upper()))
    toks = targets.tokens()
    matched = sorted(t for t in toks if t and t in content_tokens)

    # 1. An explicit error always wins.  Error payloads commonly echo the requested gene or
    #    accession; checking target presence first would turn `{"error":"no TIPARP data"}` into
    #    an exact pass merely because it repeated TIPARP.
    compact = re.sub(r"\s+", "", text[:8000]).lower()
    if any(m in compact for m in _ERROR_MARKERS):
        return VerifyResult(False, "explicit error/empty response (e.g. an error stub) — no data")

    # 2. target entities present anywhere in the content -> real, on-target data.
    if matched:
        return VerifyResult(True, "content contains the target entities", matched=matched,
                            kind="exact", exact=True, truncated=truncated,
                            columns=inspected.columns,
                            n_rows=inspected.n_rows if inspected.n_rows is not None
                            else text.count("\n"), inspected=inspected.inspected)

    # 3. tiny, entities were EXPECTED, and none are present -> almost certainly a stub. Only
    #    applies when the requirement named entities (toks): with nothing to look for, verify has
    #    no basis to call a small file a stub (that's the executor's problem, not the floor's).
    #    Judge on the LARGER of on-disk size and uncompressed content length, so a gz file (tiny on
    #    disk, substantial content) or a parquet (short schema text) is not mistaken for a stub.
    content_len = max(size, len(text))
    if toks and content_len <= STUB_BYTES:
        return VerifyResult(False, f"tiny ({content_len} bytes), expected entities "
                            f"{sorted(toks)[:3]} but found none — likely a stub")

    # 4. substantial real content; entities absent from the scanned window (a big file's needle may
    #    lie past the scan, or the requirement named none). Do NOT discard real data.
    return VerifyResult(True, f"substantial content ({size:,} bytes); no target entity in the "
                        f"scanned window — structural pass", kind="structural", truncated=truncated,
                        columns=inspected.columns,
                        n_rows=inspected.n_rows if inspected.n_rows is not None
                        else text.count("\n"), inspected=inspected.inspected)
