"""Provider v3, part 2 — the data-acquisition codegen loop.

The Executor used to do *two* jobs in one codegen loop: **data-wrangling** (fetch/parse/
filter/join/stream a multi-GB matrix/reconcile id schemes) **and** the analysis (the
statistics). It kept failing on the wrangling half — the 4.5 GB Xena matrix that could not be
stream-filtered inside the analysis step's timeout, the expression file that was never joined
to survival — and a wrangling failure sank the whole hypothesis into UNCERTAIN.

This moves the wrangling into the Provider, as its own codegen loop. Given the raw staged
file(s) and the requirement, it **reuses the Executor's Planner→Coder→sandbox→retry loop**
(`loop.runner.run`) to write code that shapes the data into a small, clean, analysis-ready
table — and on error (`KeyError`, `0 rows`, missing column, file-too-big, id-scheme mismatch)
the same loop fixes and retries. The output is a tiny **verified** table (checked with the
same `verify` contract), so the Executor receives clean data and only does statistics.

What crosses the boundary is method/shape only — never a finding, never a verdict — the same
leakage rule as the data-handling brief. The generated code runs in the same network-guarded
sandbox as the Executor; the only new thing is that it runs in a **caller-owned workspace**
(so the shaped table survives the run to be read back). Sovereign: the codegen is the local
model; no data or prompt leaves the boundary.
"""
from __future__ import annotations

import asyncio
import gzip
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import verify as V

# The agreed output filename the generated code is asked to write. Discovery also falls back
# to "newest non-input file that verifies", so a model that names it differently still works.
OUT_NAME = "acquired.tsv"
MANIFEST_MARK = "ACQUIRED_MANIFEST"
# A staged raw file at or above this size is the signal that shaping (stream-filter) is worth a
# dedicated loop rather than leaving it for the analysis step to wrestle under its own timeout.
BIG_BYTES = 300 * 1024 * 1024


@dataclass
class AcquisitionResult:
    ok: bool
    reason: str = ""
    path: str = ""                 # the shaped, verified table
    n_rows: int = 0
    columns: list[str] = field(default_factory=list)
    log_ref: str = ""              # the loop's run log, for the trace
    verify_summary: str = ""


def shaping_needed(files_with_sizes: list[tuple[str, int]]) -> bool:
    """Is there real wrangling to do? A big matrix to stream-filter, or ≥2 files to join.
    A single small file is already analysis-ready — do not pay for a second loop on it."""
    data = [(n, b) for n, b in files_with_sizes]
    if any(b >= BIG_BYTES for _, b in data):
        return True
    return len(data) >= 2


# ── mode G-a: a cheap granularity pre-check before the loop ever streams anything ──────────
# Why_Verdicts_Fail.md mode G/D: the loop fired on a target/matrix granularity mismatch it
# could not bridge (gene targets vs. an ENST-indexed matrix), streamed the full 4.47 GB file,
# retried (re-streaming each time), and gave up ~40 minutes later. Peeking a handful of the
# matrix's row ids costs milliseconds and catches the doomed case before any streaming starts.
_ENST_RE = re.compile(r"^ENST\d+")
_ENSG_RE = re.compile(r"^ENSG\d+")
_SYMBOL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9\-.]{0,19}$")
_GTF_SUFFIXES = (".gtf", ".gtf.gz", ".gff", ".gff3", ".gff.gz", ".gff3.gz")


@dataclass
class GranularityCheck:
    ok: bool
    reason: str = ""
    needs_gene_transcript_map: bool = False
    matrix_name: str = ""
    gtf_name: str = ""


def _is_gtf(path: Path) -> bool:
    name = path.name.lower()
    return name.endswith(_GTF_SUFFIXES)


def _peek_row_ids(path: Path, n: int = 8) -> list[str]:
    """First column of up to `n` data rows (header skipped). Handles `.gz`. Best-effort and
    silent on any failure — an unreadable peek must never block the loop from trying."""
    try:
        opener = gzip.open if path.name.endswith(".gz") else open
        ids: list[str] = []
        with opener(path, "rt", errors="replace") as fh:
            fh.readline()                  # header (sample barcodes for a Xena-style matrix)
            for _ in range(n):
                line = fh.readline()
                if not line:
                    break
                first = line.split("\t", 1)[0].strip()
                if first:
                    ids.append(first)
        return ids
    except Exception:
        return []


def _classify_ids(ids: list[str]) -> Optional[str]:
    """`"transcript" | "gene" | None` (ambiguous/unrecognized — never guessed)."""
    if not ids:
        return None
    if all(_ENST_RE.match(i) for i in ids):
        return "transcript"
    if all(_ENSG_RE.match(i) or _SYMBOL_RE.match(i) for i in ids):
        return "gene"
    return None


def granularity_precheck(raw_files: list[Path], targets: V.Targets,
                         log: Optional[Callable] = None) -> GranularityCheck:
    """Peek big files' row-id type against the targets before the loop streams anything.

    `ok=False` only for a mismatch this run structurally cannot bridge — everything else
    (ambiguous ids, no big files, target shape not gene/transcript) fails OPEN (`ok=True`),
    because this is a fast-skip optimization, never a stricter gate than the loop itself.
    """
    _log = log or (lambda m: None)
    gtfs = [f for f in raw_files if _is_gtf(f)]
    big = [f for f in raw_files if f.stat().st_size >= BIG_BYTES and not _is_gtf(f)]
    if not big:
        return GranularityCheck(True)
    target_type = ("transcript" if targets.transcripts
                   else "gene" if (targets.genes or targets.ensembl_genes) else None)
    if target_type is None:
        return GranularityCheck(True)
    for f in big:
        ids = _peek_row_ids(f)
        file_type = _classify_ids(ids)
        if file_type is None or file_type == target_type:
            continue
        if file_type == "transcript" and target_type == "gene":
            if gtfs:
                _log(f"  [ACQUIRE] {f.name} is transcript-indexed but the target is "
                     f"gene-level ({ids[0]}, …); a GTF is staged ({gtfs[0].name}) — "
                     f"proceeding with a gene->transcript mapping instruction")
                return GranularityCheck(True, needs_gene_transcript_map=True,
                                        matrix_name=f.name, gtf_name=gtfs[0].name)
            return GranularityCheck(
                False, f"{f.name} is transcript-indexed (e.g. {ids[0]}) but the target is "
                       f"gene-level and no GTF/transcript-map is staged to bridge them — "
                       f"streaming it would not find gene-level rows")
        if file_type == "gene" and target_type == "transcript":
            return GranularityCheck(
                False, f"{f.name} is gene-level (e.g. {ids[0]}) but the target needs "
                       f"transcript/isoform-level rows — a gene-level file cannot supply that "
                       f"resolution no matter how it is shaped")
    return GranularityCheck(True)


def _wants(targets: V.Targets, gcheck: Optional[GranularityCheck] = None) -> list[str]:
    """Describe, in method/shape terms only, what the analysis-ready table must contain."""
    wants: list[str] = []
    if targets.transcripts:
        ids = ", ".join(sorted(targets.transcripts)[:20])
        wants.append(f"one row per target Ensembl TRANSCRIPT (isoform-level, ids: {ids}). "
                     f"Match ids ignoring the version suffix (ENST0000012345.6 == ENST0000012345).")
        if targets.genes:
            wants.append("the parent gene(s) " + ", ".join(sorted(targets.genes)[:10])
                         + " are context only — keep transcript-level granularity, do NOT "
                         "collapse to gene level.")
    elif targets.genes or targets.ensembl_genes:
        ids = ", ".join(sorted(targets.genes)[:20] or sorted(targets.ensembl_genes)[:20])
        wants.append(f"one row per target GENE (gene-level, ids: {ids}).")
        # Mode D (Why_Verdicts_Fail.md): the staged matrix is transcript-indexed but the target
        # is gene-level. Rather than give up on the mismatch, use the staged GTF (already
        # confirmed present by the granularity pre-check) to bridge it.
        if gcheck is not None and gcheck.needs_gene_transcript_map:
            wants.append(
                f"GRANULARITY BRIDGE: {gcheck.matrix_name} is indexed by Ensembl TRANSCRIPT id "
                f"(ENST…), not gene. Parse {gcheck.gtf_name} (GTF: tab-separated, attributes "
                f"column carries `gene_id \"ENSG…\"; gene_name \"SYMBOL\"; transcript_id "
                f"\"ENST…\";` on transcript-feature rows) to build a mapping from each target "
                f"gene to ALL of its transcript ids (match gene_name case-insensitively AND "
                f"gene_id ignoring the version suffix). Then select every matrix row whose "
                f"transcript id (version-stripped) is in that set. Sum (or mean, whichever the "
                f"claim's units call for — state which you chose) the transcript-level values "
                f"per sample to produce ONE row per target gene; do not silently keep only the "
                f"single most-expressed transcript.")
    if targets.clinical:
        wants.append("join the per-sample survival/clinical columns (e.g. OS, OS.time, "
                     "vital_status, days_to_death) keyed by sample id, so each kept sample "
                     "carries its outcome.")
    if not wants:
        wants.append("keep the rows and columns relevant to the analysis; drop the rest.")
    return wants


def build_task(req, targets: V.Targets, files_with_sizes: list[tuple[str, int]],
               out_name: str = OUT_NAME, brief: str = "",
               gcheck: Optional[GranularityCheck] = None) -> str:
    """The acquisition prompt. Data-shaping only — explicitly forbids computing any statistic
    or verdict, so nothing the analysis should decide is decided here (the leakage rule)."""
    claim = (getattr(req, "testable_claim", "") or getattr(req, "statement", "") or "").strip()
    file_lines = "\n".join(f"  - {n}  ({b/1024/1024:.1f} MB)" for n, b in files_with_sizes)
    wants = "\n".join(f"  - {w}" for w in _wants(targets, gcheck))
    big = [n for n, b in files_with_sizes if b >= BIG_BYTES]
    mem = ""
    if big:
        mem = ("\nMEMORY-CRITICAL: " + ", ".join(big) + " is large. STREAM it line by line "
               "(open with gzip.open in text mode if gzipped; iterate rows) and keep ONLY the "
               "target rows. NEVER read the whole file into memory (no pandas.read_csv on the "
               "full matrix, no .read()/.readlines() of the whole file).")
    brief_block = f"\n\nDATA-HANDLING BRIEF (method/shape hints, not findings):\n{brief.strip()}\n" if brief.strip() else ""
    return (
        "You are the data-ACQUISITION step. Your ONLY job is to turn the raw file(s) below into "
        "one small, clean, analysis-ready table. You must NOT compute any statistic, "
        "correlation, p-value, model, or scientific conclusion — a later step does the analysis. "
        "Fetch/parse/filter/join/clean the data, write the table, and stop.\n\n"
        f"CONTEXT (the downstream analysis will test): {claim[:400]}\n\n"
        f"RAW FILE(S) available in your working directory (reference by basename):\n{file_lines}\n\n"
        f"PRODUCE a tab-separated table that contains:\n{wants}\n"
        f"{mem}{brief_block}\n"
        f"OUTPUT CONTRACT (required):\n"
        f"  1. Write the table to '{out_name}' (tab-separated, with a header row) in the working "
        f"directory.\n"
        f"  2. Print exactly one line: {MANIFEST_MARK} " + "{\"path\": \"" + out_name + "\", "
        "\"n_rows\": <int>, \"columns\": [<header names>]}\n"
        "  3. If a needed input is missing or a column/id does not match, print the specific "
        "error and the column/id names you DID see, then fix your code and retry — do not "
        "silently emit an empty table. Never invent placeholder entities or rows, and never "
        "fill a required measurement with NA merely to satisfy the requested schema."
    )


def _find_output(out_dir: Path, input_names: set[str], targets: V.Targets,
                 log: Callable, requirement: str = "") -> Optional[tuple[Path, V.VerifyResult]]:
    """Recover the shaped table the code wrote. Prefer the agreed name; else the newest
    non-input file that passes verification. Verification is the gate — a file only counts if
    it is actually the analysis-ready table we asked for."""
    candidates: list[Path] = []
    agreed = out_dir / OUT_NAME
    if agreed.exists():
        candidates.append(agreed)
    others = [p for p in out_dir.iterdir()
              if p.is_file() and p.name not in input_names and p.name != OUT_NAME
              and not p.name.endswith((".log", ".py", ".pyc"))]
    others.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    candidates.extend(others)
    for p in candidates:
        vr = V.verify_staged(p, targets, requirement=requirement,
                             analysis_ready=True, log=log)
        if vr.ok:
            return p, vr
        log(f"  [ACQUIRE] candidate {p.name} did not verify: {vr.reason}")
    return None


def acquire(req, raw_files: list[Path], targets: V.Targets, out_dir: Path, *,
            model: Optional[str] = None, timeout: float = 900.0, max_code_retries: int = 3,
            brief: str = "", sys_path: Optional[list[str]] = None,
            libraries: Optional[list[str]] = None, log: Optional[Callable] = None,
            runner: Optional[Callable] = None) -> AcquisitionResult:
    """Run the acquisition codegen loop. Returns a verified analysis-ready table or an honest
    failure. `runner` is the async loop entry point (defaults to loop.runner.run); it is
    injectable so this is testable offline without a live model."""
    log = log or (lambda m: None)
    raw_files = [Path(f) for f in raw_files if Path(f).exists()]
    if not raw_files:
        return AcquisitionResult(False, "no raw files to shape")

    gcheck = granularity_precheck(raw_files, targets, log=log)
    if not gcheck.ok:
        log(f"  [ACQUIRE] skipping — granularity pre-check: {gcheck.reason}")
        return AcquisitionResult(False, f"granularity mismatch (pre-check): {gcheck.reason}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files_with_sizes = [(f.name, f.stat().st_size) for f in raw_files]
    task = build_task(req, targets, files_with_sizes, brief=brief, gcheck=gcheck)
    input_names = {f.name for f in raw_files}

    if runner is None:
        from ..loop import runner as _runner
        runner = _runner.run

    log(f"  [ACQUIRE] shaping {len(raw_files)} raw file(s) -> analysis-ready table "
        f"(model={model or '(default)'}, timeout={timeout:.0f}s)")
    log_ref = ""
    try:
        log_path = asyncio.run(runner(
            task, files=raw_files, model=model, timeout=timeout,
            max_code_retries=max_code_retries, local=True,
            sys_path=sys_path or None, libraries=libraries or None,
            workspace_dir=out_dir))
        log_ref = str(log_path)
    except Exception as e:
        return AcquisitionResult(False, f"acquisition loop raised {type(e).__name__}: {e}")

    requirement = (getattr(req, "testable_claim", "") or
                   getattr(req, "statement", "") or "")
    found = _find_output(out_dir, input_names, targets, log, requirement=requirement)
    if found is None:
        return AcquisitionResult(False, "loop produced no table that passes verification",
                                 log_ref=log_ref)
    path, vr = found
    log(f"  [ACQUIRE] produced {path.name} — {vr.summary}")
    return AcquisitionResult(True, "shaped and verified", path=str(path), n_rows=vr.n_rows,
                             columns=vr.columns, log_ref=log_ref, verify_summary=vr.summary)


def parse_manifest(log_text: str) -> Optional[dict]:
    """Pull the ACQUIRED_MANIFEST json line from a run log, for the trace (best-effort)."""
    m = re.search(re.escape(MANIFEST_MARK) + r"\s*(\{.*\})", log_text)
    if not m:
        return None
    try:
        return json.loads(m.group(1))
    except Exception:
        return None
