"""search_literature — the PROVIDER's primitive for finding published work.

This is a CAPABILITY, not a scripted source list. The Provider decides what to search for;
this module just returns real records from a public literature index (Europe PMC — open REST,
no key, covers PubMed + PMC full text + preprints). It has two uses in the pipeline:

  1. Dataset + method discovery — a methods section names the repository it used and the
     analysis it ran, so literature is HOW you find where a data type actually lives. This
     replaces the hardcoded download-URL conventions the Provider used to carry (see
     `docs/Provider_Literature_And_Corroboration.md`).
  2. Independent corroboration — an INDEPENDENT paper that reached the same finding via its
     own data becomes a separate, cited verdict axis (never merged into data-validation).

**Anti-hallucination is the whole point.** LLMs invent plausible PMIDs and titles. Every
`LitRecord` here is a real row returned by the API — a corroboration claim is only valid when
it is tied to one of these fetched records, never to the model's memory.

**Leakage boundary.** A paper carries method/shape (safe to pass to the Executor) and findings
(poison to the data verdict). This module returns raw records; the callers decide what crosses:
method/shape may inform the Executor's plan; findings may only appear as the cited corroboration
axis, and never from the hypothesis's own source paper (see `SourcePaper` / `is_same_source`).

Never raises — a network or parse failure degrades to an empty result, like `discovery`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Optional

_EUROPE_PMC = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
_DEFAULT_LIMIT = 10
_STOP = {"the", "a", "an", "of", "in", "and", "or", "to", "for", "by", "with", "on", "is",
         "are", "that", "this", "as", "at", "from", "via", "into", "its", "their", "role",
         "study", "analysis", "expression", "cancer", "human", "cell", "cells", "gene"}


@dataclass
class LitRecord:
    """One real publication row from the literature index. Nothing here is model-generated."""
    pmid: str = ""
    doi: str = ""
    title: str = ""
    abstract: str = ""
    authors: list[str] = field(default_factory=list)   # surnames, best-effort
    year: str = ""
    journal: str = ""
    source: str = ""                                    # MED | PMC | PPR | ...

    @property
    def url(self) -> str:
        if self.doi:
            return f"https://doi.org/{self.doi}"
        if self.pmid:
            return f"https://pubmed.ncbi.nlm.nih.gov/{self.pmid}/"
        return ""

    @property
    def citation(self) -> str:
        first = self.authors[0] + " et al." if self.authors else "Anon."
        y = f" {self.year}" if self.year else ""
        ident = f" (PMID {self.pmid})" if self.pmid else (f" (DOI {self.doi})" if self.doi else "")
        return f"{first}{y}{ident}"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["url"] = self.url
        d["citation"] = self.citation
        return d


# ── the primitive ────────────────────────────────────────────────────────────────
def _europepmc_fetch(query: str, limit: int, timeout: float) -> list[dict]:
    """Real Europe PMC REST call. Routed through `requests`, so the http-cache shim (when
    active) makes it offline-reproducible for free. Returns raw result dicts; [] on any error."""
    import requests
    from ..http_cache import OfflineCacheMiss
    try:
        resp = requests.get(
            _EUROPE_PMC,
            params={"query": query, "format": "json", "resultType": "core",
                    "pageSize": max(1, min(limit, 25))},
            timeout=timeout,
            headers={"User-Agent": "sovereign-biomedical-executor/0.1"})
        if resp.status_code >= 400:
            raise RuntimeError(f"Europe PMC HTTP {resp.status_code}")
        return (resp.json().get("resultList") or {}).get("result") or []
    except OfflineCacheMiss:
        # NOT swallowed. In pinned mode this is the whole point of pinning: the query was
        # not staged, and degrading to [] here is exactly how a run emits an UNCITED report
        # with no error. Everything else still degrades to [] as before.
        raise
    except Exception as exc:
        import warnings
        warnings.warn(f"Europe PMC literature lookup unavailable: {type(exc).__name__}: {exc}", RuntimeWarning)
        return []


def _to_record(row: dict) -> LitRecord:
    auth = []
    for a in (row.get("authorList") or {}).get("author", []) or []:
        s = a.get("lastName") or a.get("collectiveName") or ""
        if s:
            auth.append(str(s))
    if not auth and row.get("authorString"):
        # "Smith J, Doe A, ..." -> ["Smith", "Doe", ...]
        auth = [p.strip().split(" ")[0] for p in str(row["authorString"]).split(",") if p.strip()]
    return LitRecord(
        pmid=str(row.get("pmid") or ""),
        doi=str(row.get("doi") or ""),
        title=str(row.get("title") or "").strip().rstrip("."),
        abstract=str(row.get("abstractText") or "")[:4000],
        authors=auth[:12],
        year=str(row.get("pubYear") or ""),
        journal=str((row.get("journalInfo") or {}).get("journal", {}).get("title", "")
                    or row.get("bookOrReportDetails", {}).get("publisher", "") or ""),
        source=str(row.get("source") or ""))


def search(query: str, *, limit: int = _DEFAULT_LIMIT, timeout: float = 30.0,
           fetch: Optional[Callable[[str, int, float], list[dict]]] = None) -> list[LitRecord]:
    """Search published literature for `query`. Returns real records (possibly empty).

    `fetch` is injectable so tests run without the network; production uses Europe PMC.
    """
    q = (query or "").strip()
    if not q:
        return []
    from ..http_cache import OfflineCacheMiss
    try:
        rows = (fetch or _europepmc_fetch)(q, limit, timeout)
    except OfflineCacheMiss:
        raise            # see _europepmc_fetch — a pinned miss must not look like "no results"
    except Exception as exc:
        import warnings
        warnings.warn(f"Europe PMC literature lookup unavailable: {type(exc).__name__}: {exc}", RuntimeWarning)
        return []
    out: list[LitRecord] = []
    for row in rows:
        try:
            rec = _to_record(row)
        except Exception:
            continue
        if rec.title and (rec.pmid or rec.doi):   # a usable, checkable record only
            out.append(rec)
    return out[:limit]


# ── dataset leads for discovery (Phase 3) ─────────────────────────────────────────
_LEADS_SYS = """You are given a DATA REQUIREMENT and the abstracts of real papers on related \
topics. From what these abstracts ACTUALLY say (plus standard practice), name WHERE this kind of \
data is publicly available: repository names, dataset/hub names, or accession IDs — and match the \
GRANULARITY the requirement asks for (e.g. transcript/isoform-level vs gene-level live in \
different places). Do NOT invent accession numbers; only give an accession if an abstract states \
it. Return ONLY JSON: {"leads": ["<source/dataset/accession> — <one line why it fits>", ...]} \
(at most 6; [] if you genuinely have no lead)."""

_LEADS_USER = """DATA REQUIREMENT:\n{req}\n\nRELATED PAPER ABSTRACTS:\n{abstracts}\n\nJSON only."""


def dataset_leads(requirement: str, *, llm_fn: Callable[[str], str], limit: int = 6,
                  fetch: Optional[Callable] = None) -> list[str]:
    """Surface candidate data sources for a requirement FROM THE LITERATURE — real papers name
    the repositories/accessions they used. Returns short lead strings (possibly empty). These are
    hints for the discovery browser, not a routing table; grounded in fetched abstracts, so it
    does not reintroduce a hardcoded source map."""
    if llm_fn is None or not (requirement or "").strip():
        return []
    recs, _ = _search_relaxed(requirement, limit=limit, fetch=fetch)
    if not recs:
        return []
    abstracts = "\n\n".join(f"[{r.citation}] {r.title}. {r.abstract[:600]}" for r in recs[:5])
    try:
        raw = llm_fn(_LEADS_SYS + "\n\n" + _LEADS_USER.format(req=requirement[:300],
                                                              abstracts=abstracts[:6000]))
    except Exception:
        return []
    obj = _parse_relation(raw)   # reuse the tolerant {..} extractor
    leads = obj.get("leads") if isinstance(obj, dict) else None
    if not isinstance(leads, list):
        return []
    return [str(x)[:200] for x in leads if str(x).strip()][:limit]


# ── source-paper identity + independence (Phase 2) ────────────────────────────────
@dataclass
class SourcePaper:
    """Best-effort identity of the paper a hypothesis was DERIVED from (Paper A). The Provider
    must never treat A (or a review of A) as independent corroboration. We rarely have A's DOI,
    so identity is content-based: the filename stem + the central-claim thesis text, plus a
    title/authors if a PDF parse supplied them. `is_same_source` is deliberately conservative —
    a probable match is excluded rather than risk laundering the paper's own conclusion."""
    stem: str = ""                 # e.g. "PanCanSurana" (the source PDF basename)
    claim_text: str = ""           # the extracted central-claim thesis
    title: str = ""                # optional, if parsed from the PDF
    doi: str = ""                  # optional
    authors: list[str] = field(default_factory=list)

    def signature_tokens(self) -> set[str]:
        text = " ".join([self.title, self.claim_text, _stem_words(self.stem)])
        return _content_tokens(text)


def _stem_words(stem: str) -> str:
    # "PanCanSurana" / "pan_can_surana" -> "pan can surana"
    s = re.sub(r"[_\-]", " ", stem or "")
    s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)
    return s.lower()


def _content_tokens(text: str) -> set[str]:
    toks = re.findall(r"[a-zA-Z][a-zA-Z0-9\-]{2,}", (text or "").lower())
    return {t for t in toks if t not in _STOP}


def _contains(sub: set[str], sup: set[str]) -> float:
    """Fraction of `sub`'s tokens that appear in `sup` (containment / overlap coefficient).
    Better than Jaccard for 'is this short title basically A's thesis?' — a larger signature
    set must not dilute the score."""
    if not sub:
        return 0.0
    return len(sub & sup) / len(sub)


def is_same_source(rec: LitRecord, src: Optional[SourcePaper], *, threshold: float = 0.6) -> bool:
    """True when `rec` is (probably) the hypothesis's own source paper A, or a review of it.

    Signals, strongest first: exact DOI; then the record's TITLE largely contained in A's
    signature (title/thesis/filename vocabulary); then a review whose abstract restates A's
    thesis. Conservative by design — when in doubt about independence we exclude, because a
    false 'independent corroboration' is worse than a missed one (it would launder A's finding).
    """
    if src is None:
        return False
    if src.doi and rec.doi and rec.doi.lower() == src.doi.lower():
        return True
    sig = src.signature_tokens()
    if not sig:
        return False
    if _contains(_content_tokens(rec.title), sig) >= threshold:
        return True
    # a review whose abstract restates A's thesis (most of A's thesis appears in the abstract)
    if src.claim_text and len(src.claim_text) > 40:
        thesis = _content_tokens(src.claim_text)
        if thesis and _contains(thesis, _content_tokens(rec.abstract)) >= threshold + 0.15:
            return True
    return False


def shares_authors(rec: LitRecord, src: Optional[SourcePaper]) -> bool:
    """True when `rec` shares an author surname with A (a weaker independence signal — the same
    group re-reporting is not independent replication)."""
    if src is None or not src.authors or not rec.authors:
        return False
    a = {x.lower() for x in src.authors}
    return any(x.lower() in a for x in rec.authors)


# ── the answer-stripped data-handling brief (Phase 4) ─────────────────────────────
# The leakage backstop. A brief may carry METHOD and DATA-SHAPE (safe, helps the Executor plan)
# but never a FINDING about the hypothesis (poison — it would make the data verdict circular).
# The generation prompt already asks for method-only; this filter is the enforcement. It is
# deliberately trigger-happy: over-stripping a method sentence is acceptable, leaking a finding
# is not. A stripped brief + this test are what let us claim the verdict came from the data.
_FINDING_RE = re.compile(
    r"\b(significant(?:ly)?|elevated|reduced|increased|decreased|higher|lower|upregulat|"
    r"downregulat|correlat|associat|predict(?:s|ed|ive)?|prognostic|drives?|confirms?|"
    r"supports?|demonstrat|we (?:found|show|observe|report|demonstrate)|results? show|"
    r"p\s*[<=]\s*0|p-?value|hazard ratio|\bHR\b|odds ratio|fold[- ]change|enriched|overexpress)",
    re.IGNORECASE)


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?;\n])\s+", (text or "").strip())
    return [p.strip() for p in parts if p.strip()]


def strip_findings(text: str) -> tuple[str, list[str]]:
    """Remove any sentence that asserts a RESULT/FINDING, keeping method + data-shape.

    Returns (clean_text, removed_sentences). The guard is intentionally conservative: a sentence
    is dropped if it trips the finding pattern, even at the cost of losing a method hint — a false
    negative here would leak the answer, which is the one thing that breaks the validation story.
    """
    kept, removed = [], []
    for s in _split_sentences(text):
        (removed if _FINDING_RE.search(s) else kept).append(s)
    return " ".join(kept), removed


_BRIEF_SYS = """You are the PROVIDER preparing a DATA-HANDLING BRIEF for the analyst who will \
write the code. Describe ONLY how to work with the data: file/columns/units/identifier scheme, \
which rows to keep or filter, transforms, the SPECIFIC statistical method that decides the \
claim, and any identifiers needed (e.g. the exact transcript/accession).

ABSOLUTELY DO NOT state or hint at any RESULT, outcome, direction, effect size, p-value, or \
whether the hypothesis holds — you have not run the analysis and neither has anyone whose \
conclusion you may echo. Method and data shape only. If you are unsure whether something is a \
finding, leave it out.

Write 3–8 short imperative sentences. No preamble."""

_BRIEF_USER = """TESTABLE CLAIM:\n{claim}\n\nANALYSIS PLAN (from requirements):\n{plan}\n\n\
STAGED FILES: {files}\nRESOLVED GENES: {genes}\n{method_hints}\nWrite the data-handling brief \
(method + data shape only)."""


# Deterministic memory-safety directive appended to the brief when a staged file is large. This
# is NOT left to the LLM: the Provider KNOWS the byte size (from the manifest), and a whole-cohort
# matrix (e.g. Xena Toil transcript TPM, 4.5 GB gz → tens of GB decompressed) will OOM a naive
# `read_csv` on the box's headroom. It carries no findings, so it is appended AFTER the strip.
_BIG_FILE_BYTES = 300 * 1024 ** 2   # 300 MB staged (gz) → assume it won't fit decompressed in RAM


_SCHEMA_MAX_COLS = 60   # cap so one very wide matrix doesn't blow the brief


def _read_header_fields(path: str) -> Optional[list[str]]:
    """Read the REAL header row of a staged tabular file. Returns None for anything not
    recognized as tabular, or on any read failure — never raises.

    **Sniffs content, does not guess from the filename.** A first version gated on a hardcoded
    extension whitelist (`.tsv`/`.csv`/`.gct`/...) and was WRONG on live data: UCSC Xena's real
    PanCanAtlas filenames (`mc3.v0.2.8.PUBLIC.xena.gz`, or no extension at all —
    `Survival_SupplementalTable_S1_20171025_xena_sp`) matched none of them, so every real staged
    file silently produced an empty note — caught only by testing against real downloads, not the
    synthetic fixtures that motivated the original fix. Gzip is now detected by MAGIC BYTES
    (`\\x1f\\x8b`), not the `.gz` suffix, and any file is tried as text; it only counts as tabular
    if a real delimiter with >=2 fields is found, so a FASTA/binary file still correctly yields
    nothing rather than a bogus one-column "header".

    Handles the one format quirk that actually caused Task #25 (the GTEx 'Brain' column bug):
    GCT files (GTEx's native format) carry TWO preamble lines (`#1.2` then a dimensions line)
    before the real header, so naively reading line 1 would return junk, not columns.
    """
    from .artifact_probe import probe_artifact
    inspected = probe_artifact(path)
    return inspected.columns if len(inspected.columns) >= 2 else None


def _schema_note(staged_paths: list[str]) -> str:
    """Deterministic addendum: the REAL column names of each staged tabular/parquet file, read
    directly off disk. NOT model-generated, so it carries no findings (safe post-strip) and can't
    hallucinate a column that isn't there — the direct fix for Task #25 (generated code assumed
    GTEx's median-TPM file had one column named 'Brain'; the real file has per-region columns like
    'Brain - Cortex'). General by construction: works for any dataset, not just GTEx.
    """
    blocks = []
    for path in staged_paths or []:
        cols = _read_header_fields(path)
        if not cols:
            continue
        name = path.split("/")[-1]
        shown = cols[:_SCHEMA_MAX_COLS]
        more = f", ... (+{len(cols) - len(shown)} more)" if len(cols) > len(shown) else ""
        blocks.append(f"  {name}: {shown}{more}")
    if not blocks:
        return ""
    return ("STAGED FILE SCHEMA (read directly from the file — these are the REAL column "
            "names; never assume a name not listed here):\n" + "\n".join(blocks))


def _memory_note(files_with_sizes: list[tuple[str, int]], genes: list[str]) -> str:
    big = [(n, b) for n, b in files_with_sizes if b and b >= _BIG_FILE_BYTES]
    if not big:
        return ""
    names = "; ".join(f"{n} (~{b/1024**3:.1f} GB gz)" for n, b in big)
    g = ", ".join(genes) or "the target gene(s)"
    return ("MEMORY-CRITICAL — a whole-cohort matrix is staged: " + names + ". Do NOT read it "
            "whole (pandas.read_csv would decompress it to tens of GB and exhaust RAM). STREAM it: "
            "open the .gz and iterate line by line (or pandas chunksize), keep ONLY rows whose "
            f"transcript/gene identifier belongs to {g} (match the Ensembl id PREFIX, ignoring any "
            "version suffix like '.14'), and discard the rest before any analysis. The header row "
            "lists the sample columns; the first column is the transcript/gene id.")


def build_brief(*, testable_claim: str, analysis_plan: list[str], files: list[str],
                genes: list[str], llm_fn: Callable[[str], str],
                method_hints: str = "",
                files_with_sizes: Optional[list[tuple[str, int]]] = None,
                staged_paths: Optional[list[str]] = None) -> tuple[str, list[str]]:
    """Produce an answer-stripped data-handling brief for the Executor.Planner.

    Returns (brief, stripped) where `stripped` is any finding-bearing sentence the guard removed
    (surfaced in the trace so a leak attempt is visible). Empty brief on no model / failure.
    When `files_with_sizes` shows a large staged matrix, a deterministic memory-safety directive
    (stream + filter to the target gene's rows) is appended — the #3 fix that lets the executor
    actually USE a multi-GB Xena matrix instead of OOMing on it. When `staged_paths` is given, a
    second deterministic addendum lists each file's REAL column names (`_schema_note`) so codegen
    never has to guess one — the Task #25 fix (GTEx's single-"Brain"-column assumption).
    """
    if llm_fn is None:
        return "", []
    plan = "\n".join(f"  {i}. {s}" for i, s in enumerate(analysis_plan or [], 1)) or "  (none)"
    mh = f"METHOD HINTS FROM LITERATURE (method only):\n{method_hints}\n" if method_hints else ""
    try:
        raw = llm_fn(_BRIEF_SYS + "\n\n" + _BRIEF_USER.format(
            claim=(testable_claim or "")[:500], plan=plan,
            files=", ".join(files) or "(none staged)",
            genes=", ".join(genes) or "(none)", method_hints=mh))
    except Exception:
        return "", []
    clean, removed = strip_findings(raw.strip())
    clean = clean[:2000]
    for note in (_memory_note(files_with_sizes or [], genes), _schema_note(staged_paths or [])):
        if note:
            clean = (clean + "\n\n" + note).strip()
    return clean, removed


# ── corroboration axis (Phase 5) ──────────────────────────────────────────────────
_CORROB_SYS = """You are assessing whether ONE published abstract provides INDEPENDENT evidence \
about a scientific hypothesis. You are given the hypothesis and the abstract of a DIFFERENT \
paper. Judge only what THIS abstract reports.

Return ONLY JSON: {"relation":"supports|refutes|neutral","evidence":"<=25 words paraphrasing \
what the abstract actually reports, no speculation","confidence":"high|medium|low"}

Rules:
- "supports" only if the abstract's OWN findings align with the hypothesis; "refutes" if they \
contradict it; "neutral" if it is about something else or is merely topically related.
- Base it on reported results in the abstract, not on the hypothesis being plausible.
- If the abstract has no relevant finding, answer neutral."""

_CORROB_USER = """HYPOTHESIS:\n{hyp}\n\nABSTRACT ({cite}):\n{abstract}\n\nJSON only."""

_RELATIONS = ("supports", "refutes", "neutral")


@dataclass
class Corroboration:
    """The third verdict axis: what INDEPENDENT literature says about the hypothesis."""
    status: str = "none"                 # supported | refuted | mixed | none | unavailable
    supporting: list[dict] = field(default_factory=list)   # [{citation,url,evidence,confidence}]
    refuting: list[dict] = field(default_factory=list)
    # Complete audit trail for every Europe PMC row the corroboration stage handled.  Unlike
    # ``supporting``/``refuting``, this deliberately retains neutral, excluded, and classifier-
    # failure records so a scientist can see what was checked and why it did or did not count.
    records_assessed: list[dict] = field(default_factory=list)
    considered: int = 0                  # independent papers actually assessed
    excluded_same_source: int = 0        # hits dropped as Paper A / same group
    independence_note: str = ""
    query: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_QUERY_SYS = """Turn a scientific hypothesis into a SHORT literature-search query: only the key \
entities as 3–6 keywords, ORDERED MOST-ESSENTIAL FIRST — gene/protein, then disease/tissue, then \
the phenomenon/assay. A literature index ANDs every term (so a full sentence, or a rare coined \
token like a specific isoform name, matches nothing) — give ONLY searchable nouns, common forms \
(e.g. 'ERBB2' not 'ERBB2Δ16'). Return ONLY JSON: {"query": "kw1 kw2 kw3"}."""


def _search_relaxed(query: str, *, limit: int, fetch: Optional[Callable]) -> tuple[list, str]:
    """Search, and if a query returns nothing, PROGRESSIVELY BROADEN it — drop the last
    (narrowing) term and retry, down to the two most-essential terms. Returns (records, query_used).

    Why: a literature index ANDs every term, so an over-specific query (a rare coined token, or one
    modifier too many) silently returns zero — confirmed live (`ERBB2 delta16 glioblastoma
    invasiveness` → 0; `ERBB2 glioblastoma` → 6). Relaxation is general — it needs no per-token
    special-casing — and the keyword builder orders terms most-essential-first so we shed modifiers,
    not the gene/disease core."""
    terms = (query or "").split()
    for k in range(len(terms), 1, -1):
        q = " ".join(terms[:k])
        recs = search(q, limit=limit, fetch=fetch)
        if recs:
            return recs, q
    # last try: the whole (short) query as-is
    return (search(query, limit=limit, fetch=fetch), query) if query else ([], "")


def search_query_for(hypothesis: str, *, llm_fn: Optional[Callable[[str], str]]) -> str:
    """Derive a keyword search query from a hypothesis sentence. A raw sentence ANDs too many
    restrictive terms and returns nothing (confirmed live: sentence→0 hits, keywords→6). Falls
    back to a heuristic keyword strip if no model / a bad reply."""
    h = (hypothesis or "").strip()
    if not h:
        return ""
    if llm_fn is not None:
        try:
            obj = _parse_relation(llm_fn(_QUERY_SYS + "\n\nHYPOTHESIS:\n" + h[:600] + "\n\nJSON only."))
            q = str((obj or {}).get("query", "")).strip()
            if q:
                return q[:200]
        except Exception:
            pass
    # heuristic fallback: keep content tokens (drops stopwords + verbs handled by _STOP), cap
    toks = [t for t in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", h) if t.lower() not in _STOP]
    return " ".join(toks[:6])


def _parse_relation(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if not m:
        return {}
    try:
        import json
        return json.loads(m.group(0))
    except Exception:
        return {}


def corroborate(hypothesis: str, *, llm_fn: Callable[[str], str],
                source_paper: Optional[SourcePaper] = None,
                query: Optional[str] = None, limit: int = 8,
                fetch: Optional[Callable] = None) -> Corroboration:
    """Search INDEPENDENT literature for evidence about `hypothesis` and return a cited verdict.

    Every judged paper is a real fetched record, EXCLUDING the source paper A (and same-group
    reports). A relation is decided by the model reading the REAL abstract — so the citation is
    always checkable and the finding is genuinely external, never A's own conclusion echoed back.
    """
    # A raw hypothesis SENTENCE returns nothing (the index ANDs every term); derive a keyword
    # query instead. An explicit `query` (e.g. from the caller) always wins.
    q0 = (query or "").strip() or search_query_for(hypothesis, llm_fn=llm_fn)
    if not q0 or llm_fn is None:
        corr = Corroboration(query=q0)
        corr.independence_note = "no query or no model backend"
        return corr
    # Relax an over-specific query until it returns something (or genuinely nothing exists).
    recs, q = _search_relaxed(q0, limit=limit, fetch=fetch)
    corr = Corroboration(query=q)
    independent: list[LitRecord] = []
    for r in recs:
        if is_same_source(r, source_paper) or shares_authors(r, source_paper):
            corr.excluded_same_source += 1
            corr.records_assessed.append({
                "citation": r.citation, "title": r.title, "url": r.url,
                "pmid": r.pmid, "doi": r.doi, "relation": "excluded_not_independent",
                "evidence": "Excluded because it matched the source paper or shared its authors.",
                "confidence": "deterministic",
            })
            continue
        independent.append(r)

    for r in independent:
        base = {"citation": r.citation, "title": r.title, "url": r.url,
                "pmid": r.pmid, "doi": r.doi}
        try:
            raw = llm_fn(_CORROB_SYS + "\n\n" + _CORROB_USER.format(
                hyp=hypothesis[:600], cite=r.citation, abstract=r.abstract[:2500]))
        except Exception as exc:
            corr.records_assessed.append({
                **base, "relation": "unassessed",
                "evidence": f"Classifier failed: {type(exc).__name__}.", "confidence": "",
            })
            continue
        obj = _parse_relation(raw)
        rel = str(obj.get("relation", "")).strip().lower()
        if rel not in _RELATIONS:
            corr.records_assessed.append({
                **base, "relation": "unassessed",
                "evidence": "Classifier returned no valid relation label.", "confidence": "",
            })
            continue
        corr.considered += 1
        entry = {**base, "relation": rel,
                 "evidence": str(obj.get("evidence", ""))[:200],
                 "confidence": str(obj.get("confidence", "")).lower()}
        corr.records_assessed.append(entry)
        if rel == "neutral":
            continue
        (corr.supporting if rel == "supports" else corr.refuting).append(entry)

    sup, ref = len(corr.supporting), len(corr.refuting)
    if sup and ref:
        corr.status = "mixed"
    elif sup:
        corr.status = "supported"
    elif ref:
        corr.status = "refuted"
    else:
        corr.status = "none"
    if source_paper is None:
        corr.independence_note = ("independence UNVERIFIED — the source paper's identity was not "
                                  "supplied, so overlap with it could not be excluded")
    else:
        corr.independence_note = (f"excluded {corr.excluded_same_source} same-source/same-group "
                                  f"hit(s); assessed {corr.considered} independent paper(s)")
    return corr
