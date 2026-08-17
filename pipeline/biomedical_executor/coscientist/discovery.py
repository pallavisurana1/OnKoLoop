"""Discovery for the PROVIDER — a browsing agent, not a lookup table.

The requirements agent is sealed: it names what the science needs from its own understanding,
with no internet. Finding those things is the PROVIDER's job, because the PROVIDER is the one
agent allowed on the network.

**Why this is a loop and not a resolver registry.** Earlier versions mapped requirement
wording onto APIs I had chosen in advance — a routing table, per-repository query builders, a
keyword list for what counted as wet-lab work. That is not a capability to search; it is a
menu with a search-shaped wrapper, and its ceiling is whatever I happened to think of. When a
requirement named a repository I had not encoded, it came back `unmet` even though the data
was sitting there in public.

So the PROVIDER gets primitives and judgement instead:

    http_get(url)     read a page or an API response
    download(url)     fetch bytes, with a size ceiling and a digest
    give_up(reason)   stop honestly

and a model that already knows GEO, GDC, ArrayExpress, Zenodo, PRIDE and the rest exist and
roughly how their APIs are shaped. It writes its own queries, reads what comes back, follows
what looks promising, and decides when it has the file. When it needs a repository nobody here
has heard of, it can go and use it.

**What stays hardcoded is safety, not capability**: a byte ceiling, a step ceiling, and
provenance on everything. Every URL visited is recorded in order with the reasoning that
chose it, which is a better audit trail than a routing table could ever produce — it shows
how the data was actually found.

**Known risk.** Fetched pages become model input, so a hostile page could try to steer the
agent. That is not fully solvable here; the mitigation is that every URL and every decision is
recorded, so a strange fetch is visible after the fact.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Optional

# A BLIND-BROWSE download ceiling, distinct from the 10 GB accessor ceiling below. Blind browse
# should never pull a multi-GB file (e.g. the GTEx all-pairs eQTL matrix ~1–2 GB): it stalls the
# run for tens of minutes and such bulk data belongs to a vetted accessor (query_*/lake), not to
# a guessed URL. If a browse target is bigger than this, skip it and let the browser find a more
# specific/smaller source. HEAD-checked before the download starts.
BROWSE_DOWNLOAD_MAX = 512 * 1024 ** 2    # 512 MB
MAX_BYTES_DEFAULT = 10 * 1024 ** 3       # per download — 10 GB, so a real transcript-level cohort
                                         # matrix fits (e.g. Xena Toil TcgaTargetGtex_rsem_isoform_tpm
                                         # is ~4.5 GB gz; the old 2 GB cap silently killed it mid-stream)
_MIN_DOWNLOAD_CEILING = 256 * 1024 ** 2  # 256 MB floor: a per-run cap below a real cohort matrix
                                         # (~52 MB for TCGA-GBM) would silently break a correct fetch
MAX_STEPS_DEFAULT = 12                   # browsing steps before giving up. A multi-hop repo like
                                         # GDC needs a filter query -> parse the file UUID ->
                                         # construct the data URL -> download (4+ steps) before it
                                         # can even attempt a file; 8 left no room to recover from
                                         # one wrong guess. The repetition guard caps wasted steps.
PAGE_CHARS = 4000                        # how much of a page the model sees per step


@dataclass
class Step:
    """One action the agent took, and what came back. The audit trail."""
    n: int
    action: str                    # get | download | give_up
    url: str = ""
    reasoning: str = ""
    status: str = ""
    bytes: int = 0
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DiscoveryResult:
    """Everything the PROVIDER did trying to satisfy one free-text requirement."""
    requirement: str
    found: bool = False
    path: str = ""
    url: str = ""
    sha256: str = ""
    bytes: int = 0
    steps: list[Step] = field(default_factory=list)
    reason: str = ""

    @property
    def urls_visited(self) -> list[str]:
        return [s.url for s in self.steps if s.url]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["steps"] = [s.to_dict() for s in self.steps]
        d["urls_visited"] = self.urls_visited
        return d


# ── primitives ──────────────────────────────────────────────────────────────────
def http_get(url: str, timeout: float = 30.0, limit: int = PAGE_CHARS) -> tuple[bool, str]:
    """Fetch a URL as text. Returns (ok, body-or-error). Truncated for the model."""
    import requests
    try:
        resp = requests.get(url, timeout=timeout, allow_redirects=True,
                            headers={"User-Agent": "sovereign-biomedical-executor/0.1"})
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"
    ctype = resp.headers.get("Content-Type", "")
    if resp.status_code >= 400:
        return False, f"HTTP {resp.status_code} ({ctype})"
    body = resp.text[:limit]
    return True, f"HTTP {resp.status_code} {ctype}\n{body}"


def _content_length(url: str, timeout: float = 15.0) -> Optional[int]:
    """HEAD a URL for its Content-Length (bytes), or None if unknown/unreachable. Used to skip a
    blind-browse download of a huge file before committing to the transfer."""
    import requests
    try:
        r = requests.head(url, timeout=timeout, allow_redirects=True,
                          headers={"User-Agent": "sovereign-biomedical-executor/0.1"})
        cl = r.headers.get("Content-Length")
        return int(cl) if cl and cl.isdigit() else None
    except Exception:
        return None


def download(url: str, dest: Path, max_bytes: int = MAX_BYTES_DEFAULT,
             timeout: float = 300.0) -> tuple[bool, str, int, str]:
    """Fetch `url` into `dest`. Returns (ok, detail, bytes, sha256).

    Mode G (Why_Verdicts_Fail.md): checks the local download cache FIRST (`download_cache.py`)
    — the same large source (e.g. the 4.47 GB Xena matrix) is often needed by more than one
    hypothesis in a paper, and re-streaming it from the network every time was the single
    biggest wall-clock cost. A cache hit serves a hardlink/copy with zero network. A miss
    downloads as before and stores the result for next time; a cache failure of any kind falls
    through to a real download — the cache is pure speedup, never a dependency for correctness.
    """
    from . import download_cache as DLC
    dest = Path(dest)
    hit = DLC.fetch_into(url, dest)
    if hit is not None:
        return True, "served from the local download cache (no network)", hit.size, hit.sha256
    ok, detail, written, digest = _download_raw(url, dest, max_bytes=max_bytes, timeout=timeout)
    if ok:
        DLC.store(url, dest, digest, written)
    return ok, detail, written, digest


def _download_raw(url: str, dest: Path, max_bytes: int = MAX_BYTES_DEFAULT,
                  timeout: float = 300.0) -> tuple[bool, str, int, str]:
    """Stream a URL to disk. Returns (ok, detail, bytes, sha256).

    The ceiling is enforced mid-stream rather than from Content-Length, because a server that
    omits or lies about the header should not be able to fill the disk.
    """
    import requests
    dest.parent.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha256()
    written = 0
    try:
        with requests.get(url, stream=True, timeout=timeout,
                          headers={"User-Agent": "sovereign-biomedical-executor/0.1"}) as r:
            if r.status_code >= 400:
                return False, f"HTTP {r.status_code}", 0, ""
            tmp = dest.with_suffix(dest.suffix + ".part")
            with tmp.open("wb") as fh:
                for chunk in r.iter_content(chunk_size=1 << 16):
                    if not chunk:
                        continue
                    written += len(chunk)
                    if written > max_bytes:
                        fh.close()
                        tmp.unlink(missing_ok=True)
                        return (False, f"exceeded the {max_bytes:,}-byte ceiling", written, "")
                    fh.write(chunk)
                    h.update(chunk)
            tmp.replace(dest)
    except Exception as e:
        return False, f"{type(e).__name__}: {e}", written, ""
    return True, "downloaded", written, h.hexdigest()


# ── the agent loop ──────────────────────────────────────────────────────────────
_SYSTEM = """You are the PROVIDER agent. Another agent, which has no internet access, has \
told you what data it needs. Your job is to find it on the public web and download it.

You may use any public repository. You already know how these work — NCBI E-utilities and \
GEO, the GDC API for TCGA, ArrayExpress/BioStudies, PRIDE, Zenodo, Ensembl, UCSC, and others. \
Construct API URLs yourself; do not wait to be told which one to use.

DOWNLOAD-URL CONVENTIONS (how each repo's *download* endpoint is shaped — the step most often \
gotten wrong; querying to FIND a record is not the same as the URL that returns the FILE):
- GDC (TCGA): after a /files query gives a file UUID, the file downloads from \
  `https://api.gdc.cancer.gov/data/<uuid>` (NOT the /files endpoint — that returns metadata). \
  Prefer an open-access, already-assembled level-3 file over per-aliquot files.
- UCSC Xena hosts whole-cohort matrices as fixed dataset paths. Xena has SEVERAL hubs, and \
  the right one depends on the DATA TYPE you need — gene-level and transcript/isoform-level live \
  in DIFFERENT hubs, so match the hub to the requirement (a gene-level path will NOT contain \
  isoform-level data). The `gdc-hub.s3...` host serves STAR gene-level files \
  (`…/download/TCGA-GBM.star_tpm.tsv.gz`); the older `htseq_*` names are RETIRED (403). \
  Transcript/isoform-level TPM for TCGA/GTEx is a DIFFERENT dataset entirely (the Toil recompute). \
  Do not force a requirement onto the first Xena path you recall — pick the hub/dataset whose \
  granularity matches what was asked.
- recount3: gene sums are per-project under \
  `https://recount3.s3.amazonaws.com/human/data_sources/tcga/gene_sums/<2-letter>/<PROJECT>/...` — \
  do not invent a short path; if unsure, use GDC instead.
- GEO: a supplementary matrix is under \
  `https://ftp.ncbi.nlm.nih.gov/geo/series/GSExxxnnn/GSEnnnnn/suppl/<file>`.
When a guessed download URL 404s twice, STOP guessing bucket paths and use the API route that \
returns a resolvable file id, then the documented /data/ endpoint.

Each turn, return ONLY a JSON object with ONE action:

  {"action": "get",      "url": "...", "reasoning": "why this URL"}
  {"action": "download", "url": "...", "filename": "x.tsv", "reasoning": "why this file"}
  {"action": "give_up",  "reasoning": "why nothing suitable exists"}

Rules:
- Prefer machine-readable API endpoints over HTML pages; they are shorter and more reliable.
- "download" must point at an actual FILE, not a landing page.
- ONE repository returning nothing is NOT grounds to give up on the requirement. Public \
biomedical data usually lives in several places (GDC, UCSC Xena, recount3, GEO, ArrayExpress, \
cBioPortal, Zenodo, a paper's supplement, …). If the first source is empty or lacks the right \
granularity, PIVOT to another plausible home for that data type before giving up. Give_up only \
after the genuinely likely sources are exhausted.
- If the requirement describes bench work or physical reagents (assays, CRISPR constructs, \
cell culture, staining) then no repository can supply it — give_up immediately and say so.
- Give up honestly rather than downloading something that only looks related. A wrong dataset \
is worse than an admitted miss.
"""

_TURN = """REQUIREMENT: {requirement}
{leads}
{history}

What is your next action? JSON only."""

_LEADS = """
LEADS FROM THE LITERATURE (real papers that used this kind of data named these sources / \
accessions / datasets — treat as strong hints for WHERE to look, verify before trusting):
{items}
"""


def _parse_action(raw: str) -> dict:
    m = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def discover(requirement: str, dest_dir: str | Path, *, llm_fn: Optional[Callable] = None,
             max_steps: int = MAX_STEPS_DEFAULT, max_bytes: int = MAX_BYTES_DEFAULT,
             hints: Optional[list[str]] = None, log=None) -> DiscoveryResult:
    """Let the PROVIDER browse for a requirement. Never raises.

    Without an LLM there is no discovery: the whole point is that a model decides where to
    look. That degrades to an honest miss rather than a fallback keyword search, because a
    keyword search is the thing this replaced.

    `hints` are LEADS surfaced from the literature (real papers naming the sources/accessions
    they used for this data type). They are DATA fed to the model's judgement, not a routing
    table — the model still decides whether to follow them.
    """
    _log = log or (lambda m: None)
    res = DiscoveryResult(requirement=requirement)
    dest_dir = Path(dest_dir)

    if llm_fn is None:
        res.reason = ("no model backend — the PROVIDER cannot browse without one "
                      "(discovery is a reasoning task, not a lookup)")
        return res

    leads = ""
    if hints:
        leads = _LEADS.format(items="\n".join(f"  - {h[:200]}" for h in hints[:8]))

    history: list[str] = []
    seen_urls: dict[str, int] = {}   # url -> the step that first fetched it
    repeats = 0
    for n in range(1, max_steps + 1):
        hist = "\n".join(history[-6:]) if history else "(nothing tried yet)"
        try:
            raw = llm_fn(_SYSTEM + "\n\n" + _TURN.format(requirement=requirement,
                                                         leads=leads, history=hist))
        except Exception as e:
            res.reason = f"model call failed at step {n}: {type(e).__name__}"
            return res

        act = _parse_action(raw)
        action = str(act.get("action", "")).lower()
        url = str(act.get("url", "")).strip()
        why = str(act.get("reasoning", ""))[:300]

        if action == "give_up" or not action:
            res.steps.append(Step(n=n, action="give_up", reasoning=why,
                                  status="stopped"))
            res.reason = why or "the agent stopped without a usable action"
            _log(f"    [PROVIDER/browse {n}] give up: {res.reason[:80]}")
            return res

        if action == "get" and url:
            # Repetition guard. A weaker model will re-request a URL it already has instead
            # of acting on the response — observed burning an entire step budget on six
            # identical GDC queries whose answer contained the file id it needed. Saying so
            # explicitly is generic loop hygiene; it does not encode anything about GDC.
            if url in seen_urls:
                repeats += 1
                note = (f"You already fetched {url} at step {seen_urls[url]} and its response "
                        f"is above. Do NOT request it again — act on what it returned. If it "
                        f"contains a file identifier, construct the download URL and use the "
                        f"download action. If it is not useful, try a different URL or give_up.")
                res.steps.append(Step(n=n, action="get", url=url, reasoning=why,
                                      status="repeat", detail="already fetched"))
                history.append(f"step {n}: REPEATED GET {url}\n  -> {note}")
                _log(f"    [PROVIDER/browse {n}] repeat of step {seen_urls[url]} — nudged")
                if repeats >= 3:
                    res.reason = ("the agent kept re-fetching the same URL instead of acting "
                                  "on the response")
                    _log(f"    [PROVIDER/browse] {res.reason}")
                    return res
                continue

            _log(f"    [PROVIDER/browse {n}] GET {url[:90]}")
            ok, body = http_get(url)
            seen_urls[url] = n
            res.steps.append(Step(n=n, action="get", url=url, reasoning=why,
                                  status="ok" if ok else "error",
                                  detail=body[:200]))
            history.append(f"step {n}: GET {url}\n  -> {body[:1800]}")
            continue

        if action == "download" and url:
            name = str(act.get("filename") or url.rsplit("/", 1)[-1] or "download.dat")
            name = re.sub(r"[^A-Za-z0-9._-]", "_", name)[:120]
            _log(f"    [PROVIDER/browse {n}] DOWNLOAD {url[:80]} -> {name}")
            # Size guard: a blind-browse pull of a multi-GB file stalls the run for tens of
            # minutes and belongs to a vetted accessor, not a guessed URL. HEAD-check first.
            _clen = _content_length(url)
            if _clen is not None and _clen > BROWSE_DOWNLOAD_MAX:
                skip = (f"target is {_clen:,} bytes (> {BROWSE_DOWNLOAD_MAX:,} browse ceiling) — "
                        f"too large for a blind-browse download; find a smaller/more specific file "
                        f"or a per-gene/region slice, not the whole bulk matrix")
                _log(f"    [PROVIDER/browse {n}] SKIP — {skip}")
                res.steps.append(Step(n=n, action="download", url=url, reasoning=why,
                                      status="error", bytes=0, detail=skip))
                history.append(f"step {n}: DOWNLOAD {url} SKIPPED -> {skip}. Do NOT retry this URL.")
                continue
            ok, detail, nbytes, digest = download(url, dest_dir / name, max_bytes=max_bytes)
            res.steps.append(Step(n=n, action="download", url=url, reasoning=why,
                                  status="ok" if ok else "error", bytes=nbytes,
                                  detail=detail))
            if ok:
                res.found, res.path, res.url = True, str(dest_dir / name), url
                res.bytes, res.sha256 = nbytes, digest
                res.reason = why or "downloaded"
                _log(f"    [PROVIDER/browse {n}] got {nbytes:,} bytes "
                     f"(sha256 {digest[:12]}…)")
                return res
            # Feed the SPECIFIC failure back so the next step fixes the cause, not retries blindly:
            # an HTTP 404/403 means the URL is wrong (try a different source or construct it from a
            # file id you already fetched), not that the data does not exist.
            history.append(
                f"step {n}: DOWNLOAD {url} FAILED -> {detail}. Do NOT re-attempt this exact URL. "
                f"If this was a guessed URL, either construct the correct one from a file id you "
                f"already retrieved, or try a DIFFERENT public source for the same data.")
            continue

        res.steps.append(Step(n=n, action=action or "?", url=url, reasoning=why,
                              status="unusable", detail=raw[:200]))
        history.append(f"step {n}: unusable action {raw[:200]}")

    res.reason = f"gave up after {max_steps} browsing steps without a usable file"
    _log(f"    [PROVIDER/browse] {res.reason}")
    return res
