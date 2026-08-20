"""Evidence-grounded hypothesis scoring — replace the critic's vibes with checkable numbers.

## The problem this fixes

`generator/onko_loop/agents.py::CriticAgent.score` asks one model for six floats
(novelty, feasibility, support, falsifiability, specificity, risk) and takes them at face value.
Nothing is behind them. When the call fails it writes 0.5 across the board and the run continues
as if the numbers meant something. `SELECTION_WEIGHTS` then spends 42% of the ranking on
`feasibility + support` — two quantities the model has *no way to know*: whether the data is on
this cluster, and what the published literature actually reports. The result is a confident
ranking built from a model's prior about how a hypothesis sounds.

Three of the six are now measured instead:

| sub-score | measured from | degrades to |
|---|---|---|
| `support` | independent papers, each a real fetched record (`literature.corroborate`) | unassessed |
| `novelty` | how much published work already exists on the same entities | unassessed |
| `feasibility` | whether the data is **actually reachable here** — lake, KG, IWC workflow | measured offline, always |

`falsifiability`, `specificity` and `risk` are properties of how the hypothesis is *written*, not
claims about the world, so the critic stays the right instrument for them and they pass through
untouched.

**Nothing is overwritten.** The critic's value and the measured value are both kept
(`grounding.novelty.critic` vs `.measured`), so a reader sees where the model and the evidence
disagreed. That disagreement is a finding — it is the most direct signal available that a
hypothesis "sounds good" for reasons the data does not share.

## Feasibility is the one that pays for itself

It is also the only one that needs no network. A hypothesis whose data is not on this machine
cannot be tested here no matter how it ranks, and the old pipeline discovered that in stage 3 —
after Requirements and Provider had already run. Measuring it at selection means the run spends
its GPU hours on hypotheses that can actually reach a verdict. This is the "look for the data
specific" requirement: the score is about *your* lake, *your* KG and the workflows installed,
not about whether the idea is good in the abstract.

## What may leave this machine

`cli.py` states the boundary and names the subtle half: a fetch is an outbound transmission, and
`literature.search("<hypothesis terms>")` leaks the research direction through the *query string*
even though no file is uploaded. So the literature half of this module is guarded, not trusted:

* `vet_query` runs on every outbound query. At most `MAX_QUERY_TERMS` short tokens, each either
  gene-symbol-shaped or attested in a public reference source (the KG, if attached). Sentences,
  long strings, file names, digit blobs and anything unattested are dropped before the call.
* The exact string sent is recorded on the artifact (`grounding.query_sent`), so what left is
  auditable after the fact rather than a matter of trust.
* `--offline` / `BIOEXEC_OFFLINE=1` skips the literature half entirely. Feasibility still runs,
  and the two literature sub-scores report `unassessed` rather than a fabricated number.
* Hits from the paper's own group are excluded via `literature.is_same_source` — the corroboration
  must be independent or it is just the source paper's conclusion echoed back.

A hypothesis whose entities cannot be vetted is not silently searched with a degraded query; it
is left unassessed and says so.

Run the self-check:  python -m biomedical_executor.coscientist.grounded_score --selftest
"""
from __future__ import annotations

import json
import math
import os
import re
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Optional

# Outbound query budget. Six is what `literature._QUERY_SYS` already asks the model for, and a
# literature index ANDs its terms, so more terms means fewer hits AND more leaked — the limit
# costs nothing in recall.
MAX_QUERY_TERMS = 6
MAX_TERM_CHARS = 30

# A gene/protein symbol: HGNC-shaped. This is a *shape* test, not a list of genes — no catalog
# is owned here, consistent with the rest of the system.
_SYMBOL_RE = re.compile(r"^[A-Z][A-Z0-9]{1,8}(-[A-Z0-9]{1,4})?$")

# Public biomedical vocabulary that is safe outbound because it describes a field of study, not
# a finding. These words appear in millions of abstracts; sending them says nothing about this
# run. Kept deliberately short — anything not here must be attested by the KG or symbol-shaped.
_PUBLIC_VOCAB = frozenset("""
expression transcription translation methylation mutation variant deletion amplification fusion
survival prognosis metastasis proliferation apoptosis differentiation immune inflammation
tumor tumour cancer carcinoma melanoma sarcoma leukemia lymphoma glioma glioblastoma adenoma
breast ovarian lung colon colorectal prostate pancreatic gastric hepatic renal thyroid brain
skin blood bone muscle liver kidney heart testis ovary
rna dna protein gene genome exome transcriptome proteome methylome microbiome
seq sequencing single cell bulk cohort tissue plasma serum biopsy
knockout knockdown overexpression inhibition activation binding interaction pathway signaling
association correlation prognostic predictive biomarker subtype stage grade
tcga gtex geo icgc gdc ensembl uniprot clinvar gnomad
""".split())


def _is_symbol(term: str) -> bool:
    """True for a gene/protein symbol AS WRITTEN — uppercase, no lowercase letters.

    The case requirement is load-bearing, not cosmetic. Upper-casing the term before matching
    (the obvious implementation) makes `_SYMBOL_RE` accept "the", "is" and "in" as gene symbols,
    which quietly turns the vetter into a passthrough for ordinary prose — exactly the leak it
    exists to prevent. Symbols are written uppercase; prose is not. A user who types `tp53`
    loses that term rather than the guard losing its meaning.
    """
    return (term == term.upper() and term != term.lower()
            and bool(_SYMBOL_RE.match(term)))


def _norm_terms(raw: str | list[str]) -> list[str]:
    if isinstance(raw, str):
        parts = re.split(r"[\s,;]+", raw)
    else:
        parts = [str(p) for p in raw]
    return [p.strip() for p in parts if p and p.strip()]


@dataclass
class QueryVet:
    """The decision about what was allowed to leave, kept so it can be audited later."""
    allowed: list[str] = field(default_factory=list)
    blocked: list[str] = field(default_factory=list)
    reason: str = ""

    @property
    def query(self) -> str:
        return " ".join(self.allowed)

    @property
    def ok(self) -> bool:
        # One term is not a search, it is a fishing expedition that returns thousands of
        # irrelevant papers; two is the floor `literature._search_relaxed` relaxes down to.
        return len(self.allowed) >= 2

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update(query=self.query, ok=self.ok)
        return d


def vet_query(terms: str | list[str], *, kb: Any = None,
              max_terms: int = MAX_QUERY_TERMS) -> QueryVet:
    """Decide which terms may go into an outbound literature query.

    A term passes if it is gene-symbol-shaped, in the public field vocabulary, or attested in the
    attached knowledge graph — i.e. it already exists in a public reference source, so sending it
    reveals nothing that source did not already publish. Everything else is dropped: coined
    tokens, sample identifiers, file names, and any phrase long enough to be a sentence fragment.

    This is intentionally strict. The failure mode of being too strict is "unassessed", which is
    honest; the failure mode of being too loose is transmitting the user's research direction to
    a third party, which cannot be undone.
    """
    vet = QueryVet()
    for term in _norm_terms(terms):
        if len(term) > MAX_TERM_CHARS or " " in term:
            vet.blocked.append(term)
            continue
        if term.isdigit() or not any(c.isalpha() for c in term):
            vet.blocked.append(term)           # accessions, counts, coordinates
            continue
        if term.lower() in _PUBLIC_VOCAB or _is_symbol(term) or (
                kb is not None and _kb_attests(kb, term)):
            vet.allowed.append(term)
        else:
            vet.blocked.append(term)
        if len(vet.allowed) >= max_terms:
            break
    vet.allowed = vet.allowed[:max_terms]
    if not vet.ok:
        vet.reason = (f"only {len(vet.allowed)} term(s) could be attested as public; "
                      f"literature scoring skipped rather than sending unvetted text")
    else:
        vet.reason = f"{len(vet.allowed)} public term(s) sent, {len(vet.blocked)} withheld"
    return vet


def _kb_attests(kb: Any, term: str) -> bool:
    """True when the knowledge graph already knows this entity (so it is public reference data)."""
    try:
        neigh = kb.neighbors(term)            # ParquetKnowledgeBase / NullKnowledgeBase protocol
        return bool(neigh)
    except Exception:
        return False


# ── the three measured sub-scores ─────────────────────────────────────────────────────

@dataclass
class Measured:
    """One measured sub-score: the number, what produced it, and the evidence behind it."""
    measured: Optional[float] = None      # None == genuinely unassessed, NOT 0.5
    critic: Optional[float] = None        # what the model claimed, kept for comparison
    basis: str = ""                       # one line a human can check
    references: list[dict] = field(default_factory=list)   # real records only

    @property
    def assessed(self) -> bool:
        return self.measured is not None

    @property
    def delta(self) -> Optional[float]:
        """How far the model was from the evidence. The interesting number."""
        if self.measured is None or self.critic is None:
            return None
        return round(self.measured - self.critic, 3)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update(assessed=self.assessed, delta=self.delta)
        return d


def novelty_from_literature(n_hits: int, *, saturate: int = 60) -> float:
    """Fewer existing papers on these entities → more novel. Log-scaled, 0–1.

    Log rather than linear because the difference between 0 and 5 papers is enormous and the
    difference between 200 and 400 is nil — both mean "thoroughly studied". Saturates at
    `saturate` hits, where novelty is 0.

    A zero-hit result is deliberately NOT scored 1.0 by this function alone; the caller
    distinguishes "nothing published" from "the query was too narrow to match anything", which
    look identical here and mean opposite things. `literature._search_relaxed` broadens before
    giving up, which is what makes the distinction meaningful.
    """
    if n_hits <= 0:
        return 1.0
    return round(max(0.0, 1.0 - math.log1p(n_hits) / math.log1p(saturate)), 3)


_CHANNEL_ALIVE: dict[str, bool] = {}


def _literature_channel_alive(*, fetch: Any = None, probe: str = "cancer") -> bool:
    """Is the literature search channel actually working?

    Control query with a guaranteed-nonzero answer. If `LIT.search("cancer")` returns
    nothing, the transport is broken (offline, netguard, DNS, rate limit) and every other
    empty result this run is meaningless rather than informative. Cached per process: one
    extra request per run, not per hypothesis.
    """
    key = str(probe)
    if key not in _CHANNEL_ALIVE:
        try:
            from . import literature as LIT
            _CHANNEL_ALIVE[key] = bool(LIT.search(probe, limit=1, fetch=fetch))
        except Exception:
            _CHANNEL_ALIVE[key] = False
    return _CHANNEL_ALIVE[key]


def support_from_corroboration(corr: Any) -> tuple[float, str]:
    """Turn a `literature.Corroboration` into a 0–1 support score plus a one-line basis.

    Support is *evidential*, never stance: `test_scoring.py` pins that a hypothesis's agreement
    with the source paper must not move its rank, and this preserves it — the input here is
    independent papers only, with the source paper's own group already excluded upstream.
    """
    sup, ref = len(corr.supporting), len(corr.refuting)
    total = sup + ref
    if not total:
        return 0.5, (f"{corr.considered} independent paper(s) assessed, none took a position "
                     f"— genuinely neutral, not unassessed")
    # Fraction supporting, pulled toward 0.5 when the evidence base is thin. Two papers agreeing
    # is weaker evidence than twenty, and a raw fraction hides that: 2/2 and 20/20 both read 1.0.
    fraction = sup / total
    confidence = total / (total + 3.0)
    score = 0.5 + (fraction - 0.5) * confidence
    return round(score, 3), (f"{sup} supporting / {ref} refuting across {total} independent "
                             f"paper(s) that took a position")


@dataclass
class DataAvailability:
    """What of the required data is actually reachable from THIS machine."""
    lake_hits: list[str] = field(default_factory=list)
    kg_entities: list[str] = field(default_factory=list)
    harmonizome_hits: list[dict] = field(default_factory=list)
    workflows: list[dict] = field(default_factory=list)   # matched IWC cards, thinned
    checked: list[str] = field(default_factory=list)      # the entities/terms looked for
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def feasibility_from_data(entities: list[str], *, lake: Any = None, kb: Any = None,
                          harmonizome: Any = None, catalog: Any = None,
                          query: str = "") -> tuple[float, DataAvailability]:
    """Score how testable a hypothesis is **on this deployment**, from local attachments only.

    Four independent signals, because they fail independently: the data may be staged but have
    no method (lake, no workflow); a validated method may exist with no data (workflow, no lake);
    the entities may not be in the reference KG at all, which usually means a naming problem
    rather than a missing dataset. Weighted toward the lake because staged data is the binding
    constraint — `README.md` says it outright: "Data availability is the real ceiling."

    Entirely offline. No network, no model, no leak. Runs on a compute node with nothing attached
    but a filesystem.
    """
    avail = DataAvailability(checked=list(entities))
    score = 0.0

    if lake is not None and getattr(lake, "available", lambda: False)():
        for ent in entities:
            try:
                hit = lake.lookup(ent)
            except Exception:
                hit = None
            if hit is not None:
                avail.lake_hits.append(getattr(hit, "path", None) and str(hit.path) or ent)
        if avail.lake_hits:
            score += 0.5
    else:
        avail.note = "no lake attached — feasibility measured from KG/workflows only; "

    if kb is not None:
        for ent in entities:
            if _kb_attests(kb, ent):
                avail.kg_entities.append(ent)
        if avail.kg_entities:
            score += 0.15

    # Harmonizome is a local gene--attribute PRIOR, not analysis-ready cohort data and not an
    # independent validation result.  It therefore contributes only a small feasibility signal:
    # it tells us that the named entities have queryable pathway/tissue/regulatory context which
    # can improve requirements planning.  Full rows remain in the audit artifact with their
    # evidence_role and independence_group, so downstream code cannot silently count repeated
    # upstream sources as independent evidence.
    if harmonizome is not None and getattr(harmonizome, "available", lambda: False)():
        try:
            rows = harmonizome.query_genes(entities, concepts=query, limit_per_gene=3)
        except Exception as exc:
            rows = []
            avail.note += (f"harmonizome query failed ({type(exc).__name__}: {exc}) — "
                           "prior signal unavailable; ")
        for row in rows:
            avail.harmonizome_hits.append({
                key: row.get(key) for key in (
                    "gene", "attribute", "dataset_id", "evidence_role",
                    "independence_group", "page_url", "sha256", "concept_filter")
            })
        if avail.harmonizome_hits:
            score += 0.1
    else:
        avail.note += ("no Harmonizome index attached — concept-prior signal not measured; ")

    if catalog is not None and query:
        try:
            for card in catalog.search(query, k=3):
                avail.workflows.append({"iwc_id": card.iwc_id, "title": card.title,
                                        "score": card.score, "validated": card.validated,
                                        "inputs": card.input_labels, "doi": card.doi})
        except Exception:
            pass
        if avail.workflows:
            score += 0.25

    avail.note += (f"lake:{len(avail.lake_hits)} kg:{len(avail.kg_entities)} "
                   f"harmonizome:{len(avail.harmonizome_hits)} "
                   f"workflows:{len(avail.workflows)}")
    return round(min(1.0, score), 3), avail


# ── the entry point ───────────────────────────────────────────────────────────────────

def _entities(hyp: dict) -> list[str]:
    """Candidate public entities for a hypothesis, from the fields the generator already fills.

    Prefers explicit structured fields when the generator supplied them; otherwise falls back to
    symbol-shaped tokens in the statement. `vet_query` is what decides which of these may leave
    the machine — this function only proposes, and is used unfiltered for the LOCAL data check.
    """
    out: list[str] = []
    for key in ("genes", "entities", "targets"):
        val = hyp.get(key)
        if isinstance(val, list):
            out.extend(str(v) for v in val)
        elif isinstance(val, str):
            out.extend(_norm_terms(val))
    if not out:
        text = " ".join(str(hyp.get(k) or "") for k in ("statement", "mechanism"))
        out = [t for t in re.findall(r"\b[A-Z][A-Z0-9]{1,8}\b", text)]
    # Preserve order, drop duplicates — order carries the generator's own priority.
    seen: set[str] = set()
    return [e for e in out if not (e in seen or seen.add(e))]


def score_hypothesis(hyp: dict, *, llm_fn: Optional[Callable[[str], str]] = None,
                     lake: Any = None, kb: Any = None, harmonizome: Any = None,
                     catalog: Any = None,
                     source_paper: Any = None, offline: Optional[bool] = None,
                     fetch: Optional[Callable] = None,
                     log: Optional[Callable[[str], None]] = None) -> dict[str, Any]:
    """Attach measured evidence to one hypothesis dict, in place, and return the evidence block.

    Writes `hyp["grounding"]` (NOT `hyp["evidence"]`, which the generator already uses for
    retrieval snippets and the report iterates as a list) and, for each sub-score it could measure, overwrites
    `hyp["<name>_score"]` so `generator.select()` ranks on the measured value with no change to
    the selection code. The critic's original is preserved inside the evidence block, never lost.
    """
    say = log or (lambda m: None)
    if offline is None:
        offline = os.environ.get("BIOEXEC_OFFLINE") == "1"

    ents = _entities(hyp)
    statement = str(hyp.get("statement") or "")
    ev: dict[str, Any] = {"entities": ents}

    # ── feasibility: local, always runs ───────────────────────────────────────────────
    feas_score, avail = feasibility_from_data(
        ents, lake=lake, kb=kb, harmonizome=harmonizome,
        catalog=catalog, query=statement)
    feas = Measured(measured=feas_score, critic=_critic(hyp, "feasibility"),
                    basis=avail.note)
    ev["feasibility"] = feas.to_dict()
    ev["data_availability"] = avail.to_dict()
    hyp["feasibility_score"] = feas_score
    say(f"  [SCORE] feasibility {feas_score} ({avail.note})")

    # ── literature: guarded, skipped offline ──────────────────────────────────────────
    nov = Measured(critic=_critic(hyp, "novelty"))
    sup = Measured(critic=_critic(hyp, "support"))

    if offline:
        nov.basis = sup.basis = "offline — literature not consulted, critic value left in place"
    elif llm_fn is None:
        nov.basis = sup.basis = "no model backend for query derivation; literature skipped"
    else:
        vet = vet_query(ents, kb=kb)
        ev["query_sent"] = vet.to_dict()
        if not vet.ok:
            nov.basis = sup.basis = vet.reason
            say(f"  [SCORE] literature skipped — {vet.reason}")
        else:
            say(f"  [SCORE] literature query (vetted, outbound): {vet.query!r}")
            from . import literature as LIT
            recs = LIT.search(vet.query, limit=25, fetch=fetch)
            independent = [r for r in recs if not LIT.is_same_source(r, source_paper)]

            # A zero-hit result has two opposite meanings and `LIT.search` cannot tell
            # them apart: it swallows network errors and returns [] (literature.py:93).
            # Untreated, an unreachable Europe PMC scores novelty 1.0 — the pipeline's
            # most flattering possible failure. So on a zero result, and ONLY then, run a
            # control query that must match. If the control also comes back empty the
            # channel is down, and novelty stays unmeasured rather than perfect.
            if not recs and not _literature_channel_alive(fetch=fetch):
                nov.measured = None
                nov.basis = ("literature channel UNREACHABLE (control query returned "
                             "nothing) — novelty NOT measured, not scored novel")
                ev["literature_channel"] = "down"
                say("  [SCORE] literature channel DOWN — novelty left unmeasured")
            else:
                nov.measured = novelty_from_literature(len(independent))
                nov.basis = (f"{len(independent)} independent paper(s) already published on "
                             f"{vet.query!r}" if independent else
                             f"no published work found for {vet.query!r} — novel, or the entities "
                             f"are named differently in the literature")
                nov.references = [r.to_dict() for r in independent[:10]]
                hyp["novelty_score"] = nov.measured

                corr = LIT.corroborate(statement, llm_fn=llm_fn, source_paper=source_paper,
                                       query=vet.query, fetch=fetch)
                sup.measured, sup.basis = support_from_corroboration(corr)
                sup.references = list(corr.supporting) + list(corr.refuting)
                hyp["support_score"] = sup.measured
                ev["corroboration"] = corr.to_dict()
                say(f"  [SCORE] novelty {nov.measured} · support {sup.measured}")

    ev["novelty"] = nov.to_dict()
    ev["support"] = sup.to_dict()
    ev["unmeasured"] = ["falsifiability", "specificity", "risk"]
    ev["note"] = ("falsifiability/specificity/risk describe how the hypothesis is written, not a "
                  "claim about the world, so the critic remains the right instrument for them")
    hyp["grounding"] = ev
    return ev


def _critic(hyp: dict, name: str) -> Optional[float]:
    try:
        return float(hyp[f"{name}_score"])
    except (KeyError, TypeError, ValueError):
        return None


def score_all(hyps: list[dict], **kw) -> list[dict]:
    """Score every hypothesis. Never raises — one bad hypothesis must not lose the run."""
    log = kw.get("log") or (lambda m: None)
    for i, h in enumerate(hyps, 1):
        try:
            score_hypothesis(h, **kw)
        except Exception as e:                     # noqa: BLE001 — degrade, never abort
            log(f"  [SCORE] hypothesis {i} not scored: {type(e).__name__}: {e}")
            h.setdefault("grounding", {})["error"] = f"{type(e).__name__}: {e}"
    return hyps


def context(*, llm_fn: Optional[Callable[[str], str]] = None, source_paper: Any = None,
            offline: Optional[bool] = None,
            log: Optional[Callable[[str], None]] = None) -> dict[str, Any]:
    """Assemble the attachments to measure against, from the environment. Never raises.

    Each attachment is optional and its absence is reported, not fatal — `feasibility_from_data`
    already scores what it can and records what was missing. A cluster node with only
    `$BIOEXEC_LAKE` set still gets a real feasibility number; one with nothing set gets zero and
    a note saying why, which is the honest answer rather than a default.
    """
    say = log or (lambda m: None)
    ctx: dict[str, Any] = {"llm_fn": llm_fn, "source_paper": source_paper,
                           "offline": offline, "log": say}

    try:
        from .lake import LakeCache
        lake = LakeCache(log=say)
        ctx["lake"] = lake if lake.available() else None
    except Exception as e:
        say(f"  [SCORE] lake unavailable: {type(e).__name__}: {e}")
        ctx["lake"] = None

    try:
        from .bioknowledge import load_kb
        ctx["kb"] = load_kb()
    except Exception as e:
        say(f"  [SCORE] knowledge graph unavailable: {type(e).__name__}: {e}")
        ctx["kb"] = None

    try:
        from .harmonizome import HarmonizomeStore
        harmonizome = HarmonizomeStore()
        ctx["harmonizome"] = harmonizome if harmonizome.available() else None
    except Exception as e:
        say(f"  [SCORE] Harmonizome unavailable: {type(e).__name__}: {e}")
        ctx["harmonizome"] = None

    # The IWC catalog is only consulted if it is ALREADY cached. Grounding a score must not
    # trigger a 15 MB download in the middle of a run — warm it deliberately with `iwc fetch`.
    try:
        from ..galaxy.iwc import Catalog, manifest_path
        ctx["catalog"] = Catalog.load(manifest_path()) if manifest_path().is_file() else None
    except Exception as e:
        say(f"  [SCORE] IWC catalog unavailable: {type(e).__name__}: {e}")
        ctx["catalog"] = None

    present = [n for n in ("lake", "kb", "harmonizome", "catalog")
               if ctx.get(n) is not None]
    say(f"  [SCORE] grounding against: {', '.join(present) or 'nothing attached'}")
    return ctx


def references_markdown(hyps: list[dict]) -> str:
    """Every real reference gathered across hypotheses, de-duplicated, as a citable list.

    This is what makes the scores checkable in the report: each number points at papers a reader
    can open. Anything without a PMID or DOI is dropped — an uncheckable citation is worse than
    none, because it looks like evidence.
    """
    seen: dict[str, str] = {}
    for h in hyps:
        ev = h.get("grounding") or {}
        for block in ("novelty", "support"):
            for r in (ev.get(block) or {}).get("references", []):
                key = r.get("pmid") or r.get("doi") or ""
                if not key:
                    continue
                cite = r.get("citation") or r.get("title") or key
                url = r.get("url") or (f"https://doi.org/{r['doi']}" if r.get("doi") else
                                       f"https://pubmed.ncbi.nlm.nih.gov/{r.get('pmid')}/")
                seen[key] = f"- {cite} — [{key}]({url})"
    if not seen:
        return "_No literature references were gathered (offline, or no query could be vetted)._"
    return "\n".join(seen[k] for k in sorted(seen))


# ── self-check ────────────────────────────────────────────────────────────────────────

def _selftest() -> int:
    failures = total = 0

    def check(name, cond):
        nonlocal failures, total
        total += 1
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    print("== vet_query withholds anything not publicly attested ==")
    v = vet_query(["TP53", "melanoma", "ZZZinternalCode7", "patient_cohort_final.tsv"])
    check("a gene symbol passes", "TP53" in v.allowed)
    check("a public field term passes", "melanoma" in v.allowed)
    check("a coined internal token is withheld", "ZZZinternalCode7" in v.blocked)
    check("a filename is withheld", "patient_cohort_final.tsv" in v.blocked)
    check("the outbound string is exactly the allowed terms", v.query == "TP53 melanoma")

    v2 = vet_query("BRCA1 is overexpressed in the discovery cohort described in section 3")
    check("prose does not smuggle terms through", len(v2.allowed) <= MAX_QUERY_TERMS)
    check("  …and unattested prose words are withheld", "discovery" in v2.blocked
          or "section" in v2.blocked)

    v3 = vet_query(["OnlyOneWeirdToken"])
    check("too few vetted terms => not ok, so nothing is sent", not v3.ok)
    check("  …and the reason is recorded", "skipped" in v3.reason)

    print("\n== novelty is inverse to published volume ==")
    check("zero hits scores maximal novelty", novelty_from_literature(0) == 1.0)
    check("heavily studied scores near zero", novelty_from_literature(500) < 0.05)
    check("monotonically decreasing",
          novelty_from_literature(1) > novelty_from_literature(10) > novelty_from_literature(100))

    print("\n== support is evidential, and thin evidence is damped ==")
    class _C:
        def __init__(s, sup, ref, considered):
            s.supporting = [{}] * sup
            s.refuting = [{}] * ref
            s.considered = considered
    lots, _ = support_from_corroboration(_C(20, 0, 20))
    few, _ = support_from_corroboration(_C(2, 0, 2))
    check("20/20 supporting scores higher than 2/2", lots > few)
    check("2/2 is pulled toward 0.5, not 1.0", few < 0.85)
    refuted, _ = support_from_corroboration(_C(0, 10, 10))
    check("uniformly refuted scores below 0.5", refuted < 0.5)
    neutral, basis = support_from_corroboration(_C(0, 0, 7))
    check("assessed-but-neutral is 0.5 and says so", neutral == 0.5 and "neutral" in basis)

    print("\n== feasibility is local, and honest when nothing is attached ==")
    score, avail = feasibility_from_data(["TP53"], lake=None, kb=None, catalog=None)
    check("nothing attached => zero feasibility", score == 0.0)
    check("  …and the reason is recorded", "no lake attached" in avail.note)

    class _Lake:
        def available(self): return True
        def lookup(self, req, **kw): return type("H", (), {"path": f"/lake/{req}.tsv"})()
    score2, avail2 = feasibility_from_data(["TP53"], lake=_Lake())
    check("a lake hit raises feasibility", score2 > score)
    check("  …and names the file it found", any("TP53" in p for p in avail2.lake_hits))

    class _Harmonizome:
        def available(self): return True
        def query_genes(self, genes, concepts="", limit_per_gene=3):
            return [{"gene": "TP53", "attribute": "DNA damage response",
                     "dataset_id": "reactome24", "evidence_role": "gene_prioritization",
                     "independence_group": "reactome", "page_url": "https://example.test",
                     "sha256": "abc"}]
    score_h, avail_h = feasibility_from_data(
        ["TP53"], lake=_Lake(), harmonizome=_Harmonizome(), query="DNA damage response")
    check("local Harmonizome context raises feasibility modestly", score_h > score2)
    check("  …and preserves evidence role / independence provenance",
          avail_h.harmonizome_hits[0]["independence_group"] == "reactome")

    class _Cat:
        def search(self, q, k=3):
            return [type("C", (), {"iwc_id": "rnaseq-de-main", "title": "RNA-Seq DE",
                                   "score": 0.8, "validated": True,
                                   "input_labels": ["Counts"], "doi": "10.5281/x"})()]
    score3, avail3 = feasibility_from_data(["TP53"], lake=_Lake(), catalog=_Cat(),
                                           query="differential expression")
    check("a matching validated workflow raises it further", score3 > score2)
    check("  …and the workflow is recorded for the report", avail3.workflows[0]["validated"])

    print("\n== scoring never overwrites the critic's value, it records the disagreement ==")
    hyp = {"id": "h1", "statement": "TP53 loss drives melanoma proliferation.",
           "novelty_score": 0.9, "feasibility_score": 0.9, "support_score": 0.9}
    ev = score_hypothesis(hyp, offline=True, lake=None, kb=None)
    check("feasibility is replaced by the measured value", hyp["feasibility_score"] == 0.0)
    check("the critic's feasibility is preserved", ev["feasibility"]["critic"] == 0.9)
    check("the disagreement is quantified", ev["feasibility"]["delta"] == -0.9)
    check("offline leaves novelty unassessed rather than invented",
          ev["novelty"]["measured"] is None and hyp["novelty_score"] == 0.9)
    check("  …and says why", "offline" in ev["novelty"]["basis"])
    check("nothing was sent offline", "query_sent" not in ev)

    print("\n== offline literature scoring cannot fabricate references ==")
    check("no references when unassessed", ev["novelty"]["references"] == [])
    check("references_markdown says so plainly", "No literature references"
          in references_markdown([hyp]))

    print("\n== grounding does NOT collide with the generator's own `evidence` list ==")
    # `onko_report._evidence_balance` iterates h["evidence"] as a LIST of snippet dicts.
    # Writing the grounding block there instead of under its own key makes the report crash on
    # `str.get` — this pins the two apart so a future rename cannot quietly reintroduce it.
    from . import onko_report as HR
    h2 = {"id": "h3", "statement": "TP53 loss drives melanoma proliferation.",
          "overall_score": 0.7,
          "evidence": [{"label": "SUPPORT", "source": "PMID:1", "text": "..."}]}
    score_hypothesis(h2, offline=True)
    check("the generator's evidence list is left untouched", isinstance(h2["evidence"], list))
    check("grounding lands under its own key", isinstance(h2["grounding"], dict))
    check("the balance counter still works", HR._evidence_balance(h2)["support"] == 1)
    md = HR.build_markdown({}, {}, [h2], [])
    check("the report renders a grounded hypothesis without crashing", "Score grounding" in md)
    check("  …and shows what was measured vs what the critic claimed", "feasibility" in md)
    check("  …and always ends with a References section", "## References" in md)

    print("\n== a fetch failure degrades to unassessed, it does not abort ==")
    bad = {"id": "h2", "statement": "TP53 drives melanoma.", "genes": ["TP53", "melanoma"]}
    def _boom(*a, **k): raise RuntimeError("network down")
    score_all([bad], offline=False, llm_fn=lambda p: '{"query":"TP53 melanoma"}', fetch=_boom)
    check("the run survives a dead index", "grounding" in bad)
    check("  …with novelty unassessed rather than rewarding a dead channel",
          bad["grounding"]["novelty"]["measured"] is None and
          bad["grounding"].get("literature_channel") == "down")

    print(f"\n{total - failures}/{total} passed"
          + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(_selftest())
    print(__doc__)
    print("run with --selftest")
