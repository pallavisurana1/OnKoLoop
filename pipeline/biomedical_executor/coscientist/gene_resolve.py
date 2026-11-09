"""Gene resolution by the PROVIDER agent, not by a hardcoded API call.

Papers name genes the way biologists talk: **BORIS**, **NY-ESO-1**, **MAGE-A1**, **SCP-1**.
Ensembl indexes official symbols: `CTCFL`, `CTAG1B`, `MAGEA1`, `SYCP1`. The old resolver was
one `requests.get` to Ensembl in a loop, so every one of those came back rejected — and the
log said "not a human gene symbol", which is simply false. NY-ESO-1 is among the most studied
cancer/testis antigens there is.

That mislabel then propagated: the metrics recorded `not_found`, and the judge read it as
"therefore not testis-restricted" and refuted a true claim. A wrong error message became a
wrong scientific conclusion three agents downstream.

The obvious patch — add MyGene as a second hardcoded call — would just be a second lookup
table, and the next alias it misses puts us back here. So resolution goes to the agent
instead, on the same reasoning as dataset discovery: the PROVIDER is the one allowed on the
network, it already knows that BORIS is CTCFL, and when it meets a symbol none of us
anticipated it can go and look rather than returning a false negative.

What stays enforced is the shape of the answer, not the knowledge: an id must look like a
real Ensembl gene id (`ENSG…`), and every symbol must end up either resolved or rejected with
a stated reason. The model supplies knowledge; the code supplies the contract.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Optional

_ENSG = re.compile(r"^ENSG\d{6,}$")

NON_GENE_TERMS = frozenset("""
TME NSCLC SCLC LUAD LUSC BRCA OV HGSOC TNBC CRC HCC AML CLL DLBCL GBM PDAC AUC ROC CI HR OR OS PFS DFS RFS
DSS ACOSOG CALGB TCGA GEO GTEX CPTAC DEPMAP CCLE GDSC CTRP METABRIC ICGC SEER NCI NIH FDA EMA
CIBERSORT CIBERSORTX XCELL MCPCOUNTER ESTIMATE SSGSEA GSEA GSVA DAVID LM22 COMBAT SVA RUV DCHIP RMA MAS5
CAF CAFS M1 M2 TAM TAMS TIL TILS TREG TREGS NK MDSC DC APC PBMC EMT IHC FISH PCR QPCR RNASEQ
RNA DNA CNV SNV SNP MSI TMB HRD PD-L1_ASSAY ECOG KPS TNM AJCC
METAGENE SIGNATURE MODEL COHORT CONTROL GROUP SAMPLE PATIENT TUMOR TUMOUR STAGE GRADE
""".split())


def is_non_gene(term: str) -> bool:
    t = str(term or "").strip().upper()
    return (not t) or t in NON_GENE_TERMS or bool(re.fullmatch(r"[0-9.\-\s]+", t))


@dataclass
class GeneResolution:
    """What became of one proposed symbol, and why."""
    proposed: str
    symbol: str = ""          # the official symbol, when it differs from what the paper said
    ensembl_id: str = ""
    status: str = "unresolved"   # resolved | not_a_gene | unresolved
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ResolutionReport:
    resolved: dict[str, str] = field(default_factory=dict)      # proposed -> ENSG
    official: dict[str, str] = field(default_factory=dict)      # proposed -> official symbol
    rejected: list[str] = field(default_factory=list)          # not_a_gene only
    unresolved: list[str] = field(default_factory=list)        # could not be verified
    details: list[GeneResolution] = field(default_factory=list)
    method: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["details"] = [g.to_dict() for g in self.details]
        return d


_PROMPT = """You are resolving gene symbols taken from a scientific paper.

Papers use common names and aliases; databases use official HGNC symbols. Map each proposed \
name to its official human gene symbol and Ensembl gene id.

PROPOSED NAMES: {names}

Some of these will NOT be genes at all — papers are full of cell lines (U87, LN229), assays \
(MTT, FISH), tumour grades (GBM, LGG), consortia (TCGA, GLASS) and protein families. Say so \
rather than forcing a match.

Return ONLY a JSON array, one object per proposed name, same order:

[{{"proposed": "...", "symbol": "OFFICIAL", "ensembl_id": "ENSG00000123456", \
"status": "resolved", "note": "brief"}},
 {{"proposed": "...", "symbol": "", "ensembl_id": "", "status": "not_a_gene", \
"note": "cell line, not a gene"}}]

status must be one of: resolved | not_a_gene | unresolved
- resolved   : you are confident of BOTH the official symbol and the Ensembl id
- not_a_gene : it is a cell line, assay, consortium, grade, or other non-gene
- unresolved : plausibly a gene but you are not confident of the id — say so rather than \
guessing. A wrong id is far worse than an admitted gap, because downstream code will happily \
look it up and report a confident number for the wrong gene.
"""


def _parse(raw: str) -> list[dict]:
    m = re.search(r"\[.*\]", raw or "", re.DOTALL)
    if not m:
        return []
    try:
        out = json.loads(m.group(0))
        return out if isinstance(out, list) else []
    except Exception:
        return []


def resolve_genes(candidates: list[str], *, llm_fn: Optional[Callable] = None,
                  verify: Optional[Callable[[str], Optional[str]]] = None,
                  log=None) -> ResolutionReport:
    """Resolve proposed gene names to official symbols + Ensembl ids.

    `verify(ensembl_id) -> official_symbol | None` is an optional confirmation hook. When
    supplied, a claimed id is checked against the live database and a claim that does not
    check out is downgraded to `unresolved` rather than trusted. Knowledge comes from the
    model; the contract is still enforced in code.
    """
    _log = log or (lambda m: None)
    rep = ResolutionReport()
    if not candidates:
        return rep
    screened = [c for c in candidates if is_non_gene(c)]
    if screened:
        for c in screened:
            rep.rejected.append(c)
            rep.details.append(GeneResolution(
                proposed=c, status="not_a_gene",
                note="known non-gene term (cohort, tool, metric, cell type or disease)",
            ))
        candidates = [c for c in candidates if not is_non_gene(c)]
        if not candidates:
            rep.method = "stop-list"
            return rep
    if llm_fn is None:
        rep.method = "database only (no model backend)"
        _direct_lookup(rep, candidates, "no model backend to resolve aliases")
        _log_summary(rep, candidates, _log)
        return rep

    rep.method = "agent"
    try:
        rows = _parse(llm_fn(_PROMPT.format(names=", ".join(candidates))))
    except Exception as e:
        rep.method = f"database only (agent failed: {type(e).__name__})"
        _direct_lookup(rep, candidates, f"resolution call failed: {type(e).__name__}")
        _log_summary(rep, candidates, _log)
        return rep

    by_name = {str(r.get("proposed", "")).strip().upper(): r
               for r in rows if isinstance(r, dict)}

    for cand in candidates:
        row = by_name.get(cand.strip().upper(), {})
        status = str(row.get("status", "unresolved")).lower()
        symbol = str(row.get("symbol", "")).strip().upper()
        gid = str(row.get("ensembl_id", "")).strip()
        note = str(row.get("note", ""))[:160]

        if status == "resolved" and _ENSG.match(gid):
            if verify is not None:
                confirmed = verify(gid)
                if confirmed is None:
                    # The model hallucinated an id — observed for real: it returned
                    # ENSG00000166789 for LDHC, one digit off ENSG00000166796. A wrong id is
                    # the dangerous failure, because downstream code looks it up happily and
                    # reports a confident number for the wrong gene.
                    #
                    # But the OFFICIAL SYMBOL it gave is usually right, and that is the part
                    # only a model can supply. So fall back to looking the id up BY SYMBOL:
                    # the model contributes knowledge (alias -> official name), the database
                    # contributes identity (name -> id). Neither is asked to do the other's job.
                    recovered = _lookup_by_symbol(symbol) if symbol else None
                    if recovered:
                        rep.resolved[cand] = recovered
                        rep.official[cand] = symbol
                        rep.details.append(GeneResolution(
                            proposed=cand, symbol=symbol, ensembl_id=recovered,
                            status="resolved",
                            note=f"model id {gid} did not verify; recovered {recovered} "
                                 f"by looking up the official symbol {symbol}"))
                        continue
                    rep.unresolved.append(cand)
                    rep.details.append(GeneResolution(
                        proposed=cand, symbol=symbol, ensembl_id=gid, status="unresolved",
                        note=f"claimed {gid}, which did not verify, and the symbol "
                             f"{symbol or '(none)'} could not be looked up either"))
                    continue
                symbol = symbol or confirmed
            rep.resolved[cand] = gid
            rep.official[cand] = symbol or cand
            rep.details.append(GeneResolution(proposed=cand, symbol=symbol, ensembl_id=gid,
                                              status="resolved", note=note))
        elif status == "not_a_gene":
            rep.rejected.append(cand)
            rep.details.append(GeneResolution(proposed=cand, status="not_a_gene",
                                              note=note or "identified as a non-gene term"))
        else:
            # `unresolved` usually means the model knows WHAT the gene is but declined to
            # guess an id — which is the behaviour we want from it. Observed: it said LDHC "is
            # already the official symbol" and stopped. Discarding that is throwing away a
            # correct answer, so ask the database for the id it was careful not to invent.
            probe = symbol or cand
            recovered = _lookup_by_symbol(probe) if verify is not None else None
            if recovered:
                rep.resolved[cand] = recovered
                rep.official[cand] = probe.upper()
                rep.details.append(GeneResolution(
                    proposed=cand, symbol=probe.upper(), ensembl_id=recovered,
                    status="resolved",
                    note=f"model declined to guess an id; looked up {probe} -> {recovered}"))
                continue
            rep.unresolved.append(cand)
            rep.details.append(GeneResolution(
                proposed=cand, symbol=symbol, ensembl_id=gid, status="unresolved",
                note=note or "not confidently resolved"))

    _log_summary(rep, candidates, _log)
    return rep


def _direct_lookup(rep: ResolutionReport, candidates: list[str], why: str) -> None:
    """No model answer: look each name up as an official symbol, never guess."""
    for cand in candidates:
        gid = _lookup_by_symbol(cand.strip().upper())
        if gid:
            rep.resolved[cand] = gid
            rep.official[cand] = cand.strip().upper()
            rep.details.append(GeneResolution(proposed=cand, symbol=cand.strip().upper(),
                                              ensembl_id=gid, status="resolved",
                                              note=f"{why}; looked up as official symbol"))
        else:
            rep.unresolved.append(cand)
            rep.details.append(GeneResolution(proposed=cand, status="unresolved", note=why))


def _log_summary(rep: ResolutionReport, candidates: list[str], _log) -> None:
    renamed = [f"{c}->{rep.official[c]}" for c in rep.resolved if rep.official.get(c, c) != c]
    _log(f"  genes: {len(rep.resolved)}/{len(candidates)} resolved"
         + (f"; aliases mapped {', '.join(renamed)}" if renamed else "")
         + (f"; not genes {', '.join(rep.rejected)}" if rep.rejected else "")
         + (f"; unverified {', '.join(rep.unresolved)}" if rep.unresolved else ""))


_ENSEMBL = "https://rest.ensembl.org"


def _ensembl_get(path: str, timeout: float = 20.0, tries: int = 3):
    """GET an Ensembl REST path. Returns (json, found). found is None on network failure."""
    import time
    import requests
    for i in range(tries):
        try:
            r = requests.get(f"{_ENSEMBL}{path}?content-type=application/json", timeout=timeout)
            if r.status_code == 200:
                return r.json(), True
            if r.status_code in (400, 404):
                return None, False
            if r.status_code == 429:
                time.sleep(float(r.headers.get("Retry-After", 2 ** i)))
                continue
        except Exception:
            pass
        time.sleep(2 ** i)
    return None, None


_KG_INDEX: Optional[tuple[dict[str, str], dict[str, str]]] = None


def _kg_index() -> tuple[dict[str, str], dict[str, str]]:
    """Offline (symbol -> ENSG, ENSG -> symbol) from the staged OptimusKG gene nodes."""
    global _KG_INDEX
    if _KG_INDEX is not None:
        return _KG_INDEX
    by_sym: dict[str, str] = {}
    by_id: dict[str, str] = {}
    try:
        import os
        import pyarrow.parquet as pq
        path = os.path.join(os.environ.get("BIOEXEC_KG", ""), "nodes.parquet")
        t = pq.read_table(path, columns=["id", "symbol", "category"]).to_pydict()
        for gid, sym, cat in zip(t["id"], t["symbol"], t["category"]):
            if cat == "gene" and gid and _ENSG.match(str(gid)):
                by_id[gid] = str(sym or "")
                if sym:
                    by_sym.setdefault(str(sym).upper(), gid)
    except Exception:
        pass
    _KG_INDEX = (by_sym, by_id)
    return _KG_INDEX


def _lookup_by_symbol(symbol: str, timeout: float = 20.0) -> Optional[str]:
    """Official symbol -> Ensembl id. The database's job, not the model's.

    This is the ONLY hardcoded lookup left, and deliberately so: it answers "what is the id
    for this official symbol", which is a fact table, not knowledge. It is not asked to know
    that BORIS means CTCFL — that was the thing a hardcoded resolver could never do.
    """
    obj, _ = _ensembl_get(f"/lookup/symbol/homo_sapiens/{symbol}", timeout)
    gid = str((obj or {}).get("id", ""))
    if _ENSG.match(gid):
        return gid
    return _kg_index()[0].get(symbol.upper())


def ensembl_verifier(timeout: float = 20.0) -> Callable[[str], Optional[str]]:
    """A `verify` hook that confirms an Ensembl id exists and returns its display symbol.

    Confirming an id is a different job from finding one: the model supplies the mapping a
    hardcoded symbol lookup could never do, and this checks the answer is real. Ensembl is
    retried, then the staged OptimusKG gene table is used if Ensembl is unreachable.
    """
    def _verify(ensembl_id: str) -> Optional[str]:
        obj, found = _ensembl_get(f"/lookup/id/{ensembl_id}", timeout)
        if found:
            return str(obj.get("display_name") or obj.get("id") or "") or None
        return _kg_index()[1].get(ensembl_id) or None
    return _verify
