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
    rejected: list[str] = field(default_factory=list)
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
        rep.method = "none — no model backend; symbols cannot be resolved"
        rep.rejected = rep.rejected + list(candidates)
        rep.details = rep.details + [GeneResolution(proposed=c, status="unresolved",
                                      note="no model backend to resolve aliases")
                       for c in candidates]
        return rep

    rep.method = "agent"
    try:
        rows = _parse(llm_fn(_PROMPT.format(names=", ".join(candidates))))
    except Exception as e:
        rep.method = f"agent (failed: {type(e).__name__})"
        rep.rejected = list(candidates)
        rep.details = [GeneResolution(proposed=c, status="unresolved",
                                      note=f"resolution call failed: {type(e).__name__}")
                       for c in candidates]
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
                    rep.rejected.append(cand)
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
            rep.rejected.append(cand)
            rep.details.append(GeneResolution(
                proposed=cand, symbol=symbol, ensembl_id=gid, status="unresolved",
                note=note or "not confidently resolved"))

    renamed = [f"{c}->{rep.official[c]}" for c in rep.resolved if rep.official.get(c, c) != c]
    _log(f"  genes: {len(rep.resolved)}/{len(candidates)} resolved"
         + (f"; aliases mapped {', '.join(renamed)}" if renamed else "")
         + (f"; rejected {', '.join(rep.rejected)}" if rep.rejected else ""))
    return rep


def _lookup_by_symbol(symbol: str, timeout: float = 20.0) -> Optional[str]:
    """Official symbol -> Ensembl id. The database's job, not the model's.

    This is the ONLY hardcoded lookup left, and deliberately so: it answers "what is the id
    for this official symbol", which is a fact table, not knowledge. It is not asked to know
    that BORIS means CTCFL — that was the thing a hardcoded resolver could never do.
    """
    try:
        import requests
        r = requests.get(f"https://rest.ensembl.org/lookup/symbol/homo_sapiens/{symbol}"
                         "?content-type=application/json", timeout=timeout)
        if r.status_code != 200:
            return None
        gid = str(r.json().get("id", ""))
        return gid if _ENSG.match(gid) else None
    except Exception:
        return None


def ensembl_verifier(timeout: float = 20.0) -> Callable[[str], Optional[str]]:
    """A `verify` hook that confirms an Ensembl id exists and returns its display symbol.

    Confirming an id is a different job from finding one: the model supplies the mapping a
    hardcoded symbol lookup could never do, and this checks the answer is real. Failures are
    treated as unverified rather than as rejections, so a flaky network downgrades confidence
    instead of discarding a correct gene.
    """
    def _verify(ensembl_id: str) -> Optional[str]:
        try:
            import requests
            r = requests.get(f"https://rest.ensembl.org/lookup/id/{ensembl_id}"
                             "?content-type=application/json", timeout=timeout)
            if r.status_code != 200:
                return None
            obj = r.json()
            return str(obj.get("display_name") or obj.get("id") or "") or None
        except Exception:
            return None
    return _verify
