"""Frozen, vetted tissue-expression tools (P3 tier-1).

`docs/Development_Path.md` P3 — *generate the disposable, freeze the trusted*. Parsing a GCT
matrix and computing a tissue-specificity index is exactly the kind of thing that must be
deterministic and validated: if the Coder re-derives it per run, the number is a different
number each time and nothing downstream can be trusted. The prior live Analyze run failed for
precisely this reason — free codegen did not thread its evidence fields correctly.

So these are frozen: pure functions, stdlib + optional pandas-free parsing, validated against
genes with textbook-known expression behaviour (see `test_expression.py`). The agent composes
them; it does not reimplement them.

Specificity metric is Tau (Yanai et al. 2005), the standard tissue-specificity index:

    tau = sum_i (1 - x_i / x_max) / (n - 1)

tau = 0 means uniformly expressed everywhere; tau = 1 means expressed in a single tissue.
Chosen over "max/median" because it is bounded, published, and does not blow up when the
median is zero — which it is for most tissue-restricted genes, the exact case we care about.
"""
from __future__ import annotations

import gzip
import zipfile
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Optional

# A gene is called "restricted" above this Tau and "ubiquitous" below the low mark.
TAU_RESTRICTED = 0.85
TAU_UBIQUITOUS = 0.50
# Below this TPM a tissue is treated as "not expressed" for detected-tissue counting.
EXPRESSED_TPM = 1.0


@dataclass
class GeneProfile:
    """Tissue expression profile for one gene, from one source."""
    gene: str
    source: str
    ensembl_id: str = ""
    tau: float = 0.0
    max_tpm: float = 0.0
    max_tissue: str = ""
    median_tpm: float = 0.0
    n_tissues: int = 0
    n_expressed: int = 0
    top_tissues: list[tuple[str, float]] = field(default_factory=list)
    testis_tpm: float = 0.0
    testis_rank: int = -1
    brain_max_tpm: float = 0.0
    brain_max_tissue: str = ""
    found: bool = True

    @property
    def classification(self) -> str:
        if not self.found:
            return "not_found"
        if self.tau >= TAU_RESTRICTED:
            return "tissue_restricted"
        if self.tau <= TAU_UBIQUITOUS:
            return "ubiquitous"
        return "intermediate"

    @property
    def testis_restricted(self) -> bool:
        """The cancer/testis-antigen shape: restricted AND testis is the top tissue."""
        return (self.found and self.tau >= TAU_RESTRICTED
                and self.testis_rank == 1 and self.testis_tpm >= EXPRESSED_TPM)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["classification"] = self.classification
        d["testis_restricted"] = self.testis_restricted
        return d


def tau_index(values: list[float], *, log: bool = True) -> float:
    """Tissue-specificity index. 0 = ubiquitous, 1 = single-tissue. Negatives clamped.

    Computed on log2(1+x) by default, which is the convention in the literature and is not
    cosmetic. On raw TPM the index is dominated by dynamic range: GAPDH is expressed in every
    tissue but hundreds of times higher in muscle than in brain, so raw-scale Tau calls it
    "restricted" — the opposite of the truth. The log scale asks the question we actually
    mean, "is it *detectable* across tissues", instead of "is its peak large".

    This was caught by the housekeeping positive controls in `test_expression.py`, not by
    inspection. `log=False` is retained for the pure-metric unit tests.
    """
    import math
    vals = [max(0.0, float(v)) for v in values]
    if len(vals) < 2:
        return 0.0
    if log:
        vals = [math.log2(1.0 + v) for v in vals]
    peak = max(vals)
    if peak <= 0:
        return 0.0
    return sum(1.0 - (v / peak) for v in vals) / (len(vals) - 1)


def _profile_from_row(gene: str, source: str, tissues: list[str], values: list[float],
                      ensembl_id: str = "") -> GeneProfile:
    pairs = sorted(zip(tissues, values), key=lambda p: p[1], reverse=True)
    ordered = sorted(values, reverse=True)
    n = len(values)
    median = (ordered[n // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2.0) if n else 0.0

    testis = [(t, v) for t, v in pairs if "testis" in t.lower()]
    testis_tpm = testis[0][1] if testis else 0.0
    testis_rank = next((i + 1 for i, (t, _) in enumerate(pairs) if "testis" in t.lower()), -1)
    brain = [(t, v) for t, v in pairs if "brain" in t.lower() or "cortex" in t.lower()]

    return GeneProfile(
        gene=gene, source=source, ensembl_id=ensembl_id,
        tau=round(tau_index(values), 4),
        max_tpm=round(pairs[0][1], 3) if pairs else 0.0,
        max_tissue=pairs[0][0] if pairs else "",
        median_tpm=round(median, 3),
        n_tissues=n,
        n_expressed=sum(1 for v in values if v >= EXPRESSED_TPM),
        top_tissues=[(t, round(v, 2)) for t, v in pairs[:5]],
        testis_tpm=round(testis_tpm, 3),
        testis_rank=testis_rank,
        brain_max_tpm=round(brain[0][1], 3) if brain else 0.0,
        brain_max_tissue=brain[0][0] if brain else "",
    )


# ── GTEx median-TPM GCT ─────────────────────────────────────────────────────────
def gtex_profiles(path: str, genes: list[str]) -> dict[str, GeneProfile]:
    """Profile genes from the GTEx v8 median-TPM GCT (gzipped).

    Format: two header lines (`#1.2`, then `<rows>\\t<cols>`), then a header row of
    `Name  Description  <54 tissues>`. `Name` carries a version suffix, so match on the
    unversioned id as well as the symbol.
    """
    wanted = {g.upper() for g in genes}
    out: dict[str, GeneProfile] = {}
    p = Path(path)
    opener = gzip.open if p.suffix == ".gz" else open
    with opener(p, "rt") as fh:                       # type: ignore[operator]
        fh.readline()                                  # #1.2
        fh.readline()                                  # dims
        header = fh.readline().rstrip("\n").split("\t")
        tissues = header[2:]
        for line in fh:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            ensg = parts[0].split(".")[0]
            symbol = parts[1].upper()
            if symbol not in wanted and ensg.upper() not in wanted:
                continue
            key = symbol if symbol in wanted else ensg.upper()
            try:
                values = [float(v) for v in parts[2:]]
            except ValueError:
                continue
            out[key] = _profile_from_row(key, "GTEx v8 median TPM", tissues, values,
                                         ensembl_id=ensg)
            if len(out) == len(wanted):
                break
    for g in wanted - set(out):
        out[g] = GeneProfile(gene=g, source="GTEx v8 median TPM", found=False)
    return out


# ── HPA consensus (long-format TSV inside a zip) ────────────────────────────────
def hpa_profiles(path: str, genes: list[str]) -> dict[str, GeneProfile]:
    """Profile genes from the HPA consensus tissue TSV (`Gene, Gene name, Tissue, nTPM`)."""
    wanted = {g.upper() for g in genes}
    acc: dict[str, dict[str, float]] = {g: {} for g in wanted}
    ensg_of: dict[str, str] = {}

    p = Path(path)
    if p.suffix == ".zip":
        z = zipfile.ZipFile(p)
        stream = z.open(z.namelist()[0])
        lines = (raw.decode("utf-8", "replace") for raw in stream)
    else:
        lines = (ln for ln in p.open("r", encoding="utf-8", errors="replace"))

    first = True
    for line in lines:
        if first:
            first = False
            continue
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 4:
            continue
        ensg, symbol, tissue, ntpm = parts[0], parts[1].upper(), parts[2], parts[3]
        key = symbol if symbol in wanted else (ensg.upper() if ensg.upper() in wanted else None)
        if key is None:
            continue
        try:
            acc[key][tissue] = float(ntpm)
        except ValueError:
            continue
        ensg_of[key] = ensg

    out: dict[str, GeneProfile] = {}
    for g in wanted:
        rows = acc.get(g) or {}
        if not rows:
            out[g] = GeneProfile(gene=g, source="HPA consensus nTPM", found=False)
            continue
        out[g] = _profile_from_row(g, "HPA consensus nTPM", list(rows.keys()),
                                   list(rows.values()), ensembl_id=ensg_of.get(g, ""))
    return out


# ── Cross-source verdict ────────────────────────────────────────────────────────
def concordance(a: dict[str, GeneProfile], b: dict[str, GeneProfile]) -> dict[str, Any]:
    """Do two independent sources agree on each gene's specificity class?

    Agreement across GTEx and HPA is the honest signal. One source calling a gene restricted
    is a hypothesis; two independent sources agreeing is evidence.
    """
    genes = sorted(set(a) | set(b))
    rows, agree, comparable = [], 0, 0
    for g in genes:
        pa, pb = a.get(g), b.get(g)
        ca = pa.classification if pa else "missing"
        cb = pb.classification if pb else "missing"
        both = ca not in ("missing", "not_found") and cb not in ("missing", "not_found")
        if both:
            comparable += 1
            if ca == cb:
                agree += 1
        rows.append({"gene": g, "gtex": ca, "hpa": cb,
                     "gtex_tau": pa.tau if pa else None, "hpa_tau": pb.tau if pb else None,
                     "agree": (ca == cb) if both else None})
    return {"n_genes": len(genes), "n_comparable": comparable, "n_agree": agree,
            "agreement_rate": round(agree / comparable, 3) if comparable else None,
            "per_gene": rows}


def summarize(profiles: dict[str, GeneProfile]) -> dict[str, Any]:
    """Aggregate metrics the judge reads. Structured, never prose."""
    found = [p for p in profiles.values() if p.found]
    return {
        "n_requested": len(profiles),
        "n_found": len(found),
        "n_tissue_restricted": sum(1 for p in found if p.classification == "tissue_restricted"),
        "n_ubiquitous": sum(1 for p in found if p.classification == "ubiquitous"),
        "n_testis_restricted": sum(1 for p in found if p.testis_restricted),
        "mean_tau": round(sum(p.tau for p in found) / len(found), 4) if found else None,
        "per_gene": {g: p.to_dict() for g, p in sorted(profiles.items())},
    }
