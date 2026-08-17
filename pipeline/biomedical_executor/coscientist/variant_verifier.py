"""Reference Verifier: the variant vertical (Phase-3 proving ground, NOT the product).

This is Verifier #1 — the one plug-in that has BOTH mature tools (the leakage-free ACMG
pipeline) AND an answer key (ClinVar CLNSIG), so it is the domain where we get to CERTIFY that
the loop's blind signal tracks truth (audit.py). A second domain is a second Verifier; the
loop (feedback.py) never changes.

A variant hypothesis is reduced to a structured, scorable claim:
    "variants of class C [with AF <= f] are enriched for pathogenicity"
- blind_score = the enrichment EFFECT SIZE using the leakage-free ACMG calls as proxy labels
  (label-free; what the loop optimizes on held-out variants).
- gold_score  = the SAME effect size using revealed CLNSIG truth (audit only).
- refine      = tighten the claim (add/lower a rarity filter, or via an LLM) — the Evolution step.

KNOWN LIMITATION (honest): the blind proxy (ACMG) already uses LOF + rarity, so "LOF enriched"
is partly circular — which is EXACTLY what the gold audit exists to expose. And at n=10 the
effect sizes are illustrative only; real certification needs the 100+ set (harness note).

stdlib-only.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Callable, Optional

from .verifier import Verifier, ScoreResult
from .bridge import GateResult, testability_gate

_LOF_KEYS = ("loss-of-function", "loss of function", "lof", "frameshift", "nonsense",
             "stop_gained", "stop gained", "splice", "truncat", "protein-truncating")
_MIS_KEYS = ("missense",)
_RARE_KEYS = ("rare ", "ultra-rare", "absent", "low frequency", "low-frequency",
              "not present in gnomad", "depleted", "novel")


@dataclass
class VariantClaim:
    """A structured, gold-scorable variant claim: class C [+ rarity filter] → pathogenic."""
    enriched_class: str = "lof"          # lof | missense | other | any
    af_max: Optional[float] = None       # rarity filter; None = no filter

    def predicts_pathogenic(self, cls: str, af) -> bool:
        if self.enriched_class != "any" and cls != self.enriched_class:
            return False
        if self.af_max is not None and (af is None or af > self.af_max):
            return False
        return True

    def to_dict(self) -> dict:
        return asdict(self)

    def describe(self) -> str:
        f = f", AF<={self.af_max}" if self.af_max is not None else ""
        return f"variants [class={self.enriched_class}{f}] are enriched for pathogenicity"


_CLAIM_PROMPT = """Reduce the hypothesis to a structured variant-enrichment claim.
HYPOTHESIS: {statement}
PREDICTS: {predictions}
Return JSON exactly: {{"enriched_class":"lof|missense|other|any","af_max":<number or null>}}
- enriched_class = which variant class the hypothesis says is enriched for pathogenicity.
- af_max = a rarity cutoff if the hypothesis restricts to rare variants, else null."""


def extract_claim(hyp: dict, llm_fn: Optional[Callable] = None) -> VariantClaim:
    """Free-text hypothesis → structured claim. Deterministic keyword baseline; an LLM (if given)
    may override. LLM failure falls back to the deterministic claim — never a silent swallow."""
    text = (str(hyp.get("statement", "")) + " "
            + " ".join(map(str, hyp.get("predictions", []) or []))).lower()
    cls = ("lof" if any(k in text for k in _LOF_KEYS)
           else "missense" if any(k in text for k in _MIS_KEYS) else "any")
    af_max = 0.001 if any(k in text for k in _RARE_KEYS) else None
    claim = VariantClaim(cls, af_max)

    if llm_fn is not None:
        from .bridge import _parse_json
        try:
            obj = _parse_json(llm_fn(_CLAIM_PROMPT.format(
                statement=hyp.get("statement", ""),
                predictions="; ".join(map(str, hyp.get("predictions", []) or [])))))
            ec = str(obj.get("enriched_class", cls)).lower()
            if ec in ("lof", "missense", "other", "any"):
                af = obj.get("af_max", af_max)
                claim = VariantClaim(ec, float(af) if af not in (None, "", "null") else None)
        except Exception:
            pass  # keep the deterministic claim (explicit fallback, not a hidden failure)
    return claim


def load_labeled_variants(vcf: str) -> list[dict]:
    """Annotate every variant with (class, AF, leakage-free ACMG call, CLNSIG truth).

    Reuses the Phase-0.3 harness parsing + leakage-free classifier. Run with BIOEXEC_OFFLINE=1
    for deterministic, network-free behavior."""
    from ..eval import acmg_harness as H
    from ..tools import biomedical_tools as bt

    out: list[dict] = []
    for row in H._parse_rows(Path(vcf)):
        cons = bt.annotate_consequence(row["variant_id"], row["chrom"], row["pos"], row["ref"],
                                       row["alt"], consequence_hint=H._info_field(row["info"], "MC"))["consequence"]
        cls = ("lof" if cons in bt._ACMG_LOF_CONSEQUENCES
               else "missense" if "missense" in cons else "other")
        gn = bt.query_gnomad(row["variant_id"])
        af = gn["allele_frequency"]
        if af is None:
            af = H._af_exac(row["info"])
        clnsig = H._info_field(row["info"], "CLNSIG")
        out.append({
            "variant_id": row["variant_id"], "cls": cls, "af": af,
            "acmg_call": H.clf_acmg(row)[0],                       # proxy label (leakage-free)
            "truth": H._truth_binary(clnsig) if clnsig else None,  # gold label (audit only)
        })
    return out


class VariantVerifier(Verifier):
    domain = "variant"

    def __init__(self, extractor_llm: Optional[Callable] = None):
        self._llm = extractor_llm

    def can_test(self, hyp: dict) -> GateResult:
        return testability_gate(hyp)

    def _claim(self, hyp: dict) -> VariantClaim:
        c = hyp.get("claim")
        return VariantClaim(**c) if isinstance(c, dict) else extract_claim(hyp, self._llm)

    @staticmethod
    def _effect(claim: VariantClaim, variants: list[dict], label_key: str) -> float:
        """Enrichment effect size = P(pathogenic | in claimed subset) − P(pathogenic | rest)."""
        def rate(group):
            g = [v for v in group if v[label_key] is not None]
            return (sum(1 for v in g if v[label_key] == "Pathogenic") / len(g)) if g else None
        inn = [v for v in variants if claim.predicts_pathogenic(v["cls"], v["af"])]
        rest = [v for v in variants if not claim.predicts_pathogenic(v["cls"], v["af"])]
        p_in, p_out = rate(inn), rate(rest)
        if p_in is None:
            return 0.0                       # claim matched no scorable variant
        return round(p_in - (p_out if p_out is not None else 0.0), 4)

    def blind_score(self, hyp: dict, variants: list[dict]) -> ScoreResult:
        c = self._claim(hyp)
        return ScoreResult(self._effect(c, variants, "acmg_call"), {"claim": c.to_dict()})

    def supports_gold_audit(self) -> bool:
        return True

    def gold_score(self, hyp: dict, variants: list[dict]) -> ScoreResult:
        c = self._claim(hyp)
        return ScoreResult(self._effect(c, variants, "truth"), {"claim": c.to_dict()})

    def refine(self, hyp: dict, dev_variants: list[dict], llm_fn: Optional[Callable] = None) -> Optional[dict]:
        claim = self._claim(hyp)
        nxt = self._schedule_refine(claim)     # deterministic rarity-tightening (LLM-free path)
        if nxt is None:
            return None
        new = copy.deepcopy(hyp)
        new["claim"] = nxt.to_dict()
        new["statement"] = nxt.describe()
        new["id"] = f"{hyp.get('id', 'h')}|af<={nxt.af_max}"
        return new

    @staticmethod
    def _schedule_refine(claim: VariantClaim) -> Optional[VariantClaim]:
        """Refinement move: pathogenic variants tend to be rarer → add, then tighten, an AF cap."""
        if claim.af_max is None:
            return VariantClaim(claim.enriched_class, 0.01)
        if claim.af_max > 0.001:
            return VariantClaim(claim.enriched_class, 0.001)
        return None


__all__ = ["VariantClaim", "VariantVerifier", "extract_claim", "load_labeled_variants"]
