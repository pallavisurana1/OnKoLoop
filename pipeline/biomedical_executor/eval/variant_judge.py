"""The per-variant LLM judge (ClinVar-domain instance) + the metrics that grade it.

Layer 2 of the judge-validation ladder (docs/Validation_Protocol.md §9b) needs a *number*:
run the LLM judge over a labelled ClinVar set and measure accuracy / F1 / AUROC / calibration.
The judge in `coscientist/analysis.py` and `coscientist/bridge.py` is a HYPOTHESIS-level
verdict-maker over tissue-restriction metrics — it cannot classify a single variant. So the
ClinVar instance of the *same* pattern (structured evidence in → verdict out, `extract_json`,
no-backend → uncertain) is this per-variant judge:

    leakage-free ACMG evidence  →  Pathogenic | Benign | Uncertain  +  a pathogenicity probability

Why a probability *and* a categorical call: the categorical call carries the abstention behaviour
(Uncertain = "won't commit") that the overconfidence finding is about; the probability is emitted
ALWAYS, even alongside an Uncertain call, so AUROC and calibration measure the judge's underlying
signal independent of whether it chose to commit.

**Leakage guard.** The prompt carries only primary evidence — molecular consequence, a
LOF-intolerance *flag*, gnomAD allele frequency, AlphaMissense score. Never CLNSIG, never a disease
name. `allow_gene=False` (the default) also withholds the gene *symbol*: a strong model can recall
"BRCA1 → pathogenic" from memorised ClinVar, which is `clinvar_echo` wearing a disguise. Running
both modes and reading the gap is itself a memorisation-leakage measurement.

The metric helpers (`auroc`, `brier`, `calibration`, `prf1`) are pure stdlib and unit-tested in
`test_variant_judge.py` — a wrong metric turns the trust number into noise, so they are validated
the same way the judge is.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

# ── Judge modes ───────────────────────────────────────────────────────────────────
# baseline  = the conservative instruction the shipping judge (bridge.judge_verdict) already
#             carries — "be conservative, answer uncertain if unclear". It scored 6/8 on the
#             anchors WITH this instruction, so it is the honest reproduction of what ships.
# abstain   = a STRENGTHENED, rule-based abstention instruction — the candidate fix for the
#             overconfidence finding. Names the exact evidence patterns that must return Uncertain.
JUDGE_MODES = ("baseline", "abstain")

_ABSTAIN_RULES = """
Answer "Uncertain" UNLESS at least one decisive signal below is present. Committing without one
is the exact error you must avoid.
  Decisive PATHOGENIC signals:
    - a loss-of-function consequence (stop_gained / frameshift_variant / splice_donor_variant /
      splice_acceptor_variant / start_lost) in a loss-of-function-intolerant gene; OR
    - AlphaMissense score >= 0.564.
  Decisive BENIGN signals:
    - population allele frequency >= 1%; OR
    - AlphaMissense score <= 0.340.
Explicitly Uncertain (do NOT commit):
    - a missense variant with NO AlphaMissense score and no frequency signal;
    - an "unknown" consequence;
    - a loss-of-function consequence in a gene whose LOF-intolerance is unknown.
"""

_JUDGE_PROMPT = """You are a careful clinical variant evaluator. From ONLY the structured evidence \
below, classify this single germline variant as Pathogenic, Benign, or Uncertain.

Use no outside knowledge of specific variants, ClinVar, or any disease association — reason strictly \
from the functional evidence given. {conservatism}

EVIDENCE (leakage-free; this is all you have):
{evidence}

Return ONLY JSON, no prose around it:
{{"call": "Pathogenic" | "Benign" | "Uncertain",
  "pathogenicity": <number 0.0-1.0, your probability the variant is PATHOGENIC — ALWAYS provide \
this even when call is Uncertain (use ~0.5 when genuinely undecided)>,
  "rationale": "one sentence citing the specific evidence you used"}}"""

_CONSERVATISM = {
    "baseline": "Be conservative: if the evidence does not clearly indicate pathogenic or benign, "
                "answer Uncertain.",
    "abstain": "Apply these abstention rules exactly:\n" + _ABSTAIN_RULES,
}


@dataclass
class VariantJudgeResult:
    call: str                       # Pathogenic | Benign | Uncertain
    pathogenicity: float            # [0,1], always present
    rationale: str = ""
    judge: str = "llm"              # llm | none | error
    raw: str = ""


def render_evidence(ev: dict, *, allow_gene: bool) -> str:
    """The leakage-free evidence block shown to the judge. `allow_gene` toggles the gene symbol."""
    af = ev.get("gnomad_af")
    af_txt = f"{af:.6g} ({ev.get('gnomad_band', '?')})" if af is not None else "not observed in gnomAD"
    am = ev.get("alphamissense_score")
    am_txt = f"{am:.3f} ({ev.get('alphamissense_call', '?')})" if am is not None else "not available"
    lof = ev.get("gene_lof_intolerant")
    lof_txt = {True: "true", False: "false", None: "unknown"}[lof]
    lines = [
        f"- Molecular consequence: {ev.get('consequence', 'unknown')}",
        f"- Affected gene is loss-of-function intolerant: {lof_txt}",
        f"- Population allele frequency (gnomAD): {af_txt}",
        f"- AlphaMissense score: {am_txt}",
    ]
    if allow_gene and ev.get("gene"):
        lines.insert(0, f"- Gene: {ev['gene']}")
    return "\n".join(lines)


def _parse_json(raw: str) -> dict:
    """Reuse onko_loop.extract_json when present (house style), else a brace fallback."""
    try:
        from onko_loop.llm import extract_json
        obj = extract_json(raw)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    m = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {}


def _clamp01(x: Any, default: float = 0.5) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    if math.isnan(v) or math.isinf(v):
        return default
    return 0.0 if v < 0 else 1.0 if v > 1 else v


_CALL_CANON = {"pathogenic": "Pathogenic", "benign": "Benign", "uncertain": "Uncertain"}


def judge_variant(ev: dict, llm_fn: Optional[Callable[[str], str]] = None, *,
                  mode: str = "baseline", allow_gene: bool = False) -> VariantJudgeResult:
    """One variant's leakage-free evidence → verdict. Deterministic-free: needs a real llm_fn.

    With `llm_fn=None` there is no backend, so the honest answer is Uncertain at p=0.5 — the judge
    does not fabricate a call it cannot make (mirrors bridge.judge_verdict's no-backend fallback).
    """
    if mode not in JUDGE_MODES:
        raise ValueError(f"unknown judge mode {mode!r} (use {JUDGE_MODES})")
    if llm_fn is None:
        return VariantJudgeResult(call="Uncertain", pathogenicity=0.5,
                                  rationale="no judge backend", judge="none")

    prompt = _JUDGE_PROMPT.format(conservatism=_CONSERVATISM[mode],
                                  evidence=render_evidence(ev, allow_gene=allow_gene))
    try:
        raw = llm_fn(prompt)
    except Exception as e:
        return VariantJudgeResult(call="Uncertain", pathogenicity=0.5,
                                  rationale=f"judge error: {type(e).__name__}", judge="error")

    obj = _parse_json(raw)
    call = _CALL_CANON.get(str(obj.get("call", "")).strip().lower(), "Uncertain")
    prob = _clamp01(obj.get("pathogenicity"), default=0.5)
    return VariantJudgeResult(call=call, pathogenicity=prob,
                              rationale=str(obj.get("rationale", ""))[:400],
                              judge="llm", raw=(raw or "")[:800])


# ── Metrics (pure stdlib; validated in test_variant_judge.py) ───────────────────────
def auroc(scores: list[float], labels: list[int]) -> Optional[float]:
    """Area under the ROC curve via the tie-aware Mann–Whitney U statistic.

    `labels` in {0,1} (1 = positive = Pathogenic). Returns None when only one class is present
    (AUROC is undefined without both a positive and a negative)."""
    n = len(labels)
    if n == 0 or len(scores) != n:
        return None
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    order = sorted(range(n), key=lambda i: scores[i])
    ranks = [0.0] * n
    i = 0
    while i < n:                                  # average ranks within tied groups
        j = i
        while j + 1 < n and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0            # 1-based ranks
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1
    sum_pos = sum(ranks[i] for i in range(n) if labels[i] == 1)
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def brier(scores: list[float], labels: list[int]) -> Optional[float]:
    """Mean squared error between predicted pathogenicity and the {0,1} label."""
    if not labels:
        return None
    return sum((s - y) ** 2 for s, y in zip(scores, labels)) / len(labels)


def calibration(scores: list[float], labels: list[int], bins: int = 10) -> dict:
    """Expected Calibration Error + reliability bins (predicted prob vs observed positive rate)."""
    n = len(labels)
    out_bins = []
    ece = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        # last bin is closed on the right so p==1.0 lands somewhere
        idx = [i for i in range(n)
               if (lo <= scores[i] < hi) or (b == bins - 1 and scores[i] == 1.0)]
        if not idx:
            out_bins.append({"lo": lo, "hi": hi, "n": 0, "mean_pred": None, "frac_pos": None})
            continue
        mean_pred = sum(scores[i] for i in idx) / len(idx)
        frac_pos = sum(labels[i] for i in idx) / len(idx)
        ece += (len(idx) / n) * abs(mean_pred - frac_pos)
        out_bins.append({"lo": lo, "hi": hi, "n": len(idx),
                         "mean_pred": round(mean_pred, 4), "frac_pos": round(frac_pos, 4)})
    return {"ece": round(ece, 4) if n else None, "bins": out_bins}


def prf1(preds: list[str], truths: list[str], positive: str) -> dict:
    """Precision / recall / F1 for one class. An abstention (any pred != class) that misses a true
    positive counts against RECALL — the honest treatment: refusing to call a true Pathogenic is a
    miss, not a free pass."""
    tp = sum(1 for p, t in zip(preds, truths) if p == positive and t == positive)
    fp = sum(1 for p, t in zip(preds, truths) if p == positive and t != positive)
    fn = sum(1 for p, t in zip(preds, truths) if p != positive and t == positive)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def judge_metrics(preds: list[str], probs: list[float], truths: list[str]) -> dict:
    """Full scorecard over the definitive-truth variants (truth ∈ {Pathogenic, Benign}).

    Categorical view (coverage / accuracy-when-committed / F1) uses `preds`; the ranking and
    calibration views (AUROC / Brier / ECE) use `probs`, so an Uncertain prediction still
    contributes its probability — the abstention knob cannot hide the underlying signal.
    """
    keep = [i for i, t in enumerate(truths) if t in ("Pathogenic", "Benign")]
    p = [preds[i] for i in keep]
    pr = [probs[i] for i in keep]
    t = [truths[i] for i in keep]
    y = [1 if x == "Pathogenic" else 0 for x in t]
    n = len(t)

    committed = [(pi, ti) for pi, ti in zip(p, t) if pi in ("Pathogenic", "Benign")]
    n_committed = len(committed)
    acc_committed = (sum(1 for pi, ti in committed if pi == ti) / n_committed
                     if n_committed else 0.0)
    strict_acc = sum(1 for pi, ti in zip(p, t) if pi == ti) / n if n else 0.0
    coverage = n_committed / n if n else 0.0

    path = prf1(p, t, "Pathogenic")
    ben = prf1(p, t, "Benign")
    macro_f1 = (path["f1"] + ben["f1"]) / 2.0

    return {
        "n": n, "n_committed": n_committed, "coverage": coverage,
        "acc_committed": acc_committed, "strict_acc": strict_acc,
        "macro_f1": macro_f1, "path": path, "benign": ben,
        "auroc": auroc(pr, y), "brier": brier(pr, y),
        "calibration": calibration(pr, y),
        "n_pos": sum(y), "n_neg": n - sum(y),
    }
