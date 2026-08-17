"""Tests for the per-variant LLM judge and the metrics that grade it (Layer 2).

The metric functions are the instrument that produces the trust number, so they are validated
against hand-computed values — a wrong AUROC would silently mis-report the judge. The judge
itself is tested for robust parsing (clamping, junk, exceptions, no-backend) and for the leakage
guard (gene-blind must not leak the gene symbol into the prompt).

Run: python -m biomedical_executor.eval.test_variant_judge
"""
from __future__ import annotations

import sys

from . import variant_judge as VJ

_ok = 0
_fail = 0


def check(name, cond):
    global _ok, _fail
    if cond:
        _ok += 1
    else:
        _fail += 1
        print(f"  FAIL: {name}")


def approx(a, b, tol=1e-9):
    return a is not None and b is not None and abs(a - b) <= tol


# ── AUROC ───────────────────────────────────────────────────────────────────────
def test_auroc():
    check("auroc perfect", approx(VJ.auroc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]), 1.0))
    check("auroc inverted", approx(VJ.auroc([0.1, 0.2, 0.8, 0.9], [1, 1, 0, 0]), 0.0))
    check("auroc all-tie=0.5", approx(VJ.auroc([0.5, 0.5, 0.5, 0.5], [0, 0, 1, 1]), 0.5))
    check("auroc known 0.75", approx(VJ.auroc([0.1, 0.4, 0.35, 0.8], [0, 0, 1, 1]), 0.75))
    check("auroc partial-tie 0.875", approx(VJ.auroc([0.2, 0.5, 0.5, 0.9], [0, 0, 1, 1]), 0.875))
    check("auroc single-class None", VJ.auroc([0.1, 0.2, 0.3], [1, 1, 1]) is None)
    check("auroc empty None", VJ.auroc([], []) is None)


# ── Brier ─────────────────────────────────────────────────────────────────────────
def test_brier():
    check("brier perfect 0", approx(VJ.brier([1.0, 0.0], [1, 0]), 0.0))
    check("brier half 0.25", approx(VJ.brier([0.5, 0.5], [1, 0]), 0.25))
    check("brier worst 1.0", approx(VJ.brier([0.0, 1.0], [1, 0]), 1.0))


# ── Calibration / ECE ───────────────────────────────────────────────────────────
def test_calibration():
    cal = VJ.calibration([0.0, 0.0, 1.0, 1.0], [0, 0, 1, 1])
    check("ece perfect 0", approx(cal["ece"], 0.0))
    # every prediction must fall in exactly one bin
    cal2 = VJ.calibration([0.05, 0.15, 0.5, 0.85, 1.0], [0, 0, 1, 1, 1], bins=10)
    check("bin counts sum to n", sum(b["n"] for b in cal2["bins"]) == 5)
    check("p=1.0 lands in last bin", cal2["bins"][-1]["n"] >= 1)
    # miscalibrated: predict 0.9 but observe 0.0 -> ECE ~ 0.9
    cal3 = VJ.calibration([0.9, 0.9], [0, 0])
    check("ece miscalibrated ~0.9", approx(cal3["ece"], 0.9, tol=1e-9))


# ── PRF1 ─────────────────────────────────────────────────────────────────────────
def test_prf1():
    r = VJ.prf1(["Pathogenic", "Pathogenic", "Benign", "Uncertain"],
                ["Pathogenic", "Benign", "Benign", "Pathogenic"], "Pathogenic")
    check("prf1 tp", r["tp"] == 1)
    check("prf1 fp", r["fp"] == 1)
    check("prf1 fn (abstain counts against recall)", r["fn"] == 1)
    check("prf1 precision", approx(r["precision"], 0.5))
    check("prf1 recall", approx(r["recall"], 0.5))
    check("prf1 f1", approx(r["f1"], 0.5))


# ── judge_metrics scorecard ───────────────────────────────────────────────────────
def test_judge_metrics():
    preds = ["Pathogenic", "Benign", "Uncertain", "Pathogenic"]
    probs = [0.9, 0.1, 0.5, 0.4]
    truth = ["Pathogenic", "Benign", "Pathogenic", "Benign"]
    m = VJ.judge_metrics(preds, probs, truth)
    check("jm n", m["n"] == 4)
    check("jm committed", m["n_committed"] == 3)
    check("jm coverage 0.75", approx(m["coverage"], 0.75))
    # committed: (P,P)ok, (B,B)ok, (P,B)wrong -> 2/3
    check("jm acc_committed 2/3", approx(m["acc_committed"], 2.0 / 3.0))
    # strict: 2 correct of 4 (the Uncertain and the wrong P both miss)
    check("jm strict 0.5", approx(m["strict_acc"], 0.5))
    check("jm auroc present", m["auroc"] is not None)


# ── judge_variant parsing / robustness / leakage ────────────────────────────────
_EV = {"variant_id": "chr17-43093464-A-G", "consequence": "missense_variant",
       "gene": "BRCA1", "gene_lof_intolerant": True, "gnomad_af": 0.0002,
       "gnomad_band": "rare", "alphamissense_score": 0.88, "alphamissense_call": "likely_pathogenic"}


def test_judge_variant():
    # no backend -> honest Uncertain, never a fabricated call
    r = VJ.judge_variant(_EV, None)
    check("no-backend uncertain", r.call == "Uncertain" and r.judge == "none")
    check("no-backend p=0.5", approx(r.pathogenicity, 0.5))

    good = lambda p: '{"call": "Pathogenic", "pathogenicity": 0.91, "rationale": "AM high"}'
    r = VJ.judge_variant(_EV, good)
    check("parses call", r.call == "Pathogenic")
    check("parses prob", approx(r.pathogenicity, 0.91))

    r = VJ.judge_variant(_EV, lambda p: '{"call":"Benign","pathogenicity":1.7}')
    check("clamps high prob", approx(r.pathogenicity, 1.0))
    r = VJ.judge_variant(_EV, lambda p: '{"call":"Benign","pathogenicity":-3}')
    check("clamps low prob", approx(r.pathogenicity, 0.0))
    r = VJ.judge_variant(_EV, lambda p: '{"call":"Benign"}')
    check("missing prob -> 0.5", approx(r.pathogenicity, 0.5))

    r = VJ.judge_variant(_EV, lambda p: "no json here at all")
    check("junk -> uncertain", r.call == "Uncertain")

    def boom(p):
        raise RuntimeError("model down")
    r = VJ.judge_variant(_EV, boom)
    check("exception -> error verdict", r.call == "Uncertain" and r.judge == "error")

    try:
        VJ.judge_variant(_EV, good, mode="nonsense")
        check("bad mode raises", False)
    except ValueError:
        check("bad mode raises", True)


def test_leakage_guard():
    blind = VJ.render_evidence(_EV, allow_gene=False)
    aware = VJ.render_evidence(_EV, allow_gene=True)
    check("gene-blind hides symbol", "BRCA1" not in blind)
    check("gene-aware shows symbol", "BRCA1" in aware)
    check("blind still has LOF flag", "loss-of-function intolerant: true" in blind)
    # the prompt itself, blind, must not carry the gene symbol
    captured = {}

    def cap(p):
        captured["p"] = p
        return '{"call":"Uncertain","pathogenicity":0.5}'
    VJ.judge_variant(_EV, cap, allow_gene=False)
    check("blind prompt omits gene", "BRCA1" not in captured["p"])
    VJ.judge_variant(_EV, cap, allow_gene=True)
    check("aware prompt includes gene", "BRCA1" in captured["p"])
    # abstain mode must strengthen the instruction
    VJ.judge_variant(_EV, cap, mode="abstain")
    check("abstain mode adds rules", "abstention rules" in captured["p"].lower())


def main():
    for t in (test_auroc, test_brier, test_calibration, test_prf1, test_judge_metrics,
              test_judge_variant, test_leakage_guard):
        t()
    total = _ok + _fail
    print(f"variant_judge tests: {_ok}/{total} passed")
    return 1 if _fail else 0


if __name__ == "__main__":
    sys.exit(main())
