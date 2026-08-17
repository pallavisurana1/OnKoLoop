"""Gold-standard test for the frozen expression tools.

Two layers, deliberately:

1. **Pure-function tests** (always run, no data) — Tau behaves as published on synthetic
   vectors, and the classification thresholds do what they say.
2. **Positive/negative controls against the real staged data** (skipped when the data is not
   mirrored) — genes whose tissue behaviour is textbook. `GAPDH`/`ACTB` are housekeeping and
   must come back ubiquitous; `MAGEA1` is the archetypal cancer/testis antigen and must come
   back testis-restricted; `GFAP` is an astrocyte marker and must peak in brain.

Layer 2 is what makes the pipeline's numbers trustworthy. Per
[[feedback-generality-and-gold]] the gold tests the METHOD, not the hypothesis: if the tool
cannot recover known biology on controls, no verdict it produces about a novel claim means
anything. A hypothesis-specific result that we cannot check is not evidence.
"""
from __future__ import annotations

import sys
from pathlib import Path

from . import expression_tools as ET

_STAGE = Path(__file__).resolve().parents[2] / "outputs" / "demo" / "stage" / "data"
_GTEX = _STAGE / "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz"
_HPA = _STAGE / "rna_tissue_consensus.tsv.zip"

_failures = 0
_total = 0


def check(label: str, cond: bool, detail: str = "") -> None:
    global _failures, _total
    _total += 1
    if not cond:
        _failures += 1
        print(f"  FAIL: {label}" + (f"  [{detail}]" if detail else ""))


def _run() -> int:
    # ── layer 1: the metric itself ──────────────────────────────────────────────
    check("tau of a uniform vector is 0", abs(ET.tau_index([5.0] * 10)) < 1e-9)
    check("tau of a single-tissue vector is 1",
          abs(ET.tau_index([0.0] * 9 + [100.0]) - 1.0) < 1e-9)
    check("tau of an all-zero vector is 0 (no divide-by-zero)",
          ET.tau_index([0.0] * 8) == 0.0)
    check("tau is bounded in [0,1] for a skewed vector",
          0.0 <= ET.tau_index([0.1, 0.2, 50.0, 0.0, 3.0]) <= 1.0)
    check("tau of a 1-element vector is 0 (guard)", ET.tau_index([7.0]) == 0.0)
    check("negative values are clamped, not propagated",
          0.0 <= ET.tau_index([-5.0, 10.0, 0.0]) <= 1.0)
    # The log scale is the whole reason housekeeping genes classify correctly (see the
    # docstring). Pin it: same vector, raw scale calls it far more "specific" than log scale.
    _hk = [500.0, 20.0, 40.0, 15.0, 60.0]
    check("log-scale tau is materially lower than raw-scale tau for a wide-range vector",
          ET.tau_index(_hk, log=True) < ET.tau_index(_hk, log=False) - 0.2,
          f"log={ET.tau_index(_hk, log=True):.3f} raw={ET.tau_index(_hk, log=False):.3f}")

    tissues = ["Testis", "Brain - Cortex", "Liver", "Lung"]
    restricted = ET._profile_from_row("X", "unit", tissues, [90.0, 0.1, 0.0, 0.2])
    check("restricted gene classifies as tissue_restricted",
          restricted.classification == "tissue_restricted", f"tau={restricted.tau}")
    check("testis-peaked restricted gene is flagged testis_restricted",
          restricted.testis_restricted is True)
    check("top tissue is reported correctly", restricted.max_tissue == "Testis")
    check("testis rank is 1 for a testis-peaked gene", restricted.testis_rank == 1)

    flat = ET._profile_from_row("Y", "unit", tissues, [30.0, 28.0, 33.0, 31.0])
    check("evenly expressed gene classifies as ubiquitous",
          flat.classification == "ubiquitous", f"tau={flat.tau}")
    check("ubiquitous gene is NOT testis_restricted", flat.testis_restricted is False)
    check("n_expressed counts tissues above the TPM floor", flat.n_expressed == 4)
    check("brain tissue is picked up by name match", flat.brain_max_tissue == "Brain - Cortex")

    missing = ET.GeneProfile(gene="ZZZ", source="unit", found=False)
    check("a not-found gene classifies as not_found", missing.classification == "not_found")
    check("a not-found gene is never testis_restricted", missing.testis_restricted is False)

    conc = ET.concordance(
        {"A": ET._profile_from_row("A", "s1", tissues, [90.0, 0.1, 0.0, 0.2]),
         "B": ET._profile_from_row("B", "s1", tissues, [30.0, 28.0, 33.0, 31.0])},
        {"A": ET._profile_from_row("A", "s2", tissues, [88.0, 0.2, 0.1, 0.1]),
         "B": ET._profile_from_row("B", "s2", tissues, [29.0, 30.0, 31.0, 30.0])})
    check("concordance counts two agreeing genes", conc["n_agree"] == 2)
    check("agreement rate is 1.0 when both sources agree", conc["agreement_rate"] == 1.0)

    # ── layer 2: known biology on the real mirrored data ────────────────────────
    if not _GTEX.exists():
        print(f"\n  (skipped GTEx controls — not mirrored at {_GTEX})")
    else:
        controls = ["GAPDH", "ACTB", "MAGEA1", "GFAP", "ALB"]
        prof = ET.gtex_profiles(str(_GTEX), controls)
        check("GTEx: all control genes found", all(prof[g].found for g in controls),
              str({g: prof[g].found for g in controls}))
        check("GTEx: GAPDH is ubiquitous (housekeeping)",
              prof["GAPDH"].classification == "ubiquitous", f"tau={prof['GAPDH'].tau}")
        check("GTEx: ACTB is ubiquitous (housekeeping)",
              prof["ACTB"].classification == "ubiquitous", f"tau={prof['ACTB'].tau}")
        check("GTEx: MAGEA1 is tissue-restricted (archetypal CTA)",
              prof["MAGEA1"].classification == "tissue_restricted", f"tau={prof['MAGEA1'].tau}")
        check("GTEx: MAGEA1 peaks in testis (CTA definition)",
              "testis" in prof["MAGEA1"].max_tissue.lower(), prof["MAGEA1"].max_tissue)
        check("GTEx: MAGEA1 is flagged testis_restricted",
              prof["MAGEA1"].testis_restricted is True)
        check("GTEx: GFAP peaks in brain (astrocyte marker)",
              "brain" in prof["GFAP"].max_tissue.lower(), prof["GFAP"].max_tissue)
        check("GTEx: ALB peaks in liver (albumin)",
              "liver" in prof["ALB"].max_tissue.lower(), prof["ALB"].max_tissue)
        check("GTEx: housekeeping tau is below CTA tau (ordering holds)",
              prof["GAPDH"].tau < prof["MAGEA1"].tau)
        check("GTEx: a nonsense symbol is reported not-found, not fabricated",
              ET.gtex_profiles(str(_GTEX), ["NOTAREALGENE1"])["NOTAREALGENE1"].found is False)

    if not _HPA.exists():
        print(f"  (skipped HPA controls — not mirrored at {_HPA})")
    else:
        hp = ET.hpa_profiles(str(_HPA), ["GAPDH", "MAGEA1", "GFAP"])
        check("HPA: GAPDH is ubiquitous", hp["GAPDH"].classification == "ubiquitous",
              f"tau={hp['GAPDH'].tau}")
        check("HPA: MAGEA1 is tissue-restricted",
              hp["MAGEA1"].classification == "tissue_restricted", f"tau={hp['MAGEA1'].tau}")
        # GFAP is a glial marker, so its HPA peak is "spinal cord" — CNS, not cerebrum.
        # The control asserts the right biology (CNS), not the tissue label we first guessed.
        _cns = ("brain", "cortex", "spinal", "cerebell", "hypothalamus", "amygdala")
        check("HPA: GFAP peaks in a CNS tissue (glial marker)",
              any(t in hp["GFAP"].max_tissue.lower() for t in _cns), hp["GFAP"].max_tissue)

        if _GTEX.exists():
            gt = ET.gtex_profiles(str(_GTEX), ["GAPDH", "MAGEA1", "GFAP"])
            cc = ET.concordance(gt, hp)
            check("cross-source: the two independent sources agree on all 3 controls",
                  cc["n_agree"] == 3, str(cc["per_gene"]))

    print(f"\n{_total - _failures}/{_total} passed"
          + ("" if not _failures else f"  — {_failures} FAILURE(S)"))
    return 1 if _failures else 0


if __name__ == "__main__":
    sys.exit(_run())
