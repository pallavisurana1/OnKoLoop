"""Gold-standard test for the ACMG rule engine — the validation contract for a frozen,
vetted tool (Development_Path.md P3, tier-1).

The combining-rule cases below are transcribed from ACMG/AMP 2015 Table 5 (Richards et al.,
Genet Med 2015), the authoritative source. If `acmg_combine` ever stops matching this table,
this fails loudly — which is exactly what must happen before the tool is trusted (or before
a regenerated/edited version is allowed to certify variants).

Run:
    /opt/anaconda3/bin/python3 -m biomedical_executor.tools.test_acmg
"""

from __future__ import annotations

import os
import sys

# Force deterministic, offline behavior so this gold-standard test never depends on the
# network (annotate_consequence uses the indel heuristic; gnomAD/AlphaMissense use tables).
os.environ.setdefault("BIOEXEC_OFFLINE", "1")

from .biomedical_tools import (  # noqa: E402
    acmg_combine, acmg_classify, annotate_consequence, gene_lof_intolerance, acmg_pipeline,
    score_missense,
)

# ── ACMG/AMP 2015 Table 5 — combining rules (criteria -> expected 5-tier) ────────
TABLE5 = [
    # Pathogenic
    (["PVS1", "PS1"],                         "Pathogenic"),               # 1a: PVS1 + >=1 Strong
    (["PVS1", "PM1", "PM2"],                  "Pathogenic"),               # 1b: PVS1 + >=2 Moderate
    (["PVS1", "PM1", "PP1"],                  "Pathogenic"),               # 1c: PVS1 + 1 Mod + 1 Supp
    (["PVS1", "PP1", "PP2"],                  "Pathogenic"),               # 1d: PVS1 + >=2 Supporting
    (["PS1", "PS2"],                          "Pathogenic"),               # 2 : >=2 Strong
    (["PS1", "PM1", "PM2", "PM3"],            "Pathogenic"),               # 3a: 1 Strong + >=3 Moderate
    (["PS1", "PM1", "PM2", "PP1", "PP2"],     "Pathogenic"),               # 3b: 1 Strong + 2 Mod + >=2 Supp
    (["PS1", "PM1", "PP1", "PP2", "PP3", "PP4"], "Pathogenic"),            # 3c: 1 Strong + 1 Mod + >=4 Supp
    # Likely pathogenic
    (["PVS1", "PM1"],                         "Likely pathogenic"),        # i  : PVS1 + 1 Moderate
    (["PS1", "PM1"],                          "Likely pathogenic"),        # ii : 1 Strong + 1-2 Moderate
    (["PS1", "PM1", "PM2"],                   "Likely pathogenic"),        # ii : 1 Strong + 2 Moderate
    (["PS1", "PP1", "PP2"],                   "Likely pathogenic"),        # iii: 1 Strong + >=2 Supporting
    (["PM1", "PM2", "PM3"],                   "Likely pathogenic"),        # iv : >=3 Moderate
    (["PM1", "PM2", "PP1", "PP2"],            "Likely pathogenic"),        # v  : 2 Moderate + >=2 Supporting
    (["PM1", "PP1", "PP2", "PP3", "PP4"],     "Likely pathogenic"),        # vi : 1 Moderate + >=4 Supporting
    # Benign
    (["BA1"],                                 "Benign"),                   # 1 : stand-alone
    (["BS1", "BS2"],                          "Benign"),                   # 2 : >=2 Strong
    # Likely benign
    (["BS1", "BP1"],                          "Likely benign"),            # i : 1 Strong + 1 Supporting
    (["BP1", "BP2"],                          "Likely benign"),            # ii: >=2 Supporting
    # Uncertain
    ([],                                      "Uncertain significance"),   # no criteria
    (["PVS1"],                                "Uncertain significance"),   # PVS1 alone insufficient (pure table)
    (["PM1"],                                 "Uncertain significance"),   # 1 Moderate alone
    (["PM1", "PM2"],                          "Uncertain significance"),   # 2 Moderate alone
    (["PP1", "PP2"],                          "Uncertain significance"),   # supporting-only pathogenic
    (["PVS1", "PS1", "BA1"],                  "Uncertain significance"),   # contradictory P + B
]

# ── Leakage-free evidence -> classification scenarios (acmg_classify) ─────────────
EVIDENCE = [
    # (kwargs, expected binary, note)
    (dict(consequence="missense_variant", gnomad_af=0.30, alphamissense_score=0.08),
     "Benign", "common (>=5%) missense + low AlphaMissense -> BA1 -> Benign"),
    (dict(consequence="stop_gained", gnomad_af=None, gene_lof_intolerant=True),
     "Pathogenic", "nonsense in LOF-intolerant gene, absent from gnomAD -> PVS1+PM2 -> Likely pathogenic"),
    (dict(consequence="missense_variant", gnomad_af=None, alphamissense_score=0.97),
     "Uncertain", "rare missense + high AlphaMissense only -> PM2+PP3 -> VUS (conservative, correct)"),
    (dict(consequence="missense_variant", gnomad_af=0.02),
     "Uncertain", "1-5% frequency -> BS1 alone is insufficient under ACMG (needs >=2 strong "
     "or 1 strong + 1 supporting) -> correctly Uncertain, not Benign"),
]


# ── annotate_consequence — deterministic offline (indel heuristic + is_lof) ──────
CONSEQUENCE = [
    # (kwargs, expected_consequence, expected_is_lof)
    (dict(variant_id="1-100-ATG-A"),        "frameshift_variant", True),   # 2-bp del (diff 2, not %3)
    (dict(variant_id="1-100-ATGC-A"),       "inframe_deletion", False),    # 3-bp del (diff 3, %3 == 0)
    (dict(variant_id="1-100-A-AT"),         "frameshift_variant", True),   # 1-bp ins (diff 1)
    (dict(variant_id="1-100-A-G"),          "unknown", False),             # SNV unknowable offline
    (dict(variant_id="1-100-A-G", consequence_hint="SO:0001587|stop_gained"), "stop_gained", True),  # hint parses
    (dict(variant_id="1-100-A-G", consequence_hint="missense_variant"), "missense_variant", False),
]

# ── gene_lof_intolerance — curated table (deterministic) ─────────────────────────
GENE_LOF = [
    ("BRCA1", True), ("TP53", True), ("SCN1A", True), ("TTN", False), ("PCSK9", False),
]

# ── score_missense consequence gate (regression: non-missense -> not_applicable, no VEP) ──
SCORE_MISSENSE_GATE = [
    ("stop_gained", "not_applicable"),
    ("intron_variant", "not_applicable"),
    ("synonymous_variant", "not_applicable"),
    ("missense_variant", "score_unavailable"),   # offline + not in table -> unavailable, NOT n/a
]


def _run() -> int:
    failures = 0

    print("== ACMG/AMP 2015 Table 5 (combining rules) ==")
    for crit, expected in TABLE5:
        got = acmg_combine(crit)["classification"]
        ok = got == expected
        failures += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {str(crit):48s} -> {got}"
              + ("" if ok else f"   (expected {expected})"))

    print("\n== Leakage-free evidence -> classification (acmg_classify) ==")
    for kwargs, expected_binary, note in EVIDENCE:
        r = acmg_classify(**kwargs)
        got = r["binary"]
        ok = got == expected_binary
        failures += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {got:11s} = {r['classification']:22s} "
              f"{r['criteria']}   ({note})"
              + ("" if ok else f"   EXPECTED {expected_binary}"))

    print("\n== annotate_consequence (offline indel heuristic + hint) ==")
    for kwargs, exp_cons, exp_lof in CONSEQUENCE:
        r = annotate_consequence(**kwargs)
        ok = r["consequence"] == exp_cons and r["is_lof"] == exp_lof
        failures += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {kwargs.get('variant_id'):16s} "
              f"hint={kwargs.get('consequence_hint','-'):24s} -> {r['consequence']} (lof={r['is_lof']})"
              + ("" if ok else f"   EXPECTED {exp_cons}/{exp_lof}"))

    print("\n== gene_lof_intolerance (curated table) ==")
    for gene, exp in GENE_LOF:
        r = gene_lof_intolerance(gene)
        ok = r["lof_intolerant"] == exp
        failures += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] {gene:8s} -> lof_intolerant={r['lof_intolerant']} ({r['source']})"
              + ("" if ok else f"   EXPECTED {exp}"))

    print("\n== score_missense consequence gate (non-missense -> not_applicable) ==")
    for cons, exp_call in SCORE_MISSENSE_GATE:
        r = score_missense("2-166051934-A-T", "A", "T", consequence=cons)
        ok = r["call"] == exp_call
        failures += not ok
        print(f"  [{'PASS' if ok else 'FAIL'}] consequence={cons:20s} -> {r['call']} ({r['source']})"
              + ("" if ok else f"   EXPECTED {exp_call}"))

    print("\n== acmg_pipeline (end-to-end, offline) ==")
    # PCSK9 common benign SNP (1-55039974-G-T): offline gnomAD AF 0.214 -> BA1 -> Benign
    r = acmg_pipeline("1-55039974-G-T", gene="PCSK9", consequence_hint="missense_variant")
    ok = r["binary"] == "Benign"
    failures += not ok
    print(f"  [{'PASS' if ok else 'FAIL'}] PCSK9 1-55039974-G-T -> {r['binary']} = {r['classification']} "
          f"{r['criteria']}" + ("" if ok else "   EXPECTED Benign"))

    total = (len(TABLE5) + len(EVIDENCE) + len(CONSEQUENCE) + len(GENE_LOF)
             + len(SCORE_MISSENSE_GATE) + 1)
    print(f"\n{total - failures}/{total} passed"
          + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
