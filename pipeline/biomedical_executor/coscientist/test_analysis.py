"""Mode I regression: a directional verdict must never come from n=0 metrics.

Real incident (Why_Verdicts_Fail.md mode I): pleiotropic h1 staged no GWAS SNPs or ChIP-seq
peaks, the executor honestly computed n=0 everywhere, and an LLM judge read "0 overlaps,
p=1.0" as evidence the claim is FALSE and returned `refuted`. These tests pin the fix (a
deterministic n>0 guard in `analysis.judge`) against that real case and against the real
TSProm h2 counter-case, where a genuine partial result (n_TCGA_GBM=1431) must NOT be blocked
just because a different half of the metrics is zero.
"""
from .analysis import _has_any_real_datapoint, judge
from .resources import ResourceRequest


def _req(statement="a pleiotropic risk locus regulates two genes via a shared enhancer"):
    return ResourceRequest(hypothesis_id="h1", statement=statement,
                           testable_claim=statement, decided_by="llm")


# ── _has_any_real_datapoint ───────────────────────────────────────────────────────

def test_all_n_fields_zero_is_false():
    metrics = {"n_variants_examined": 0, "n_peak_overlaps": 0, "n_supported_variants": 0,
              "p_value": 1.0, "proportion_overlapping": 0.0}
    assert _has_any_real_datapoint(metrics) is False


def test_one_positive_n_field_is_true():
    metrics = {"n_GTEx_brain": 0, "n_GTEx_testis": 0, "n_TCGA_GBM": 1431, "rho": -0.181}
    assert _has_any_real_datapoint(metrics) is True


def test_no_n_shaped_key_is_none_not_blocked():
    metrics = {"pathogenic_rate": 0.0, "coverage": 0.10}
    assert _has_any_real_datapoint(metrics) is None


def test_bool_values_not_mistaken_for_counts():
    # bool is a subclass of int in Python — must not let a stray `n_found: True` count as data.
    metrics = {"n_found": True}
    assert _has_any_real_datapoint(metrics) is None


def test_plain_n_key_recognized():
    assert _has_any_real_datapoint({"n": 0}) is False
    assert _has_any_real_datapoint({"n": 5}) is True


# ── judge() end-to-end, with a fake LLM standing in for the judge backend ─────────

def test_judge_overrides_fabricated_refuted_on_n0():
    """The real pleiotropic h1 shape: LLM says refuted, all n_* are 0 -> forced uncertain."""
    metrics = {"n_variants_examined": 0, "n_peak_overlaps": 0, "n_supported_variants": 0,
              "p_value": 1.0, "proportion_overlapping": 0.0}

    def fake_llm(prompt):
        return '{"status": "refuted", "rationale": "0 overlaps observed, p=1.0"}'

    out = judge(_req(), metrics, llm_fn=fake_llm)
    assert out["status"] == "uncertain"
    assert out["llm_status"] == "refuted"
    assert out["judge"] == "llm+n_guard"
    assert "OVERRIDDEN" in out["rationale"]


def test_judge_overrides_fabricated_supported_on_n0():
    metrics = {"n_pairs": 0}

    def fake_llm(prompt):
        return '{"status": "supported", "rationale": "trend looks consistent"}'

    out = judge(_req(), metrics, llm_fn=fake_llm)
    assert out["status"] == "uncertain"
    assert out["llm_status"] == "supported"


def test_judge_does_not_block_genuine_partial_result():
    """The real TSProm h2 shape: one real n>0 count alongside zeroed counts must NOT be blocked,
    even when the LLM's own verdict is directional — this is a genuine partial result, not a
    fabrication, and the guard must not suppress real evidence."""
    metrics = {"n_GTEx_brain": 0, "n_GTEx_testis": 0, "n_TCGA_GBM": 1431,
              "rho_ZNF460": -0.181, "p_ZNF460": 4.66e-12}

    def fake_llm(prompt):
        return '{"status": "supported", "rationale": "significant correlation in TCGA-GBM"}'

    out = judge(_req(), metrics, llm_fn=fake_llm)
    assert out["status"] == "supported"
    assert "llm_status" not in out


def test_judge_leaves_uncertain_alone():
    """An honest uncertain from the LLM must pass through unchanged — the guard only fires on
    a directional (supported/refuted) verdict."""
    metrics = {"n_variants_examined": 0}

    def fake_llm(prompt):
        return '{"status": "uncertain", "rationale": "no data reached the analysis"}'

    out = judge(_req(), metrics, llm_fn=fake_llm)
    assert out["status"] == "uncertain"
    assert out["judge"] == "llm"          # not the guard path — nothing to override


def test_judge_no_llm_falls_back_to_deterministic():
    metrics = {"n_variants_examined": 0}
    out = judge(_req(), metrics, llm_fn=None)
    assert out["status"] == "uncertain"
    assert out["judge"] == "deterministic"


# ── Task #18: the h4 shape a flat top-level scan missed ────────────────────────────
# Real incident (GPT5TSP3_Run_Findings.md): a multi-criterion aggregation step marked
# criterion_a "available: True" from the file existing, not from n_analyzed>0 -- the real
# n_analyzed=0 signal (from an earlier step) never reached these top-level metrics at all, only
# an unrelated positive meta-count (n_available_criteria) did. This is the exact metrics shape
# that produced a real, confirmed-spurious `refuted`.
_H4_METRICS = {
    "genes_requested": ["MYC"], "genes_resolved": {"MYC": "ENSG00000136997"},
    "genes_rejected": ["HES6"],
    "files_present": {"motif_enrichment.json": True, "accessibility_stats.json": True,
                      "expression_pathway_stats.json": True},
    "criterion_a_motif_enrichment": {"fisher_p": 1.0, "adjusted_or": 0.0,
                                     "support": False, "available": True},
    "criterion_b_accessibility": {"wilcoxon_p": None, "support": None, "available": False},
    "criterion_c_expression_pathways": {"wilcoxon_p": None, "support": None, "available": False},
    "n_available_criteria": 1,          # a meta-count -- NOT a real sample size
    "n_criteria_true": 0,
    "overall_supported": False,
}


def test_h4_shape_is_recognized_as_no_real_data():
    assert _has_any_real_datapoint(_H4_METRICS) is False


def test_judge_overrides_the_real_h4_refuted():
    def fake_llm(prompt):
        return ('{"status": "refuted", "rationale": "Motif co-occurrence enrichment was not '
               'supported (Fisher p=1.0; adjusted OR=0.0)"}')

    out = judge(_req(), _H4_METRICS, llm_fn=fake_llm)
    assert out["status"] == "uncertain"
    assert out["llm_status"] == "refuted"
    assert out["judge"] == "llm+n_guard"


def test_a_claim_backed_by_its_own_n_is_trusted():
    """The counterpart to the h4 case: a criterion whose available:True IS backed by a
    positive n_analyzed sibling in the same object must NOT be blocked, even though an
    unrelated top-level meta-count is also present."""
    metrics = {
        "criterion_a": {"available": True, "n_analyzed": 214, "p": 0.002, "or": 3.1},
        "criterion_b": {"available": False, "support": None},
        "n_available_criteria": 1,
    }
    assert _has_any_real_datapoint(metrics) is True

    def fake_llm(prompt):
        return '{"status": "supported", "rationale": "criterion A significant, n=214"}'

    out = judge(_req(), metrics, llm_fn=fake_llm)
    assert out["status"] == "supported"
    assert "llm_status" not in out


def test_one_backed_claim_among_several_unbacked_is_still_trusted():
    """If AT LEAST ONE claim in the tree has real backing, the guard must not block on the
    others being unbacked -- partial real evidence, same principle as mode A'."""
    metrics = {
        "criterion_a": {"available": True, "support": False},          # unbacked
        "criterion_b": {"available": True, "n_analyzed": 50, "p": 0.01},  # backed
    }
    assert _has_any_real_datapoint(metrics) is True


def test_no_claims_and_no_n_fields_anywhere_is_none():
    """Neither heuristic tier applies -- must fail open, not guess."""
    metrics = {"pathogenic_rate": 0.0, "coverage": 0.10, "nested": {"foo": "bar"}}
    assert _has_any_real_datapoint(metrics) is None


def test_nested_n_field_now_found_recursively():
    """A genuine positive count nested (but NOT inside a claim-shaped dict) is now found --
    the flat-scan tier is recursive, unlike the original top-level-only version."""
    metrics = {"sources": {"gtex": {"n_found": 7, "mean_tau": 0.4}}}
    assert _has_any_real_datapoint(metrics) is True


if __name__ == "__main__":
    import sys
    failures = 0
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        try:
            t()
            print(f"  ok    {t.__name__}")
        except AssertionError as e:
            failures += 1
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    sys.exit(1 if failures else 0)
