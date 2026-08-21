"""Offline tests for the deterministic predicted-vs-observed check and its judge wiring."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from .analysis import _deterministic_verdict, judge
from .hypothesis_verdict import (check_directions, check_from_bundle,
                                 extract_expectations, rows_from_bundle)
from .resources import ResourceRequest


def _hyp(**over) -> dict:
    base = {
        "id": "aaaa1111-0000-0000-0000-000000000000",
        "statement": "EGFR drives the tumour phenotype in this cohort.",
        "discriminating_prediction": "EGFR is upregulated in Primary Tumor versus "
                                     "Solid Tissue Normal, while TP53 is downregulated.",
        "predictions": ["KRAS expression is increased in tumour samples."],
        "mechanism": "receptor signalling",
    }
    base.update(over)
    return base


class ExtractionTests(unittest.TestCase):
    def test_per_gene_directions(self):
        exp = extract_expectations(_hyp(), ["EGFR", "TP53", "KRAS"])
        by = {e["gene"]: e["expected"] for e in exp}
        self.assertEqual(by["EGFR"], "up")
        self.assertEqual(by["TP53"], "down")
        self.assertEqual(by["KRAS"], "up")

    def test_conflicting_direction_becomes_none(self):
        h = _hyp(discriminating_prediction="EGFR is upregulated in tumours.",
                 predictions=["EGFR is decreased in tumour samples."])
        exp = extract_expectations(h, ["EGFR"])
        self.assertEqual(exp[0]["expected"], "")
        self.assertIn("conflicting", exp[0]["basis"])

    def test_global_cue_fallback_single_polarity(self):
        h = _hyp(discriminating_prediction="Oncogene expression is increased in tumours.",
                 predictions=[], statement="MYC matters here.", mechanism="")
        exp = extract_expectations(h, ["MYC"])
        self.assertEqual(exp[0]["expected"], "up")
        self.assertEqual(exp[0]["basis"], "global_cue")

    def test_no_cue_no_direction(self):
        h = _hyp(discriminating_prediction="EGFR is associated with outcome; TP53 differs.",
                 predictions=[], statement="", mechanism="")
        exp = extract_expectations(h, ["EGFR"])
        self.assertEqual(exp[0]["expected"], "")


_CONTRAST = ["Primary Tumor", "Solid Tissue Normal"]
_HTEXT = "EGFR is upregulated in primary tumor versus solid tissue normal samples."


class CheckTests(unittest.TestCase):
    def rows(self):
        return [
            {"gene": "ENSG0001", "symbol": "EGFR", "log2fc": 2.1, "padj": 0.001},
            {"gene": "ENSG0002", "symbol": "TP53", "log2fc": -1.4, "padj": 0.010},
            {"gene": "ENSG0003", "symbol": "KRAS", "log2fc": 0.2, "padj": 0.900},
        ]

    def test_supported_and_decisive(self):
        exp = [{"gene": "EGFR", "expected": "up", "basis": "t"},
               {"gene": "TP53", "expected": "down", "basis": "t"}]
        out = check_directions(exp, self.rows(), contrast=_CONTRAST, hypothesis_text=_HTEXT)
        self.assertEqual(out["verdict"], "supported")
        self.assertTrue(out["decisive"])
        self.assertTrue(out["orientation_confirmed"])
        self.assertEqual(out["n_match"], 2)
        self.assertEqual(out["n_contradict"], 0)

    def test_refuted(self):
        exp = [{"gene": "EGFR", "expected": "down", "basis": "t"}]
        out = check_directions(exp, self.rows(), contrast=_CONTRAST, hypothesis_text=_HTEXT)
        self.assertEqual(out["verdict"], "refuted")
        self.assertTrue(out["decisive"])

    def test_global_cue_is_never_decisive(self):
        exp = [{"gene": "EGFR", "expected": "up", "basis": "global_cue"}]
        out = check_directions(exp, self.rows(), contrast=_CONTRAST, hypothesis_text=_HTEXT)
        self.assertEqual(out["verdict"], "supported")
        self.assertFalse(out["decisive"])

    def test_unconfirmed_orientation_is_never_decisive(self):
        exp = [{"gene": "EGFR", "expected": "up", "basis": "t"}]
        # Hypothesis text never names the contrast numerator -> orientation is an assumption.
        out = check_directions(exp, self.rows(), contrast=_CONTRAST,
                               hypothesis_text="EGFR is upregulated in aggressive disease.")
        self.assertEqual(out["verdict"], "supported")
        self.assertFalse(out["decisive"])
        self.assertFalse(out["orientation_confirmed"])
        self.assertIn("orientation NOT confirmed", out["note"])
        # No contrast at all -> same.
        out2 = check_directions(exp, self.rows(), hypothesis_text=_HTEXT)
        self.assertFalse(out2["decisive"])

    def test_orientation_tumour_spelling_equivalence(self):
        exp = [{"gene": "EGFR", "expected": "up", "basis": "t"}]
        out = check_directions(exp, self.rows(), contrast=_CONTRAST,
                               hypothesis_text="EGFR is upregulated in the tumour cohort.")
        self.assertTrue(out["orientation_confirmed"])
        self.assertTrue(out["decisive"])

    def test_mixed(self):
        exp = [{"gene": "EGFR", "expected": "up", "basis": "t"},
               {"gene": "TP53", "expected": "up", "basis": "t"}]
        out = check_directions(exp, self.rows())
        self.assertEqual(out["verdict"], "mixed")
        self.assertFalse(out["decisive"])

    def test_inconclusive_when_nothing_significant(self):
        exp = [{"gene": "KRAS", "expected": "up", "basis": "t"}]
        out = check_directions(exp, self.rows())
        self.assertEqual(out["verdict"], "inconclusive")
        self.assertFalse(out["decisive"])

    def test_untested_when_genes_absent_or_no_direction(self):
        out = check_directions([{"gene": "BRAF", "expected": "up", "basis": "t"}], self.rows())
        self.assertEqual(out["verdict"], "untested")
        out2 = check_directions([{"gene": "EGFR", "expected": "", "basis": ""}], self.rows())
        self.assertEqual(out2["verdict"], "untested")

    def test_not_decisive_with_partial_coverage(self):
        exp = [{"gene": "EGFR", "expected": "up", "basis": "t"},
               {"gene": "BRAF", "expected": "up", "basis": "t"}]  # BRAF not measured
        out = check_directions(exp, self.rows())
        self.assertEqual(out["verdict"], "supported")
        self.assertFalse(out["decisive"])


class BundleTests(unittest.TestCase):
    def test_annotated_table_preferred_and_symbol_matched(self):
        with tempfile.TemporaryDirectory() as temp:
            annotated = Path(temp) / "deseq2_annotated_results.tsv"
            annotated.write_text(
                "gene\tlog2FoldChange\tpadj\tensembl_id\tgene_symbol\n"
                "ENSG0001.5\t2.0\t0.001\tENSG0001\tEGFR\n"
                "ENSG0002.2\t-1.0\t0.020\tENSG0002\tTP53\n")
            bundle = {"outputs": {"annotated DE results": str(annotated)},
                      "manifest": {"contrast": ["Primary Tumor", "Solid Tissue Normal"],
                                   "factor": "sample_type"}}
            req = ResourceRequest(hypothesis_id="h", statement="s", genes=["EGFR", "TP53"])
            out = check_from_bundle(_hyp(), req, bundle)
            self.assertEqual(out["source"], "annotated_table")
            self.assertEqual(out["verdict"], "supported")
            self.assertEqual(out["contrast"], ["Primary Tumor", "Solid Tissue Normal"])

    def test_top_table_fallback(self):
        bundle = {"outputs": {},
                  "top_table": [{"gene": "ENSG0001.5", "log2FoldChange": 2.0, "padj": 0.001}]}
        rows, source = rows_from_bundle(bundle)
        self.assertEqual(source, "top_table")
        self.assertEqual(rows[0]["gene"], "ENSG0001")


class JudgeIntegrationTests(unittest.TestCase):
    def metrics(self, verdict="refuted", decisive=True):
        return {"n": 100,
                "direction_check": {"verdict": verdict, "decisive": decisive,
                                    "n_match": 0 if verdict == "refuted" else 1,
                                    "n_contradict": 1 if verdict == "refuted" else 0,
                                    "n_significant": 1, "n_measured": 1, "n_expected": 1,
                                    "fdr_threshold": 0.05, "note": "test"}}

    def req(self):
        r = ResourceRequest(hypothesis_id="h", statement="EGFR is up in tumour")
        r.testable_claim = "EGFR upregulated in Primary Tumor vs Solid Tissue Normal"
        r.discriminating_prediction = "EGFR up in tumour"
        r.decisive_test = "compare EGFR expression between tumour and matched normal samples"
        return r

    def test_deterministic_uses_direction_check(self):
        v = _deterministic_verdict(self.req(), self.metrics("refuted"))
        self.assertEqual(v["status"], "refuted")
        self.assertEqual(v["judge"], "deterministic_direction")
        self.assertTrue(v.get("applicable"))

    def test_direction_guard_overrides_contradicting_llm(self):
        verdict = judge(self.req(), self.metrics("refuted", decisive=True),
                        llm_fn=lambda p: '{"status": "supported", "rationale": "r", "limits": "l"}')
        self.assertEqual(verdict["status"], "refuted")
        self.assertEqual(verdict["judge"], "llm+direction_guard")
        self.assertEqual(verdict["llm_status"], "supported")

    def test_non_decisive_check_does_not_override(self):
        verdict = judge(self.req(), self.metrics("refuted", decisive=False),
                        llm_fn=lambda p: '{"status": "supported", "rationale": "r", "limits": "l"}')
        self.assertEqual(verdict["status"], "supported")
        self.assertEqual(verdict["judge"], "llm")
        self.assertIs(verdict["agrees_with_rule"], False)

    def test_rule_abstention_reports_none_not_disagreement(self):
        verdict = judge(self.req(), {"n": 5},  # no direction_check, not expression-shaped
                        llm_fn=lambda p: '{"status": "supported", "rationale": "r", "limits": "l"}')
        self.assertIsNone(verdict["agrees_with_rule"])

    def test_judge_prompt_carries_falsification_contract(self):
        seen = {}
        def llm(p):
            seen["prompt"] = p
            return '{"status": "uncertain", "rationale": "r", "limits": "l"}'
        judge(self.req(), self.metrics("mixed", decisive=False), llm_fn=llm)
        self.assertIn("DISCRIMINATING PREDICTION", seen["prompt"])
        self.assertIn("DECISIVE TEST", seen["prompt"])
        self.assertIn("direction_check", seen["prompt"])

    def test_direction_guard_records_llm_disagreement_not_rule_disagreement(self):
        verdict = judge(self.req(), self.metrics("refuted", decisive=True),
                        llm_fn=lambda p: '{"status": "supported", "rationale": "r", "limits": "l"}')
        # The emitted status IS the rule's status — that is agreement, and the model's
        # divergence is a separate, explicit record.
        self.assertIs(verdict["agrees_with_rule"], True)
        self.assertIs(verdict["llm_disagreed"], True)

    def test_direction_check_counters_do_not_defeat_n_guard(self):
        # All real sample-size metrics are 0 (unmet data), but the check's own bookkeeping
        # counters (n_expected etc.) are positive. The n>0 guard must still fire: a
        # directional LLM verdict on zero analysed data is a fabricated verdict.
        metrics = {"n": 0, "n_samples": 0,
                   "direction_check": {"verdict": "untested", "decisive": False,
                                       "n_match": 0, "n_contradict": 0, "n_significant": 0,
                                       "n_measured": 0, "n_expected": 3, "n_directional": 3,
                                       "fdr_threshold": 0.05, "note": "test"}}
        verdict = judge(self.req(), metrics,
                        llm_fn=lambda p: '{"status": "refuted", "rationale": "r", "limits": "l"}')
        self.assertEqual(verdict["status"], "uncertain")
        self.assertEqual(verdict["judge"], "llm+n_guard")


if __name__ == "__main__":
    unittest.main()
