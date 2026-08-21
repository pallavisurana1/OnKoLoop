"""Offline tests for the closed-loop refinement round and the verdict write-back."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from .refinement import (build_revision, is_refinable, run_refinement,
                         write_back_verdicts)


def _hyp(hid="aaaa1111-0000-0000-0000-000000000000", **over) -> dict:
    base = {
        "id": hid,
        "agent": "oncologist",
        "statement": "EGFR drives the tumour phenotype in this cohort.",
        "alternative": "EGFR is a passenger.",
        "mechanism": "receptor signalling",
        "discriminating_prediction": "EGFR is upregulated in tumour vs normal.",
        "decisive_test": "compare EGFR expression between tumour and matched normal samples",
        "predictions": ["EGFR up in tumour"],
        "overall_score": 0.7,
    }
    base.update(over)
    return base


def _result(hid="aaaa1111-0000-0000-0000-000000000000", status="refuted", check="refuted",
            **over) -> dict:
    base = {
        "id": hid,
        "statement": "EGFR drives the tumour phenotype in this cohort.",
        "status": status,
        "judge": "llm",
        "rationale": "EGFR was significantly DOWN in tumour (log2fc=-1.4, padj=0.01).",
        "direction_check": {"verdict": check, "decisive": True, "n_match": 0,
                            "n_contradict": 1, "n_significant": 1, "n_measured": 1,
                            "n_expected": 1, "source": "annotated_table",
                            "per_gene": [{"gene": "EGFR", "expected": "up",
                                          "observed": "down", "outcome": "contradict",
                                          "log2fc": -1.4, "padj": 0.01}]},
        "analysis_result": {"statistics": {"genes_tested": 100, "fdr_threshold": 0.05,
                                           "fdr_significant": 10,
                                           "top_upregulated": [{"gene": "TP53",
                                                                "log2fc": 2.0,
                                                                "padj": 0.001}],
                                           "top_downregulated": [{"gene": "EGFR",
                                                                  "log2fc": -1.4,
                                                                  "padj": 0.01}]}},
    }
    base.update(over)
    return base


_GOOD_REVISION = json.dumps({
    "action": "revise",
    "statement": "Loss of EGFR signalling, not gain, marks the tumour phenotype in this cohort.",
    "alternative": "EGFR change is a byproduct of tissue composition.",
    "mechanism": "pathway rewiring under selective pressure",
    "discriminating_prediction": "EGFR is downregulated while TP53 is upregulated in tumour.",
    "decisive_test": "compare EGFR and TP53 expression between Primary Tumor and Solid "
                     "Tissue Normal groups in this matrix",
    "predictions": ["EGFR down in tumour", "TP53 up in tumour"],
})


class RefinableTests(unittest.TestCase):
    def test_refuted_is_refinable(self):
        self.assertTrue(is_refinable(_result(status="refuted")))

    def test_supported_is_not(self):
        self.assertFalse(is_refinable(_result(status="supported", check="supported")))

    def test_uncertain_with_engaged_check_is_refinable(self):
        self.assertTrue(is_refinable(_result(status="uncertain", check="mixed")))
        self.assertTrue(is_refinable(_result(status="uncertain", check="inconclusive")))

    def test_uncertain_without_evidence_is_not(self):
        r = _result(status="uncertain")
        r["direction_check"] = {"verdict": "untested"}
        self.assertFalse(is_refinable(r))
        r2 = _result(status="uncertain")
        r2.pop("direction_check")
        self.assertFalse(is_refinable(r2))


class BuildRevisionTests(unittest.TestCase):
    def test_valid_revision(self):
        revised, why = build_revision(_hyp(), _result(), lambda p: _GOOD_REVISION, iteration=1)
        self.assertEqual(why, "revised")
        self.assertIsNotNone(revised)
        self.assertEqual(revised["parent_id"], _hyp()["id"])
        self.assertEqual(revised["iteration"], 1)
        self.assertNotEqual(revised["id"], _hyp()["id"])
        self.assertIn("+refiner", revised["agent"])
        self.assertTrue(revised["scores_inherited_from_parent"])
        self.assertNotEqual(revised["statement"], _hyp()["statement"])

    def test_evidence_reaches_the_prompt(self):
        seen = {}
        def llm(p):
            seen["prompt"] = p
            return _GOOD_REVISION
        build_revision(_hyp(), _result(), llm, iteration=1)
        self.assertIn("contradict", seen["prompt"])          # direction check went in
        self.assertIn("fdr_significant=10", seen["prompt"])  # DE summary went in
        self.assertIn("refuted", seen["prompt"])             # verdict went in

    def test_drop_action(self):
        reply = '{"action": "drop", "reason": "decisively refuted"}'
        revised, why = build_revision(_hyp(), _result(), lambda p: reply, iteration=1)
        self.assertIsNone(revised)
        self.assertIn("dropped", why)

    def test_unchanged_statement_rejected(self):
        obj = json.loads(_GOOD_REVISION)
        obj["statement"] = _hyp()["statement"]
        revised, why = build_revision(_hyp(), _result(), lambda p: json.dumps(obj), iteration=1)
        self.assertIsNone(revised)

    def test_missing_falsification_contract_rejected(self):
        obj = json.loads(_GOOD_REVISION)
        obj["decisive_test"] = "check it"      # < 10 words
        revised, why = build_revision(_hyp(), _result(), lambda p: json.dumps(obj), iteration=1)
        self.assertIsNone(revised)
        obj2 = json.loads(_GOOD_REVISION)
        obj2["discriminating_prediction"] = ""
        revised2, _ = build_revision(_hyp(), _result(), lambda p: json.dumps(obj2), iteration=1)
        self.assertIsNone(revised2)

    def test_unparseable_reply(self):
        revised, why = build_revision(_hyp(), _result(), lambda p: "not json", iteration=1)
        self.assertIsNone(revised)


class RunRefinementTests(unittest.TestCase):
    def test_disabled_by_default(self):
        out = run_refinement([_hyp()], [_result()], llm_fn=lambda p: _GOOD_REVISION,
                             process_fn=lambda h, i, t: self.fail("must not execute"),
                             trace=lambda m: None, rounds=0)
        self.assertEqual(len(out), 1)

    def test_production_shape_truncated_result_ids_still_match(self):
        # process_one writes result["id"] = hyp["id"][:8] while the generator carries full
        # UUIDs. The loop must be prefix-tolerant or it silently refines nothing — this is
        # the exact shape the real pipeline produces.
        truncated = _result()
        truncated["id"] = _hyp()["id"][:8]
        executed = []
        def process_fn(h, i, t):
            executed.append(h)
            return {"id": h["id"][:8], "statement": h["statement"], "status": "supported"}
        out = run_refinement([_hyp()], [truncated], llm_fn=lambda p: _GOOD_REVISION,
                             process_fn=process_fn, trace=lambda m: None,
                             rounds=1, max_per_round=3)
        self.assertEqual(len(executed), 1, "truncated result id failed to match its hypothesis")
        self.assertEqual(executed[0]["parent_id"], _hyp()["id"])
        self.assertEqual(len(out), 2)

    def test_one_round_refines_and_reexecutes(self):
        executed = []
        def process_fn(h, i, t):
            executed.append(h)
            return {"id": h["id"], "statement": h["statement"], "status": "supported",
                    "judge": "llm", "rationale": "revision matched the data"}
        out = run_refinement([_hyp()], [_result()], llm_fn=lambda p: _GOOD_REVISION,
                             process_fn=process_fn, trace=lambda m: None,
                             rounds=1, max_per_round=3)
        self.assertEqual(len(executed), 1)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[1]["refined_from"], _hyp()["id"])
        self.assertEqual(out[1]["iteration"], 1)
        self.assertEqual(executed[0]["parent_id"], _hyp()["id"])

    def test_supported_results_left_alone(self):
        out = run_refinement([_hyp()], [_result(status="supported", check="supported")],
                             llm_fn=lambda p: _GOOD_REVISION,
                             process_fn=lambda h, i, t: self.fail("must not execute"),
                             trace=lambda m: None, rounds=2)
        self.assertEqual(len(out), 1)

    def test_cap_per_round(self):
        hyps = [_hyp(hid=f"h{i}-0000") for i in range(5)]
        results = [_result(hid=f"h{i}-0000") for i in range(5)]
        executed = []
        def process_fn(h, i, t):
            executed.append(h)
            return {"id": h["id"], "status": "supported", "statement": h["statement"]}
        run_refinement(hyps, results, llm_fn=lambda p: _GOOD_REVISION,
                       process_fn=process_fn, trace=lambda m: None,
                       rounds=1, max_per_round=2)
        self.assertEqual(len(executed), 2)

    def test_second_round_stops_when_revision_supported(self):
        calls = []
        def process_fn(h, i, t):
            calls.append(h)
            return {"id": h["id"], "status": "supported", "statement": h["statement"]}
        out = run_refinement([_hyp()], [_result()], llm_fn=lambda p: _GOOD_REVISION,
                             process_fn=process_fn, trace=lambda m: None,
                             rounds=3, max_per_round=3)
        self.assertEqual(len(calls), 1)   # round 2 frontier had nothing refinable
        self.assertEqual(len(out), 2)


class WriteBackTests(unittest.TestCase):
    def test_verdicts_joined_and_persisted(self):
        with tempfile.TemporaryDirectory() as temp:
            gen = Path(temp) / "hypotheses.json"
            gen.write_text(json.dumps({"hypotheses": [_hyp(), _hyp(hid="bbbb2222-0000")]}))
            refined = {"id": "cccc3333-0000", "refined_from": _hyp()["id"], "iteration": 1,
                       "statement": "revised", "status": "supported", "judge": "llm",
                       "rationale": "ok"}
            out = write_back_verdicts(gen, [_result(), refined])
            self.assertIsNotNone(out)
            payload = json.loads(out.read_text())
            self.assertEqual(payload["n_hypotheses"], 2)
            self.assertEqual(payload["n_tested"], 1)
            tested = {h["id"]: h for h in payload["hypotheses"]}
            self.assertEqual(tested[_hyp()["id"]]["verdict"], "refuted")
            self.assertTrue(tested[_hyp()["id"]]["tested"])
            self.assertFalse(tested["bbbb2222-0000"]["tested"])
            self.assertEqual(len(payload["refined_results"]), 1)
            self.assertEqual(payload["refined_results"][0]["refined_from"], _hyp()["id"])
            # the immutable artifact was not touched
            self.assertNotIn("verdict", json.loads(gen.read_text())["hypotheses"][0])

    def test_prefix_id_matching(self):
        with tempfile.TemporaryDirectory() as temp:
            gen = Path(temp) / "hypotheses.json"
            gen.write_text(json.dumps({"hypotheses": [_hyp()]}))
            r = _result()
            r["id"] = _hyp()["id"][:8]     # truncated id, as some artifacts carry
            out = write_back_verdicts(gen, [r])
            payload = json.loads(out.read_text())
            self.assertEqual(payload["n_tested"], 1)

    def test_missing_file_is_none(self):
        self.assertIsNone(write_back_verdicts("/nonexistent/h.json", []))


if __name__ == "__main__":
    unittest.main()
