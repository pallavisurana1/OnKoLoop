"""Offline tests for the P-Bench loader and evaluator."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from onkoloop.pbench import evaluate_pbench, list_pbench_tasks, load_pbench_task


TASK_ID = "binomial_test/biodsa__sclc_clcgp__task_1"
TASK_PREFIX = f"tasks/{TASK_ID}"
TREE = [
    {"type": "directory", "path": f"tasks/{TASK_ID}"},
    {"type": "directory", "path": "tasks/cox_regression/dfeep__paper_1__task_1"},
]
SPLITS = {TASK_ID: "Easy", "cox_regression/dfeep__paper_1__task_1": "Hard"}
QUESTION = "Is TP53 mutated more frequently than the background rate?"
CSV = "tp53_mutated\n1\n1\n0\n"
ANSWER = {"p_value": 0.01, "decision": "reject"}


class FakeResponse:
    def __init__(self, *, body="", json_value=None):
        self.content = body.encode("utf-8")
        self._json_value = json_value

    def raise_for_status(self):
        return None

    def json(self):
        return self._json_value


def fake_get(url, timeout):
    if "/tree/" in url:
        return FakeResponse(json_value=TREE)
    if url.endswith("/splits.json"):
        return FakeResponse(body=json.dumps(SPLITS))
    if url.endswith("/question.txt"):
        return FakeResponse(body=QUESTION)
    if url.endswith("/dataset.csv"):
        return FakeResponse(body=CSV)
    if url.endswith("/answer_key.json"):
        return FakeResponse(body=json.dumps(ANSWER))
    raise AssertionError(f"Unexpected URL requested by test: {url}")


class PBenchTests(unittest.TestCase):
    def test_listing_filters_without_exposing_labels(self):
        with tempfile.TemporaryDirectory() as cache_dir, patch(
            "onkoloop.pbench.requests.get", side_effect=fake_get
        ):
            refs = list_pbench_tasks(
                source_domains=["biodsa"],
                difficulty="Easy",
                cache_dir=cache_dir,
            )
        self.assertEqual([ref.task_id for ref in refs], [TASK_ID])
        self.assertFalse(hasattr(refs[0], "answer_key"))

    def test_task_loader_exposes_question_and_table_only(self):
        with tempfile.TemporaryDirectory() as cache_dir, patch(
            "onkoloop.pbench.requests.get", side_effect=fake_get
        ):
            task = load_pbench_task(TASK_ID, cache_dir=cache_dir)
        self.assertEqual(task.question, QUESTION)
        self.assertEqual(task.data["tp53_mutated"].sum(), 2)
        self.assertEqual(task.difficulty, "Easy")
        self.assertFalse(hasattr(task, "answer_key"))

    def test_evaluator_scores_predictor_after_it_sees_only_task_inputs(self):
        seen = []

        def predictor(task):
            seen.append(task)
            self.assertFalse(hasattr(task, "answer_key"))
            return {"p_value": 0.02}

        with tempfile.TemporaryDirectory() as cache_dir, patch(
            "onkoloop.pbench.requests.get", side_effect=fake_get
        ):
            result = evaluate_pbench(
                predictor, task_ids=[TASK_ID], cache_dir=cache_dir
            )
        self.assertEqual(len(seen), 1)
        self.assertEqual(result["decision_accuracy"], 1.0)
        self.assertEqual(result["mean_absolute_p_value_error"], 0.01)
        self.assertEqual(result["n_errors"], 0)

    def test_input_guards_reject_path_traversal_and_invalid_alpha(self):
        with self.assertRaises(ValueError):
            load_pbench_task("../answer_key.json")
        with self.assertRaises(ValueError):
            evaluate_pbench(lambda task: {"p_value": 0.2}, task_ids=[TASK_ID], alpha=1)


if __name__ == "__main__":
    unittest.main()
