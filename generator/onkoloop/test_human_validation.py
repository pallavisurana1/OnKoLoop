"""Tests for human rating forms and Bradley-Terry preference fitting."""
from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

from onkoloop.human_validation import (
    HUMAN_RATING_METRICS,
    create_human_review_template,
    fit_bradley_terry,
    summarize_human_ratings,
)


class HumanValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

    def test_template_has_human_metrics_and_one_pair(self):
        paths = create_human_review_template(
            [
                {"id": "H1", "statement": "Hypothesis one"},
                {"id": "H2", "statement": "Hypothesis two"},
            ],
            self.temp_dir.name,
        )
        with Path(paths["ratings_csv"]).open(newline="", encoding="utf-8") as handle:
            ratings = list(csv.DictReader(handle))
        with Path(paths["comparisons_csv"]).open(newline="", encoding="utf-8") as handle:
            comparisons = list(csv.DictReader(handle))
        self.assertEqual(paths["pairwise_rows"], 1)
        self.assertEqual(set(HUMAN_RATING_METRICS) - set(ratings[0]), set())
        self.assertTrue(all(ratings[0][metric] == "" for metric in HUMAN_RATING_METRICS))
        self.assertEqual(
            (comparisons[0]["hypothesis_a_id"], comparisons[0]["hypothesis_b_id"]),
            ("H1", "H2"),
        )

    def test_rating_summary_uses_human_entered_values(self):
        row = {"hypothesis_id": "H1"}
        row.update({metric: "4" for metric in HUMAN_RATING_METRICS})
        result = summarize_human_ratings([row])
        self.assertEqual(result["human_assessment_score"], 4.0)
        self.assertEqual(result["metric_means"]["testability"], 4.0)

    def test_bradley_terry_ranks_human_preference(self):
        comparisons = [
            {"criterion": "overall_priority", "hypothesis_a_id": "H1",
             "hypothesis_b_id": "H2", "winner_id": "H1"},
            {"criterion": "overall_priority", "hypothesis_a_id": "H1",
             "hypothesis_b_id": "H2", "winner_id": "H1"},
            {"criterion": "overall_priority", "hypothesis_a_id": "H2",
             "hypothesis_b_id": "H3", "winner_id": "H2"},
            {"criterion": "overall_priority", "hypothesis_a_id": "H1",
             "hypothesis_b_id": "H3", "winner_id": "H1"},
        ]
        result = fit_bradley_terry(comparisons, criterion="overall_priority")
        self.assertEqual(result["ranking"][0]["hypothesis_id"], "H1")
        self.assertEqual(result["n_comparisons"], 4)
        self.assertGreaterEqual(
            result["equal_strength_likelihood_ratio"]["p_value"], 0
        )
        self.assertLessEqual(
            result["equal_strength_likelihood_ratio"]["p_value"], 1
        )

    def test_bradley_terry_rejects_disconnected_comparison_graph(self):
        comparisons = [
            {"hypothesis_a_id": "H1", "hypothesis_b_id": "H2", "winner_id": "H1"},
            {"hypothesis_a_id": "H3", "hypothesis_b_id": "H4", "winner_id": "H3"},
        ]
        with self.assertRaisesRegex(ValueError, "connected"):
            fit_bradley_terry(comparisons)


if __name__ == "__main__":
    unittest.main()
