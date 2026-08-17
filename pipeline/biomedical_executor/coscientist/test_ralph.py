"""Fast, dependency-free checks for per-run Ralph journal isolation."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from .ralph import Journal, journal_path_for_log


class RalphJournalIsolationTest(unittest.TestCase):
    def test_journal_is_beside_executor_log(self):
        root = Path(tempfile.mkdtemp(prefix="onkoloop_ralph_test_"))
        log = root / "paper" / "run_a" / "exec" / "h0.log"
        self.assertEqual(journal_path_for_log(log), log.parent / "h0.ralph.json")

    def test_parallel_runs_do_not_share_journal(self):
        root = Path(tempfile.mkdtemp(prefix="onkoloop_ralph_test_"))
        first = journal_path_for_log(root / "cell_model_a" / "run_a" / "exec" / "h0.log")
        second = journal_path_for_log(root / "cell_model_b" / "run_b" / "exec" / "h0.log")
        self.assertNotEqual(first, second)
        Journal(first, task="same task", model="a", max_rounds=2)
        Journal(second, task="same task", model="b", max_rounds=2)
        self.assertTrue(first.is_file())
        self.assertTrue(second.is_file())

    def test_missing_log_path_is_refused(self):
        with self.assertRaisesRegex(ValueError, "run-local log_path"):
            journal_path_for_log(None)


if __name__ == "__main__":
    unittest.main()
