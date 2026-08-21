"""Fast, dependency-free checks for per-run Ralph journal isolation and the outer loop."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import types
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


class RalphOuterLoopTest(unittest.TestCase):
    """The bounded evidence-contract loop in demo_pipeline.run_executor_stage, with the real
    runner replaced by a scripted fake — no academy, no model, no network."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="onkoloop_ralph_loop_"))
        self._saved_rounds = os.environ.get("BIOEXEC_RALPH_ROUNDS")
        os.environ["BIOEXEC_RALPH_ROUNDS"] = "2"
        # run_executor_stage lazily does `from ..loop import runner as _runner`; injecting a
        # fake module here keeps this suite runnable without the academy dependency.
        import biomedical_executor.loop as loop_pkg
        self._saved_runner = sys.modules.get("biomedical_executor.loop.runner")
        self._saved_attr = getattr(loop_pkg, "runner", None)
        self.fake_runner = types.ModuleType("biomedical_executor.loop.runner")
        sys.modules["biomedical_executor.loop.runner"] = self.fake_runner
        loop_pkg.runner = self.fake_runner
        from . import demo_pipeline as dp
        self.dp = dp
        self._saved_derive = dp.derive_executor_task
        dp.derive_executor_task = lambda req, man, brief="": "FAKE TASK"

    def tearDown(self):
        import biomedical_executor.loop as loop_pkg
        if self._saved_rounds is None:
            os.environ.pop("BIOEXEC_RALPH_ROUNDS", None)
        else:
            os.environ["BIOEXEC_RALPH_ROUNDS"] = self._saved_rounds
        if self._saved_runner is None:
            sys.modules.pop("biomedical_executor.loop.runner", None)
        else:
            sys.modules["biomedical_executor.loop.runner"] = self._saved_runner
        if self._saved_attr is None:
            delattr(loop_pkg, "runner")
        else:
            loop_pkg.runner = self._saved_attr
        self.dp.derive_executor_task = self._saved_derive

    def _scripted_runner(self, metrics_per_round):
        """A fake runner.run: writes a log with the scripted METRICS_JSON, records tasks."""
        tasks = []

        async def run(task, *, log_path=None, **kw):
            tasks.append(task)
            log_path = log_path or self.root / f"auto_{len(tasks)}.log"
            payload = metrics_per_round[len(tasks) - 1]
            log_path.parent.mkdir(parents=True, exist_ok=True)
            # Mimic the runner's log shape: metrics only count inside captured stdout,
            # which starts at the "[EXECUTOR] ✓" success banner.
            log_path.write_text(
                f"[EXECUTOR] ✓\nMETRICS_JSON: {json.dumps(payload)}\n[SYNTHESIZER]\n")
            return log_path

        self.fake_runner.run = run
        return tasks

    def _stage(self, log_path):
        man = types.SimpleNamespace(staged_files=lambda: [])
        return self.dp.run_executor_stage(
            req=None, man=man, trace=lambda *a, **k: None, model=None,
            timeout=5.0, max_code_retries=1, inputs=None, log_path=log_path)

    def test_bad_then_good_metrics_recovers_in_round_two(self):
        log = self.root / "exec" / "h0.log"
        tasks = self._scripted_runner([{"note": "no n key"}, {"n": 5}])
        metrics, log_ref, err = self._stage(log)
        self.assertEqual(metrics.get("n"), 5)
        self.assertEqual(err, "")
        journal = json.loads((log.parent / "h0.ralph.json").read_text())
        self.assertEqual(len(journal["rounds"]), 2)
        self.assertTrue(journal["complete"])
        self.assertEqual(journal["stop_reason"], "evidence_contract_satisfied")
        self.assertNotIn("RALPH RECOVERY CONTEXT", tasks[0])
        self.assertIn("RALPH RECOVERY CONTEXT", tasks[1])
        self.assertIn("_ralph2", log_ref)  # round 2 got its own log, round 1's is preserved

    def test_all_rounds_bad_finishes_incomplete(self):
        log = self.root / "exec" / "h1.log"
        self._scripted_runner([{"nope": 1}, {"n": -3}])
        metrics, _, err = self._stage(log)
        self.assertEqual(metrics, {})
        self.assertIn("n", err)
        journal = json.loads((log.parent / "h1.ralph.json").read_text())
        self.assertEqual(len(journal["rounds"]), 2)
        self.assertFalse(journal["complete"])

    def test_log_path_none_autonames_instead_of_crashing(self):
        # Regression: run=None callers passed log_path=None and died in journal_path_for_log.
        auto = self.root / "autonamed" / "run.log"
        self.fake_runner._log_path = lambda: auto
        self._scripted_runner([{"n": 2}])
        metrics, log_ref, err = self._stage(None)
        self.assertEqual(metrics.get("n"), 2)
        self.assertEqual(err, "")
        self.assertTrue((auto.parent / "run.ralph.json").is_file())


if __name__ == "__main__":
    unittest.main()
