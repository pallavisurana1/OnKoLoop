"""Offline manuscript-safety regressions for benchmark collection and cloud usage."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from .llm import LiteLLMLLM

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('cafcw_collector', ROOT / 'generator/scripts/compare_cafcw_models.py')
collector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(collector)

class CafcwRegressionTests(unittest.TestCase):
    def collect(self, root):
        with patch.object(sys, 'argv', ['collector', '--root', str(root), '--out-dir', str(root/'comparison')]):
            return collector.main()

    def test_empty_benchmark_records_all_missing_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertEqual(self.collect(root), 1)
            summary = json.loads((root/'comparison/cafcw_benchmark_summary.json').read_text())
            self.assertEqual(summary['observed_status_records'], 0)
            self.assertEqual(len(summary['missing_or_failed']), 90)
            groups = collector.pd.read_csv(root/'comparison/cafcw_model_summary.csv')
            self.assertEqual(len(groups), 30)
            self.assertTrue((groups.completion_rate == 0).all())

    def test_failed_cell_keeps_missing_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'status').mkdir()
            cell = collector.expected_cells()[0]
            (root/'status/one.json').write_text(json.dumps({**cell, 'run_dir': str(root/'absent'), 'status': 'failed', 'exit_code': 1}))
            self.assertEqual(self.collect(root), 1)
            summary = json.loads((root/'comparison/cafcw_benchmark_summary.json').read_text())
            self.assertEqual(summary['observed_status_records'], 1)
            self.assertEqual(len(summary['missing_or_failed']), 90)

    def test_one_complete_run_keeps_zero_completion_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'status').mkdir()
            run = root/'run'; (run/'generator').mkdir(parents=True)
            (run/'generator/hypotheses.json').write_text(json.dumps({
                'metrics': {'mean_overall_score': 0.5, 'n_hypotheses': 1},
                'run_meta': {'execution_metrics': {'wall_seconds': 1, 'total_reported_tokens': 10}}}))
            cell = collector.expected_cells()[0]
            (root/'status/one.json').write_text(json.dumps({**cell,
                'run_dir': str(run), 'status': 'complete', 'exit_code': 0}))
            self.assertEqual(self.collect(root), 0)
            groups = collector.pd.read_csv(root/'comparison/cafcw_model_summary.csv')
            self.assertEqual(len(groups), 30)
            self.assertEqual((groups.completed_runs == 0).sum(), 29)
            self.assertAlmostEqual(groups.completion_rate.max(), 1/3)
            self.assertTrue((root/'comparison/cafcw_model_benchmark.pdf').is_file())

    def test_duplicate_cell_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'status').mkdir()
            cell = {**collector.expected_cells()[0], 'run_dir': str(root/'run'), 'status': 'failed'}
            for name in ('one', 'two'):
                (root/f'status/{name}.json').write_text(json.dumps(cell))
            with self.assertRaisesRegex(SystemExit, 'Duplicate'):
                self.collect(root)

    def test_missing_run_path_cannot_scan_current_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'status').mkdir()
            (root/'status/one.json').write_text('{}')
            with self.assertRaisesRegex(SystemExit, 'missing run_dir'):
                self.collect(root)

    def test_cloud_records_reported_model_and_usage(self):
        cfg = {'models': {'remote_general': 'openrouter/test/model'}, 'litellm': {'max_tokens': 123, 'timeout': 30}}
        response = SimpleNamespace(model='actual/model', id='call-1', usage=SimpleNamespace(prompt_tokens=10, completion_tokens=4, total_tokens=14), choices=[SimpleNamespace(message=SimpleNamespace(content='hello'))])
        with patch.dict(sys.modules, {'litellm': SimpleNamespace(completion=lambda **kw: response)}):
            self.assertEqual(LiteLLMLLM(cfg).generate('test'), 'hello')
        event = cfg['_llm_usage'][0]
        self.assertEqual(event['resolved_model'], 'actual/model')
        self.assertEqual(event['prompt_tokens'], 10)
        self.assertEqual(event['completion_tokens'], 4)

if __name__ == '__main__':
    unittest.main()
