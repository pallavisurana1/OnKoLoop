import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("run_study", Path(__file__).parents[1] / "run_study.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class StudyRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.draft = {"title": "Test study", "mode": "paper_data", "paper": "paper.md", "data": "data.csv", "question": "What explains the signal?", "internet": False}
        self.path = self.root / "study.onkoloop.json"

    def write(self, payload):
        self.path.write_text(json.dumps(payload))

    def test_preserves_question_and_network_choice_without_shell_interpolation(self):
        self.draft["paper"] = "$(touch unexpected).md"
        self.write({"format": "onkoloop-study", "version": 1, "draft": self.draft})
        args = runner.run_arguments(runner.read_brief(self.path), self.root / "output")
        self.assertEqual(args["paper"], "$(touch unexpected).md")
        self.assertEqual(json.loads(args["context_note"])["research_question"], self.draft["question"])
        self.assertFalse(args["internet"])
        self.assertEqual(args["workflow"], "hypothesis")

    def test_each_entry_mode_uses_only_its_inputs(self):
        self.draft["mode"] = "paper_only"
        self.assertIsNone(runner.run_arguments(self.draft, self.root)["data"])
        self.draft["mode"] = "data_only"
        self.assertIsNone(runner.run_arguments(self.draft, self.root)["paper"])

    def test_rejects_wrong_format_and_invalid_configuration(self):
        for payload in [None, [], {}, {"format": "onkoloop-study", "version": 2, "draft": self.draft}, {"format": "onkoloop-study", "version": True, "draft": self.draft}, {"format": "onkoloop-study", "version": 1, "draft": {**self.draft, "internet": "false"}}, {"format": "onkoloop-study", "version": 1, "draft": {**self.draft, "mode": "data_only", "question": ""}}]:
            self.write(payload)
            with self.assertRaises(ValueError):
                runner.read_brief(self.path)

    def test_plan_checks_inputs_without_loading_generator(self):
        paper = self.root / "paper.md"
        paper.write_text("An example observation")
        self.draft.update(mode="paper_only", paper=str(paper))
        self.write({"format": "onkoloop-study", "version": 1, "draft": self.draft})
        out = self.root / "run"
        self.assertEqual(runner.main([str(self.path), "--out-dir", str(out), "--print-plan"]), 0)
        self.assertFalse(out.exists())
        out.mkdir()
        with self.assertRaises(SystemExit) as error:
            runner.main([str(self.path), "--out-dir", str(out), "--print-plan"])
        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
