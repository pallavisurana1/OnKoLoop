import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import test_agents as fixtures
from .agents import CriticAgent, EvidenceAgent
from .judge import make_judge
from .rescore import rescore
from .schemas import EvidenceItem
from .test_agents import Retriever, Scripted, cfg


class JudgeTests(unittest.TestCase):
    def test_requires_all_six_finite_scores(self):
        good = dict.fromkeys(CriticAgent._SCORE_KEYS, 0.5)
        self.assertTrue(CriticAgent._valid_scores(good))
        for bad in ({"support": 0.5}, dict(good, risk=float("nan")),
                    dict(good, support=True), dict(good, novelty=7)):
            self.assertFalse(CriticAgent._valid_scores(bad))

    def test_model_is_fixed_across_roles(self):
        c = cfg()
        c["judge"] = {"provider": "ollama", "model": "fixed-judge"}
        llm, meta = make_judge(c)
        self.assertEqual({llm._model(r) for r in ("fast", "bio", "reasoning")}, {"fixed-judge"})
        self.assertEqual(meta["model"], "fixed-judge")

    def test_missing_quote_cannot_support(self):
        h = fixtures.EvidenceTests().hyp()
        EvidenceAgent(Scripted([json.dumps({"items": [{"idx": 0, "label": "SUPPORT"}]})]), cfg()).attach(h, Retriever(1))
        self.assertEqual(h.evidence[0].label, "NEUTRAL")

    def test_critic_sees_all_evidence(self):
        h = fixtures.EvidenceTests().hyp()
        h.evidence = [EvidenceItem(source=f"source-{i}", text="text") for i in range(12)]
        self.assertEqual(len(json.loads(CriticAgent._evidence_view(h))), 12)

    def test_rescore_preserves_input_and_blinds_generator(self):
        h = fixtures.EvidenceTests().hyp()
        reply = json.dumps(dict.fromkeys(CriticAgent._SCORE_KEYS, 0.5))
        fake = Scripted([reply, reply])
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "hypotheses.json"
            original = json.dumps({"hypotheses": [h.to_dict(), h.to_dict()], "metrics": {"old": 1}})
            source.write_text(original)
            with patch("onko_loop.rescore.make_judge", return_value=(fake, {"model": "fixed"})):
                outputs = rescore([source], Path(tmp) / "out", cfg())
            result = json.loads(Path(outputs[0]).read_text())
            self.assertEqual(source.read_text(), original)
            self.assertEqual(result["rescore_metrics"]["mean_overall_score"], 0.5)
            self.assertNotIn('"agent"', fake.prompts[0])
            self.assertEqual(result["metrics"], {"old": 1})

    def discover(self, configuration, models):
        from unittest.mock import Mock
        response = Mock()
        response.json.return_value = {'models': models}
        with patch('onko_loop.judge.requests.get', return_value=response) as get:
            llm, meta = make_judge(configuration)
        get.assert_called_once()
        return llm, meta

    def test_auto_chooses_an_installed_alternative_and_keeps_it_fixed(self):
        c = cfg()
        c['models'].update(local_general='llama3.2:3b', local_bio='llama3.2:3b')
        c['judge'] = {'provider': 'ollama', 'model': 'auto'}
        llm, meta = self.discover(c, [{'name': 'llama3.2:3b'}, {'name': 'deepseek-r1:8b'}])
        self.assertEqual(meta['model'], 'deepseek-r1:8b')
        self.assertTrue(meta['distinct_from_generators'])
        self.assertEqual({llm._model(role) for role in ['general', 'bio', 'reasoning', 'fast']}, {'deepseek-r1:8b'})

    def test_auto_ignores_embeddings_and_same_weight_aliases(self):
        c = cfg()
        c['models'].update(local_general='generator:latest', local_bio='generator')
        c['judge'] = {'provider': 'ollama', 'model': 'auto'}
        _, meta = self.discover(c, [
            {'name': 'generator:latest', 'digest': 'same'},
            {'name': 'deepseek-r1:8b', 'digest': 'same'},
            {'name': 'nomic-embed-text:latest', 'capabilities': ['embedding']},
            {'name': 'deepseek-r1:14b', 'digest': 'other'},
        ])
        self.assertEqual(meta['model'], 'deepseek-r1:14b')

    def test_no_separate_model_fails_clearly(self):
        from .llm import LLMError
        c = cfg()
        c['models'].update(local_general='only-model', local_bio='only-model')
        c['judge'] = {'provider': 'ollama', 'model': 'auto'}
        with self.assertRaisesRegex(LLMError, 'No separate Ollama'):
            self.discover(c, [{'name': 'only-model'}])

    def test_explicit_self_judge_is_rejected_unless_deliberately_allowed(self):
        c = cfg()
        c['judge'] = {'provider': 'ollama', 'model': c['models']['local_bio']}
        with self.assertRaisesRegex(ValueError, 'hypothesis-generation model'):
            make_judge(c)
        c['judge']['allow_self_judging'] = True
        _, meta = make_judge(c)
        self.assertFalse(meta['distinct_from_generators'])

    def test_mock_runs_do_not_probe_ollama(self):
        c = cfg()
        c['provider'] = 'mock'
        with patch('onko_loop.judge.requests.get') as get:
            _, meta = make_judge(c)
        get.assert_not_called()
        self.assertEqual(meta['provider'], 'mock')

    def test_explicit_user_model_bypasses_automatic_discovery(self):
        c = cfg()
        with patch.dict('os.environ', {'ONKO_LOOP_JUDGE_MODEL': 'custom-reviewer'}), \
             patch('onko_loop.judge.requests.get') as get:
            _, meta = make_judge(c)
        get.assert_not_called()
        self.assertEqual(meta['model'], 'custom-reviewer')
