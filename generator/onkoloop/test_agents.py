"""Offline tests for the card gate, validated retry, open-data route, evidence grounding and
agent-selection filtering in agents.py. A scripted fake LLM replaces the model."""
from __future__ import annotations

import json
import unittest

from .agents import (CriticAgent, DomainExpertAgent, EvidenceAgent, card_problems,
                     infer_agent_roles, normalize_public_test)
from .config import DEFAULT_CONFIG, deep_update
from .llm import BaseLLM
from .schemas import AgentRole, Hypothesis

GOOD_CARD = {
    "source_claim_ids": ["C1"],
    "statement": "EGFR signalling drives CD8 T-cell exclusion in lung adenocarcinoma.",
    "discriminating_prediction": ("In TCGA-LUAD, EGFR-mutant tumours will show lower CD8A expression than "
                                  "EGFR-wild-type tumours if the competing claim holds."),
    "decisive_test": ("Compare CD8A expression between EGFR-mutant and wild-type TCGA-LUAD tumours, adjusting "
                      "for tumour purity; no difference after adjustment falsifies this card."),
    "scope": "lung adenocarcinoma bulk RNA-seq",
    "mechanism": "EGFR signalling suppresses chemokine production, reducing T-cell infiltration.",
    "public_data_test": {"route": "open_data", "resource": "TCGA / GDC", "cohort_or_accession": "TCGA-LUAD",
                         "variables": "EGFR mutation status, CD8A TPM", "comparison": "mutant vs wild-type"},
}


class Scripted(BaseLLM):
    def __init__(self, replies):
        self.replies = list(replies)
        self.prompts = []

    def generate(self, prompt, system="", model_role="general", json_mode=False):
        self.prompts.append(prompt)
        return self.replies.pop(0) if self.replies else "{}"

    def embed(self, texts):
        return [[0.0] for _ in texts]


class Retriever:
    def __init__(self, n=8):
        self.n = n

    def search(self, query, k=8):
        return [{"source": "paper.pdf", "text": f"chunk {i} " + "word " * 200, "retrieval_score": 0.5}
                for i in range(self.n)]


def cfg():
    c = json.loads(json.dumps(DEFAULT_CONFIG))
    return deep_update(c, {"internet": False, "limits": {"max_hypotheses_per_agent": 1}})


def role():
    return AgentRole(name="Cancer Biologist", domain="cancer biology", perspective="tumour biology")


class CardGateTests(unittest.TestCase):
    def test_good_card_has_no_problems(self):
        self.assertEqual(card_problems(GOOD_CARD), [])

    def test_short_discriminator_is_reported(self):
        bad = dict(GOOD_CARD, discriminating_prediction="EGFR matters")
        self.assertTrue(any("discriminating_prediction" in p for p in card_problems(bad)))

    def test_open_data_needs_resource_and_comparison(self):
        self.assertEqual(normalize_public_test({"route": "open_data"})["route"], "unspecified")
        self.assertEqual(normalize_public_test(GOOD_CARD["public_data_test"])["route"], "open_data")
        self.assertEqual(normalize_public_test("nonsense")["route"], "unspecified")


class ProposeTests(unittest.TestCase):
    def test_retry_carries_specific_reasons_and_succeeds(self):
        vague = dict(GOOD_CARD, discriminating_prediction="EGFR matters")
        llm = Scripted([json.dumps({"hypotheses": [vague]}), json.dumps({"hypotheses": [GOOD_CARD]})])
        out = DomainExpertAgent(role(), llm, cfg()).propose("paper", "", Retriever(), False)
        self.assertEqual(len(out), 1)
        self.assertEqual(len(llm.prompts), 2)
        self.assertIn("rejected", llm.prompts[1])
        self.assertIn("discriminating_prediction", llm.prompts[1])
        self.assertEqual(out[0].public_data_test["route"], "open_data")
        self.assertFalse(any("No open-data" in r for r in out[0].rejection_risks))

    def test_card_without_open_route_is_flagged_not_dropped(self):
        card = {k: v for k, v in GOOD_CARD.items() if k != "public_data_test"}
        out = DomainExpertAgent(role(), Scripted([json.dumps({"hypotheses": [card]})]), cfg()).propose(
            "paper", "", Retriever(), False)
        self.assertEqual(len(out), 1)
        self.assertTrue(any("No open-data" in r for r in out[0].rejection_risks))


class EvidenceTests(unittest.TestCase):
    def hyp(self):
        return Hypothesis(agent="a", domain="d", statement=GOOD_CARD["statement"], alternative="",
                          mechanism=GOOD_CARD["mechanism"], predictions=[], future_directions=[],
                          experiment_plan=[], discriminating_prediction=GOOD_CARD["discriminating_prediction"])

    def test_quote_must_appear_in_snippet(self):
        reply = json.dumps({"items": [
            {"idx": 0, "label": "SUPPORTS", "score": 0.9, "quote": "this phrase is not in the text"},
            {"idx": 1, "label": "CONTRADICTS", "score": 0.8, "quote": "chunk 1"}]})
        h = EvidenceAgent(Scripted([reply]), cfg()).attach(self.hyp(), Retriever(3))
        self.assertEqual(h.evidence[0].label, "NEUTRAL")
        self.assertEqual(h.evidence[1].label, "CONTRADICT")

    def test_prompt_budget_batches_all_records(self):
        c = cfg()
        c["runtime"]["evidence_prompt_chars"] = 1500
        llm = Scripted(["{}"])
        h = EvidenceAgent(llm, c).attach(self.hyp(), Retriever(8))
        self.assertEqual(len(h.evidence), 8)
        self.assertGreater(len(llm.prompts), 1)
        self.assertIn('"idx": 7', llm.prompts[-1])
        self.assertTrue(all(len(p) <= 4000 for p in llm.prompts))


class SelectionTests(unittest.TestCase):
    def test_invented_agents_are_ignored(self):
        c = cfg()
        reply = json.dumps({"agents": [{"name": "Quantum Oncologist"}, {"name": "Genomics Expert"}]})
        roles = infer_agent_roles(c, Scripted([reply]), "paper_only", "paper text", "")
        names = [r.name for r in roles]
        self.assertNotIn("Quantum Oncologist", names)
        self.assertIn("Genomics Expert", names)


class ResourceBlockTests(unittest.TestCase):
    def test_prompt_uses_injected_list_and_hardcodes_nothing(self):
        from .agents import HYPOTHESIS_PROMPT, resources_block
        c = cfg()
        c["open_data_resources"] = ["staged reference: Example normal-tissue atlas"]
        self.assertIn("Example normal-tissue atlas", resources_block(c))
        for name in ("TCGA", "GTEx", "cBioPortal", "ClinVar"):
            self.assertNotIn(name, HYPOTHESIS_PROMPT)

    def test_no_list_gives_generic_instruction(self):
        from .agents import resources_block
        text = resources_block(cfg())
        self.assertIn("No list of available data", text)
        self.assertNotIn("TCGA", text)

    def test_list_reaches_the_model_prompt(self):
        c = cfg()
        c["open_data_resources"] = ["database: example_db — example description"]
        llm = Scripted([json.dumps({"hypotheses": [GOOD_CARD]})])
        DomainExpertAgent(role(), llm, c).propose("paper", "", Retriever(), False)
        self.assertIn("example_db", llm.prompts[0])


class CriticTests(unittest.TestCase):
    def test_weakest_point_is_kept(self):
        h = Hypothesis(agent="a", domain="d", statement="s" * 30, alternative="", mechanism="m" * 30,
                       predictions=[], future_directions=[], experiment_plan=[])
        reply = json.dumps({"weakest_point": "no control", "novelty": 0.5, "feasibility": 0.5, "support": 0.4,
                            "falsifiability": 0.6, "specificity": 0.5, "risk": 0.5, "brief_review": "ok"})
        CriticAgent(Scripted([reply]), cfg()).score(h)
        self.assertIn("no control", h.critic_review)
        self.assertGreater(h.overall_score, 0)


if __name__ == "__main__":
    unittest.main()
