"""Offline contract test for the source-claim ledger and comparison cards."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from .claim_ledger import SourceClaim, _fallback_claims, extract_claims, validate_comparison
from .config import load_config
from .orchestrator import OnKoLoopRunner
from .schemas import AgentRole, Hypothesis
from .agents import DomainExpertAgent


def main() -> int:
    claim = SourceClaim(id="C1", claim="KRAS signalling drives lung tumour growth in the studied model.",
                         excerpt="We find that KRAS signalling drives tumour growth in this model.")
    good = Hypothesis(agent="test", domain="oncology", statement="A parallel stress pathway mediates KRAS dependence.",
                      alternative="KRAS association reflects cell-state composition.", mechanism="Test mechanism.",
                      predictions=[], future_directions=[], experiment_plan=[], source_claim_ids=["C1"],
                      scope="KRAS-mutant lung tumour cells", shared_observation="Both claims explain reduced growth after KRAS inhibition.",
                      null_confounder="Cell-state composition causes the observed association without direct pathway dependence.",
                      discriminating_prediction="Stress-pathway rescue restores growth after KRAS inhibition while composition adjustment does not.",
                      decisive_test="Compare matched KRAS perturbation, stress-pathway rescue, and negative-control cells by growth readout; absent rescue falsifies this claim.")
    assert validate_comparison(good, [claim])["passed"]
    bad = Hypothesis(agent="test", domain="oncology", statement="KRAS drives lung tumour growth in the studied model.",
                     alternative="", mechanism="Test mechanism.", predictions=[], future_directions=[], experiment_plan=[])
    assert not validate_comparison(bad, [claim])["passed"]
    placeholder = Hypothesis(
        agent="test", domain="oncology",
        statement="XYZ controls KRAS dependence in the studied model.",
        alternative="A placeholder pathway explains the observation.", mechanism="Test mechanism.",
        predictions=[], future_directions=[], experiment_plan=[], source_claim_ids=["C1"],
        scope="KRAS-mutant lung tumour cells",
        shared_observation="Both explanations address reduced growth after inhibition.",
        null_confounder="Cell-state composition could generate the observed association.",
        discriminating_prediction="Matched perturbations distinguish direct and indirect effects.",
        decisive_test="Compare matched perturbation and negative-control cells with a growth readout; no difference falsifies it.")
    placeholder_audit = validate_comparison(placeholder, [claim])
    assert placeholder_audit["fatal"] and any("Placeholder" in x for x in placeholder_audit["issues"])
    placeholder.statement = "Transcription factor X controls KRAS dependence in the studied model."
    factor_audit = validate_comparison(placeholder, [claim])
    assert factor_audit["fatal"] and any("transcription factor x" in x.lower()
                                         for x in factor_audit["issues"])

    prospective = Hypothesis(
        agent="test", domain="oncology",
        statement="A parallel stress pathway mediates KRAS dependence.",
        alternative="KRAS association reflects cell state.", mechanism="Test mechanism.",
        predictions=["The perturbation produces a 1.5-fold change."], future_directions=[],
        experiment_plan=[], source_claim_ids=["C1"], scope="KRAS-mutant cells",
        shared_observation="Both explanations address reduced growth after inhibition.",
        null_confounder="Cell-state composition could generate the observed association.",
        discriminating_prediction="Matched perturbations distinguish direct and indirect effects.",
        decisive_test="Compare matched perturbation and negative-control cells with a growth readout; no difference falsifies it.")
    assert any("prospective decision rule" in x
               for x in validate_comparison(prospective, [claim])["issues"])

    class RevisionLLM:
        def generate(self, prompt, system="", model_role="general", json_mode=False):
            return json.dumps({"hypotheses": [{
                "source_claim_ids": ["C1"],
                "source_claim_summary": claim.claim,
                "statement": "A parallel stress pathway mediates KRAS dependence.",
                "alternative": "KRAS association reflects cell-state composition.",
                "mechanism": "Stress signalling may maintain growth after KRAS perturbation.",
                "claim_type": "mechanistic",
                "scope": "KRAS-mutant lung tumour cells under pathway perturbation",
                "shared_observation": "Both explanations account for reduced growth after KRAS inhibition.",
                "null_confounder": "Cell-state composition could produce the observed association without direct pathway dependence.",
                "discriminating_prediction": "Stress-pathway rescue restores growth after KRAS inhibition while composition adjustment does not.",
                "decisive_test": "Compare matched KRAS perturbation, stress-pathway rescue, and negative-control cells by growth readout; absent rescue falsifies this claim.",
                "known_vs_speculative": "The paper reports KRAS-associated growth; stress-pathway mediation is speculative.",
                "predictions": [], "future_directions": [], "experiment_plan": [], "assumptions": [],
                "analysis_contract": {},
            }]})

    failed = Hypothesis(
        agent="test", domain="oncology", statement=good.statement, alternative=good.alternative,
        mechanism=good.mechanism, predictions=[], future_directions=[], experiment_plan=[],
        source_claim_ids=["C1"], scope="population",
        shared_observation=good.shared_observation,
        null_confounder=good.null_confounder,
        discriminating_prediction=good.discriminating_prediction,
        decisive_test=good.decisive_test,
    )
    initial_validation = validate_comparison(failed, [claim])
    assert not initial_validation["passed"]
    reviser = DomainExpertAgent(
        AgentRole(name="test", domain="oncology", perspective="comparison repair"),
        RevisionLLM(), {"runtime": {"save_raw_llm": False}},
    )
    assert reviser.revise_failed_proposal(failed, initial_validation["issues"], "C1")
    assert validate_comparison(failed, [claim])["passed"]

    paper = """Abstract
We found that genetic architectures show more similarities than differences across populations.
The lead loci had heterogeneous allele frequencies across the studied ancestry groups.
Author disclosures
An author received research support and is a coinventor on a patent related to genetic risk prediction.
References
This referenced paper reports a separate association.
"""
    fallback = _fallback_claims(paper, 5)
    assert fallback
    assert all("patent" not in item.claim.lower() for item in fallback)
    assert all("reference" not in item.claim.lower() for item in fallback)
    assert "genetic architectures" in fallback[0].claim.lower()

    class FailedClaimLLM:
        def generate(self, prompt, system="", model_role="general", json_mode=False):
            raise RuntimeError("local model unavailable")

    fallback_cfg = {"runtime": {"save_raw_llm": True}}
    claims = extract_claims(
        "Paper context",
        llm=FailedClaimLLM(),
        cfg=fallback_cfg,
        fallback_text=paper,
    )
    assert claims and claims[0].claim == fallback[0].claim
    assert fallback_cfg["_raw_llm_events"][0]["stage"] == "claim_extraction_fallback"
    assert "local model unavailable" in fallback_cfg["_raw_llm_events"][0]["fallback_reason"]

    class ClaimPromptLLM:
        def __init__(self):
            self.system = ""
            self.prompt = ""

        def generate(self, prompt, system="", model_role="general", json_mode=False):
            self.system = system
            self.prompt = prompt
            return json.dumps({"claims": [{
                "claim": "Genetic architectures are broadly similar across studied populations.",
                "claim_type": "association",
                "scope": "African and European population cohorts",
                "entities": ["genetic architecture"],
                "direction": "similar",
                "status": "finding",
                "excerpt": "Genetic architectures are broadly similar across studied populations.",
                "caveat": "",
            }]})

    claim_prompt_llm = ClaimPromptLLM()
    extracted = extract_claims("Paper context", llm=claim_prompt_llm, cfg={})
    assert extracted[0].scope == "African and European population cohorts"
    assert "oncology" not in claim_prompt_llm.system.lower()
    assert "Do not assume the paper is about cancer" in claim_prompt_llm.prompt

    class MalformedThenValidLLM:
        def __init__(self):
            self.prompts = []

        def generate(self, prompt, system="", model_role="general", json_mode=False):
            self.prompts.append(prompt)
            if len(self.prompts) == 1:
                return "not valid json"
            return json.dumps({"hypotheses": [{
                "source_claim_ids": ["C1"], "source_claim_summary": claim.claim,
                "statement": good.statement, "alternative": good.alternative,
                "mechanism": "Stress signalling may maintain growth after KRAS perturbation.",
                "claim_type": "mechanistic",
                "scope": good.scope, "shared_observation": good.shared_observation,
                "null_confounder": good.null_confounder,
                "discriminating_prediction": good.discriminating_prediction,
                "decisive_test": good.decisive_test, "known_vs_speculative": "Test inference.",
                "predictions": [], "future_directions": [], "experiment_plan": [],
                "assumptions": [], "analysis_contract": {},
            }]})

    malformed_llm = MalformedThenValidLLM()
    repair_agent = DomainExpertAgent(
        AgentRole(name="test", domain="oncology", perspective="comparison repair"),
        malformed_llm, {"retrieval": {"top_k": 1},
                        "limits": {"max_web_results": 0, "max_hypotheses_per_agent": 1},
                        "runtime": {"save_raw_llm": False}},
    )
    repaired_proposals = repair_agent.propose(
        paper_context="The paper reports a test claim.", data_context="",
        retriever=None, internet=False,
        claim_ledger="ASSIGNED SOURCE CLAIM FOR THIS AGENT: C1: " + claim.claim,
    )
    assert len(repaired_proposals) == 1
    assert "discriminating_prediction" in malformed_llm.prompts[1]
    assert "decisive_test" in malformed_llm.prompts[1]
    assert "C1" in malformed_llm.prompts[1]

    with tempfile.TemporaryDirectory(prefix="onkoloop_claim_test_") as td:
        root = Path(td)
        paper = root / "paper.txt"
        paper.write_text("""Abstract
We found treatment changes a cancer-cell readout in the treated sample, while
the control group remained stable across the full observation period.

Discussion
The mechanism may involve a pathway and needs independent validation in a
larger cohort using a separate assay and prespecified analysis plan.
""")
        supplement = root / "supplement.txt"
        supplement.write_text(
            "Supplementary Methods\nThe experimental samples were randomized and the measured readout was collected at baseline.\n")
        cfg = root / "dry.json"
        cfg.write_text(json.dumps({"provider": "mock", "model_profile": "dry_run", "mode": "paper_only",
                                   "agent_selection": {"mode": "fixed"},
                                   "agents": [{"name": "Test", "domain": "oncology", "perspective": "test"}],
                                   "limits": {"max_hypotheses_per_agent": 1}, "pubmed": {"enabled": False}}))
        paths = OnKoLoopRunner(str(cfg)).run(
            paper=str(paper), supplement=str(supplement), data=None,
            out_dir=str(root / "out"), mode="paper_only")
        payload = json.loads(Path(paths["json"]).read_text())
        assert payload["run_meta"]["source_claim_ledger"]
        assert payload["run_meta"]["supplements"] == [str(supplement)]
        assert payload["run_meta"]["input_diagnostics"]["n_supplement_chunks"] > 0
        hyp = payload["hypotheses"][0]
        assert hyp["source_claim_ids"] == ["C1"]
        assert hyp["comparison_validation"]["passed"]
        assert payload["run_meta"]["source_claim_ledger"][0]["source_evidence"][0]["status"] == "located"
        assert Path(paths["claim_ledger"]).exists()
        assert Path(paths["paper_claim_evidence_map"]).exists()
    print("ONKOLOOP_CLAIM_COMPARISON_TEST: passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
