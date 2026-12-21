"""Offline contract test for the source-claim ledger and comparison cards."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from .agents import EvidenceAgent
from .claim_ledger import SourceClaim, validate_comparison
from .config import load_config
from .evidence_graph import build as build_evidence_graph
from .orchestrator import OnKoLoopRunner
from .schemas import Hypothesis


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

    class EvidenceLLM:
        def generate(self, *_args, **_kwargs):
            return json.dumps({"items": [
                {"idx": 0, "label": "SUPPORT", "score": 0.6, "rationale": "Paper note."},
                {"idx": 1, "label": "NEUTRAL", "score": 0.4, "rationale": "Data note."},
                {"idx": 2, "label": "CONTRADICT", "score": 0.8, "rationale": "Literature note."},
            ]})

    class EvidenceRetriever:
        def search(self, *_args, **_kwargs):
            return [
                {"id": "paper.txt:0", "source": "paper.txt", "source_kind": "paper",
                 "text": "The paper reports the measured association."},
                {"id": "cohort.csv:0", "source": "cohort.csv", "source_kind": "data",
                 "text": "The cohort data show no association."},
                {"id": "PMID:1", "source": "PMID:1", "url": "https://example.org/1",
                 "text": "An independent study reports a different outcome."},
            ]

    # No network in a unit test; independent literature comes only from the Europe PMC axis.
    EvidenceAgent(EvidenceLLM(), {"pubmed": {"enabled": False}}).attach(good, EvidenceRetriever())
    assert [item.source_kind for item in good.evidence] == ["paper", "data", "literature"]
    assert all(item.axis == "paper_retrieval" for item in good.evidence)
    evidence_graph = build_evidence_graph([claim], [good])
    assert {node["type"] for node in evidence_graph["nodes"]} >= {
        "paper_passage", "data_passage", "independent_literature", "decision_summary"}

    with tempfile.TemporaryDirectory(prefix="onkoloop_claim_test_") as td:
        root = Path(td)
        paper = root / "paper.txt"
        paper.write_text("""Abstract\nWe found treatment changes a cancer-cell readout.\n
Discussion\nThe mechanism may involve a pathway and needs independent validation.\n""")
        cfg = root / "dry.json"
        cfg.write_text(json.dumps({"provider": "mock", "model_profile": "dry_run", "mode": "paper_only",
                                   "agent_selection": {"mode": "fixed"},
                                   "agents": [{"name": "Test", "domain": "oncology", "perspective": "test"}],
                                   "limits": {"max_hypotheses_per_agent": 1}, "pubmed": {"enabled": False}}))
        paths = OnKoLoopRunner(str(cfg)).run(paper=str(paper), data=None, out_dir=str(root / "out"), mode="paper_only")
        payload = json.loads(Path(paths["json"]).read_text())
        assert payload["run_meta"]["source_claim_ledger"]
        hyp = payload["hypotheses"][0]
        assert hyp["source_claim_ids"] == ["C1"]
        assert hyp["comparison_validation"]["passed"]
        assert Path(paths["claim_ledger"]).exists()
        evidence_map = Path(paths["evidence_map"]).read_text()
        assert "```mermaid\nflowchart LR" in evidence_map
        assert "Source claims and text excerpts" in evidence_map
        assert "Retrieved evidence passages" in evidence_map
        assert "Evidence note: dry-run overlap" in evidence_map
        assert "chunk `paper.txt:0`" in evidence_map
        assert "not presented as the cause of the generated hypothesis" in evidence_map
        assert hyp["evidence"][0]["source_kind"] == "paper"
        assert hyp["evidence"][0]["axis"] == "paper_retrieval"
        graph = json.loads(Path(paths["evidence_graph"]).read_text())
        passage = next(node for node in graph["nodes"] if node["type"] == "paper_passage")
        assert passage["rationale"] == "dry-run overlap"
        assert passage["text"]
        assert any(node["type"] == "decision_summary" for node in graph["nodes"])
    print("ONKOLOOP_CLAIM_COMPARISON_TEST: passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
