"""Contract for the combined 'Biology Hypothesis Loop Report' (onko_report): the generator's
native format (P. Surana's) with our executor results woven into each tested hypothesis.

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.coscientist.test_onko_report
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

from . import onko_report as H


def _gen_json():
    return {
        "run_meta": {"created_at": "2026-07-24", "mode": "paper_only", "provider": "ollama",
                     "model_profile": "local_nvidia_nemotron", "internet": False,
                     "papers": ["PanCanSurana.pdf"],
                     "source_claim_ledger": [{
                         "id": "C1", "claim_type": "association", "status": "finding",
                         "claim": "ERBB2-dECD is associated with survival.",
                         "scope": "glioblastoma cohort",
                         "excerpt": "ERBB2-dECD was associated with survival in the study cohort.",
                         "caveat": "Observational association."}],
                     "evidence_graph": {
                         "nodes": [
                             {"id": "claim:C1", "type": "source_claim", "label": "ERBB2-dECD association",
                              "excerpt": "ERBB2-dECD was associated with survival."},
                             {"id": "hypothesis:H1", "type": "comparison_card", "label": "ERBB2-dECD predicts survival"},
                             {"id": "passage:H1:0", "type": "paper_passage", "label": "PanCanSurana.pdf",
                              "text": "ERBB2-dECD was associated with survival.", "evidence_label": "SUPPORT",
                              "rationale": "The passage directly reports the survival association."}],
                         "edges": [
                             {"source": "claim:C1", "target": "hypothesis:H1", "relation": "frames_alternative"},
                             {"source": "passage:H1:0", "target": "hypothesis:H1", "relation": "support"}]},
                     "input_diagnostics": {"paper_characters": {"PanCanSurana.pdf": 53508},
                                           "n_retrieval_chunks": 28},
                     "agents": [{"name": "Cancer Biologist"}, {"name": "Molecular Biologist"}]},
        "metrics": {"n_hypotheses": 2, "mean_overall_score": 0.6,
                    "evidence_label_counts": {"NEUTRAL": 30, "SUPPORT": 5}},
        "hypotheses": [
            {"id": "0305edcd-6715-4f83", "statement": "ERBB2-dECD predicts survival",
             "agent": "Cancer Biologist", "domain": "cancer biology", "overall_score": 0.6,
             "source_claim_ids": ["C1"], "source_claim_summary": "ERBB2-dECD survival association",
             "alternative": "passenger", "mechanism": "SRC/FAK", "predictions": ["P1", "P2"],
             "future_directions": ["F1"], "experiment_plan": ["E1"], "rejection_risks": ["R1"],
             "critic_review": "well-supported",
             "evidence": [{"label": "NEUTRAL", "source": "PanCanSurana.pdf", "text": "ctx",
                           "source_kind": "paper", "rationale": "The passage gives background but no outcome."},
                          {"label": "SUPPORT", "source": "PanCanSurana.pdf", "text": "yes",
                           "source_kind": "paper", "rationale": "The passage reports the survival result."}]},
            {"id": "bbbb1111-2222", "statement": "an untested hypothesis", "agent": "X",
             "domain": "y", "overall_score": 0.5, "alternative": "", "mechanism": "",
             "predictions": [], "future_directions": [], "experiment_plan": [],
             "rejection_risks": [], "critic_review": "", "evidence": []}]}


def _results():
    return [{"id": "0305edcd", "statement": "ERBB2-dECD predicts survival", "status": "uncertain",
             "judge": "llm", "agrees_with_rule": True, "rationale": "n=0, null effects",
             "execution_trace": {"analysis_attempted": True, "metrics_emitted": True,
                                 "verdict_completed": True},
             "metrics": {"n": 0, "hr": None}, "produced_by": "generated code",
             "unmet": ["TCGA isoform TPM"],
             "corroboration": {"status": "supported", "independence_note": "excluded 1 same-source",
                               "query": "ERBB2 glioblastoma",
                               "supporting": [{"citation": "Smith 2023 (PMID 39000001)",
                                               "evidence": "higher in GBM",
                                               "url": "https://doi.org/x"}],
                               "refuting": [],
                               "records_assessed": [
                                   {"citation": "Smith 2023 (PMID 39000001)",
                                    "title": "ERBB2 in glioblastoma", "pmid": "39000001",
                                    "url": "https://doi.org/x", "relation": "supports",
                                    "evidence": "higher in GBM", "confidence": "high"},
                                   {"citation": "Jones 2022 (PMID 39000002)",
                                    "title": "Other ERBB2 biology", "pmid": "39000002",
                                    "url": "https://doi.org/y", "relation": "neutral",
                                    "evidence": "did not test survival", "confidence": "high"},
                               ]}}]


def _run() -> int:
    failures = 0
    total = 0

    def check(name, cond):
        nonlocal failures, total
        total += 1
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    meta = {"mode": "paper", "backend": "ollama", "git_sha": "abc1234",
            "command": "bioexec --mode paper --paper PanCanSurana.pdf",
            "models": {"requirements": "nemotron-super-120b-dgx", "executor": "nemotron-super-120b-dgx"}}
    print("== combined report · her FORMAT, OUR stats + run-specific validation ==")
    md = H.build_markdown(_gen_json()["run_meta"], _gen_json()["metrics"],
                          _gen_json()["hypotheses"], _results(), meta)
    check("title is her report title (format preserved)", md.startswith("# Biology Hypothesis Loop Report"))
    check("run-metadata is OURS (models per role, git, re-run cmd)",
          "Models (per role)" in md and "abc1234" in md and "Re-run:" in md)
    check("STATISTICS are OURS, not the generator's mean_* scores",
          "## Statistics (this run)" in md and "hypotheses_entered_validation" in md
          and "data_validation_verdicts" in md and "mean_novelty" not in md and "mean_bio_grounding" not in md)
    check("our stats reflect this run (1 entered validation, 1 UNCERTAIN, corroboration supported)",
          "hypotheses_entered_validation | 1" in md and "UNCERTAIN: 1" in md and "supported: 1" in md)
    check("ranked hypotheses keep her rich fields (content, run-specific)",
          "### 1." in md and "**Mechanism:**" in md and "**Evidence balance:**" in md)
    check("evidence balance counted from labels (1 support, 1 neutral)",
          "'support': 1" in md and "'neutral': 1" in md)
    check("EXECUTOR block woven into the tested hypothesis",
          "Executor result (this system)" in md and "Data validation:" in md and "UNCERTAIN" in md)
    check("corroboration axis + real citation shown",
          "corroboration:" in md.lower() and "Smith 2023 (PMID 39000001)" in md
          and "https://doi.org/x" in md)
    check("neutral consulted papers remain visible and tagged in references",
          "References and literature audit trail" in md and "**NEUTRAL**" in md
          and "Jones 2022 (PMID 39000002)" in md)
    check("untested hypothesis marked, no fabricated verdict",
          "not selected for testing" in md)
    check("evidence snippets rendered", "`paper · NEUTRAL`" in md and "`paper · SUPPORT`" in md)
    check("paper evidence graph is rendered",
          "## Paper evidence map" in md and "```mermaid\nflowchart LR" in md
          and "frames_alternative" in md)
    check("evidence notes explain retained passages without chain-of-thought",
          "Evidence note: The passage reports the survival result." in md
          and "private step-by-step reasoning" in md)
    check("validation summary is OURS + run-specific (not static boilerplate)",
          "## Validation summary (this run)" in md and "generated **2**" in md
          and "top **1**" in md and "Data-validation verdicts" in md)
    failed_narrative = H._our_validation_narrative([], [{
        "status": "execution_failed",
        "execution_trace": {"analysis_attempted": True, "metrics_emitted": False,
                            "verdict_completed": False},
    }], meta)
    check("stage counts use explicit execution trace, not failure labels",
          "**1** reached an executor attempt" in failed_narrative
          and "**0** completed an evidence verdict" in failed_narrative)

    print("\n== matching + degradation ==")
    check("result matches on 8-char id prefix",
          H._result_for(_gen_json()["hypotheses"][0], _results()) is not None)
    check("no match for the untested hypothesis",
          H._result_for(_gen_json()["hypotheses"][1], _results()) is None)
    check("missing generator json -> no crash, empty result",
          H.assemble("/nonexistent/xx.json", _results(), "/tmp/x.md") == {"md": None, "pdf": None})

    print("\n== full assemble writes md (+ pdf if reportlab present) ==")
    td = tempfile.mkdtemp()
    gj = os.path.join(td, "hypotheses.json")
    open(gj, "w").write(json.dumps(_gen_json()))
    out = H.assemble(gj, _results(), os.path.join(td, "c.md"), os.path.join(td, "c.pdf"))
    check("markdown written", out.get("md") and os.path.exists(out["md"]))
    # pdf is best-effort (reportlab may be absent in some envs) — only assert it didn't crash
    check("pdf attempted without crashing", "pdf" in out)

    print(f"\n{total - failures}/{total} passed"
          + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
