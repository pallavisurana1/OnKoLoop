from __future__ import annotations

import json
import tempfile
from pathlib import Path

from .orchestrator import OnKoLoopRunner
from .paper_analysis import analysis_claims, load_paper_analysis


def _payload() -> dict:
    return {
        "paper": {"title": "Paper one", "page_count": 4},
        "claims": [{
            "id": "C1",
            "claim": "Pathway A is associated with growth in the studied model.",
            "claim_type": "association",
            "status": "finding",
            "scope": "lung cancer model",
            "entities": ["Pathway A"],
            "excerpt": "Pathway A is associated with growth.",
            "source_pages": [2],
            "source_section": "results",
        }],
        "hypotheses": [{
            "id": "H1",
            "statement": "A stress response may mediate the association.",
        }],
        "model": {"model": "qwen3:32b"},
    }


def _prefixed_payload() -> dict:
    payload = _payload()
    payload["claims"][0]["id"] = "P2-C1"
    return payload


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="onkoloop_analysis_") as directory:
        root = Path(directory)
        analysis_path = root / "paper_analysis.json"
        analysis_path.write_text(json.dumps(_payload()))
        loaded = load_paper_analysis(str(analysis_path))
        claims = analysis_claims(loaded)
        assert claims[0].id == "P1-C1"
        assert claims[0].source_pages == [2]
        prefixed = load_paper_analysis(str(analysis_path), paper_index=2)
        prefixed["claims"] = _prefixed_payload()["claims"]
        assert analysis_claims(prefixed)[0].id == "P2-C1"
        config = root / "config.json"
        config.write_text(json.dumps({
            "provider": "mock",
            "model_profile": "dry_run",
            "mode": "paper_only",
            "agent_selection": {"mode": "fixed"},
            "agents": [{"name": "Test", "domain": "biology", "perspective": "test"}],
            "limits": {"max_hypotheses_per_agent": 1},
            "pubmed": {"enabled": False},
        }))
        paths = OnKoLoopRunner(str(config)).run(
            paper=None,
            data=None,
            paper_analysis=str(analysis_path),
            out_dir=str(root / "out"),
            mode="paper_only",
        )
        output = json.loads(Path(paths["json"]).read_text())
        assert output["run_meta"]["paper_analysis_inputs"][0]["n_claims"] == 1
        assert output["run_meta"]["source_claim_ledger"][0]["id"] == "P1-C1"
    print("ONKOLOOP_PAPER_ANALYSIS_TEST: passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
