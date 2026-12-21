"""Stable, minimal Python API for running OnKoLoop on papers and datasets."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from .orchestrator import OnKoLoopRunner


def run_paper(
    paper: str | Path | Sequence[str | Path],
    *,
    data: Optional[str | Path | Sequence[str | Path]] = None,
    out_dir: str | Path = "outputs/run",
    mode: str = "paper_only",
    workflow: str = "hypothesis",
    internet: Optional[bool] = None,
    config_path: Optional[str | Path] = None,
    config: Optional[Dict[str, Any]] = None,
    model_profile: Optional[str] = None,
) -> Dict[str, str]:
    """Run the OnKoLoop workflow and return paths to generated artifacts.

    Configure models and the agent team with ``config`` or ``config_path``.
    For example, ``model_profile="dry_run"`` runs the deterministic offline
    mock model; it is intended for software checks, not scientific analysis.
    """
    runner = OnKoLoopRunner(
        config_path=str(config_path) if config_path is not None else None,
        model_profile=model_profile,
        config=config,
    )
    return runner.run(
        paper=str(paper) if isinstance(paper, Path) else paper,
        data=str(data) if isinstance(data, Path) else data,
        out_dir=str(out_dir),
        mode=mode,
        workflow=workflow,
        internet=internet,
    )
