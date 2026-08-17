"""Thin Open Science Desktop adapter for the canonical co-scientist runner."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from . import run as coscientist


def get_config() -> dict[str, Any]:
    """Return default configuration for the OnKoLoop agent."""
    return {
        "agent_name": "OnKoLoop Cancer Analysis Agent",
        "description": "Local-first agentic cancer hypothesis generation and bioinformatics analysis",
        "modes": ["paper", "paper+data", "data+prompt"],
        "default_profile": "dry_run",
    }


def run(config: dict[str, Any]) -> dict[str, Any]:
    """Validate and dispatch through the same runner used by the main CLI."""
    paper = config.get("paper")
    data = config.get("data")
    prompt = str(config.get("prompt") or "")
    mode = str(config.get("mode") or "paper")
    out_dir = config.get("out_dir", "outputs/onkoloop_run")
    aliases = {"paper_only": "paper", "paper_data": "paper+data", "data_only": "data+prompt"}
    mode = aliases.get(mode, mode)

    try:
        run_dir = coscientist.run(
            mode,
            paper=paper,
            data=data,
            prompt=prompt,
            backend=str(config.get("backend") or "stub"),
            out_dir=str(out_dir),
            top_k=int(config.get("top_k") or 5),
            offline=not bool(config.get("internet", False)),
            model_profile=str(config.get("model_profile") or "dry_run"),
            generator_config=config.get("config"),
        )
    except (coscientist.InvalidRequest, coscientist.PipelineFailed, NotImplementedError) as exc:
        return {"status": "error", "error": str(exc)}

    return {"status": "success", "mode": mode, "run_dir": str(run_dir)}


def run_from_cli(argv: list[str]) -> int:
    """Parse CLI arguments and invoke :func:`run`."""
    import argparse

    parser = argparse.ArgumentParser(description="OnKoLoop agent for Open Science Desktop")
    parser.add_argument("--paper")
    parser.add_argument("--data", action="append", help="Path to an input data file")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--mode", choices=["paper", "paper+data", "data+prompt", "paper_only", "paper_data", "data_only"])
    parser.add_argument("--model-profile", default="dry_run")
    parser.add_argument("--backend", default="stub")
    parser.add_argument("--config", help="Hypothesis generator config")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--internet", action="store_true")

    args = parser.parse_args(argv)

    result = run({
        "paper": args.paper,
        "data": args.data,
        "prompt": args.prompt,
        "mode": args.mode,
        "model_profile": args.model_profile,
        "backend": args.backend,
        "config": args.config,
        "out_dir": args.out_dir,
        "top_k": args.top_k,
        "internet": args.internet,
    })

    if result["status"] == "error":
        print(f"ERROR: {result['error']}")
        return 1

    print(f"Run folder: {Path(result['run_dir'])}")
    return 0


if __name__ == "__main__":
    sys.exit(run_from_cli(sys.argv[1:]))
