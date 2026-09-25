#!/usr/bin/env python3
"""Run an exported UI brief through the existing OnKoLoop hypothesis generator.

Run from the repository root in the environment where generator/ is installed.
This adapter does not run the downstream capability executor or start a web API.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

MODES = {"paper_only", "paper_data", "data_only"}
PROFILES = ("local_open_weight", "local_nvidia_nemotron", "api_best_available", "dry_run")


def read_brief(path: Path) -> dict[str, Any]:
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("Study briefs must be smaller than 1 MB.")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("format") != "onkoloop-study" or type(payload.get("version")) is not int or payload["version"] != 1:
        raise ValueError("Expected an OnKoLoop study brief (version 1).")
    draft = payload.get("draft")
    if not isinstance(draft, dict):
        raise ValueError("The study configuration is missing.")
    for key in ("title", "mode", "paper", "data", "question"):
        if not isinstance(draft.get(key), str) or len(draft[key]) > 8000:
            raise ValueError(f"Invalid study field: {key}.")
    if draft["mode"] not in MODES or not isinstance(draft.get("internet"), bool):
        raise ValueError("Invalid entry mode or literature setting.")
    clean = {key: draft[key].strip() for key in ("title", "mode", "paper", "data", "question")}
    clean["internet"] = draft["internet"]
    if len(clean["title"]) > 200 or len(clean["paper"]) > 4096 or len(clean["data"]) > 4096:
        raise ValueError("Study names must be at most 200 characters and paths at most 4096 characters.")
    if not clean["title"]:
        raise ValueError("The study needs a name.")
    if clean["mode"] != "data_only" and not clean["paper"]:
        raise ValueError("This entry mode requires a paper path.")
    if clean["mode"] != "paper_only" and not clean["data"]:
        raise ValueError("This entry mode requires a dataset path.")
    if clean["mode"] == "data_only" and not clean["question"]:
        raise ValueError("Data + question requires a scientific question.")
    return clean


def run_arguments(draft: dict[str, Any], output: Path) -> dict[str, Any]:
    return {
        "paper": draft["paper"] if draft["mode"] != "data_only" else None,
        "data": draft["data"] if draft["mode"] != "paper_only" else None,
        "out_dir": str(output),
        "mode": draft["mode"],
        "internet": draft["internet"],
        "workflow": "hypothesis",
        # The generator already accepts caller-supplied context for every agent.
        # The question is data, never Python or a shell command.
        "context_note": json.dumps({"study_title": draft["title"], "research_question": draft["question"]}, ensure_ascii=False),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("brief", type=Path, help="Exported .onkoloop.json study brief")
    parser.add_argument("--config", type=Path, help="Existing OnKoLoop model configuration")
    parser.add_argument("--model-profile", choices=PROFILES)
    parser.add_argument("--out-dir", type=Path, required=True, help="New directory for this run; existing paths are refused")
    parser.add_argument("--print-plan", action="store_true", help="Validate and print the generator arguments without running anything")
    args = parser.parse_args(argv)
    try:
        draft = read_brief(args.brief)
        if args.config and not args.config.is_file():
            raise ValueError(f"Configuration does not exist: {args.config}")
        kwargs = run_arguments(draft, args.out_dir)
        for key in ("paper", "data"):
            if kwargs[key] and not Path(kwargs[key]).exists():
                raise ValueError(f"Input path does not exist: {kwargs[key]}")
        if args.out_dir.exists():
            raise ValueError("Choose a new --out-dir so an earlier run cannot be overwritten.")
        if args.print_plan:
            print(json.dumps({"config": str(args.config) if args.config else None, "model_profile": args.model_profile, **kwargs}, indent=2))
            return 0
        from onko_loop.orchestrator import OnKoLoopRunner
        runner = OnKoLoopRunner(str(args.config) if args.config else None, model_profile=args.model_profile)
        # Exclusive creation prevents concurrent launches from sharing an output directory.
        args.out_dir.mkdir(parents=True, exist_ok=False)
        (args.out_dir / "study_brief.json").write_text(json.dumps({"format": "onkoloop-study", "version": 1, "draft": draft}, indent=2), encoding="utf-8")
        paths = runner.run(**kwargs)
        print(json.dumps(paths, indent=2))
        return 0
    except (ValueError, OSError) as error:
        parser.error(str(error))
    except ModuleNotFoundError as error:
        parser.error(f"Activate the OnKoLoop environment and install generator/: {error}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
