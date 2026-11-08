from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import apply_model_profile, load_config
from .loaders import read_paper
from .paper_extractor import extract_paper
from .llm import make_llm
from .orchestrator import OnKoLoopRunner

MODEL_PROFILES = ["local_open_weight", "local_nvidia_nemotron", "api_best_available", "dry_run"]


def cmd_preflight(args) -> int:
    cfg = load_config(args.config)
    if args.model_profile:
        apply_model_profile(cfg, args.model_profile)
    print(json.dumps({"config": cfg, "provider": cfg.get("provider")}, indent=2))
    if args.check_model:
        llm = make_llm(cfg)
        print(llm.generate("Reply with the word OK.", model_role="fast")[:200])
    return 0


def cmd_run(args) -> int:
    runner = OnKoLoopRunner(args.config, model_profile=args.model_profile)
    paths = runner.run(
        paper=args.paper,
        data=args.data,
        out_dir=args.out_dir,
        mode=args.mode,
        internet=args.internet,
        workflow=args.workflow,
        paper_analysis=args.paper_analysis,
    )
    print(json.dumps(paths, indent=2))
    return 0


def cmd_inspect_paper(args) -> int:
    text = read_paper(args.paper)
    preview = text[: args.preview_chars]
    print(json.dumps({
        "paper": args.paper,
        "characters": len(text),
        "words": len(text.split()),
        "preview": preview,
    }, indent=2))
    return 0


def cmd_extract_paper(args) -> int:
    document = extract_paper(args.paper)
    payload = document.to_dict()
    if args.with_claims:
        cfg = load_config(args.config)
        if args.model_profile:
            apply_model_profile(cfg, args.model_profile)
        from .claim_ledger import extract_claims
        claims = extract_claims(
            document.model_context(max_chars=args.context_chars),
            llm=make_llm(cfg),
            cfg={**cfg, "claim_ledger": {**cfg.get("claim_ledger", {}),
                                        "max_claims": args.max_claims}},
        )
        payload["claims"] = [claim.to_dict() for claim in claims]
    rendered = json.dumps(payload, indent=2)
    if args.out:
        Path(args.out).write_text(rendered + "\n")
        print(json.dumps({"output": args.out, "pages": len(document.pages),
                          "sections": len(document.sections),
                          "claims": len(payload.get("claims", []))}, indent=2))
    else:
        print(rendered)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="OnKoLoop paper-grounded hypothesis generator")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("preflight")
    pr.add_argument("--config")
    pr.add_argument("--model-profile", choices=MODEL_PROFILES)
    pr.add_argument("--check-model", action="store_true")
    pr.set_defaults(func=cmd_preflight)

    run = sub.add_parser("run")
    run.add_argument("--paper", action="append", help="PDF/TXT/MD paper or directory. Repeat for a corpus.")
    run.add_argument("--paper-analysis", action="append",
                     help="Pre-extracted paper_analysis JSON. Repeat once for paired-paper runs.")
    run.add_argument("--data", action="append", help="CSV/TSV/JSON/TXT data file or directory. Repeat for multiple datasets.")
    run.add_argument("--mode", choices=["paper_only", "data_only", "paper_data"], default=None)
    run.add_argument("--workflow", choices=["hypothesis", "reproduce", "full"], default="hypothesis")
    run.add_argument("--internet", action="store_true", help="Enable public literature and related-paper APIs (default)")
    run.add_argument("--no-internet", dest="internet", action="store_false", help="Disable all generator public API lookups")
    run.set_defaults(internet=None)
    run.add_argument("--model-profile", choices=MODEL_PROFILES)
    run.add_argument("--config")
    run.add_argument("--out-dir", default="outputs/run")
    run.set_defaults(func=cmd_run)

    inspect = sub.add_parser("inspect-paper")
    inspect.add_argument("--paper", required=True)
    inspect.add_argument("--preview-chars", type=int, default=1500)
    inspect.set_defaults(func=cmd_inspect_paper)

    extract = sub.add_parser(
        "extract-paper",
        help="Create a provenance-preserving JSON input for claim/hypothesis models.",
    )
    extract.add_argument("--paper", required=True, help="PDF, TXT, or Markdown paper.")
    extract.add_argument("--out", help="Write structured JSON to this path.")
    extract.add_argument("--with-claims", action="store_true",
                         help="Use the configured model to extract a claim ledger.")
    extract.add_argument("--max-claims", type=int, default=14)
    extract.add_argument("--context-chars", type=int, default=18000)
    extract.add_argument("--model-profile", choices=MODEL_PROFILES)
    extract.add_argument("--config")
    extract.set_defaults(func=cmd_extract_paper)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
