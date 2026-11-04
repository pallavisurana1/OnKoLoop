#!/usr/bin/env python3
"""Helpers for the frontier (Argo) arm. Two sub-commands:

  config  --model ID --base-url URL --api-key KEY --out FILE    generator config (litellm provider) for plain-LLM
          baseline / SciFact on an Argo model (same template as experiments/argo2026/run_one.sh)
  status  --out FILE --json '{...}'                              write a flat status record (same schema the local arrays write)
"""
from __future__ import annotations
import argparse, json, re
from datetime import datetime, timezone
from pathlib import Path

def main() -> int:
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("config"); [c.add_argument(f"--{k}", required=True) for k in ("model", "base-url", "api-key", "out")]
    s = sub.add_parser("status"); s.add_argument("--out", required=True); s.add_argument("--json", required=True)
    a = ap.parse_args()
    if a.cmd == "config":
        repo = Path(__file__).resolve().parents[2]
        cfg = json.loads((repo / "generator/configs/argo_frontier.json").read_text()); cfg.pop("_comment", None)
        cfg["project_name"] = "argo2026_" + re.sub(r"[/:]", "_", a.model)
        cfg["models"].update({k: f"openai/{a.model}" for k in ("remote_general", "remote_reasoning", "remote_bio", "remote_fast")})
        cfg["litellm"].update(api_base=a.base_url, api_key=a.api_key)
        cfg["internet"] = False; cfg.setdefault("pubmed", {})["enabled"] = False
        Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(cfg, indent=2) + "\n")
    else:
        rec = json.loads(a.json); rec["updated_utc"] = datetime.now(timezone.utc).isoformat()
        Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(rec, indent=2) + "\n")
    return 0
if __name__ == "__main__": raise SystemExit(main())
