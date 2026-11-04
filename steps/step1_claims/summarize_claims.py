#!/usr/bin/env python3
"""Summarise the claim JSONs written by step 1 into one table and one readable overview.

  claims_index.tsv     one row per paper: code, title, pages, #claims, claim types, status mix, pair/arm (if a pair paper)
  claims_overview.md   the first claims of every paper, in plain language, for a quick sanity read
"""
from __future__ import annotations
import argparse, csv, json
from collections import Counter
from pathlib import Path

def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", type=Path, required=True); ap.add_argument("--pairs-dir", type=Path)
    a = ap.parse_args()
    key = {}
    if a.pairs_dir and (a.pairs_dir / "pairs_key.tsv").is_file():
        for r in csv.DictReader((a.pairs_dir / "pairs_key.tsv").open(), delimiter="\t"):
            key[r["code"]] = (r["pair_id"], r["arm"])
    rows, md = [], ["# Step 1: claims extracted from each paper\n"]
    for f in sorted(a.dir.glob("*.json")):
        if f.name == "config.json": continue
        d = json.loads(f.read_text()); claims = d.get("claims") or []
        pid, arm = key.get(f.stem, ("", ""))
        rows.append(dict(code=f.stem, pair_id=pid, arm=arm, title=(d.get("title") or (d.get("paper") or {}).get("title") or "")[:120],
                         pages=len(d.get("pages") or []), n_claims=len(claims),
                         claim_types=";".join(f"{k}:{v}" for k, v in Counter(c.get("claim_type") for c in claims).items()),
                         status_mix=";".join(f"{k}:{v}" for k, v in Counter(c.get("status") for c in claims).items())))
        md.append(f"\n## {f.stem}" + (f" (pair {pid})" if pid else "") + f" — {len(claims)} claims\n")
        md += [f"- **{c.get('id')}** [{c.get('status')}, {c.get('claim_type')}] {c.get('claim')}" for c in claims[:5]]
    with (a.dir / "claims_index.tsv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]) if rows else ["code"], delimiter="\t"); w.writeheader(); w.writerows(rows)
    (a.dir / "claims_overview.md").write_text("\n".join(md) + "\n")
    print(f"summarised {len(rows)} papers -> {a.dir}/claims_index.tsv"); return 0 if rows else 1
if __name__ == "__main__": raise SystemExit(main())
