#!/usr/bin/env python3
"""Stage the validation pairs (a FLAWED paper and its matched COMPARATOR) for step 2. NOT blinded.

Main text only (no supplements). Layouts, detected in this order:
  1. <src>/<pair_id>/flawed.pdf  and  <src>/<pair_id>/comparator.pdf          <- the repo layout (manuscript/validation_pairs/source)
  2. <src>/<pair_id>/flawed/paper/<one PDF>  and  .../comparator/paper/<one PDF>   <- raw onkoloop_tools layout
  flawed = retracted or later critiqued.
Everything else in a pair folder (supplement/, critique/, paper_blinded/, results/, provenance, .DS_Store, ._*) is ignored.
If a paper/ folder holds more than one PDF the script stops and lists them (nothing is guessed).

Also accepted (older layouts): manifest.csv|tsv|json with columns pair_id, flawed, comparator (paths); or
<pair_id>/ with two PDFs whose paths contain flawed|retract / comparator|control|matched.

Copies the originals, unmodified, into --out-dir:
    P01A.pdf, P01B.pdf ... P05B.pdf   neutral names; which of A/B is flawed is a fixed coin flip per pair
    pairs.tsv      code  pair_id  pdf                  <- what the cluster jobs read (no label)
    pairs_key.tsv  code  pair_id  arm  source_pdf  sha256   <- arm = flawed | comparator; used only by the collectors
OnKoLoop is never told the label.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, re, shutil, sys
from pathlib import Path

COMP = re.compile(r"comparator|non[-_ ]?retract|un[-_ ]?retract|control|matched|clean", re.I)
FLAW = re.compile(r"flawed|retract", re.I)
ARMS = ("flawed", "comparator")

def pdfs_in(d: Path) -> list[Path]:
    return sorted(p for p in d.glob("*.pdf") if not p.name.startswith("."))

def classify(p: Path):
    s = str(p)
    return "comparator" if COMP.search(s) else ("flawed" if FLAW.search(s) else None)

def from_manifest(src: Path):
    for name in ("manifest.csv", "manifest.tsv", "manifest.json"):
        f = src / name
        if not f.is_file(): continue
        rows = json.loads(f.read_text()) if name.endswith(".json") else \
            list(csv.DictReader(f.open(), delimiter="\t" if name.endswith("tsv") else ","))
        return {str(r["pair_id"]): {a: src / r[a] for a in ARMS} for r in rows}
    return None

def from_layout(src: Path) -> dict:
    pairs: dict = {}
    for d in sorted(p for p in src.iterdir() if p.is_dir() and not p.name.startswith(".")):
        if all((d / f"{a}.pdf").is_file() for a in ARMS):                       # repo layout
            pairs[d.name] = {a: d / f"{a}.pdf" for a in ARMS}; continue
        if all((d / a / "paper").is_dir() for a in ARMS):                       # raw onkoloop_tools layout
            found = {a: pdfs_in(d / a / "paper") for a in ARMS}
            bad = {a: [p.name for p in v] for a, v in found.items() if len(v) != 1}
            if bad: sys.exit(f"{d.name}: expected exactly one PDF in flawed/paper and comparator/paper, found {bad}")
            pairs[d.name] = {a: found[a][0] for a in ARMS}; continue
        arms: dict = {a: [] for a in ARMS}                                       # fallback: classify by path
        for pdf in sorted(p for p in d.rglob("*.pdf") if not p.name.startswith(".")):
            arm = classify(pdf.relative_to(src))
            if arm: arms[arm].append(pdf)
        if all(len(arms[a]) == 1 for a in ARMS): pairs[d.name] = {a: arms[a][0] for a in ARMS}
        else: sys.exit(f"Cannot identify flawed/comparator PDFs in {d}: {({a: [str(p.relative_to(d)) for p in v] for a, v in arms.items()})}")
    return pairs

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True); ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--expect", type=int, default=5)
    a = ap.parse_args()
    if not a.src.is_dir(): sys.exit(f"validation pairs directory not found: {a.src}")
    pairs = from_manifest(a.src) or from_layout(a.src)
    if len(pairs) != a.expect:
        sys.exit(f"Expected {a.expect} pairs, found {len(pairs)}: {sorted(pairs)}")
    pub, key = ["code\tpair_id\tpdf"], ["code\tpair_id\tarm\tsource_pdf\tsha256"]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    for i, pid in enumerate(sorted(pairs), 1):
        order = ARMS if int(hashlib.sha1(pid.encode()).hexdigest(), 16) % 2 else ARMS[::-1]
        for tag, arm in zip("AB", order):
            src_pdf = pairs[pid][arm]
            if not src_pdf.is_file(): sys.exit(f"missing PDF: {src_pdf}")
            code = f"P{i:02d}{tag}"; dst = a.out_dir / f"{code}.pdf"
            shutil.copyfile(src_pdf, dst); sha = hashlib.sha256(dst.read_bytes()).hexdigest()
            pub.append(f"{code}\t{pid}\t{dst}"); key.append(f"{code}\t{pid}\t{arm}\t{src_pdf}\t{sha}")
    (a.out_dir / "pairs.tsv").write_text("\n".join(pub) + "\n")
    (a.out_dir / "pairs_key.tsv").write_text("\n".join(key) + "\n")
    print(f"PAIRS OK: {len(pairs)} pairs / {2 * len(pairs)} PDFs copied -> {a.out_dir}")
    for pid in sorted(pairs): print(f"  {pid}: flawed={pairs[pid]['flawed'].name} | comparator={pairs[pid]['comparator'].name}")
    return 0
if __name__ == "__main__": raise SystemExit(main())
