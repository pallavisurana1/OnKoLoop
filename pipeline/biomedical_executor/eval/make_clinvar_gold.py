"""Build a scale ClinVar gold set (blinded + truth VCF pair) for judge validation (Layer 2).

The judge trust number needs 100+ labelled variants; the shipped `clinvar_10_blinded_phylo.vcf`
is 10. This reads `benchmark/large_test_variants.csv` (10k ClinVar variants with HGVS names and
ClinicalSignificance) and emits a balanced, reproducible pair:

    clinvar_gold_<N>_blinded.vcf   CHROM POS ID REF ALT + INFO GENEINFO,MC   (CLNSIG stripped)
    clinvar_gold_<N>_truth.vcf     same, plus INFO CLNSIG                     (the label)

Same structural leakage guard as the 10-variant pair: the classifier reads the blinded file and
can never see CLNSIG; the truth file supplies ground truth only for scoring.

Molecular consequence (MC) is derived from the HGVS protein/cDNA change in the `Name` column
(`p.*Ter` → stop_gained, a missense AA swap → missense_variant, `c.…+1` → splice, …). This is
STRUCTURAL annotation — what VEP would return — not the clinical label, so it is leakage-free
evidence. Variants whose consequence cannot be derived get no MC and rely on live VEP at run time.

Run:
    python -m biomedical_executor.eval.make_clinvar_gold --n 200          # balanced 100 P / 100 B
    python -m biomedical_executor.eval.make_clinvar_gold --n 400 --seed 0
"""
from __future__ import annotations

import argparse
import csv
import random
import re
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CSV = _REPO_ROOT / "benchmark" / "large_test_variants.csv"
_OUT_DIR = _REPO_ROOT / "benchmark" / "vcfs"

_AA3 = {
    "Ala", "Arg", "Asn", "Asp", "Cys", "Gln", "Glu", "Gly", "His", "Ile", "Leu",
    "Lys", "Met", "Phe", "Pro", "Ser", "Thr", "Trp", "Tyr", "Val", "Sec", "Pyl", "Ter",
}


def consequence_from_name(name: str) -> str:
    """Derive an SO consequence term from a ClinVar HGVS Name, or '' if undeterminable.

    Leakage-free: this reads the structural change (what the variant does to the protein/splice
    site), never the clinical significance."""
    mp = re.search(r"\(p\.([^)]*)\)", name or "")
    prot = (mp.group(1) if mp else "").strip()
    mc = re.search(r":c\.([^ )]+)", name or "")
    cdna = (mc.group(1) if mc else "").strip()

    if prot:
        low = prot.lower()
        if "fs" in low:
            return "frameshift_variant"
        if prot.endswith("*") or re.search(r"ter$", low):
            return "stop_gained"
        if prot in ("=", "(=)"):
            return "synonymous_variant"
        if re.match(r"met1(\?|=)?$", low) or "met1?" in low:
            return "start_lost"
        m = re.match(r"^([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})$", prot)
        if m:
            a, _, b = m.groups()
            if a in _AA3 and b in _AA3:
                if a == "Ter":
                    return "stop_lost"          # readthrough — NOT an ACMG LOF consequence
                if b == "Ter":
                    return "stop_gained"
                return "synonymous_variant" if a == b else "missense_variant"
        if "del" in low and "fs" not in low:
            return "inframe_deletion"
        if ("ins" in low or "dup" in low) and "fs" not in low:
            return "inframe_insertion"

    if cdna:
        # Only the CANONICAL splice dinucleotides (±1, ±2 of the exon boundary) are LOF splice
        # consequences. A larger intronic offset (c.100-50A>G) is a deep-intronic variant, NOT
        # splice-disrupting — calling it splice_acceptor_variant would fabricate LOF evidence.
        m = re.search(r"\d+([+-])(\d+)", cdna)
        if m:
            side, off = m.group(1), int(m.group(2))
            if off <= 2:
                return "splice_donor_variant" if side == "+" else "splice_acceptor_variant"
            return "intron_variant"
        if cdna.endswith("="):
            return "synonymous_variant"
    return ""


def _bucket(clnsig: str) -> str:
    """Normalize ClinicalSignificance to a definitive bucket, or '' to skip."""
    s = (clnsig or "").strip().lower()
    if not s or "conflict" in s or "uncertain" in s or "not provided" in s or "other" in s:
        return ""
    has_p = "pathogenic" in s
    has_b = "benign" in s
    if has_p and not has_b:
        return "Pathogenic"
    if has_b and not has_p:
        return "Benign"
    return ""


def _norm_chrom(c: str) -> str:
    c = (c or "").strip()
    return c if c.lower().startswith("chr") else f"chr{c}"


def load_rows(csv_path: Path) -> list[dict]:
    rows = []
    with open(csv_path, newline="") as fh:
        for r in csv.DictReader(fh):
            ref, alt = (r.get("Ref") or "").strip(), (r.get("Alt") or "").strip()
            start = (r.get("Start") or "").strip()
            bucket = _bucket(r.get("ClinicalSignificance", ""))
            if not (ref and alt and start.isdigit() and bucket):
                continue
            rows.append({
                "chrom": _norm_chrom(r.get("Chromosome", "")),
                "pos": int(start), "ref": ref.upper(), "alt": alt.upper(),
                "gene": (r.get("GeneSymbol") or "").strip() or ".",
                "clnsig": (r.get("ClinicalSignificance") or "").strip().replace(" ", "_"),
                "bucket": bucket,
                "mc": consequence_from_name(r.get("Name", "")),
            })
    return rows


def balanced_sample(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Deterministic balanced sample: n//2 Pathogenic + n//2 Benign."""
    rng = random.Random(seed)
    path = [r for r in rows if r["bucket"] == "Pathogenic"]
    ben = [r for r in rows if r["bucket"] == "Benign"]
    rng.shuffle(path)
    rng.shuffle(ben)
    half = n // 2
    take_p, take_b = path[:half], ben[:half]
    sample = take_p + take_b
    rng.shuffle(sample)
    return sample


_HEADER = [
    "##fileformat=VCFv4.1",
    "##source=ClinVar (large_test_variants.csv, balanced gold sample for judge validation)",
    "##reference=GRCh38",
    '##INFO=<ID=GENEINFO,Number=1,Type=String,Description="Gene symbol">',
    '##INFO=<ID=MC,Number=.,Type=String,Description="Molecular consequence (SO term), derived from HGVS">',
    '##INFO=<ID=CLNSIG,Number=.,Type=String,Description="Aggregate germline classification (TRUTH file only)">',
    "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
]


def _vcf_line(r: dict, idx: int, *, with_clnsig: bool) -> str:
    info = [f"GENEINFO={r['gene']}:0"]
    if r["mc"]:
        info.append(f"MC={r['mc']}")
    if with_clnsig:
        info.append(f"CLNSIG={r['clnsig']}")
    return "\t".join([r["chrom"], str(r["pos"]), str(idx), r["ref"], r["alt"],
                      ".", ".", ";".join(info)])


def write_pair(sample: list[dict], out_dir: Path, n: int) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    blinded = out_dir / f"clinvar_gold_{n}_blinded.vcf"
    truth = out_dir / f"clinvar_gold_{n}_truth.vcf"
    for path, with_clnsig in ((blinded, False), (truth, True)):
        lines = list(_HEADER)
        for i, r in enumerate(sample, 1):
            lines.append(_vcf_line(r, i, with_clnsig=with_clnsig))
        path.write_text("\n".join(lines) + "\n")
    return blinded, truth


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="build a balanced ClinVar gold VCF pair")
    ap.add_argument("--csv", default=str(_DEFAULT_CSV))
    ap.add_argument("--n", type=int, default=200, help="total variants (balanced P/B)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default=str(_OUT_DIR))
    args = ap.parse_args(argv)

    rows = load_rows(Path(args.csv))
    n_p = sum(1 for r in rows if r["bucket"] == "Pathogenic")
    n_b = sum(1 for r in rows if r["bucket"] == "Benign")
    want_half = args.n // 2
    if n_p < want_half or n_b < want_half:
        print(f"WARNING: only {n_p} Pathogenic / {n_b} Benign definitive variants available; "
              f"requested {want_half} each.", file=sys.stderr)
    sample = balanced_sample(rows, args.n, args.seed)

    n_actual = len(sample)
    blinded, truth = write_pair(sample, Path(args.out_dir), n_actual)

    # consequence coverage report — how much MC we could derive offline
    derived = sum(1 for r in sample if r["mc"])
    by_cons: dict[str, int] = {}
    for r in sample:
        by_cons[r["mc"] or "(live-VEP)"] = by_cons.get(r["mc"] or "(live-VEP)", 0) + 1
    n_sp = sum(1 for r in sample if r["bucket"] == "Pathogenic")
    print(f"gold set: n={n_actual}  ({n_sp} Pathogenic / {n_actual - n_sp} Benign)  seed={args.seed}")
    print(f"MC derived offline: {derived}/{n_actual}  ({derived * 100 // max(n_actual,1)}%)")
    for k in sorted(by_cons, key=lambda k: -by_cons[k]):
        print(f"  {by_cons[k]:4d}  {k}")
    print(f"[blinded] {blinded}")
    print(f"[truth]   {truth}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
