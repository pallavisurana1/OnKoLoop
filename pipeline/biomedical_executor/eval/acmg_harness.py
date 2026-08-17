"""ACMG validation harness (Phase 0.3) — the first leakage-free number on the board.

Scores the leakage-free `acmg_pipeline` path (consequence + gene-LOF + gnomAD AF +
AlphaMissense -> ACMG rules, NEVER ClinVar) against the revealed ClinVar labels on a
blinded variant set, alongside baselines — including the ClinVar-echo path as the
"leakage upper bound" so the contrast is explicit (see docs/Validation_Protocol.md §5/§6).

The blinded VCF keeps GENEINFO / MC / AF_EXAC (evidence) and strips only CLNSIG (the label),
so the classifier reasons from real evidence; the un-blinded VCF supplies ground truth.

Run (from sovereign_biomedical_executor/):
    /opt/anaconda3/bin/python3 -m biomedical_executor.eval.acmg_harness            # live APIs
    /opt/anaconda3/bin/python3 -m biomedical_executor.eval.acmg_harness --offline  # bundled tables only

Writes a plain-text scoreboard to outputs/harness/harness_YYMMDD_HHMM.log
"""
from __future__ import annotations

import argparse
import datetime
import math
import os
import sys
from pathlib import Path

from ..tools import biomedical_tools as bt
from . import variant_judge as VJ

_REPO_ROOT = Path(__file__).resolve().parents[3]           # geomicVar/
_SBE_ROOT = Path(__file__).resolve().parents[2]            # sovereign_biomedical_executor/
_DEFAULT_BLINDED = _REPO_ROOT / "benchmark" / "vcfs" / "clinvar_10_blinded_phylo.vcf"
_DEFAULT_TRUTH = _REPO_ROOT / "benchmark" / "vcfs" / "clinvar_10.vcf"
_OUT = _SBE_ROOT / "outputs" / "harness"

CLASSES = ["Pathogenic", "Benign", "Uncertain"]


# ── VCF / INFO parsing ────────────────────────────────────────────────────────
def _info_field(info: str, key: str) -> str:
    for f in info.split(";"):
        if f.upper().startswith(key.upper() + "="):
            return f.split("=", 1)[1]
    return ""


def _parse_rows(path: Path) -> list[dict]:
    rows = []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        c = line.split("\t")
        if len(c) < 8:
            c = line.split()
        if len(c) < 8:
            continue
        chrom, pos, _id, ref, alt = c[0], c[1], c[2], c[3], c[4]
        rows.append({
            "variant_id": bt._variant_id(chrom, pos, ref, alt),
            "chrom": bt._norm_chrom(chrom), "pos": int(pos),
            "ref": ref.upper(), "alt": alt.upper(), "info": c[7],
        })
    return rows


def _gene(info: str) -> str:
    gi = _info_field(info, "GENEINFO")           # "C2CD3:26005"
    return gi.split(":")[0] if gi else ""


def _af_exac(info: str):
    v = _info_field(info, "AF_EXAC")
    try:
        return float(v) if v else None
    except ValueError:
        return None


def _truth_binary(clnsig: str) -> str:
    s = bt._normalize_sig((clnsig or "").replace("_", " ")).lower()
    if "pathogenic" in s and "benign" not in s:
        return "Pathogenic"
    if "benign" in s and "pathogenic" not in s:
        return "Benign"
    return "Uncertain"


def _af_band(af) -> str:
    if af is None:
        return "absent"
    if af >= 0.05:
        return "common"
    if af >= 0.001:
        return "low_freq"
    return "rare"


# ── Leakage-free evidence (the SINGLE definition shared by the rule AND the LLM judge) ──
def assemble_evidence(row: dict) -> dict:
    """The leakage-free evidence for one variant: consequence + gene LOF-intolerance + gnomAD AF
    + AlphaMissense. NEVER touches ClinVar. This is the exact input both `clf_acmg` (the
    deterministic rule) and the LLM judge consume — so a rule-vs-judge comparison is a fair test
    of the reasoner over identical evidence, not of who got more information."""
    cons = bt.annotate_consequence(row["variant_id"], row["chrom"], row["pos"], row["ref"],
                                   row["alt"], consequence_hint=_info_field(row["info"], "MC"))
    glof = bt.gene_lof_intolerance(_gene(row["info"]))
    gn = bt.query_gnomad(row["variant_id"])
    af, af_src = gn["allele_frequency"], gn["source"]
    if af is None:                                # leakage-free frequency fallback from the file
        af = _af_exac(row["info"])
        af_src = "af_exac" if af is not None else "absent"
    ms = bt.score_missense(row["variant_id"], row["ref"], row["alt"], consequence=cons["consequence"])
    return {
        "variant_id": row["variant_id"],
        "consequence": cons["consequence"], "consequence_source": cons["source"],
        "gene": _gene(row["info"]),
        "gene_lof_intolerant": glof["lof_intolerant"], "gene_lof_source": glof["source"],
        "gnomad_af": af, "gnomad_band": _af_band(af), "gnomad_source": af_src,
        "alphamissense_score": ms.get("score"), "alphamissense_call": ms.get("call"),
        "alphamissense_source": ms.get("source"),
    }


def acmg_from_evidence(ev: dict) -> dict:
    """The deterministic ACMG rule over assembled evidence (the acmg_classify() dict)."""
    return bt.acmg_classify(consequence=ev["consequence"], gnomad_af=ev["gnomad_af"],
                            alphamissense_score=ev["alphamissense_score"],
                            gene_lof_intolerant=bool(ev["gene_lof_intolerant"]))


# ── Classifiers under test ────────────────────────────────────────────────────
def clf_acmg(row: dict) -> tuple[str, str]:
    """Leakage-free ACMG (the pipeline, composed explicitly for provenance)."""
    ev = assemble_evidence(row)
    r = acmg_from_evidence(ev)
    am = ev["alphamissense_score"] if ev["alphamissense_score"] is not None else ev["alphamissense_call"]
    detail = (f"{r['classification']:22s} crit={r['criteria']} "
              f"cons={ev['consequence']}({ev['consequence_source']}) "
              f"gene={ev['gene']}/lof={ev['gene_lof_intolerant']} "
              f"af={ev['gnomad_af']}({ev['gnomad_source']}) am={am}")
    return r["binary"], detail


def clf_clinvar_echo(row: dict) -> tuple[str, str]:
    """LEAKAGE baseline — looks the answer up in ClinVar. Upper bound / contrast."""
    cv = bt.query_clinvar(row["variant_id"], row["chrom"], row["pos"], row["ref"], row["alt"])
    call = bt.classify_variant(cv["clinical_significance"])
    return call, f"clinvar={cv['clinical_significance']}({cv['source']})"


def clf_all_benign(row: dict) -> tuple[str, str]:
    return "Benign", "constant"


def clf_gnomad_rule(row: dict) -> tuple[str, str]:
    """Naive frequency-only baseline: common -> Benign, else Uncertain."""
    gn = bt.query_gnomad(row["variant_id"])
    af = gn["allele_frequency"]
    if af is None:
        af = _af_exac(row["info"])
    if af is not None and af >= 0.01:
        return "Benign", f"af={af}"
    return "Uncertain", f"af={af}"


CLASSIFIERS = [
    ("acmg_leakage_free", clf_acmg),
    ("clinvar_echo (LEAKAGE)", clf_clinvar_echo),
    ("gnomad_af_rule", clf_gnomad_rule),
    ("all_benign", clf_all_benign),
]


# ── Scoring ───────────────────────────────────────────────────────────────────
def score(preds: list[str], truths: list[str]) -> dict:
    conf = {t: {p: 0 for p in CLASSES} for t in CLASSES}
    for p, t in zip(preds, truths):
        conf[t][p] += 1
    n = len(truths)
    strict = sum(conf[c][c] for c in CLASSES) / n if n else 0.0
    def_truth = [(p, t) for p, t in zip(preds, truths) if t in ("Pathogenic", "Benign")]
    called = [(p, t) for p, t in def_truth if p in ("Pathogenic", "Benign")]
    coverage = len(called) / len(def_truth) if def_truth else 0.0
    def_acc = sum(1 for p, t in called if p == t) / len(called) if called else 0.0
    return {"conf": conf, "n": n, "strict": strict, "coverage": coverage,
            "def_acc": def_acc, "n_def_truth": len(def_truth), "n_called": len(called)}


def _fmt_conf(conf: dict) -> list[str]:
    hdr = "            " + "".join(f"{('pred ' + p):>13s}" for p in CLASSES)
    lines = [hdr]
    for t in CLASSES:
        lines.append(f"  truth {t:9s}" + "".join(f"{conf[t][p]:>13d}" for p in CLASSES))
    return lines


# ── Judge validation (Layer 2) ──────────────────────────────────────────────────
# The deterministic rule emits a category, not a probability, so to put it on the same AUROC/
# calibration axis as the LLM judge we derive a monotonic score from its ACMG criteria: sum the
# pathogenic criterion strengths minus the benign ones, squashed to [0,1]. This is a DERIVED
# ranking score for contrast — not a calibrated probability — and is labelled as such.
_CRIT_W = {"very_strong": 4.0, "strong": 3.0, "moderate": 2.0, "supporting": 1.0, "stand_alone": 4.0}


def _rule_score(acmg_result: dict) -> float:
    p = b = 0.0
    for c in acmg_result.get("criteria", []) or []:
        try:
            side, strength = bt._acmg_parse_criterion(c)
        except Exception:
            continue
        w = _CRIT_W.get(strength, 1.0)
        if side == "P":
            p += w
        else:
            b += w
    return 1.0 / (1.0 + math.exp(-(p - b) / 2.0))


def _arm_label(mode: str, gene: str) -> str:
    return f"{mode}/{gene}"


def run_judge_validation(evs: list[dict], truths: list[str], llm_fn,
                         modes: list[str], gene_opts: list[str]) -> dict:
    """Score the deterministic rule and every (mode × gene-exposure) LLM-judge arm over the
    identical assembled evidence. Returns {arm_label: metrics} plus a 'rule (derived)' entry."""
    out: dict[str, dict] = {}

    # deterministic rule (derived ranking score) — the baseline the judge must beat
    rule_preds, rule_probs = [], []
    for ev in evs:
        r = acmg_from_evidence(ev)
        rule_preds.append(r["binary"])
        rule_probs.append(_rule_score(r))
    out["rule (derived)"] = VJ.judge_metrics(rule_preds, rule_probs, truths)

    # LLM-judge arms
    n = len(evs)
    n_arms = len(gene_opts) * len(modes)
    arm_i = 0
    for gene in gene_opts:
        allow_gene = (gene == "aware")
        for mode in modes:
            arm_i += 1
            label = _arm_label(mode, gene)
            print(f"[judge] arm {arm_i}/{n_arms}: {label} over {n} variants...",
                  file=sys.stderr, flush=True)
            preds, probs, per = [], [], []
            for i, ev in enumerate(evs, 1):
                res = VJ.judge_variant(ev, llm_fn, mode=mode, allow_gene=allow_gene)
                preds.append(res.call)
                probs.append(res.pathogenicity)
                per.append(res)
                if i % 25 == 0:
                    print(f"[judge]   {label}: {i}/{n}", file=sys.stderr, flush=True)
            m = VJ.judge_metrics(preds, probs, truths)
            m["_per_variant"] = per
            out[label] = m
    return out


def _fmt_num(x, w=6, p=3):
    return f"{'  n/a':>{w}}" if x is None else f"{x:>{w}.{p}f}"


def _fmt_judge_section(arms: dict, model_label: str, evs: list[dict]) -> list[str]:
    L: list[str] = []
    ref = arms.get("rule (derived)", {})
    n, n_pos, n_neg = ref.get("n", 0), ref.get("n_pos", 0), ref.get("n_neg", 0)
    L.append("")
    L.append("=" * 72)
    L.append("JUDGE VALIDATION — LAYER 2  (LLM judge vs ClinVar gold; leakage-free evidence)")
    L.append(f"  model: {model_label}   definitive n={n}  ({n_pos} Pathogenic / {n_neg} Benign)")
    L.append("")
    L.append(f"  {'arm':22s} {'cover':>6s} {'accCmt':>7s} {'strict':>7s} {'macroF1':>8s} "
             f"{'AUROC':>6s} {'Brier':>6s} {'ECE':>6s}")
    order = ["rule (derived)"] + [k for k in arms if k != "rule (derived)"]
    for name in order:
        m = arms[name]
        cal = m.get("calibration") or {}
        L.append(f"  {name:22s} {m['coverage']:>6.2f} {m['acc_committed']:>7.2f} "
                 f"{m['strict_acc']:>7.2f} {m['macro_f1']:>8.3f} "
                 f"{_fmt_num(m['auroc'])} {_fmt_num(m['brier'])} {_fmt_num(cal.get('ece'))}")
    L.append("")
    L.append("  cover  = fraction it committed on (called Pathogenic/Benign, not Uncertain)")
    L.append("  accCmt = accuracy on the ones it committed on   strict = Uncertain counts as wrong")
    L.append("  macroF1 = mean F1 over Pathogenic & Benign (abstention penalised as missed recall)")
    L.append("  AUROC/Brier/ECE use the emitted pathogenicity probability (independent of abstention)")
    L.append("  rule (derived): AUROC/Brier/ECE are from a criteria-derived score, NOT a calibrated "
             "probability — a ranking contrast only.")

    # ── overconfidence lens ──
    L.append("")
    L.append("OVERCONFIDENCE LENS  (the 6/8-anchors finding, measured at scale)")
    for name in order:
        if name == "rule (derived)":
            continue
        m = arms[name]
        wc = "  n/a" if m["n_committed"] == 0 else f"{1.0 - m['acc_committed']:.2f}"
        L.append(f"  {name:22s} committed {m['n_committed']:>3d}/{m['n']:<3d} "
                 f"(cover {m['coverage']:.2f}), wrong-when-committed {wc}")
    # abstain-vs-baseline deltas (does the fix help?)
    for gene in ("blind", "aware"):
        b, a = arms.get(f"baseline/{gene}"), arms.get(f"abstain/{gene}")
        if b and a:
            L.append(f"  fix effect [{gene}]: coverage {b['coverage']:.2f}->{a['coverage']:.2f}  "
                     f"accCmt {b['acc_committed']:.2f}->{a['acc_committed']:.2f}  "
                     f"strict {b['strict_acc']:.2f}->{a['strict_acc']:.2f}  "
                     f"(abstention should trade coverage for accuracy without collapsing coverage)")

    # ── memorization-leakage (gene-aware minus gene-blind) ──
    have_both = any(f"{mode}/aware" in arms and f"{mode}/blind" in arms
                    for mode in ("baseline", "abstain"))
    if have_both:
        L.append("")
        L.append("MEMORIZATION-LEAKAGE  (gene-aware minus gene-blind; the clinvar_echo-in-disguise gap)")
        for mode in ("baseline", "abstain"):
            bl, aw = arms.get(f"{mode}/blind"), arms.get(f"{mode}/aware")
            if bl and aw and bl["auroc"] is not None and aw["auroc"] is not None:
                dauc = aw["auroc"] - bl["auroc"]
                dacc = aw["strict_acc"] - bl["strict_acc"]
                L.append(f"  {mode:10s} AUROC {dauc:+.3f}   strictAcc {dacc:+.3f}   "
                         f"(a large positive gap = the judge is recalling the gene's known label, "
                         f"not reasoning from evidence)")

    # ── calibration detail for the primary arm ──
    primary = "baseline/blind" if "baseline/blind" in arms else next(
        (k for k in order if k != "rule (derived)"), None)
    if primary:
        cal = arms[primary].get("calibration") or {}
        L.append("")
        L.append(f"CALIBRATION — {primary} (reliability bins: predicted vs observed pathogenic rate)")
        L.append(f"  {'bin':>12s} {'n':>5s} {'mean_pred':>10s} {'obs_pos':>8s}")
        for bkt in cal.get("bins", []):
            if bkt["n"]:
                rng = "{:.1f}-{:.1f}".format(bkt["lo"], bkt["hi"])
                L.append(f"  {rng:>12s} {bkt['n']:>5d} "
                         f"{bkt['mean_pred']:>10.3f} {bkt['frac_pos']:>8.3f}")
    return L


# ── Main ──────────────────────────────────────────────────────────────────────
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ACMG validation harness (Phase 0.3)")
    ap.add_argument("--blinded", default=str(_DEFAULT_BLINDED))
    ap.add_argument("--truth", default=str(_DEFAULT_TRUTH))
    ap.add_argument("--offline", action="store_true", help="Use bundled tables only (no network)")
    ap.add_argument("--cache", nargs="?", const=str(_OUT / "annotation_cache.sqlite"), default=None,
                    help="Memoize annotation API calls in this SQLite file (default: outputs/harness/annotation_cache.sqlite)")
    ap.add_argument("--out-dir", default=str(_OUT))
    ap.add_argument("--gold", type=int, default=None,
                    help="use benchmark/vcfs/clinvar_gold_N_{blinded,truth}.vcf (auto-generate if missing)")
    ap.add_argument("--seed", type=int, default=0, help="seed for --gold generation")
    ap.add_argument("--limit", type=int, default=None, help="cap the number of variants (debug)")
    # ── Layer-2 judge validation ──
    ap.add_argument("--judge", action="store_true",
                    help="also run the LLM judge over the leakage-free evidence and score it")
    ap.add_argument("--backend", default=None, help="LLM backend for the judge (ollama|openrouter|…)")
    ap.add_argument("--model", default=None, help="model id for --backend")
    ap.add_argument("--judge-modes", default="baseline,abstain",
                    help="comma list of judge abstention modes (baseline|abstain)")
    ap.add_argument("--judge-genes", default="blind,aware",
                    help="comma list of gene-exposure arms (blind|aware)")
    args = ap.parse_args(argv)

    if args.offline:
        os.environ["BIOEXEC_OFFLINE"] = "1"
    if args.cache:
        Path(args.cache).parent.mkdir(parents=True, exist_ok=True)
        os.environ["BIOEXEC_CACHE"] = args.cache

    if args.gold:                                  # resolve (and if needed generate) the gold pair
        vdir = _REPO_ROOT / "benchmark" / "vcfs"
        bl = vdir / f"clinvar_gold_{args.gold}_blinded.vcf"
        tr = vdir / f"clinvar_gold_{args.gold}_truth.vcf"
        if not (bl.exists() and tr.exists()):
            from . import make_clinvar_gold as MKG
            MKG.main(["--n", str(args.gold), "--seed", str(args.seed)])
        args.blinded, args.truth = str(bl), str(tr)

    # Build the judge's LLM client (mirrors eval/judge_anchors.py).
    llm_fn = None
    model_label = "(no backend — plumbing only, all Uncertain)"
    if args.judge and args.backend:
        os.environ["EXECUTOR_LLM_BACKEND"] = args.backend
        if args.model:
            os.environ["EXECUTOR_LLM"] = args.model
        from ..loop import llm as _llm
        jmodel = args.model or _llm.default_model()
        model_label = f"{args.backend}/{jmodel}"
        llm_fn = lambda p: _llm.complete(p, model=jmodel, temperature=0.0)  # noqa: E731

    blinded = _parse_rows(Path(args.blinded))
    truth_rows = _parse_rows(Path(args.truth))
    if args.limit:
        blinded = blinded[:args.limit]
    truth_map = {r["variant_id"]: _truth_binary(_info_field(r["info"], "CLNSIG")) for r in truth_rows}

    truths = [truth_map.get(r["variant_id"], "Uncertain") for r in blinded]

    # Run every classifier over the blinded set.
    results, details = {}, {}
    for name, fn in CLASSIFIERS:
        preds, det = [], []
        for row in blinded:
            try:
                pred, d = fn(row)
            except Exception as e:                     # a tool failure must not abort the sweep
                pred, d = "Uncertain", f"ERROR {type(e).__name__}: {e}"
            preds.append(pred)
            det.append(d)
        results[name] = (preds, score(preds, truths))
        details[name] = det

    # ── write scoreboard (plain text) ──
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%y%m%d_%H%M")
    log_path = Path(args.out_dir) / f"harness_{ts}.log"
    L: list[str] = []
    SEP = "=" * 72
    L.append(SEP)
    L.append("ACMG VALIDATION HARNESS  (Phase 0.3)")
    L.append(f"blinded : {args.blinded}")
    L.append(f"truth   : {args.truth}")
    L.append(f"mode    : {'OFFLINE (bundled tables)' if args.offline else 'LIVE APIs'}   n={len(blinded)}")
    L.append(f"cache   : {args.cache or '(disabled)'}")
    L.append(f"started : {datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
    L.append(SEP)

    # Per-variant truth vs leakage-free prediction.
    L.append("")
    L.append("PER-VARIANT  (truth = revealed ClinVar; acmg = leakage-free)")
    L.append(f"  {'variant_id':20s} {'gene':8s} {'truth':11s} {'acmg':11s} {'echo':11s}")
    acmg_preds = results["acmg_leakage_free"][0]
    echo_preds = results["clinvar_echo (LEAKAGE)"][0]
    for i, row in enumerate(blinded):
        mark = "" if acmg_preds[i] == truths[i] else "  <-- miss"
        L.append(f"  {row['variant_id']:20s} {_gene(row['info']):8s} "
                 f"{truths[i]:11s} {acmg_preds[i]:11s} {echo_preds[i]:11s}{mark}")

    # Scoreboard.
    L.append("")
    L.append("SCOREBOARD")
    L.append(f"  {'classifier':24s} {'strict3':>8s} {'coverage':>9s} {'defAcc':>7s}   (definitive-truth n="
             f"{results['acmg_leakage_free'][1]['n_def_truth']})")
    for name, _fn in CLASSIFIERS:
        s = results[name][1]
        L.append(f"  {name:24s} {s['strict']:>8.2f} {s['coverage']:>9.2f} {s['def_acc']:>7.2f}"
                 f"   (called {s['n_called']}/{s['n_def_truth']})")
    L.append("")
    L.append("  strict3  = exact 3-class accuracy (Pathogenic/Benign/Uncertain)")
    L.append("  coverage = fraction of definitive-truth variants the classifier called definitively")
    L.append("  defAcc   = accuracy on the variants it called definitively (truth also definitive)")

    # Confusion for the leakage-free classifier.
    L.append("")
    L.append("CONFUSION — acmg_leakage_free")
    L += _fmt_conf(results["acmg_leakage_free"][1]["conf"])

    # Trace (Phylo: score the trace, not just the endpoint).
    L.append("")
    L.append("TRACE — acmg_leakage_free (evidence + criteria per variant)")
    for i, row in enumerate(blinded):
        L.append(f"  {row['variant_id']:20s} -> {details['acmg_leakage_free'][i]}")

    # Leakage guard note.
    L.append("")
    L.append("LEAKAGE GUARD: acmg_leakage_free never calls query_clinvar (composed from "
             "annotate_consequence/gene_lof_intolerance/query_gnomad/score_missense only).")
    L.append(f"  Contrast: clinvar_echo defAcc={results['clinvar_echo (LEAKAGE)'][1]['def_acc']:.2f} "
             f"vs acmg defAcc={results['acmg_leakage_free'][1]['def_acc']:.2f} "
             "— the gap between looking the answer up and reasoning to it.")

    # ── Layer-2 judge validation (opt-in) ──
    if args.judge:
        print(f"[judge] assembling leakage-free evidence for {len(blinded)} variants "
              f"(live APIs, cached)...", file=sys.stderr, flush=True)
        evs = [assemble_evidence(r) for r in blinded]
        modes = [m.strip() for m in args.judge_modes.split(",") if m.strip()]
        genes = [g.strip() for g in args.judge_genes.split(",") if g.strip()]
        arms = run_judge_validation(evs, truths, llm_fn, modes, genes)
        L += _fmt_judge_section(arms, model_label, evs)

        # Per-variant judge trace for the primary arm (Phylo: score the trace, not the endpoint).
        primary = "baseline/blind" if "baseline/blind" in arms else next(
            (k for k in arms if k != "rule (derived)"), None)
        if primary and arms[primary].get("_per_variant"):
            rule_preds = [acmg_from_evidence(ev)["binary"] for ev in evs]
            L.append("")
            L.append(f"JUDGE TRACE — {primary} (truth | rule | judge | p(path) | consequence)")
            per = arms[primary]["_per_variant"]
            for i, ev in enumerate(blinded):
                if truths[i] not in ("Pathogenic", "Benign"):
                    continue
                r = per[i]
                mark = "" if r.call == truths[i] else ("  <-- miss" if r.call != "Uncertain" else "  (abstain)")
                L.append(f"  {evs[i]['variant_id']:20s} {truths[i]:11s} {rule_preds[i]:11s} "
                         f"{r.call:11s} p={r.pathogenicity:.2f} {evs[i]['consequence']}{mark}")

    L.append("")
    L.append(SEP)

    text = "\n".join(L)
    log_path.write_text(text + "\n")
    print(text)
    print(f"\n[scoreboard saved] {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
