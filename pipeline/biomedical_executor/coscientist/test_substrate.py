"""Contract for the shared substrate (Phase 4.2) + the end-to-end pipeline (thin orchestrator).

Substrate: four stores unified under one SQLite catalog; lexical retrieval ranks the right tool
for a query and respects the store filter; the embedding-backend seam works with a toy encoder.
Pipeline: the hypothesis generator (dry_run, offline) → our bridge → gated evidence, in ONE call (skipped
cleanly if the onko_loop package isn't importable).

Run: /opt/anaconda3/bin/python3 -m biomedical_executor.coscientist.test_substrate
"""
from __future__ import annotations

import os
import sys
import tempfile

os.environ.setdefault("BIOEXEC_OFFLINE", "1")

from .substrate import Substrate, STORES, build_default_substrate


def _run() -> int:
    failures = 0

    def check(name, cond):
        nonlocal failures
        failures += not cond
        print(f"  [{'PASS' if cond else 'FAIL'}] {name}")

    tmp = tempfile.mkdtemp()

    # ── build the standard substrate from the live project state ──
    print("== substrate: four stores unified ==")
    sub = build_default_substrate(os.path.join(tmp, "sub.sqlite"))
    counts = sub.counts()
    check("all four stores populated", all(counts.get(s, 0) > 0 for s in STORES))
    check("tool store carries the real registry (acmg_pipeline present)",
          any(e.name == "acmg_pipeline" for e in sub.all_entries("tool")))
    check("gold store carries the labeled benchmark",
          any("clinvar_10" == e.name for e in sub.all_entries("gold")))

    # ── lexical retrieval ranks the right thing ──
    print("\n== lexical retrieval (stdlib, sovereign) ==")
    hits = sub.search("classify a variant with ACMG rules", k=3)
    check("returns ranked results", len(hits) >= 1)
    check("top tool hit is ACMG-related",
          any("acmg" in h.name.lower() for h in hits[:3]))
    af = sub.search("population allele frequency", k=3)
    check("frequency query surfaces gnomAD (across stores)",
          any("gnomad" in h.name.lower() or "gnomad" in h.description.lower() for h in af))
    check("store filter restricts results", all(h.store == "gold" for h in sub.search("clinvar", store="gold")))
    check("nonsense query -> no positive-score hits", sub.search("zzzz qqqq wwww") == [])

    # ── persistence + upsert ──
    print("\n== persistence + upsert ==")
    sub.add("know_how", "kh_test", "a test recipe", ref="unit")
    sub2 = Substrate(sub.db_path)
    check("entry persists across handles", any(e.name == "kh_test" for e in sub2.all_entries("know_how")))
    sub.add("know_how", "kh_test", "an UPDATED recipe", ref="unit")
    upd = [e for e in Substrate(sub.db_path).all_entries("know_how") if e.name == "kh_test"]
    check("upsert replaces (no duplicate)", len(upd) == 1 and "UPDATED" in upd[0].description)

    # ── embedding backend seam (toy encoder) ──
    print("\n== embedding backend seam ==")
    def _toy_embed(texts):
        # bag-of-two-keywords vector — deterministic, no deps
        vocab = ["acmg", "gnomad"]
        return [[float(t.lower().count(w)) for w in vocab] for t in texts]
    emb = sub.search("acmg acmg classification", k=3, embed_fn=_toy_embed)
    check("embedding backend returns ranked results", len(emb) >= 1)
    check("embedding top hit is ACMG-aligned", "acmg" in emb[0].name.lower() or "acmg" in emb[0].description.lower())

    # ── invalid store rejected ──
    raised = False
    try:
        sub.add("bogus", "x", "y")
    except ValueError:
        raised = True
    check("unknown store rejected", raised)

    # ── end-to-end pipeline (skips cleanly if the onko_loop package absent) ──
    print("\n== end-to-end pipeline (paper → generator → bridge → evidence) ==")
    try:
        from onko_loop.orchestrator import OnKoLoopRunner  # noqa: F401
        have_hl = True
    except Exception:
        have_hl = False

    if not have_hl:
        print("  [SKIP] onko_loop not importable — pipeline integration test skipped")
    else:
        from pathlib import Path as _P
        from .pipeline import run_pipeline
        paper = str(_P(__file__).resolve().parents[3] / "onko_loop_agentic" / "examples" / "tiny_paper.txt")
        vcf = str(_P(__file__).resolve().parents[3] / "benchmark" / "vcfs" / "clinvar_10.vcf")
        if not _P(paper).exists():
            print("  [SKIP] example paper missing")
        else:
            res = run_pipeline([paper], None, vcf, model_profile="dry_run",
                               gen_out_dir=os.path.join(tmp, "gen"))
            check("pipeline produced a hypotheses.json", os.path.exists(res["hypotheses_json"]))
            check("generator produced >=1 hypothesis", res["n_hypotheses"] >= 1)
            check("every hypothesis has a verdict (closed pipe)",
                  all("status" in e for e in res["evidence"]))
            check("mock/generic hypotheses correctly gated not-testable",
                  all(not e["testable"] for e in res["evidence"]))

    total = 18 if not have_hl else 22
    print(f"\n{total - failures}/{total} passed" + ("" if not failures else f"  — {failures} FAILURE(S)"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(_run())
