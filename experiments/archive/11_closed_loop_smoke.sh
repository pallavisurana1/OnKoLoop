#!/usr/bin/env bash
# Closed-loop smoke test — NO GPU, NO network, NO Ollama required.
#
# Verifies the hypothesis-gen <-> data-analysis closed loop offline, end to end:
#   1. unit suites: predicted-vs-observed direction check + refinement loop + judge guards
#   2. a real mode-2 (paper+data) rehearsal run through modes.run_paper_data with the stub
#      backend and the dry_run generator profile, asserting the closed-loop artifacts:
#        - the generator actually received the dataset schema (context_note_characters > 0)
#        - hypotheses_with_verdicts.json was written (verdict write-back)
#        - hypotheses.json itself was NOT mutated
#
# Runs anywhere Python + the two packages import (login node, laptop, CI). For the loop
# with a REAL model and REAL DE, use 12_closed_loop_ollama.sh on a GPU node.
#
#   bash experiments/11_closed_loop_smoke.sh
set -euo pipefail

export ONKOLOOP="${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator${PYTHONPATH:+:$PYTHONPATH}"
WORK="${WORK:-$(mktemp -d /tmp/onkoloop_closed_loop.XXXXXX)}"
echo "== closed-loop smoke =="
echo "   repo: $ONKOLOOP"
echo "   work: $WORK"

echo
echo "-- 1/3 unit suites (direction check, refinement, judge guards) --"
python3 -m biomedical_executor.coscientist.test_hypothesis_verdict
python3 -m biomedical_executor.coscientist.test_refinement
python3 -m biomedical_executor.coscientist.test_analysis >/dev/null && echo "test_analysis: passed"
python3 -m biomedical_executor.coscientist.test_modes >/dev/null && echo "test_modes: passed"

echo
echo "-- 2/3 offline mode-2 rehearsal (stub backend, dry_run generator) --"
python3 - "$WORK" <<'EOF'
import sys
from pathlib import Path
work = Path(sys.argv[1])
paper = work / "paper.txt"
paper.write_text(
    "Title: EGFR pathway activation in lung adenocarcinoma.\n\n"
    "Abstract: Here we show that EGFR is upregulated in primary tumor tissue relative to "
    "solid tissue normal, while TP53 expression is reduced. EGFR overexpression predicts "
    "poorer survival; KRAS expression is increased in tumours with wild-type EGFR.\n\n"
    "Methods: RNA-seq differential expression, primary tumor vs solid tissue normal, "
    "DESeq2, FDR 0.05.\n")
expr = work / "expr_matrix.tsv"
rows = ["Ensembl_ID\tT1\tT2\tT3\tN1\tN2\tN3"]
for g, tv, nv in [("ENSG0000EGFR", 9.1, 4.2), ("ENSG0000TP53", 3.0, 6.8),
                  ("ENSG0000KRAS", 7.5, 7.4)]:
    rows.append("\t".join([g] + [f"{tv + i * 0.1:.2f}" for i in range(3)]
                          + [f"{nv + i * 0.1:.2f}" for i in range(3)]))
expr.write_text("\n".join(rows) + "\n")
clin = work / "clinical.tsv"
clin.write_text("sample_barcode\tsample_type\n" + "\n".join(
    [f"T{i}\tPrimary Tumor" for i in (1, 2, 3)]
    + [f"N{i}\tSolid Tissue Normal" for i in (1, 2, 3)]) + "\n")

from biomedical_executor.coscientist import modes as M
root = M.run_paper_data(paper=str(paper), data=[str(expr), str(clin)],
                        out_dir=str(work / "out"), stage_dir=str(work / "out" / "stage"),
                        backend="stub", model=None, top_k=3, stamp="smoke",
                        offline=True, execute=False, model_profile="dry_run", quiet=True)
print(f"run root: {root}")
EOF

echo
echo "-- 3/3 closed-loop artifact assertions --"
python3 - "$WORK" <<'EOF'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1]) / "out" / "paper+data" / "run_smoke"
gen = json.loads((root / "generator" / "hypotheses.json").read_text())
n_note = gen["run_meta"]["input_diagnostics"].get("context_note_characters") or 0
assert n_note > 0, "generator did NOT receive the dataset schema (context_note empty)"
print(f"PASS  data-aware generation: context_note_characters={n_note}")

wb_path = root / "generator" / "hypotheses_with_verdicts.json"
assert wb_path.exists(), "verdict write-back file missing"
wb = json.loads(wb_path.read_text())
assert wb["n_tested"] >= 1, "no verdict was joined back onto any hypothesis"
print(f"PASS  verdict write-back: {wb['n_tested']}/{wb['n_hypotheses']} tested; "
      f"counts={wb['verdict_counts']}")

assert all("verdict" not in h for h in gen["hypotheses"]), \
    "hypotheses.json was mutated — it must stay the immutable generator artifact"
print("PASS  hypotheses.json unmutated (write-back is a separate artifact)")

for f in ("report.md", "report_detailed.md", "results.json"):
    assert (root / f).exists(), f"missing deliverable: {f}"
print("PASS  deliverables present (report.md, report_detailed.md, results.json)")
EOF

echo
echo "ONKOLOOP_CLOSED_LOOP_SMOKE: passed  (work dir kept at $WORK)"
