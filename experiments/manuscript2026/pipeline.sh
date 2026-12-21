#!/usr/bin/env bash
# Two-stage study: benchmark every model on SciFact + BioDSA-1K, then run the top 3 on the IDO1 paper.
#
#   bash experiments/manuscript2026/pipeline.sh all        # stage 1 now; stage 2 starts by itself when stage 1 ends
#   bash experiments/manuscript2026/pipeline.sh benchmark  # stage 1 only
#   bash experiments/manuscript2026/pipeline.sh status     # progress per model
#   bash experiments/manuscript2026/pipeline.sh select     # rank models now (login node)
#   bash experiments/manuscript2026/pipeline.sh run-top    # stage 2 by hand: top models -> IDO1 hypotheses
#   bash experiments/manuscript2026/pipeline.sh judge      # phase 2: one judge job scores all saved IDO1 cards
#
# Options (env): MS_MODELS (default all enabled in models.tsv)  MS_TOP_K (3)
#   MS_SCIFACT_N (200 claim-abstract pairs)  MS_BIODSA_N (60 tasks)  -- the same fixed, label-stratified
#   subset for every model; set to 0 for the full sets (slow on free tiers)
#   MS_IDO1 (default <repo>/manuscript/ido1.pdf)  MS_REPS (3 replicate runs on IDO1)
# Free tiers have daily caps: a job that hits one stops cleanly ("quota_exhausted"). Run `pipeline.sh
# benchmark` again the next day; finished items are skipped. Stage 2 only ranks models whose benchmark
# coverage is >= 90% of the best-covered model, so partial runs are not ranked unfairly.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ONKOLOOP="$(cd "$HERE/../.." && pwd)"; export ONKOLOOP
source "$ONKOLOOP/experiments/hpc/paths.sh"
PY="$ONKOLOOP_ENV_PREFIX/bin/python"; [[ -x "$PY" ]] || PY=python3
export PYTHONPATH="$ONKOLOOP/generator"
MS_ROOT="$ONKO_HPC_ROOT/manuscript2026"; export MS_RESULTS="$MS_ROOT/results"
SEL="$MS_ROOT/selection"; mkdir -p "$SEL" "$MS_ROOT/logs"
MODELS="${MS_MODELS:-all}"; K="${MS_TOP_K:-3}"
IDO1="${MS_IDO1:-$ONKOLOOP/manuscript/ido1.pdf}"
SF_N="${MS_SCIFACT_N:-200}"; BD_N="${MS_BIODSA_N:-60}"
lim() { (( $1 > 0 )) && echo "--limit $1" || echo ""; }

benchmark() {
  echo "== Stage 1: SciFact ($([[ $SF_N == 0 ]] && echo all || echo $SF_N) pairs) + BioDSA-1K ($([[ $BD_N == 0 ]] && echo all || echo $BD_N) tasks), models: $MODELS"
  local before after new_ids prev_ids merged
  before=$(wc -l <"$MS_ROOT/submitted.tsv" 2>/dev/null || echo 0)
  MS_ARGS_SCIFACT="$(lim "$SF_N")" MS_ARGS_BIODSA="$(lim "$BD_N")" \
    bash "$HERE/submit.sh" --tasks scifact,biodsa --models "$MODELS"
  after=$(wc -l <"$MS_ROOT/submitted.tsv")
  new_ids="$(tail -n $((after - before)) "$MS_ROOT/submitted.tsv" | cut -f2 | grep -E '^[0-9]+$' | paste -sd: - || true)"
  if [[ "$MODELS" != "all" && -s "$SEL/stage1_jobs.txt" ]]; then
    prev_ids="$(cat "$SEL/stage1_jobs.txt")"
    merged="$(printf '%s\n' "${prev_ids//:/$'\n'}" "${new_ids//:/$'\n'}" | grep -E '^[0-9]+$' | awk '!seen[$0]++' | paste -sd: -)"
    printf '%s\n' "$merged" >"$SEL/stage1_jobs.txt"
  else
    printf '%s\n' "$new_ids" >"$SEL/stage1_jobs.txt"
  fi
  echo "Stage-1 job IDs: $(cat "$SEL/stage1_jobs.txt")"
}

status() {
  "$PY" - "$MS_RESULTS" <<'PY'
import json, sys
from pathlib import Path
sys.path.insert(0, __import__("os").environ["ONKOLOOP"] + "/experiments/manuscript2026")
import common
res = Path(sys.argv[1])
def info(task, key):
    p = res / task / key
    n = len({json.loads(l).get("pair_id") or json.loads(l).get("task_id") for l in (p / "predictions.jsonl").read_text().splitlines() if l.strip()}) if (p / "predictions.jsonl").is_file() else 0
    try: st = json.loads((p / "run_record.json").read_text())["status"]
    except Exception: st = "running/not run" if n else "not run"
    return f"{n:>4} {st:<16}"
print(f"{'model':22s} {'SciFact':>21} {'BioDSA-1K':>21}  IDO1 runs")
for key in common.load_registry():
    ido = sum(1 for r in (res / "hypotheses" / "ido1" / key).glob("rep*/run_record.json")
              if json.loads(r.read_text()).get("status") == "ok") if (res / "hypotheses" / "ido1" / key).is_dir() else 0
    print(f"{key:22s} {info('scifact', key)}  {info('biodsa1k', key)}  {ido}")
PY
  squeue -u "$USER" -h -o '%.10i %.30j %.8T %.10M %R' 2>/dev/null | grep ms_ || true
}

select_models() {
  "$PY" "$HERE/select_top.py" --k "$K" --results "$MS_RESULTS"
}

run_top() {
  [[ -s "$SEL/top_models.txt" ]] || select_models
  local top; top="$(paste -sd, "$SEL/top_models.txt")"
  [[ -n "$top" ]] || { echo "No top models selected yet." >&2; exit 1; }
  echo "== Stage 2: IDO1 hypotheses with top $K: $top"
  MS_PAPERS="$IDO1" MS_REPS="${MS_REPS:-3}" bash "$HERE/submit.sh" --tasks hypotheses --models "$top"
}

case "${1:-help}" in
  benchmark) benchmark ;;
  status) status ;;
  select) select_models ;;
  run-top) run_top ;;
  select-and-run) select_models && run_top ;;
  judge)
    # Phase 2: one job loads only the judge model (judge.json) and scores every saved IDO1 card.
    JKEY="${MS_JUDGE_KEY:-$("$PY" - <<'PYJ'
import json, os, sys
sys.path.insert(0, os.environ["ONKOLOOP"] + "/experiments/manuscript2026")
import common
j = common.load_judge()
keys = [k for k, m in common.load_registry().items() if m.backend == "ollama" and m.model == j["model"]]
print(keys[0] if keys else "")
PYJ
)}"
    [[ -n "$JKEY" ]] || { echo "judge.json model is not a local model in models.tsv; set MS_JUDGE_KEY" >&2; exit 1; }
    echo "== Phase 2: judging all saved hypotheses with $JKEY"
    MS_ARGS_JUDGE="${MS_ARGS_JUDGE:-}" bash "$HERE/submit.sh" --tasks judge --models "$JKEY" ;;
  all)
    benchmark
    DEP="$(cat "$SEL/stage1_jobs.txt")"
    [[ -n "$DEP" ]] || { echo "No stage-1 jobs were submitted." >&2; exit 1; }
    # Stage 2 waits for every stage-1 job (afterany: also runs if some stopped on a quota).
    JID=$(sbatch --parsable ${MS_ACCOUNT:+--account=$MS_ACCOUNT} --partition="${ONKO_KG_SLURM_PARTITION:?set ONKO_KG_SLURM_PARTITION}" \
          --cpus-per-task=1 --mem=4G --time=00:30:00 --dependency="afterany:$DEP" --kill-on-invalid-dep=yes \
          --job-name=ms_select_top --output="$MS_ROOT/logs/%x_%j.out" --export=ALL \
          --wrap "bash '$HERE/pipeline.sh' select-and-run")
    echo "Stage 2 (select top $K -> IDO1) queued as job $JID; it starts when all stage-1 jobs finish."
    echo "If a free-tier quota stops stage 1 early, stage 2 will report which models are incomplete;"
    echo "then run 'pipeline.sh benchmark' again later and 'pipeline.sh select-and-run' when coverage is complete." ;;
  *) sed -n 2,17p "$0" ;;
esac
