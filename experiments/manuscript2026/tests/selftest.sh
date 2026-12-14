#!/usr/bin/env bash
# End-to-end offline self-test: fake Ollama server + synthetic fixtures -> every runner ->
# collect.py -> make_figures.py. No GPU, keys or internet. Numbers are meaningless by design.
#   bash experiments/manuscript2026/tests/selftest.sh [workdir]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
W="${1:-$(mktemp -d "${TMPDIR:-/tmp}/ms_selftest.XXXX")}"; mkdir -p "$W"
PY="${PYTHON:-python3}"
export PYTHONPATH="$REPO/generator" MPLBACKEND=Agg
PORT=$((30000 + RANDOM % 20000)); export OLLAMA_HOST="127.0.0.1:$PORT"
export no_proxy="localhost,127.0.0.1" NO_PROXY="localhost,127.0.0.1"
"$PY" "$HERE/tests/fake_ollama.py" "$PORT" & SRV=$!
trap 'kill $SRV 2>/dev/null || true' EXIT
for _ in $(seq 1 30); do
  "$PY" -c "import os, sys, urllib.request; sys.exit(0 if urllib.request.urlopen(f'http://{os.environ[\"OLLAMA_HOST\"]}/api/tags', timeout=2).status == 200 else 1)" 2>/dev/null && break
  sleep 0.5
done
"$PY" "$HERE/tests/make_fixtures.py" "$W" >/dev/null
export MS_MODELS_TSV="$W/models.tsv" MS_JUDGE_JSON="$W/judge.json" MS_PRICES="$W/prices.json"
export ONKO_DATA_ROOT="$W/data" MS_RESULTS="$W/results" PUBLIC_DATA_DIR="$W/data/public"
cd "$HERE"
for m in small large frontier; do
  "$PY" run_hypotheses.py --model "$m" --paper "$REPO/manuscript/ido1.pdf" --paper "$REPO/manuscript/neoantigen.pdf" \
        --reps 2 --no-internet >"$W/hyp_$m.log" 2>&1 || { tail -30 "$W/hyp_$m.log"; exit 1; }
  "$PY" run_scifact.py --model "$m" >"$W/sf_$m.log" 2>&1 || { tail -20 "$W/sf_$m.log"; exit 1; }
  "$PY" run_pbench.py --model "$m" >"$W/pb_$m.log" 2>&1 || { tail -20 "$W/pb_$m.log"; exit 1; }
  "$PY" run_biomnibench.py --model "$m" >"$W/bm_$m.log" 2>&1 || { tail -20 "$W/bm_$m.log"; exit 1; }
  "$PY" run_biodsa1k.py --model "$m" >"$W/bd_$m.log" 2>&1 || { tail -20 "$W/bd_$m.log"; exit 1; }
  grep -h "^DONE" "$W"/*_"$m".log
done
# resume: a second call must skip finished cells
"$PY" run_hypotheses.py --model small --paper "$REPO/manuscript/ido1.pdf" --reps 2 --no-internet | grep -c "\[skip\]" \
  | grep -qx 2 && echo "resume OK"
"$PY" validate_claims.py --out "$W/tables"
# Offline there is no KG or literature, so every claim is 'not_found'. Assign test statuses
# (test only) so the validation figure's colours and panels are exercised.
"$PY" - "$W/tables/claim_validation.csv" <<'EOF'
import sys, pandas as pd
df = pd.read_csv(sys.argv[1]); st = ["confirmed", "partial", "not_found", "contradicted"]
df["status"] = [st[i % 4] for i in range(len(df))]
df["n_kg_relations"] = [1 if s == "confirmed" else 0 for s in df.status]
df["kg_relations"] = ["IDO1 -ASSOCIATED_WITH-> AHR" if s == "confirmed" else "" for s in df.status]
df["literature_assessment"] = [{"confirmed": "supports", "contradicted": "contradicts", "partial": "mixed"}.get(s, "not assessed") for s in df.status]
df.to_csv(sys.argv[1], index=False)
EOF
"$PY" collect.py tables --out "$W/tables"
"$PY" collect.py review-sheets --out "$W/review" --top 2
"$PY" make_figures.py --tables "$W/tables" --out "$W/figures" --registry "$W/models.tsv" --with-rationale \
      --only 1,2,3,3b,4,5,6,S1
ls "$W/figures"
echo "SELFTEST PASS: $W"
