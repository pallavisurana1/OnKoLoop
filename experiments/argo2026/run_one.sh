#!/usr/bin/env bash
# Run OnKoLoop's paper workflow through ONE Argo-proxied frontier model.
# Plain script, not a PBS job: Argo calls are network-only. Run on the login node where
# the argo-proxy tunnel is open (see README.md).
#
# Required: ARGO_MODEL_ID, ARGO_BASE_URL, PAPER
# Optional: BENCH_MODE, TOP_K, METHOD_POLICY, DATA, RUN_ROOT, PROMPT
set -euo pipefail

: "${ARGO_MODEL_ID:?set ARGO_MODEL_ID to an id from the check_argo.sh output}"
: "${ARGO_BASE_URL:?export ARGO_BASE_URL=http://localhost:<port>/v1 first (see README.md)}"
: "${PAPER:?set PAPER=/path/to/paper.pdf}"
export ARGO_API_KEY="${ARGO_API_KEY:-placeholder}"  # any non-empty value works

# Avoid OpenBLAS thread crashes on this heavily loaded login node.
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Bypass the login node's http_proxy for localhost, or requests to the tunnel fail.
export no_proxy="localhost,127.0.0.1,${no_proxy:-}"
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"

BENCH_MODE="${BENCH_MODE:-paper}"
case "$BENCH_MODE" in paper|paper+data) ;; *) echo "Invalid BENCH_MODE=$BENCH_MODE" >&2; exit 2 ;; esac
TOP_K="${TOP_K:-2}"
METHOD_POLICY="${METHOD_POLICY:-hybrid}"
case "$METHOD_POLICY" in validated|hybrid|agentic) ;; *) echo "Invalid METHOD_POLICY=$METHOD_POLICY" >&2; exit 2 ;; esac
if test "$BENCH_MODE" = paper+data; then
  : "${DATA:?BENCH_MODE=paper+data requires DATA=/path/to/data}"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ONKOLOOP="${ONKOLOOP:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
export PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator${PYTHONPATH:+:$PYTHONPATH}"

MODEL_SLUG="$(tr ':/. ' '____' <<<"$ARGO_MODEL_ID" | tr -cd '[:alnum:]_-')"
STAMP="${RUN_STAMP:-argo2026_${MODEL_SLUG}_$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-$ONKOLOOP/outputs/argo2026/$STAMP}"
CONFIG_DIR="$RUN_ROOT/config"
STATUS_DIR="$RUN_ROOT/status"
GENERATOR_CONFIG="$CONFIG_DIR/generator.json"
MODEL_REGISTRY="$CONFIG_DIR/models.json"
STATUS_FILE="$STATUS_DIR/${BENCH_MODE//+/_}_${MODEL_SLUG}.json"
TASK_OUT_ROOT="$RUN_ROOT/${BENCH_MODE//+/_}/cells/$MODEL_SLUG"
RUN_DIR="$TASK_OUT_ROOT/$BENCH_MODE/run_$STAMP"
mkdir -p "$CONFIG_DIR" "$STATUS_DIR"

REGISTRY_KEY="argo-$MODEL_SLUG"

echo "MODEL:   $ARGO_MODEL_ID (registry key $REGISTRY_KEY)"
echo "MODE:    $BENCH_MODE"
echo "METHOD:  $METHOD_POLICY"
echo "OUTPUT:  $RUN_ROOT"

# Confirm the model id is real before spending any tokens. Bypass the proxy for localhost.
python3 - "$ARGO_BASE_URL" "$ARGO_MODEL_ID" <<'PY'
import json, sys, urllib.request
base, model = sys.argv[1].rstrip("/"), sys.argv[2]
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
with opener.open(f"{base}/models", timeout=30) as response:
    payload = json.load(response)
ids = {str(row.get("id", "")) for row in payload.get("data", [])}
if model not in ids:
    raise SystemExit(f"Argo model is not in the live catalog: {model}. Run check_argo.sh to see valid ids.")
print(f"ARGO OK: {model} is listed in the live catalog")
PY

# Add one entry to a copy of pipeline/models.yaml. sovereign=false: Argo forwards to
# real OpenAI/Anthropic infra outside ANL, like the other cloud entries in that file.
python3 - "$ONKOLOOP/pipeline/models.yaml" "$MODEL_REGISTRY" "$REGISTRY_KEY" "$ARGO_MODEL_ID" "$ARGO_BASE_URL" <<'PY'
import json, sys
from pathlib import Path
import yaml

registry_source, registry_target, key, model, base_url = sys.argv[1:]
registry = yaml.safe_load(Path(registry_source).read_text())
registry["models"][key] = {
    "backend": "argo",
    "model": model,
    "base_url": base_url,
    "ctx": 128000,
    "sovereign": False,
    "api_key_env": "ARGO_API_KEY",
    "notes": "argo2026 frontier benchmark; runtime-selected via check_argo.sh",
}
Path(registry_target).write_text(json.dumps(registry, indent=2) + "\n")
PY

# Resolve api_base/api_key/model into literal values (the config loader doesn't expand ${VAR}).
python3 - "$ONKOLOOP/generator/configs/argo_frontier.json" "$GENERATOR_CONFIG" \
  "$ARGO_MODEL_ID" "$ARGO_BASE_URL" "$ARGO_API_KEY" <<'PY'
import json, sys, os
from pathlib import Path

source, target, model, base_url, api_key = sys.argv[1:]
cfg = json.loads(Path(source).read_text())
cfg.pop("_comment", None)
cfg["project_name"] = f"argo2026_{model.replace('/', '_').replace(':', '_')}"
cfg["models"].update({
    "remote_general": f"openai/{model}",
    "remote_reasoning": f"openai/{model}",
    "remote_bio": f"openai/{model}",
    "remote_fast": f"openai/{model}",
})
judge_model = os.environ.get("ONKO_LOOP_JUDGE_MODEL")
if not judge_model:
    raise SystemExit("Set ONKO_LOOP_JUDGE_MODEL to the same Argo judge model for every sweep cell")
cfg["judge"] = {"provider": "litellm", "model": judge_model if judge_model.startswith("openai/") else f"openai/{judge_model}"}
cfg["semantic_scholar"] = {"enabled": True}
cfg["litellm"]["api_base"] = base_url
cfg["litellm"]["api_key"] = api_key
Path(target).write_text(json.dumps(cfg, indent=2) + "\n")
PY

export BIOEXEC_MODELS="$MODEL_REGISTRY"
export EXECUTOR_LLM_BACKEND=argo
export EXECUTOR_LLM="$REGISTRY_KEY"
export BIOEXEC_METHOD_POLICY="$METHOD_POLICY"

PROMPT="${PROMPT:-Argo 2026 frontier-model reference run. Generate paper-grounded, computationally testable cancer hypotheses. Separate source claims, alternative mechanisms, confounders, decisive tests, known evidence, and speculation. Do not infer biological truth from model scores.}"

CURRENT_STATUS=running
write_status() {
  STATUS_VALUE="$1" EXIT_VALUE="$2" python3 - <<'PY'
import json, os
from datetime import datetime, timezone
from pathlib import Path
Path(os.environ["STATUS_FILE"]).write_text(json.dumps({
    "mode": os.environ["BENCH_MODE"], "model_key": os.environ["REGISTRY_KEY"],
    "model_tag": os.environ["ARGO_MODEL_ID"], "method_key": os.environ["METHOD_POLICY"],
    "run_stamp": os.environ["STAMP"], "run_dir": os.environ["RUN_DIR"],
    "status": os.environ["STATUS_VALUE"], "exit_code": int(os.environ["EXIT_VALUE"]),
    "updated_utc": datetime.now(timezone.utc).isoformat(),
}, indent=2) + "\n")
PY
}
cleanup() {
  rc=$?
  if test "$CURRENT_STATUS" != complete; then write_status failed "$rc"; fi
  exit "$rc"
}
export STATUS_FILE BENCH_MODE REGISTRY_KEY ARGO_MODEL_ID METHOD_POLICY STAMP RUN_DIR
trap cleanup EXIT
write_status running 0

cd "$ONKOLOOP/pipeline"
CMD=(python3 -m biomedical_executor.coscientist.cli --mode "$BENCH_MODE" --paper "$PAPER"
  --prompt "$PROMPT" --backend argo --model "$REGISTRY_KEY"
  --generator-config "$GENERATOR_CONFIG" --method-policy "$METHOD_POLICY"
  --model-profile api_best_available --top-k "$TOP_K" --stamp "$STAMP" --out-dir "$TASK_OUT_ROOT")
if test "$BENCH_MODE" = paper+data; then
  CMD+=(--data "$DATA")
fi
"${CMD[@]}"

test -s "$RUN_DIR/report.md"
test -s "$RUN_DIR/report.pdf"
test -s "$RUN_DIR/report_detailed.md"
test -s "$RUN_DIR/report_detailed.pdf"
test -s "$RUN_DIR/generator/hypotheses.json"

CURRENT_STATUS=complete
write_status complete 0
echo "ARGO2026_RUN: COMPLETE | mode=$BENCH_MODE | model=$ARGO_MODEL_ID | run_dir=$RUN_DIR"
