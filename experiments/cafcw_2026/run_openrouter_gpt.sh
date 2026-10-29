#!/usr/bin/env bash
# Run the CAFCW paper and paper+data workflows with free models via OpenRouter.
#
# The model is selected at submission time; no application routing is hard-coded here.
# Default: OpenRouter's zero-cost free-model router.
#
# Submit from the RCC login node after exporting OPENROUTER_API_KEY:
#   sbatch --export=ALL experiments/cafcw_2026/run_openrouter_gpt.sh
#
# Useful overrides:
#   RUN_MODES=paper TOP_K=1 sbatch --export=ALL ...
#   OPENROUTER_MODEL='openai/gpt-oss-120b:free' sbatch --export=ALL ...
#
# RUN_MODES accepts: "paper", "paper+data", or "paper paper+data".
# Free routes are accepted by default; paid IDs require ALLOW_PAID_MODELS=1. The requested route is
# recorded in every run's generated model registry and generator configuration.
#SBATCH --job-name=cafcw_free
#SBATCH --partition=tier1q
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --no-requeue
#SBATCH --output=/scratch/suranap/logs/cafcw_free_%j.out
#SBATCH --error=/scratch/suranap/logs/cafcw_free_%j.err
set -euo pipefail

: "${OPENROUTER_API_KEY:?Set OPENROUTER_API_KEY before submitting with sbatch --export=ALL}"

export ONKOLOOP="${ONKOLOOP:-/scratch/suranap/git_dir/OnKoLoop_Sept4/OnKoLoop}"
export PAPER="${PAPER:-/scratch/suranap/OnKoLoop_generated_files/gwasmeta_bundle/GWASMeta.pdf}"
export SUPPLEMENT="${SUPPLEMENT:-/scratch/suranap/OnKoLoop_generated_files/gwasmeta_bundle/GWASMeta_supplementary.pdf}"
export OPENROUTER_MODEL="${OPENROUTER_MODEL:-openrouter/free}"
export OPENROUTER_CONTEXT="${OPENROUTER_CONTEXT:-200000}"
export RUN_MODES="${RUN_MODES:-paper paper+data}"
export TOP_K="${TOP_K:-2}"
export OPENROUTER_TEMPERATURE="${OPENROUTER_TEMPERATURE:-0.25}"
export EXECUTOR_MAX_TOKENS="${EXECUTOR_MAX_TOKENS:-16384}"
export OPENROUTER_RUN_ID="${OPENROUTER_RUN_ID:-openrouter_free_${SLURM_JOB_ID:-manual}_$(date +%Y%m%d_%H%M%S)}"
export RUN_ROOT="$ONKOLOOP/outputs/cafcw2026_openrouter/$OPENROUTER_RUN_ID"
export CONFIG_DIR="$RUN_ROOT/config"
export GENERATOR_CONFIG="$CONFIG_DIR/generator.json"
export MODEL_REGISTRY="$CONFIG_DIR/models.json"
export PUBLIC_DATA="${PUBLIC_DATA:-$RUN_ROOT/public_data/paper_public_data.tsv}"
export PUBLIC_DATA_CACHE="${PUBLIC_DATA_CACHE:-$ONKOLOOP/outputs/public_data/cache}"

export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-/scratch/suranap/micromamba}"
export BIOEXEC_KG="${BIOEXEC_KG:-/scratch/suranap/hypoloop_data/kg_subsets/requirements}"
export BIOEXEC_KG_EXEC="${BIOEXEC_KG_EXEC:-/scratch/suranap/hypoloop_data/kg_subsets/executor}"
export BIOEXEC_LAKE="${BIOEXEC_LAKE:-/scratch/suranap/hypoloop_data/biomni_lake_staged}"
export BIOEXEC_HARMONIZOME="${BIOEXEC_HARMONIZOME:-/scratch/suranap/hypoloop_data/harmonizome}"
export BIOEXEC_RALPH_ROUNDS="${BIOEXEC_RALPH_ROUNDS:-2}"
export BIOEXEC_METHOD_POLICY="${BIOEXEC_METHOD_POLICY:-hybrid}"
export BIOEXEC_ANALYSIS_BACKEND="${BIOEXEC_ANALYSIS_BACKEND:-generic}"
export PYTHONPATH="$ONKOLOOP/pipeline:$ONKOLOOP/generator:/scratch/suranap/hypoloop_data/Biomni${PYTHONPATH:+:$PYTHONPATH}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/cafcw_openrouter_${SLURM_JOB_ID:-manual}}"

# The executor uses the repository's generic OpenAI-compatible client. The generator uses
# LiteLLM's OpenRouter provider. Both credentials come from the same environment variable.
export EXECUTOR_LLM_BACKEND=openrouter
export EXECUTOR_LLM=openrouter-selected
export BIOMNI_CUSTOM_API_KEY="$OPENROUTER_API_KEY"
export BIOMNI_CUSTOM_BASE_URL="${BIOMNI_CUSTOM_BASE_URL:-https://openrouter.ai/api/v1}"

mkdir -p /scratch/suranap/logs "$CONFIG_DIR" "$MPLCONFIGDIR" "$(dirname "$PUBLIC_DATA")"

test -s "$PAPER" || { echo "Missing paper: $PAPER" >&2; exit 1; }
test -s "$SUPPLEMENT" || { echo "Missing supplement: $SUPPLEMENT" >&2; exit 1; }
test -s "$ONKOLOOP/pipeline/models.yaml" || { echo "Missing repository model registry" >&2; exit 1; }
test -s "$ONKOLOOP/generator/configs/cafcw_five_model.json" || { echo "Missing CAFCW generator config" >&2; exit 1; }
case " $RUN_MODES " in
  *" paper "*|*" paper+data "*) ;;
  *) echo "RUN_MODES must contain paper and/or paper+data: $RUN_MODES" >&2; exit 2 ;;
esac
for mode in $RUN_MODES; do
  case "$mode" in paper|paper+data) ;; *) echo "Invalid mode in RUN_MODES: $mode" >&2; exit 2 ;; esac
done
case "$OPENROUTER_MODEL" in
  openrouter/free|*:free) ;;
  *)
    if test "${ALLOW_PAID_MODELS:-0}" != 1; then
    echo "Refusing non-free model '$OPENROUTER_MODEL'. Use openrouter/free or a model ending in :free." >&2
    exit 2
    fi
    ;;
esac

eval "$(micromamba shell hook --shell bash)"
micromamba activate hypoLoop_gpu
export LD_LIBRARY_PATH="$(python -c 'import sys; print(sys.prefix)')/lib:${LD_LIBRARY_PATH:-}"

# Build per-run configs from the repository configs. This keeps model selection configurable
# without changing global roles or adding a GPT-specific branch to application code.
python - "$ONKOLOOP/pipeline/models.yaml" "$MODEL_REGISTRY" \
  "$ONKOLOOP/generator/configs/cafcw_five_model.json" "$GENERATOR_CONFIG" <<'PY'
import json
import os
import sys
from pathlib import Path

import yaml

registry_source, registry_target, config_source, config_target = map(Path, sys.argv[1:])
model = os.environ["OPENROUTER_MODEL"]
temperature = float(os.environ["OPENROUTER_TEMPERATURE"])

registry = yaml.safe_load(registry_source.read_text())
registry["models"]["openrouter-selected"] = {
    "backend": "openrouter",
    "model": model,
    "ctx": int(os.environ["OPENROUTER_CONTEXT"]),
    "sovereign": False,
    "notes": "runtime-selected model via OpenRouter; cloud inference",
}
registry_target.write_text(json.dumps(registry, indent=2) + "\n")

cfg = json.loads(config_source.read_text())
cfg["project_name"] = f"cafcw2026_openrouter_{model.replace('/', '_').replace('~', 'latest_')}"
cfg["provider"] = "litellm"
cfg["model_profile"] = "api_best_available"
cfg["models"].update({
    "remote_general": f"openrouter/{model}",
    "remote_reasoning": f"openrouter/{model}",
    "remote_bio": f"openrouter/{model}",
    "remote_fast": f"openrouter/{model}",
})
cfg["litellm"] = {"temperature": temperature, "max_tokens": int(os.environ["EXECUTOR_MAX_TOKENS"]), "timeout": 180}
cfg["limits"]["max_hypotheses_per_agent"] = 1
cfg["runtime"]["critic_fallback"] = "fail"
config_target.write_text(json.dumps(cfg, indent=2) + "\n")
PY
export BIOEXEC_MODELS="$MODEL_REGISTRY"

# Public catalogue availability check; this endpoint does not validate the API key.
python - <<'PY'
import json
import os
import urllib.request

model = os.environ["OPENROUTER_MODEL"]
base = os.environ["BIOMNI_CUSTOM_BASE_URL"].rstrip("/")
request = urllib.request.Request(
    f"{base}/models",
    headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
)
with urllib.request.urlopen(request, timeout=30) as response:
    payload = json.load(response)
ids = {str(row.get("id", "")) for row in payload.get("data", [])}
if model not in ids:
    raise SystemExit(f"OpenRouter model is not available to this key: {model}")
print(f"OPENROUTER OK: {model} is listed; key validity is not established; no completion tokens spent")
PY

echo "RUN ID:       $OPENROUTER_RUN_ID"
echo "MODEL:        $OPENROUTER_MODEL"
echo "MODES:        $RUN_MODES"
echo "METHOD:       $BIOEXEC_METHOD_POLICY"
echo "OUTPUT ROOT:  $RUN_ROOT"
echo "CLOUD NOTICE: the paper, supplement, prompts, and paper+data table are sent to OpenRouter."

if [[ " $RUN_MODES " == *" paper+data "* ]] && ! test -s "$PUBLIC_DATA"; then
  python "$ONKOLOOP/generator/scripts/resolve_paper_public_data.py" \
    --paper "$PAPER" --out-dir "$(dirname "$PUBLIC_DATA")" --cache-dir "$PUBLIC_DATA_CACHE"
fi

cd "$ONKOLOOP/pipeline"
PROMPT_PAPER='CAFCW 2026 OpenRouter reference run. Generate paper-grounded, computationally testable cancer hypotheses from GWASMeta and its supplement. Separate source claims, alternative mechanisms, confounders, decisive tests, known evidence, and speculation. Do not infer biological truth from model scores.'
PROMPT_DATA='CAFCW 2026 OpenRouter paper-plus-data reference run. Analyze GWASMeta and its supplement with the fixed NHGRI-EBI GWAS Catalog table resolved from the paper. Use relation labels to separate source-publication recuration from phenotype-matched other publications; external comparison is not automatically independent replication. This is curated GWAS association data, not individual-level data or RNA-seq. Verify loci, effects, and P values, and mark unavailable mechanistic tests inconclusive. Keep source claims, computed checks, literature context, and speculation separate.'

for mode in $RUN_MODES; do
  safe_mode="${mode//+/_}"
  stamp="${OPENROUTER_RUN_ID}_${safe_mode}"
  out_root="$RUN_ROOT/$safe_mode"
  run_dir="$out_root/$mode/run_$stamp"
  prompt="$PROMPT_PAPER"
  if test "$mode" = paper+data; then
    test -s "$PUBLIC_DATA" || { echo "Missing resolved public data: $PUBLIC_DATA" >&2; exit 1; }
    prompt="$PROMPT_DATA"
  fi

  command=(python -m biomedical_executor.coscientist.cli
    --mode "$mode"
    --paper "$PAPER"
    --supplement "$SUPPLEMENT"
    --prompt "$prompt"
    --backend openrouter
    --model openrouter-selected
    --method-policy "$BIOEXEC_METHOD_POLICY"
    --generator-config "$GENERATOR_CONFIG"
    --model-profile api_best_available
    --top-k "$TOP_K"
    --stamp "$stamp"
    --out-dir "$out_root")
  if test "$mode" = paper+data; then
    command+=(--data "$PUBLIC_DATA")
  fi

  echo "START: $mode"
  "${command[@]}"
  test -s "$run_dir/report.md"
  test -s "$run_dir/report.pdf"
  test -s "$run_dir/report_detailed.md"
  test -s "$run_dir/report_detailed.pdf"
  test -s "$run_dir/generator/hypotheses.json"
  echo "COMPLETE: $mode | $run_dir"
done

echo "OPENROUTER FREE RUN COMPLETE: $RUN_ROOT"
