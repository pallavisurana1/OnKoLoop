#!/usr/bin/env bash
# One-time preparation on a Randi LOGIN node (needs internet): keys, packages, benchmark data,
# model checks, and pulling any missing Ollama weights. Safe to re-run.
#
#   bash experiments/manuscript2026/prepare.sh            # everything
#   bash experiments/manuscript2026/prepare.sh --no-pull  # skip downloading Ollama weights
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ONKOLOOP="$(cd "$HERE/../.." && pwd)"; export ONKOLOOP
source "$ONKOLOOP/experiments/hpc/paths.sh"
PULL=1; [[ "${1:-}" == --no-pull ]] && PULL=0
PY="$ONKOLOOP_ENV_PREFIX/bin/python"
export PYTHONPATH="$ONKOLOOP/generator"

echo "== 1/5 API keys"
SECRETS="${MS_SECRETS:-/scratch/$USER/onkoloop_secrets.env}"
if [[ ! -f "$SECRETS" ]]; then
  umask 077
  cat >"$SECRETS" <<'EOF'
# API keys for manuscript2026 jobs. Keep this file private (chmod 600); never commit it.
export OPENROUTER_API_KEY=""
export NVIDIA_NIM_API_KEY=""
# Google AI Studio (free tier): https://aistudio.google.com/apikey
export GEMINI_API_KEY=""
# Only if the BiomniBench-DA dataset is gated on Hugging Face:
export HF_TOKEN=""
EOF
  echo "  Created $SECRETS - add your keys, then re-run this script."; exit 0
fi
chmod 600 "$SECRETS"
# shellcheck disable=SC1090
source "$SECRETS"
[[ -n "${OPENROUTER_API_KEY:-}" ]] || echo "  WARNING: OPENROUTER_API_KEY is empty (OpenRouter models will fail)"
[[ -n "${NVIDIA_NIM_API_KEY:-}" ]] || echo "  WARNING: NVIDIA_NIM_API_KEY is empty (NIM models and the NIM judge will fail)"
[[ -n "${GEMINI_API_KEY:-}" ]] || echo "  WARNING: GEMINI_API_KEY is empty (Gemini models will fail; add export GEMINI_API_KEY=... to $SECRETS)"

echo "== 2/5 Python packages"
"$PY" -m pip install -q "litellm>=1.70" huggingface_hub scikit-learn scipy statsmodels matplotlib
"$PY" -c "import litellm, huggingface_hub, sklearn, statsmodels, onkoloop; print('  imports OK')"

echo "== 3/5 Benchmark data (cached under $ONKO_DATA_ROOT)"
cd "$HERE"
"$PY" run_scifact.py --download-only
"$PY" run_pbench.py --download-only
"$PY" run_biomnibench.py --download-only | tail -40 || echo "  BiomniBench-DA download failed (gated? set HF_TOKEN and accept the dataset terms on huggingface.co)"
PUBLIC_DATA_DIR="${PUBLIC_DATA_DIR:-$ONKO_DATA_ROOT/public}" "$PY" run_biodsa1k.py --download-only | tail -40 \
  || echo "  BioDSA-1K download failed (check HF access); cBioPortal studies go to \$PUBLIC_DATA_DIR/cbioportal"

echo "== 4/5 Model IDs, keys and prices"
"$PY" check_models.py --ping || echo "  Fix the problems above (edit models.tsv / judge.json) before submitting."

echo "== 5/5 Local Ollama weights"
MISSING="$("$PY" - <<'PY'
import common, os
models = [m.model for m in common.load_registry().values() if m.backend == "ollama"] + ["nomic-embed-text"]
have = common.pulled_ollama_tags() or set()
print(" ".join(m for m in models if m not in have and f"{m}:latest" not in have))
PY
)"
if [[ -z "$MISSING" ]]; then echo "  all local models pulled"
elif (( PULL )); then
  echo "  pulling: $MISSING  (70B+ models are 40-70 GB each)"
  ONKO_OLLAMA_MODEL_TAGS="$MISSING" bash "$ONKOLOOP/experiments/hpc/setup_ollama.sh"
else echo "  not pulled: $MISSING"; fi
echo
echo "Ready. Next: bash experiments/manuscript2026/submit.sh --dry-run   then without --dry-run"
