#!/usr/bin/env bash
# One-time, idempotent install of a self-contained Ollama binary plus model weights,
# shared by the team under GeomicVar. Runs on the login node; no GPU needed to download.
set -euo pipefail

TOOLS_ROOT="${ONKO_OLLAMA_ROOT:-/lus/grand/projects/GeomicVar/onkoloop_tools/ollama}"
export OLLAMA_MODELS="${OLLAMA_MODELS:-/lus/grand/projects/GeomicVar/onkoloop_tools/ollama_models}"
read -r -a MODELS <<<"${ONKO_OLLAMA_MODEL_TAGS:-qwen2.5:32b qwen3:30b-a3b qwen3:32b deepseek-r1:32b gpt-oss:20b gemma3:27b mistral-small3.2:24b nomic-embed-text:latest}"

umask 0002

# Bypass the login node's http_proxy for localhost, or local ollama calls fail.
export no_proxy="localhost,127.0.0.1,${no_proxy:-}"
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"
mkdir -p "$TOOLS_ROOT" "$OLLAMA_MODELS"

if [[ ! -x "$TOOLS_ROOT/bin/ollama" ]]; then
  echo "Installing ollama into $TOOLS_ROOT ..."
  # Releases ship as .tar.zst now, not .tgz. GNU tar >= 1.31 extracts it via --zstd.
  TARBALL="$(mktemp -p "${TMPDIR:-/tmp}" ollama-linux-amd64.XXXXXX.tar.zst)"
  trap 'rm -f "$TARBALL"' EXIT
  curl -fL https://github.com/ollama/ollama/releases/latest/download/ollama-linux-amd64.tar.zst -o "$TARBALL"
  tar -C "$TOOLS_ROOT" --zstd -xf "$TARBALL"
  trap - EXIT
  rm -f "$TARBALL"
else
  echo "ollama already installed at $TOOLS_ROOT/bin/ollama, skipping download."
fi

export PATH="$TOOLS_ROOT/bin:$PATH"
export LD_LIBRARY_PATH="$TOOLS_ROOT/lib/ollama:${LD_LIBRARY_PATH:-}"
ollama --version

OLLAMA_PORT="${OLLAMA_SETUP_PORT:-39127}"
export OLLAMA_HOST="127.0.0.1:$OLLAMA_PORT"
echo "Starting a temporary (CPU-only) ollama serve on $OLLAMA_HOST to pull weights ..."
ollama serve >"$TOOLS_ROOT/setup_ollama_serve.log" 2>&1 &
OLLAMA_PID=$!
cleanup() { kill "$OLLAMA_PID" 2>/dev/null || true; }
trap cleanup EXIT

probe="import sys, urllib.request
try: sys.exit(0 if urllib.request.urlopen('http://$OLLAMA_HOST/api/tags', timeout=3).status == 200 else 1)
except Exception: sys.exit(1)"
for _ in $(seq 1 60); do
  sleep 1
  python3 -c "$probe" && break
done
python3 -c "$probe" || { echo "Temporary ollama server did not start" >&2; exit 1; }

PULLED="$(ollama list | awk 'NR>1 {print $1}')"
for model in "${MODELS[@]}"; do
  if grep -qxF "$model" <<<"$PULLED"; then
    echo "Already pulled: $model"
  else
    echo "Pulling $model into $OLLAMA_MODELS ..."
    ollama pull "$model"
  fi
done

echo "Done. Models available under OLLAMA_MODELS=$OLLAMA_MODELS:"
ollama list
