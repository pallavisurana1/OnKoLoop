#!/usr/bin/env bash
# Provision and test the optional ClawBio RNA-seq executor in the active environment.
# This is intentionally opt-in: the standard local PyDESeq2 executor remains dependency-light.
set -euo pipefail
: "${PYTHON_BIN:=python3}"

if [[ "${1:-}" == "--install" ]]; then
  if ! "$PYTHON_BIN" -c 'import clawbio' 2>/dev/null; then
    echo "ClawBio is absent; provisioning the versioned local skill library..."
    "$PYTHON_BIN" -m pip install --disable-pip-version-check "clawbio>=0.5,<0.6"
  fi
elif [[ -n "${1:-}" ]]; then
  echo "Usage: $0 [--install]" >&2
  exit 2
fi

"$PYTHON_BIN" -c 'import clawbio' >/dev/null || { echo "ClawBio is not installed; run 00_check_clawbio.sh --install" >&2; exit 1; }
# Probe the exact bundled script the OnKoLoop adapter invokes. The full end-to-end test uses
# real local counts/metadata and writes into the selected timestamped run directory.
"$PYTHON_BIN" -c 'import importlib.resources as r; print(r.files("clawbio").joinpath("skills", "rnaseq-de", "rnaseq_de.py"))' \
  >/tmp/onkoloop_clawbio_rnaseq_script.txt
CLAWBIO_RNASEQ_SCRIPT="$(cat /tmp/onkoloop_clawbio_rnaseq_script.txt)"
"$PYTHON_BIN" "$CLAWBIO_RNASEQ_SCRIPT" --help >/tmp/onkoloop_clawbio_rnaseq_help.log 2>&1 || {
  tail -80 /tmp/onkoloop_clawbio_rnaseq_help.log >&2
  exit 1
}
echo "ClawBio RNA-seq skill ready: registered command and input contract available"
