#!/usr/bin/env bash
# Prints every external resource the study needs, where common.sh resolved it, and whether it exists.
# Run on the cluster:  bash steps/step0_setup/find_resources.sh      (paste the output if anything says MISSING)
source "${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}/steps/common.sh"
chk() { if [ -e "$2" ]; then printf '  OK       %-22s %s\n' "$1" "$2"; else printf '  MISSING  %-22s %s\n' "$1" "$2"; fi; }
echo "ONKOLOOP=$ONKOLOOP  TOOLS=$TOOLS"
chk GWAS_PAPER "$GWAS_PAPER"; chk pairs.tsv "$PAIRS_STAGE/pairs.tsv"
chk harmonizome.sqlite "$BIOEXEC_HARMONIZOME/harmonizome.sqlite"
chk KG_requirements "$BIOEXEC_KG"; chk KG_executor "$BIOEXEC_KG_EXEC"; chk biomni_lake "$BIOEXEC_LAKE"; chk Biomni_dir "$BIOMNI_DIR"
chk conda_sh "$CONDA_SH"; chk conda_env "$ONKO_ENV"; chk ollama_models_dir "$OLLAMA_MODELS"
command -v ollama >/dev/null && chk ollama_binary "$(command -v ollama)" || echo "  MISSING  ollama_binary         (not on PATH after common.sh)"
activate_env 2>/dev/null; command -v python >/dev/null && chk python_in_env "$(command -v python)"; python -c "import biomni" 2>/dev/null && echo "  OK       python import biomni" || echo "  MISSING  python import biomni  (copy/install Biomni into $TOOLS/Biomni, or export BIOMNI_DIR=<clone>)"
python -c "import pandas, matplotlib, onko_loop" 2>/dev/null && echo "  OK       python imports (pandas, matplotlib, onko_loop)" || echo "  MISSING  python imports (pandas/matplotlib/onko_loop) in the active env"
echo "Where the data might be instead:"; ls -d "$TOOLS"/data/* "$TOOLS"/* 2>/dev/null | head -30
