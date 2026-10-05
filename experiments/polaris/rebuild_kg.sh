#!/usr/bin/env bash
# Rebuild the shared OptimusKG subset. Runs as a PBS job: loading the full edge table
# interactively crashes the login-node session.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ONKOLOOP="${ONKOLOOP:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
TOOLS="${ONKO_TOOLS_ROOT:-/lus/grand/projects/GeomicVar/onkoloop_tools}"
ENV_PREFIX="${ONKOLOOP_ENV_PREFIX:-/lus/grand/projects/GeomicVar/envs/onkoloop}"

qsub -A GeomicVar -q debug -l select=1:system=polaris -l walltime=00:10:00 -l filesystems=home:grand -- \
  bash -c "cd '$ONKOLOOP/pipeline' && \
    PYTHONPATH='$ONKOLOOP/pipeline' OPTIMUSKG_CACHE_DIR='$TOOLS/optimuskg_cache' \
    '$ENV_PREFIX/bin/python' -m biomedical_executor.data.kg_from_optimuskg --out '$TOOLS/kg_full' && \
    PYTHONPATH='$ONKOLOOP/pipeline' '$ENV_PREFIX/bin/python' -m biomedical_executor.tools.kg_subset \
    --source '$TOOLS/kg_full' --out '$TOOLS/kg_subsets'"

echo "Submitted. Track with: qstat -u \$USER"
echo "When it finishes, check: $TOOLS/kg_subsets/requirements/nodes.parquet"
