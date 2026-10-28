#!/usr/bin/env bash
# Checks the tunnel is alive and lists real Argo model ids. Use the output to fill in
# models.tsv, don't guess ids.
set -euo pipefail

: "${ARGO_BASE_URL:?export ARGO_BASE_URL=http://localhost:<port>/v1 first (see README.md)}"

echo "Checking $ARGO_BASE_URL/models ..."
curl -sf --noproxy '*' "$ARGO_BASE_URL/models" | python3 -m json.tool
