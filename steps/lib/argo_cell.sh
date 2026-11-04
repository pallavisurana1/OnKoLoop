#!/usr/bin/env bash
# One frontier-model cell through the FULL OnKoLoop pipeline (login node; network only).
#   argo_cell.sh MODEL_ID LABEL MODE PAPER CELL STATUS_DIR OUT_DIR REPEAT [EXTRA_JSON] [DATA]
# Wraps experiments/argo2026/run_one.sh and writes a flat status record <STATUS_DIR>/<CELL>.json that the
# collectors read exactly like the local arrays' records (model_key starts with "argo-" => drawn as frontier).
set -uo pipefail
MODEL_ID="$1" LABEL="$2" MODE="$3" PAPER_PATH="$4" CELL="$5" STATUS_DIR="$6" OUT_DIR="$7" REPEAT="$8" EXTRA="${9:-}" DATA_PATH="${10:-}"; [ -n "$EXTRA" ] || EXTRA='{}'
ONKOLOOP="${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
SLUG="$(tr ':/. ' '____' <<<"$MODEL_ID" | tr -cd '[:alnum:]_-')"
mkdir -p "$STATUS_DIR" "$OUT_DIR/$CELL"
export ARGO_MODEL_ID="$MODEL_ID" PAPER="$PAPER_PATH" BENCH_MODE="$MODE" RUN_ROOT="$OUT_DIR/$CELL" RUN_STAMP="${BENCHMARK_ID:-argo}_argo_${CELL}" ONKOLOOP
[ -n "$DATA_PATH" ] && export DATA="$DATA_PATH"
bash "$ONKOLOOP/experiments/argo2026/run_one.sh"; rc=$?
python3 - "$RUN_ROOT/status/${MODE//+/_}_${SLUG}.json" "$STATUS_DIR/$CELL.json" "$LABEL" "$MODE" "$REPEAT" "$rc" "$EXTRA" <<'PY'
import json, sys
from pathlib import Path
src, dst, label, mode, rep, rc, extra = sys.argv[1:]
rec = json.loads(Path(src).read_text()) if Path(src).is_file() else {}
rec.update(json.loads(extra)); rec.update(mode=mode, model_label=label, repeat=int(rep), experiment="argo")
rec.setdefault("model_key", "argo-" + label); rec.setdefault("model_tag", label)
if int(rc) != 0 and rec.get("status") == "complete": rec["status"] = "failed"
rec.setdefault("status", "failed"); rec["exit_code"] = int(rc)
Path(dst).write_text(json.dumps(rec, indent=2) + "\n")
PY
exit 0
