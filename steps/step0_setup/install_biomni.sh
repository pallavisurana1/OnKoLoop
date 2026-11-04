#!/usr/bin/env bash
# Fresh, minimal Biomni install into onkoloop_tools (login node, needs internet; ~minutes, NOT the 10-hour full env build).
# OnKoLoop only needs `import biomni.tool.database` (the 37 pure-Python query_* tools) and `biomni.config`.
#   bash steps/step0_setup/install_biomni.sh            # clone latest main + pip install -e
#   BIOMNI_REF=v0.0.8 bash steps/step0_setup/install_biomni.sh   # pin a tag/commit instead
set -uo pipefail
source "${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}/steps/common.sh"
activate_env
DEST="$TOOLS/Biomni"; REF="${BIOMNI_REF:-}"
if [ -d "$DEST/.git" ]; then echo "[biomni] updating existing clone $DEST"; git -C "$DEST" fetch --all -q
else rm -rf "$DEST"; git clone -q https://github.com/snap-stanford/Biomni.git "$DEST" || { echo "clone failed (no internet?)" >&2; exit 1; }; fi
# OnKoLoop needs biomni/tool/database.py; newer Biomni releases may have moved/removed it, so pick a commit that has it.
has_db() { git -C "$DEST" cat-file -e "$1:biomni/tool/database.py" 2>/dev/null || git -C "$DEST" cat-file -e "$1:biomni/tool/database/__init__.py" 2>/dev/null; }
if [ -z "$REF" ]; then
  OLD="$OLDDATA/Biomni"
  if has_db HEAD; then REF=""                                           # latest already has it
  elif [ -d "$OLD/.git" ] && has_db "$(git -C "$OLD" rev-parse HEAD)"; then REF="$(git -C "$OLD" rev-parse HEAD)"; echo "[biomni] latest lacks tool/database.py; using the commit your old clone was on"
  else
    c="$(git -C "$DEST" rev-list -n1 HEAD -- biomni/tool/database.py)"
    if [ -n "$c" ]; then if has_db "$c"; then REF="$c"; else REF="$c^"; fi; echo "[biomni] latest lacks tool/database.py; using the last commit that has it"; fi
  fi
fi
if [ -n "$REF" ]; then git -C "$DEST" checkout -q "$REF" || { echo "checkout of $REF failed" >&2; exit 1; }; fi
has_db HEAD || { echo "[biomni] no commit with biomni/tool/database.py found; paste: git -C $DEST log --oneline -3 -- biomni/tool" >&2; exit 1; }
echo "[biomni] commit: $(git -C "$DEST" log -1 --format='%h %ad %s' | cut -c1-100)"
pip install -e "$DEST" || echo "[biomni] pip install -e reported errors; continuing with the import repair loop"
# repair loop: install whatever the import still lacks (maps common module->package names)
for i in $(seq 1 25); do
  out="$(cd /tmp && python -c "import biomni.tool.database as DB, biomni.config; print(sum(n.startswith('query_') for n in dir(DB)))" 2>&1)"
  if [[ "$out" =~ ^[0-9]+$ ]]; then echo "[biomni] OK: import works, $out query_* tools found (preflight expects 37)"; exit 0; fi
  if grep -q "No module named 'biomni" <<<"$out"; then echo "[biomni] the biomni package itself lacks a module (wrong Biomni version):"; echo "$out" | tail -4; exit 1; fi
  mod="$(grep -oP "No module named '\K[^'.]+" <<<"$out" | tail -1)"
  [ -z "$mod" ] && { echo "[biomni] import still failing, last error:"; echo "$out" | tail -8; exit 1; }
  case "$mod" in yaml) pkg=pyyaml;; sklearn) pkg=scikit-learn;; Bio) pkg=biopython;; PIL) pkg=pillow;; cv2) pkg=opencv-python-headless;; dotenv) pkg=python-dotenv;; bs4) pkg=beautifulsoup4;; *) pkg="$mod";; esac
  echo "[biomni] missing module '$mod' -> pip install $pkg"; pip install "$pkg" || { echo "could not install $pkg" >&2; exit 1; }
done
echo "[biomni] gave up after 25 repairs; last error:"; echo "$out" | tail -8; exit 1
