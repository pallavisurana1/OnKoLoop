#!/usr/bin/env bash
# Discover paper + supplementary PDF pairs in a directory and submit one
# 02_gwasmeta_paper_data.sh SLURM job per paper. Run from the login node (not itself
# an sbatch job). ALWAYS dry-run first to check the pairing before burning GPU time.
#
# Usage:
#   bash experiments/09_run_manuscript_corpus.sh --dir /scratch/suranap/OnKoLoop_generated_files/gwas_bundle --dry-run
#   bash experiments/09_run_manuscript_corpus.sh --dir /scratch/suranap/OnKoLoop_generated_files/gwas_bundle
#   bash experiments/09_run_manuscript_corpus.sh --dir ... --max-concurrent 2   # throttle GPU contention
#
# Pairing rule: any PDF whose name contains "supplement" (case-insensitive, any of
# _supplementary/-supplementary/_supplement/_supp/_si) is treated as a supplementary file;
# its base name (with that token removed) is matched against the remaining PDFs. A paper
# with no matching supplementary file still runs, paper-only-data. A supplementary file
# with no matching paper is reported and skipped (nothing to attach it to).
set -euo pipefail

: "${ONKOLOOP:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
DIR=""
DRY_RUN=0
MAX_CONCURRENT=0   # 0 = no throttling (submit all immediately; SLURM queues them anyway)
MANIFEST="$ONKOLOOP/outputs/manuscript_corpus_manifest_$(date +%y%m%d_%H%M%S).tsv"

while [ $# -gt 0 ]; do
  case "$1" in
    --dir) DIR="$2"; shift 2;;
    --dry-run) DRY_RUN=1; shift;;
    --max-concurrent) MAX_CONCURRENT="$2"; shift 2;;
    --manifest) MANIFEST="$2"; shift 2;;
    *) echo "Unknown argument: $1" >&2; exit 1;;
  esac
done
[ -n "$DIR" ] || { echo "Usage: $0 --dir <manuscripts dir> [--dry-run] [--max-concurrent N]" >&2; exit 1; }
[ -d "$DIR" ] || { echo "Not a directory: $DIR" >&2; exit 1; }

mkdir -p "$(dirname "$MANIFEST")"
printf 'run_tag\tpaper\tsupp\tstatus\n' > "$MANIFEST"

python3 - "$DIR" <<'PYEOF' > /tmp/onkoloop_corpus_pairs.tsv
import sys, re
from pathlib import Path

root = Path(sys.argv[1])
pdfs = sorted(root.rglob("*.pdf"))
supp_re = re.compile(r"[_\-. ]?(supplementary|supplement|supp|si)\b", re.IGNORECASE)

def base_key(p: Path) -> str:
    stem = supp_re.sub("", p.stem)
    return re.sub(r"[^a-z0-9]+", "", stem.lower())

supplements, papers = {}, {}
for p in pdfs:
    key = base_key(p)
    if supp_re.search(p.stem):
        supplements.setdefault(key, []).append(p)
    else:
        papers.setdefault(key, []).append(p)

seen_supp_keys = set()
for key, plist in sorted(papers.items()):
    for paper in plist:
        supp = supplements.get(key, [None])[0]
        if supp is not None:
            seen_supp_keys.add(key)
        print(f"{paper}\t{supp or ''}")

orphans = [s for key, slist in supplements.items() if key not in seen_supp_keys for s in slist]
for s in orphans:
    print(f"\t{s}\tORPHAN_SUPPLEMENT")
PYEOF

TOTAL=0
SUBMITTED=0
RUNNING_JOBS=()
while IFS=$'\t' read -r PAPER SUPP FLAG; do
  [ -n "$PAPER$SUPP" ] || continue
  TOTAL=$((TOTAL + 1))
  if [ "$FLAG" = "ORPHAN_SUPPLEMENT" ]; then
    echo "[CORPUS] SKIP (no matching paper): $SUPP"
    printf '%s\t%s\t%s\t%s\n' "-" "-" "$SUPP" "skipped_orphan_supplement" >> "$MANIFEST"
    continue
  fi
  RUN_TAG="$(basename "${PAPER%.pdf}" | tr -c 'a-zA-Z0-9_' '_')"
  echo "[CORPUS] paper=$PAPER  supp=${SUPP:-none}  run_tag=$RUN_TAG"
  if [ "$DRY_RUN" -eq 1 ]; then
    printf '%s\t%s\t%s\t%s\n' "$RUN_TAG" "$PAPER" "${SUPP:-}" "dry_run_only" >> "$MANIFEST"
    continue
  fi
  if [ "$MAX_CONCURRENT" -gt 0 ]; then
    while [ "${#RUNNING_JOBS[@]}" -ge "$MAX_CONCURRENT" ]; do
      sleep 15
      NEW=()
      for jid in "${RUNNING_JOBS[@]}"; do
        squeue -j "$jid" -h -o "%i" 2>/dev/null | grep -q "$jid" && NEW+=("$jid")
      done
      RUNNING_JOBS=("${NEW[@]:-}")
    done
  fi
  JOB_ID=$(sbatch --parsable \
    --job-name="onko_${RUN_TAG}" \
    --export=ALL,PAPER="$PAPER",SUPP="${SUPP:-}" \
    "$ONKOLOOP/experiments/archive/02_gwasmeta_paper_data.sh")
  RUNNING_JOBS+=("$JOB_ID")
  SUBMITTED=$((SUBMITTED + 1))
  printf '%s\t%s\t%s\tsubmitted_job_%s\n' "$RUN_TAG" "$PAPER" "${SUPP:-}" "$JOB_ID" >> "$MANIFEST"
done < /tmp/onkoloop_corpus_pairs.tsv

echo "[CORPUS] discovered $TOTAL paper(s); manifest: $MANIFEST"
if [ "$DRY_RUN" -eq 1 ]; then
  echo "[CORPUS] DRY RUN — nothing submitted. Review $MANIFEST, then rerun without --dry-run."
else
  echo "[CORPUS] submitted $SUBMITTED SLURM job(s). Track with: squeue -u \$USER"
  echo "[CORPUS] once jobs finish, audit with:"
  echo "  python3 $ONKOLOOP/generator/scripts/audit_manuscript_runs.py --manifest $MANIFEST"
fi
