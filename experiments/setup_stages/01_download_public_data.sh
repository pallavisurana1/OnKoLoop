#!/usr/bin/env bash
# SETUP PART 2 — free public datasets, downloaded once (resumable, skips what exists).
#
#   bash experiments/setup_stages/01_download_public_data.sh                # EVERYTHING (very large)
#   bash experiments/setup_stages/01_download_public_data.sh clinvar gtex   # pick targets
#   LIST=1 bash experiments/setup_stages/01_download_public_data.sh         # show URLs + sizes, download nothing
#   PUBLIC_DATA_DIR=/scratch/suranap/onkoloop_tools/data/public sbatch --wrap "bash experiments/setup_stages/01_download_public_data.sh" -t 2-00:00:00 -p <partition>
#
# Targets:
#   cbioportal  every study in cBioPortal's DataHub (override with CBIO_STUDIES="id1 id2")   ~ tens of GB
#   clinvar     variant_summary, submission_summary, gene_specific_summary, var_citations, GRCh38 VCF
#   dbsnp       full GRCh38 dbSNP VCF + index                                                ~ 20+ GB
#   gtex        v8 gene TPM, gene read counts, sample attributes, eQTL tables                ~ several GB
#   hpa         Human Protein Atlas RNA (tissue consensus) + normal tissue + pathology
#   depmap      DepMap latest public release: CRISPR gene effect, model metadata, expression  ~ 2-4 GB
#   scifact     SciFact benchmark
# Default location: $ONKOLOOP/data/public (git-ignored). Also run as part 2 of experiments/setup.sh.
# Failed targets print FAILED and the script continues; re-run to resume (curl -C -).
# NOTE: URLs come from public documentation and were NOT checked live by the author — send any
#       FAILED lines back and they get corrected. Check `df -h` first; "everything" is big.
#       Non-interactive/SLURM runs never prompt. Set ASSUME_YES=1 to skip the prompt in a terminal.
set -u
ONKOLOOP="${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
DEST="${PUBLIC_DATA_DIR:-${DEST:-$ONKOLOOP/data/public}}"
LIST="${LIST:-0}"
mkdir -p "$DEST"
ok=(); bad=()

size_of() { curl -sIL --max-time 20 "$1" | awk 'tolower($1)=="content-length:"{s=$2} END{if(s) printf "%.1f GB", s/1073741824; else print "size ?"}'; }

get() {  # get URL OUTFILE
  local url="$1" out="$2"
  if [ "$LIST" = 1 ]; then echo "  $url  [$(size_of "$url")]"; return 0; fi
  if [ -s "$out" ]; then echo "  have  $out"; return 0; fi
  mkdir -p "$(dirname "$out")"
  echo "  fetch $url"
  if curl -fL --retry 3 --retry-delay 5 -C - -o "$out.part" "$url"; then
    mv "$out.part" "$out"
  else
    rm -f "$out.part"; return 1
  fi
}
run() { local name="$1"; shift; echo "== $name"; if "$@"; then ok+=("$name"); else echo "  FAILED $name"; bad+=("$name"); fi; }

t_cbioportal() {   # every DataHub study: clinical + mutations + CNA + expression
  local ids rc=0 s
  ids="${CBIO_STUDIES:-}"
  if [ -z "$ids" ]; then
    ids="$(curl -fsL --retry 3 'https://www.cbioportal.org/api/studies?projection=ID' \
          | python3 -c 'import sys,json; print(" ".join(s["studyId"] for s in json.load(sys.stdin)))')" \
      || { echo "  could not list studies from cBioPortal API"; return 1; }
  fi
  echo "  $(echo $ids | wc -w) studies"
  for s in $ids; do
    get "https://datahub.assets.cbioportal.org/${s}.tar.gz" "$DEST/cbioportal/${s}.tar.gz" || { echo "  skip $s (no DataHub archive)"; rc=1; continue; }
    [ "$LIST" = 1 ] || [ -d "$DEST/cbioportal/$s" ] || tar -xzf "$DEST/cbioportal/${s}.tar.gz" -C "$DEST/cbioportal"
  done
  return 0   # some studies have no archive; that is expected, not a failure
}
t_clinvar() {
  local b=https://ftp.ncbi.nlm.nih.gov/pub/clinvar rc=0
  get "$b/tab_delimited/variant_summary.txt.gz"        "$DEST/clinvar/variant_summary.txt.gz"        || rc=1
  get "$b/tab_delimited/submission_summary.txt.gz"     "$DEST/clinvar/submission_summary.txt.gz"     || rc=1
  get "$b/tab_delimited/gene_specific_summary.txt"     "$DEST/clinvar/gene_specific_summary.txt"     || rc=1
  get "$b/tab_delimited/var_citations.txt"             "$DEST/clinvar/var_citations.txt"             || rc=1
  get "$b/vcf_GRCh38/clinvar.vcf.gz"                   "$DEST/clinvar/clinvar_GRCh38.vcf.gz"         || rc=1
  get "$b/vcf_GRCh38/clinvar.vcf.gz.tbi"               "$DEST/clinvar/clinvar_GRCh38.vcf.gz.tbi"     || rc=1
  return $rc
}
t_dbsnp() {        # full GRCh38 dbSNP (build 156 path "latest_release")
  local b=https://ftp.ncbi.nih.gov/snp/latest_release/VCF rc=0
  get "$b/GCF_000001405.40.gz"     "$DEST/dbsnp/GCF_000001405.40.vcf.gz"     || rc=1
  get "$b/GCF_000001405.40.gz.tbi" "$DEST/dbsnp/GCF_000001405.40.vcf.gz.tbi" || rc=1
  return $rc
}
t_gtex() {         # GTEx v8 open-access bulk data
  local b=https://storage.googleapis.com/adult-gtex rc=0 v=GTEx_Analysis_2017-06-05_v8
  get "$b/bulk-tissue-expression/v8/rna-seq/${v}_RNASeQCv1.1.9_gene_median_tpm.gct.gz" "$DEST/gtex/gene_median_tpm.gct.gz" || rc=1
  get "$b/bulk-tissue-expression/v8/rna-seq/${v}_RNASeQCv1.1.9_gene_tpm.gct.gz"        "$DEST/gtex/gene_tpm.gct.gz"        || rc=1
  get "$b/bulk-tissue-expression/v8/rna-seq/${v}_RNASeQCv1.1.9_gene_reads.gct.gz"      "$DEST/gtex/gene_reads.gct.gz"      || rc=1
  get "$b/annotations/v8/metadata-files/GTEx_Analysis_v8_Annotations_SampleAttributesDS.txt" "$DEST/gtex/sample_attributes.txt" || rc=1
  get "$b/single-tissue-cis-qtl/GTEx_Analysis_v8_eQTL.tar" "$DEST/gtex/GTEx_Analysis_v8_eQTL.tar" || rc=1
  return $rc
}
t_hpa() {          # Human Protein Atlas
  local b=https://www.proteinatlas.org/download/tsv rc=0 f
  for f in rna_tissue_consensus normal_tissue pathology; do
    get "$b/$f.tsv.zip" "$DEST/hpa/$f.tsv.zip" || { rc=1; continue; }
    [ "$LIST" = 1 ] || [ -s "$DEST/hpa/$f.tsv" ] || unzip -oq "$DEST/hpa/$f.tsv.zip" -d "$DEST/hpa"
  done
  return $rc
}
t_depmap() {       # DepMap has no public API; files come from its download manifest (columns: release,release_date,filename,url,...)
  local man="$DEST/depmap/files_manifest.csv" rc=0 f
  get "https://depmap.org/portal/api/download/files" "$man" || return 1
  [ "$LIST" = 1 ] && return 0
  for f in CRISPRGeneEffect.csv Model.csv OmicsExpressionProteinCodingGenesTPMLogp1.csv; do
    local url
    url="$(python3 - "$man" "$f" <<'PY'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r.get("filename") == sys.argv[2] and r.get("release", "").startswith("DepMap Public")]
rows.sort(key=lambda r: r.get("release_date", ""))
print(rows[-1]["url"] if rows else "")
PY
)"
    if [ -n "$url" ]; then get "$url" "$DEST/depmap/$f" || rc=1; else echo "  not in manifest: $f"; rc=1; fi
  done
  return $rc
}
t_scifact() {
  get "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz" "$DEST/scifact/data.tar.gz" || return 1
  [ "$LIST" = 1 ] || [ -d "$DEST/scifact/data" ] || tar -xzf "$DEST/scifact/data.tar.gz" -C "$DEST/scifact"
}

targets=("$@"); [ ${#targets[@]} -eq 0 ] && targets=(cbioportal clinvar dbsnp gtex hpa depmap scifact)

if [ "$LIST" != 1 ] && [ -t 0 ] && [ "${ASSUME_YES:-0}" != 1 ]; then
  echo "Targets: ${targets[*]}  ->  $DEST"; df -h "$DEST" | tail -1
  read -r -p "This can be tens of GB. Continue? [y/N] " a; [[ "$a" =~ ^[Yy] ]] || { echo aborted; exit 1; }
fi

for t in "${targets[@]}"; do
  case "$t" in
    cbioportal|clinvar|dbsnp|gtex|hpa|depmap|scifact) run "$t" "t_$t" ;;
    *) echo "unknown target: $t"; bad+=("$t") ;;
  esac
done
echo; echo "data dir : $DEST"; echo "ok       : ${ok[*]:-none}"; echo "failed   : ${bad[*]:-none}"
[ ${#bad[@]} -eq 0 ]
