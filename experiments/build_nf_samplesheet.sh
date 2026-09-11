#!/usr/bin/env bash
set -euo pipefail
shopt -s nullglob

ROOT=/scratch/suranap/collaborators/odunsi/ATAC_RNA
RNA_DIR="$ROOT/RNA"
ATAC_DIR="$ROOT/ATAC"
RNA_SHEET="$ROOT/rnaseq_samplesheet.csv"
ATAC_SHEET="$ROOT/atacseq_samplesheet.csv"

# RNA: files are directly inside RNA/
echo 'sample,fastq_1,fastq_2,strandedness' > "$RNA_SHEET"

for r1 in "$RNA_DIR"/*_R1_001.fastq.gz; do
    r2="${r1/_R1_/_R2_}"
    [ -f "$r2" ] || { echo "Missing R2: $r2" >&2; exit 1; }

    name="$(basename "$r1")"
    prefix="${name%% GAL*}"       # e.g. "A2780 CisR"
    cell="${prefix%% *}"
    condition="${prefix#* }"

    case "$condition" in
        P|Parent) condition=Parent ;;
        CP|CisR|CisPR) condition=CisR ;;
    esac

    printf '%s_%s,"%s","%s",auto\n' \
        "$cell" "$condition" "$r1" "$r2" >> "$RNA_SHEET"
done

# ATAC: files are inside cell-line directories
echo 'sample,fastq_1,fastq_2,replicate' > "$ATAC_SHEET"

for r1 in "$ATAC_DIR"/*/*_R1_001.fastq.gz; do
    r2="${r1/_R1_/_R2_}"
    [ -f "$r2" ] || { echo "Missing R2: $r2" >&2; exit 1; }

    name="$(basename "$r1")"
    IFS=_ read -r _ cell condition replicate _ <<< "$name"

    case "$condition" in
        P|Parent) condition=Parent ;;
        CP|CisR|CisPR) condition=CisR ;;
    esac

    replicate="${replicate//[^0-9]/}"

    printf '%s_%s,"%s","%s",%s\n' \
        "$cell" "$condition" "$r1" "$r2" "$replicate" >> "$ATAC_SHEET"
done

echo "Created:"
echo "  $RNA_SHEET"
echo "  $ATAC_SHEET"

echo
echo "RNA:"
column -s, -t < "$RNA_SHEET"

echo
echo "ATAC:"
column -s, -t < "$ATAC_SHEET"