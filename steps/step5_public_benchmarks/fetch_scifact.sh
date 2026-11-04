#!/usr/bin/env bash
# Download SciFact (dev claims + corpus) once into $OUT_BASE/datasets/scifact. Run on a node with internet
# (login node). SCIFACT_URL is the release tarball from the allenai/scifact repo; I could NOT verify the URL
# from the authoring environment, so if it 404s do:  git clone https://github.com/allenai/scifact && bash scifact/script/download-data.sh
# then copy data/{corpus.jsonl,claims_dev.jsonl} into the folder printed below.
set -euo pipefail
source "${ONKOLOOP:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}/steps/common.sh"
DEST="$OUT_BASE/datasets/scifact"; mkdir -p "$DEST"
if [ -s "$DEST/corpus.jsonl" ] && [ -s "$DEST/claims_dev.jsonl" ]; then echo "SciFact already at $DEST"; exit 0; fi
URL="${SCIFACT_URL:-https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz}"
T="$(mktemp -d)"; curl -fL "$URL" -o "$T/data.tar.gz"; tar -xzf "$T/data.tar.gz" -C "$T"
find "$T" -name corpus.jsonl -exec cp {} "$DEST/" \; ; find "$T" -name claims_dev.jsonl -exec cp {} "$DEST/" \;
test -s "$DEST/corpus.jsonl" -a -s "$DEST/claims_dev.jsonl" || { echo "SciFact files not found in archive; see header comment" >&2; exit 1; }
echo "SciFact ready: $DEST"
