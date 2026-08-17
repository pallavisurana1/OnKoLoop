"""Create the validated input contract for running ClawBio directly.

The source GDC biospecimen export is deliberately not passed unchanged to ClawBio: it
contains multiple rows per participant and longer aliquot identifiers.  This command creates
one ``sample_id, sample_type`` row for every selected expression-matrix column and recovers
integer counts only after verifying that the matrix is losslessly log2(count+1).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .rna_contract import MIN_GROUP, verify_log2_transform
from .local_de import _assign_groups, _de_log2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True)
    parser.add_argument("--clinical", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--factor", default="sample_type")
    parser.add_argument("--tumour", default="Primary Tumor")
    parser.add_argument("--normal", default="Solid Tissue Normal")
    args = parser.parse_args(argv)
    import pandas as pd

    for label, value in (("matrix", args.matrix), ("clinical", args.clinical)):
        if not Path(value).is_file():
            parser.error(f"{label} does not exist: {value}")
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    contrast = (args.tumour, args.normal)
    tumour, normal, diagnostics = _assign_groups(args.matrix, args.clinical,
                                                   factor=args.factor, contrast=contrast)
    if len(tumour) < MIN_GROUP or len(normal) < MIN_GROUP:
        parser.error(f"need at least {MIN_GROUP} samples/group; found {len(tumour)} and {len(normal)}")
    transform = verify_log2_transform(args.matrix, log=print)
    if not transform["is_log2_counts"]:
        parser.error("input is not losslessly log2(count+1); do not use ClawBio's DESeq2 backend")

    samples = tumour + normal
    matrix = pd.read_csv(args.matrix, sep="\t", index_col=0,
                         usecols=lambda c: c == "Ensembl_ID" or c in samples)
    matrix = matrix.loc[:, samples]
    matrix.index = matrix.index.astype(str).str.split(".").str[0]
    matrix = matrix.loc[~matrix.index.duplicated(keep="first")]
    counts = _de_log2(matrix)
    counts.insert(0, "gene", counts.index.astype(str))
    counts_path = out / "counts.tsv"
    counts.to_csv(counts_path, sep="\t", index=False)
    metadata = pd.DataFrame({"sample_id": samples,
                             args.factor: [args.tumour] * len(tumour) + [args.normal] * len(normal)})
    metadata_path = out / "metadata.tsv"
    metadata.to_csv(metadata_path, sep="\t", index=False)
    manifest = {"matrix_source": str(Path(args.matrix).resolve()),
                "clinical_source": str(Path(args.clinical).resolve()),
                "counts": str(counts_path.resolve()), "metadata": str(metadata_path.resolve()),
                "factor": args.factor, "contrast": list(contrast),
                "group_counts": {args.tumour: len(tumour), args.normal: len(normal)},
                "n_genes": int(len(counts)), "join_diagnostics": diagnostics,
                "transform_check": transform,
                "note": "Input is recovered raw counts from a verified log2(count+1) Xena matrix."}
    (out / "input_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("CLAWBIO_INPUTS_JSON:" + json.dumps(manifest, sort_keys=True))
    print(f"Prepared {len(counts):,} genes x {len(samples)} samples: {counts_path}")
    print(f"Prepared metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
