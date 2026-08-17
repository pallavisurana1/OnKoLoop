"""Small contract checks for capability-first executor selection."""
from .analysis_contract import from_requirements
from .capabilities import select


def main() -> int:
    de = from_requirements(analysis_spec={"kind": "differential_expression",
                                          "modalities": ["count_matrix", "sample_metadata"]})
    assert select(de, "clawbio").executor == "clawbio_rnaseq"
    assert select(de, "local").executor == "native_pydeseq2"
    survival = from_requirements(analysis_spec={"kind": "survival"})
    assert select(survival, "clawbio").status == "generic_codegen"
    print("capability selection: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
