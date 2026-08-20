#!/usr/bin/env nextflow
/*
 * OnKoLoop bulk RNA-seq differential-expression pipeline (DSL2).
 *
 * Stage/validate -> DE (native PyDESeq2 or ClawBio) -> annotate/enrich -> figures.
 * Every process is a thin wrapper (bin/onko_*.py) over the same versioned Python modules
 * the agentic executor uses, so both routes run identical scientific code.
 *
 * Typical runs:
 *   tools/nextflow run nextflow/main.nf -profile test                    # seeded toy data
 *   tools/nextflow run nextflow/main.nf -profile local \
 *       --matrix /path/TCGA-LUAD.star_counts.tsv \
 *       --clinical /path/TCGA-LUAD.gdc_clinical_biospecimen.tsv
 *   tools/nextflow run nextflow/main.nf -profile slurm --matrix ... --clinical ...
 */

nextflow.enable.dsl = 2

def usage() {
    log.info """
    OnKoLoop DE pipeline
      --matrix      gene-by-sample TSV, first column Ensembl_ID, values log2(count+1) or raw counts
      --clinical    sample sheet TSV (sample_barcode+sample_type, or sample_id+<factor>)
      --factor      design factor                       [${params.factor}]
      --contrast_a  first contrast level                [${params.contrast_a}]
      --contrast_b  second contrast level               [${params.contrast_b}]
      --backend     local | clawbio                     [${params.backend}]
      --outdir      publish directory                   [${params.outdir}]
      --make_toy    generate the seeded toy dataset instead of --matrix/--clinical
    Profiles: local (default), slurm (RCC), test (toy data)
    """.stripIndent()
}

process MAKE_TOY {
    tag "seeded toy fixture"
    publishDir "${params.outdir}/toy", mode: 'copy'

    output:
    path 'toy/toy_xena.tsv', emit: matrix
    path 'toy/toy_gdc.tsv',  emit: clinical

    script:
    """
    onko_toy.py --out-dir toy
    """
}

process VALIDATE_INPUTS {
    tag "contract check"
    publishDir "${params.outdir}", mode: 'copy'

    input:
    path matrix
    path clinical

    output:
    path 'validation.json'

    script:
    """
    onko_validate.py --matrix ${matrix} --clinical ${clinical} \\
        --factor "${params.factor}" \\
        --contrast-a "${params.contrast_a}" --contrast-b "${params.contrast_b}" \\
        --out validation.json
    """
}

process RUN_DE {
    tag "${params.backend} DE"
    publishDir "${params.outdir}", mode: 'copy'

    input:
    path matrix
    path clinical
    path validation   // ordering dependency: DE only runs after validation passed

    output:
    path 'de', emit: de_dir

    script:
    """
    onko_de.py --matrix ${matrix} --clinical ${clinical} --out-dir de \\
        --factor "${params.factor}" \\
        --contrast-a "${params.contrast_a}" --contrast-b "${params.contrast_b}" \\
        --backend ${params.backend}
    """
}

process ANNOTATE_ENRICH {
    tag "annotation + local MSigDB ORA"
    publishDir "${params.outdir}", mode: 'copy'

    input:
    path de_dir

    output:
    path 'enrich', emit: enrich_dir

    script:
    """
    onko_enrich.py --results ${de_dir}/deseq2_results.tsv --out-dir enrich
    """
}

process FIGURES {
    tag "analysis figure"
    publishDir "${params.outdir}", mode: 'copy'

    input:
    path de_dir
    path enrich_dir

    output:
    path 'figures'

    script:
    """
    onko_figures.py --run-dir . --out-dir figures
    """
}

workflow {
    if (params.help) { usage(); exit 0 }

    if (params.make_toy) {
        MAKE_TOY()
        matrix_ch   = MAKE_TOY.out.matrix
        clinical_ch = MAKE_TOY.out.clinical
    } else {
        if (!params.matrix || !params.clinical) {
            usage()
            error "Provide --matrix and --clinical (or use -profile test / --make_toy)."
        }
        matrix_ch   = Channel.value(file(params.matrix, checkIfExists: true))
        clinical_ch = Channel.value(file(params.clinical, checkIfExists: true))
    }

    VALIDATE_INPUTS(matrix_ch, clinical_ch)
    RUN_DE(matrix_ch, clinical_ch, VALIDATE_INPUTS.out)
    ANNOTATE_ENRICH(RUN_DE.out.de_dir)
    FIGURES(RUN_DE.out.de_dir, ANNOTATE_ENRICH.out.enrich_dir)
}

workflow.onComplete {
    log.info "OnKoLoop DE pipeline ${workflow.success ? 'completed' : 'FAILED'}; " +
             "outputs: ${params.outdir}"
}
