#!/usr/bin/env nextflow

/*
 * Fit the thermal SEIR-SEI dengue model to one or many places.
 *
 * The point of running this under a workflow manager rather than calling the tool directly is that
 * a health department usually has more than one place to fit, each fit takes tens of minutes, and
 * the fits do not depend on each other. Nextflow runs them in parallel, keeps every step's work in
 * its own directory, and resumes from where it stopped when something fails. It also records the
 * container and the command for every task, which is most of what reproducibility asks for.
 *
 *   nextflow run nextflow/main.nf --studies 'examples/*//*.yaml'
 *   nextflow run nextflow/main.nf --studies 'studies/*.yaml' --steps 30000 -profile slurm
 *   nextflow run nextflow/main.nf --studies 'studies/*.yaml' -resume
 *
 * Each study file is independent, so a hundred counties cost the same wall-clock time as one if
 * there are a hundred cores. The last step gathers the per-study summaries into one table.
 */

nextflow.enable.dsl = 2

params.studies = 'examples/**/*.yaml'
params.outdir  = 'nextflow_results'
params.steps   = null          // override mcmc.steps in every study file
params.draws   = 400           // posterior draws used by the summaries
params.figures = true

def stepsArg = params.steps ? "--steps ${params.steps}" : ''

process VALIDATE {
    tag "${study.baseName}"
    publishDir "${params.outdir}/${study.baseName}", mode: 'copy', pattern: 'validation.txt'

    input:
    path study

    output:
    tuple path(study), path('validation.txt'), emit: checked

    script:
    """
    arbofit validate ${study} | tee validation.txt
    """
}

process FIT {
    tag "${study.baseName}"
    label 'long'
    publishDir "${params.outdir}/${study.baseName}", mode: 'copy'

    input:
    tuple path(study), path(validation)

    output:
    tuple path(study), path('output/*'), emit: fitted

    script:
    """
    export OMP_NUM_THREADS=1
    arbofit fit ${study} ${stepsArg}
    """
}

process SUMMARISE {
    tag "${study.baseName}"
    publishDir "${params.outdir}/${study.baseName}", mode: 'copy'

    input:
    tuple path(study), path(fit_outputs)

    output:
    tuple val("${study.baseName}"), path('output/posterior_summary.json'), emit: summary
    path 'output/*'

    script:
    def figures = params.figures ? "arbofit figures ${study}" : 'true'
    """
    export OMP_NUM_THREADS=1
    arbofit summarise ${study} --draws ${params.draws}
    arbofit scenarios ${study} --draws ${params.draws}
    ${figures}
    """
}

process COLLECT {
    publishDir "${params.outdir}", mode: 'copy'

    input:
    path summaries

    output:
    path 'studies.csv'

    script:
    """
    collect_summaries.py ${summaries} > studies.csv
    """
}

workflow {
    Channel.fromPath(params.studies, checkIfExists: true) | VALIDATE | FIT | SUMMARISE
    SUMMARISE.out.summary.map { name, json -> json }.collect() | COLLECT
}

workflow.onComplete {
    log.info "${workflow.success ? 'done' : 'failed'} in ${workflow.duration}; results in ${params.outdir}"
}
