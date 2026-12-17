qa_summary = bids(root=str(output_dir), suffix="qa.json", **sessions.wildcards)


rule run_qa:
    """Run QA on every image of one subject/session."""
    input:
        images=get_images,
        sidecars=get_sidecars,
        # Listed so that QA is redone when the library changes
        library=Path(workflow.basedir) / "lib/qa_utils.py",
    output:
        summary=qa_summary,
        # Figures of each scan, e.g. figures/snr/<scan>.png for the SNR mask
        figures=directory(str(Path(qa_summary).parent / "figures")),
    log:
        bids(root=str(output_dir / "logs"), suffix="qa.log", **sessions.wildcards),
    threads: config["resources"]["threads"]
    resources:
        mem_mb=config["resources"]["mem_mb"],
        runtime=config["resources"]["runtime"],
    script:
        "../scripts/run_qa.py"


rule aggregate_report:
    """Summarize the QA of all sessions in one html report."""
    input:
        summaries=sessions.expand(qa_summary),
        scans_tsvs=get_scans_tsvs,
    output:
        report=output_dir / "aggregate_report.html",
    params:
        version=version,
        snr_outliers=config["snr_outliers"],
        mask_size_outliers=config["mask_size_outliers"],
    localrule: True
    script:
        "../scripts/aggregate_report.py"
