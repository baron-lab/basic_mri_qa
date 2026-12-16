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
    log:
        bids(root=str(output_dir / "logs"), suffix="qa.log", **sessions.wildcards),
    threads: config["resources"]["threads"]
    resources:
        mem_mb=config["resources"]["mem_mb"],
        runtime=config["resources"]["runtime"],
    script:
        "../scripts/run_qa.py"
