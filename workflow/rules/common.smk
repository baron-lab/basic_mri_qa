"""Validate the config and find the images belonging to each subject/session."""

import tomllib
from collections import defaultdict
from pathlib import Path

from bids import BIDSLayout, BIDSLayoutIndexer
from snakebids import BidsComponent
from snakemake.exceptions import WorkflowError


def get_bids_dir():
    if not config["bids_dir"]:
        raise WorkflowError(
            "'bids_dir' is not set. Set it in your own config file and pass that with "
            "--configfile /path/to/userconfig.yml"
        )
    return Path(config["bids_dir"]).expanduser().absolute()


def get_version():
    pixi_toml = Path(workflow.source_path("../../pixi.toml"))
    return tomllib.loads(pixi_toml.read_text())["workspace"]["version"]


def find_images():
    """Return {(subject, session): [image paths]}; session is None if not used.

    This queries pybids directly rather than using snakebids.generate_inputs, which
    needs all images in a component to have the same set of BIDS entities.
    """
    layout = BIDSLayout(
        str(bids_dir),
        derivatives=False,
        validate=False,
        indexer=BIDSLayoutIndexer(validate=False, index_metadata=False),
    )

    included = {str(label) for label in config["participant_label"]}
    excluded = {str(label) for label in config["exclude_participant_label"]}
    unknown = (included | excluded) - set(layout.get_subjects())
    if unknown:
        raise WorkflowError(f"Subjects not found in {bids_dir}: {sorted(unknown)}")

    query = {"extension": [".nii", ".nii.gz"], **config["filters"]}
    found = defaultdict(list)
    for image in layout.get(**query):
        subject = image.entities.get("subject")
        if subject is None or subject in excluded:
            continue
        if included and subject not in included:
            continue
        if image.entities.get("suffix") in config["exclude_suffix"]:
            continue
        found[subject, image.entities.get("session")].append(image.path)

    if not found:
        raise WorkflowError(f"No images in {bids_dir} match the config")
    return {key: sorted(paths) for key, paths in sorted(found.items(), key=str)}


def build_sessions():
    """Create a snakebids component with one entry per subject/session."""
    has_session = {session is not None for _, session in images}
    if len(has_session) > 1:
        raise WorkflowError(
            f"Some images in {bids_dir} have a session and others do not. "
            "Use 'filters' in the config to select one or the other."
        )

    zip_lists = {"subject": [subject for subject, _ in images]}
    if has_session == {True}:
        zip_lists["session"] = [session for _, session in images]
    wildcards = {entity: f"{{{entity}}}" for entity in zip_lists}
    return BidsComponent(
        name="sessions", path=bids(root=str(bids_dir), **wildcards), zip_lists=zip_lists
    )


def get_images(wildcards):
    return images[wildcards.subject, wildcards.get("session")]


def get_sidecars(wildcards):
    """Sidecars located beside the images (BIDS inheritance is not handled)."""
    sidecars = [
        Path(image.removesuffix(".gz")).with_suffix(extension)
        for image in get_images(wildcards)
        for extension in (".json", ".bval")
    ]
    return [str(sidecar) for sidecar in sidecars if sidecar.exists()]


def get_scans_tsvs(wildcards):
    """The scans.tsv of each session that has one, which list acquisition times."""
    pattern = bids(root=str(bids_dir), suffix="scans.tsv", **sessions.wildcards)
    return [path for path in sessions.expand(pattern) if Path(path).exists()]


bids_dir = get_bids_dir()
version = get_version()
output_dir = bids_dir / "derivatives" / f"basic_mri_qa_v{version}"
images = find_images()
sessions = build_sessions()


wildcard_constraints:
    subject="[a-zA-Z0-9]+",
    session="[a-zA-Z0-9]+",
