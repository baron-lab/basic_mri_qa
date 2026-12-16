"""Run QA on every image of one subject/session.

Called by the run_qa rule, which provides the `snakemake` object.
"""

import json
import logging
from pathlib import Path

logger = logging.getLogger("run_qa")


def load_sidecar(image_path):
    """Return the contents of the JSON sidecar beside an image ({} if there is none)."""
    sidecar = Path(image_path.removesuffix(".gz")).with_suffix(".json")
    if not sidecar.exists():
        logger.warning("No sidecar found for %s", image_path)
        return {}
    return json.loads(sidecar.read_text())


def select_qa_methods(image_path, metadata):
    """Return the QA functions to run on an image, based on its sidecar metadata.

    Each function is called as method(image_path, metadata) and returns a
    JSON-serializable dict of results.
    """
    # TODO: implement QA methods and choose between them here
    return []


def run_qa(image_path):
    metadata = load_sidecar(image_path)
    methods = select_qa_methods(image_path, metadata)
    logger.info("%s: %d QA methods", Path(image_path).name, len(methods))
    return {method.__name__: method(image_path, metadata) for method in methods}


def main(image_paths, summary_path):
    # Placeholder output: {image path: {method name: results}}
    summary = {image_path: run_qa(image_path) for image_path in image_paths}
    Path(summary_path).write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    logging.basicConfig(
        filename=snakemake.log[0],
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        main(snakemake.input.images, snakemake.output.summary)
    except Exception:
        logger.exception("QA failed")
        raise
