"""Run QA on every scan of one subject/session.

Called by the run_qa rule, which provides the `snakemake` object.
"""

import json
import logging
import os
import re
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from qa_utils import calc_snr  # noqa: E402

logger = logging.getLogger("run_qa")


def sidecar_path(image_path, extension):
    return Path(image_path.removesuffix(".gz")).with_suffix(extension)


def group_scans(image_paths):
    """Return {scan name: [image paths]}.

    The real and imaginary parts of a scan are grouped as [real, imag], and named
    without the part entity. Every other image is a scan by itself.
    """
    available = set(image_paths)
    scans = {}
    for path in image_paths:
        real = path.replace("_part-imag", "_part-real")
        imag = path.replace("_part-real", "_part-imag")
        is_pair = real != imag and {real, imag} <= available
        name = re.sub(r"\.nii(\.gz)?$", "", Path(path).name)
        if is_pair:
            scans[name.replace("_part-real", "").replace("_part-imag", "")] = [real, imag]
        else:
            scans[name] = [path]
    return scans


def load_image(paths):
    """Load a scan as float32, or as complex64 if given [real, imag] paths."""
    # Keeping the file open makes reading successive volumes of a .nii.gz efficient
    parts = [nib.load(path, keep_file_open=True) for path in paths]
    shape = parts[0].shape
    if any(part.shape != shape for part in parts):
        raise ValueError(f"Real and imaginary shapes differ: {paths}")

    is_complex = len(parts) == 2
    im = np.empty(shape, dtype=np.complex64 if is_complex else np.float32, order="F")
    for part, target in zip(parts, (im.real, im.imag) if is_complex else (im,)):
        # One volume at a time, since nibabel may use float64 (a lot of memory) to scale
        for index in np.ndindex(shape[3:]):
            target[(..., *index)] = part.dataobj[(..., *index)]
    return im


def load_metadata(image_path):
    """Return the contents of the JSON sidecar beside an image ({} if there is none)."""
    sidecar = sidecar_path(image_path, ".json")
    if not sidecar.exists():
        logger.warning("No JSON sidecar found for %s", image_path)
        return {}
    return json.loads(sidecar.read_text())


def load_bvals(image_path):
    """Return the b-values of an image (None if there is no .bval sidecar)."""
    sidecar = sidecar_path(image_path, ".bval")
    return np.loadtxt(sidecar).ravel() if sidecar.exists() else None


def snr(im, metadata, bvals, figure_path):
    return calc_snr(im, metadata, bvals, figure_path=figure_path)


def select_qa_methods(metadata, bvals):
    """Return the QA functions to run on a scan, based on its sidecars.

    Each function is called as method(im, metadata, bvals, figure_path) and returns a
    JSON-serializable dict of results. It may save a png figure of the scan to
    figure_path, which is then linked in the results. It should raise RuntimeError if the scan is not
    suitable, which is recorded in the results without stopping the other QA.
    """
    return [snr]


def run_qa(name, paths, figure_dir, summary_dir):
    logger.info("Processing %s", name)
    metadata = load_metadata(paths[0])
    bvals = load_bvals(paths[0])
    im = load_image(paths)

    results = {"images": [Path(path).name for path in paths]}
    for method in select_qa_methods(metadata, bvals):
        figure_path = figure_dir / method.__name__ / f"{name}.png"
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            result = method(im, metadata, bvals, figure_path)
            if figure_path.exists():
                # Relative to the summary JSON, so the outputs can be moved together
                result["figure"] = os.path.relpath(figure_path, summary_dir)
            results[method.__name__] = result
        except RuntimeError as err:
            logger.warning("%s failed for %s: %s", method.__name__, name, err)
            results[method.__name__] = {"error": str(err)}
    return results


def main(image_paths, summary_path, figure_dir):
    figure_dir = Path(figure_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    summary_dir = Path(summary_path).parent
    scans = group_scans(image_paths)
    summary = {
        name: run_qa(name, paths, figure_dir, summary_dir)
        for name, paths in scans.items()
    }
    Path(summary_path).write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    logging.basicConfig(
        filename=snakemake.log[0],
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    try:
        main(snakemake.input.images, snakemake.output.summary, snakemake.output.figures)
    except Exception:
        logger.exception("QA failed")
        raise
