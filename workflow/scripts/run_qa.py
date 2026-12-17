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
from nibabel.orientations import (
    apply_orientation,
    axcodes2ornt,
    io_orientation,
    ornt_transform,
)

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


def to_ras(affine):
    """Return the transform that reorients an image's voxel axes to the closest RAS+.

    After it, the first three axes run left to right, posterior to anterior and
    inferior to superior in the patient frame. Axes are only flipped and swapped (no
    interpolation), so oblique images get the closest orientation.
    """
    return ornt_transform(io_orientation(affine), axcodes2ornt("RAS"))


def load_image(paths, transform):
    """Load a scan as float32, or as complex64 if given [real, imag] paths.

    The first three axes are reoriented with transform (see to_ras).
    """
    # Keeping the file open makes reading successive volumes of a .nii.gz efficient
    parts = [nib.load(path, keep_file_open=True) for path in paths]
    shape = parts[0].shape
    if any(part.shape != shape for part in parts):
        raise ValueError(f"Real and imaginary shapes differ: {paths}")

    # Shape after reorienting, found without allocating memory
    shape_3d = apply_orientation(np.broadcast_to(np.float32(0), shape[:3]), transform)
    is_complex = len(parts) == 2
    im = np.empty(
        shape_3d.shape + shape[3:],
        dtype=np.complex64 if is_complex else np.float32,
        order="F",
    )
    for part, target in zip(parts, (im.real, im.imag) if is_complex else (im,)):
        # One volume at a time, since nibabel may use float64 (a lot of memory) to scale
        for index in np.ndindex(shape[3:]):
            volume = np.asarray(part.dataobj[(..., *index)])
            target[(..., *index)] = apply_orientation(volume, transform)
    return im


# Factors to convert NIfTI spatial units to mm (unset units are usually mm)
MM_PER_UNIT = {"meter": 1000.0, "mm": 1.0, "micron": 0.001, "unknown": 1.0}


def load_voxel_size(image_path, transform):
    """Return the voxel size of an image in mm, from its NIfTI header.

    The sizes are reordered to match the axes after reorienting with transform.
    """
    header = nib.load(image_path).header
    unit = header.get_xyzt_units()[0]
    if unit not in MM_PER_UNIT:
        logger.warning("Unknown spatial unit %r in %s; assuming mm", unit, image_path)
    scale = MM_PER_UNIT.get(unit, 1.0)
    sizes = [0.0] * 3
    for axis, size in enumerate(header.get_zooms()[:3]):
        sizes[int(transform[axis, 0])] = float(size) * scale
    return sizes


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


def snr(im, metadata, bvals, voxel_size, figure_path):
    return calc_snr(
        im, metadata, bvals, voxel_size=voxel_size, figure_path=figure_path
    )


def select_qa_methods(metadata, bvals):
    """Return the QA functions to run on a scan, based on its sidecars.

    Each function is called as method(im, metadata, bvals, voxel_size, figure_path) and
    returns a JSON-serializable dict of results. The image axes are in the patient frame
    (RAS+, see to_ras), and voxel_size is in mm. The method may save a png figure of the
    scan to figure_path, which is then linked in the results. It should raise RuntimeError if the scan is not
    suitable, which is recorded in the results without stopping the other QA.
    """
    return [snr]


def run_qa(name, paths, figure_dir, summary_dir):
    logger.info("Processing %s", name)
    metadata = load_metadata(paths[0])
    bvals = load_bvals(paths[0])
    affine = nib.load(paths[0]).affine
    transform = to_ras(affine)
    voxel_size = load_voxel_size(paths[0], transform)
    im = load_image(paths, transform)

    results = {
        "images": [Path(path).name for path in paths],
        # Orientation of the stored voxel axes; QA uses them reoriented to RAS
        "voxel_axes": "".join(nib.aff2axcodes(affine)),
    }
    for method in select_qa_methods(metadata, bvals):
        figure_path = figure_dir / method.__name__ / f"{name}.png"
        figure_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            result = method(im, metadata, bvals, voxel_size, figure_path)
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
