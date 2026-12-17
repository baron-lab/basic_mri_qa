import logging
from pathlib import Path

import matplotlib
import numpy as np
from scipy.ndimage import convolve

matplotlib.use("Agg")  # no display needed (e.g. cluster nodes)
import matplotlib.pyplot as plt  # noqa: E402

logger = logging.getLogger(__name__)

# Resolution of the saved QA figures (they are embedded in html QC reports)
QA_DPI = 50


def find_noise_mask(im):
    # Find threshold for masking noise.
    # Primary assumption: the bin with the most counts represents the peak of the noise histogram. This assumption is usually pretty safe for mri.
    # Sum magnitudes over all dimensions beyond 3 to make separation of noise and signal easier. A complex sum is not used because
    # phase differences (e.g. between echoes or coils) can cancel signal. One volume is added at a time to limit memory use.
    im_a = np.zeros(im.shape[:3], dtype=np.abs(im[:1]).dtype)
    for index in np.ndindex(im.shape[3:]):
        im_a += np.abs(im[(..., *index)])

    # Compute histogram
    num_bins = int(min(10000, max(1, im_a.size // 200)))
    counts, edges = np.histogram(im_a, bins=num_bins)
    i_max = int(np.argmax(counts))
    n_max = counts[i_max]

    # Check for too few or too many bins
    ntry = 0
    while i_max < 9:
        if n_max < 50 or ntry > 10:
            raise RuntimeError(
                f"Cannot find noise threshold (i_max={i_max}, n_max={n_max})."
            )
        num_bins = num_bins * 2
        counts, edges = np.histogram(im_a, bins=num_bins)
        i_max = int(np.argmax(counts))
        n_max = counts[i_max]
        ntry = ntry + 1

    thresh = edges[i_max] + edges[i_max + 1]

    # Enforce that local magnitude is less than threshold (3x3 for 2D, 3x3x3 for >=3D)
    n_spatial = min(3, im_a.ndim)
    kern_shape = (3,) * n_spatial + (1,) * (im_a.ndim - n_spatial)
    kern = np.ones(kern_shape, dtype=im_a.dtype) / (3**n_spatial)
    mask = convolve(im_a, kern, mode="constant", cval=0.0) < thresh

    return mask, thresh


def spaced_indices(n, max_count):
    """Return up to max_count equally spaced indices covering 0 to n - 1."""
    return np.linspace(0, n - 1, min(n, max_count)).round().astype(int)


def lowest_indices(values, max_count):
    """Return the indices of up to max_count of the lowest values.

    Ties are broken by choosing equally spaced indices.
    """
    values = np.asarray(values)
    if values.size <= max_count:
        return np.arange(values.size)
    cutoff = np.sort(values)[max_count - 1]
    below = np.flatnonzero(values < cutoff)
    tied = np.flatnonzero(values == cutoff)
    chosen = tied[spaced_indices(tied.size, max_count - below.size)]
    return np.sort(np.concatenate([below, chosen]))


def group_coils(n_images, metadata):
    """Work out which 3D images of a 4D scan are different coils of the same volume.

    Uses the VolumeLoopOrder and VolumeLoopSizes sidecar fields, which list the loops
    from outermost (slowest changing) to innermost. Without them, each 3D image is
    assumed to be a separate volume.

    Returns
    -------
    images : array of shape (coils, volumes)
        Index of each 3D image.
    echo_times : array of shape (volumes,), or None if unknown
    """
    order = metadata.get("VolumeLoopOrder") or []
    sizes = metadata.get("VolumeLoopSizes") or []
    images = np.arange(n_images)
    if not order:
        return images[np.newaxis], None
    if len(order) != len(sizes) or np.prod(sizes) != n_images:
        logger.warning(
            "Ignoring VolumeLoopOrder %s with sizes %s, which does not match %d images",
            order,
            sizes,
            n_images,
        )
        return images[np.newaxis], None

    echo_times = None
    if "ECHO" in order:
        echo_axis = order.index("ECHO")
        known = metadata.get("EchoTimes") or []
        if len(known) == sizes[echo_axis]:
            echo_times = np.asarray(known)[np.indices(sizes)[echo_axis]]

    n_coils = 1
    images = images.reshape(sizes)
    if "COIL" in order:
        coil_axis = order.index("COIL")
        n_coils = sizes[coil_axis]
        images = np.moveaxis(images, coil_axis, 0)
        if echo_times is not None:
            echo_times = np.moveaxis(echo_times, coil_axis, 0)
    if echo_times is not None:
        echo_times = echo_times.reshape(n_coils, -1)[0]
    return images.reshape(n_coils, -1), echo_times


def circular_offsets(positions, n):
    """Return signed distances of positions from their circular center of mass.

    The positions (0 to n - 1) are treated as points on a circle, as in an MRI field of
    view, where anything beyond one edge wraps around to the other. The distances are
    in the range -n/2 to n/2.
    """
    angles = 2 * np.pi * positions / n
    center = np.angle(np.mean(np.exp(1j * angles))) * n / (2 * np.pi)
    return (positions - center + n / 2) % n - n / 2


def mask_size(mask, voxel_size, percentile=1):
    """Return the extent of a 3D mask along each axis, in the units of voxel_size.

    The extent along an axis is the distance between the given low and high
    percentiles (1st and 99th by default) of the distances of the mask voxels from the
    mask's center of mass along it, so that a few stray voxels do not count. The field
    of view is treated as circular, so an object that wraps around from one edge to
    the other has the same extent as if it did not. Anything else included in the mask
    away from the object, such as a ghost, makes the extent larger along the axis it
    lies on.
    """
    sizes = []
    for axis, positions in enumerate(np.nonzero(mask)):
        if positions.size == 0:
            sizes.append(0.0)
            continue
        offsets = circular_offsets(positions, mask.shape[axis])
        low, high = np.percentile(offsets, [percentile, 100 - percentile])
        sizes.append(float((high - low + 1) * voxel_size[axis]))
    return sizes


def save_mask_figure(image, signal_mask, path, title="", volume=None, voxel_size=None):
    """Save three orthogonal slices of a 3D image above the same slices of its mask.

    Each slice is the one with the most signal in the mask along its axis. Slices
    across the x axis show the y-z plane, and so on, so anything in the mask beyond the
    ends of the object along any axis can be seen. The image axes should be in the RAS+
    patient frame, so that the views are sagittal, coronal and axial.
    """
    voxel_size = voxel_size if voxel_size is not None else (1, 1, 1)
    vmax = np.percentile(image[signal_mask], 99) if signal_mask.any() else image.max()
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    # Views across each axis, for images in the RAS+ patient frame
    views = ["Sagittal", "Coronal", "Axial"]
    for axis in range(3):
        others = [a for a in range(3) if a != axis]
        index = int(np.argmax(signal_mask.sum(axis=tuple(others))))
        # Horizontal is the first remaining axis and vertical the second
        aspect = voxel_size[others[1]] / voxel_size[others[0]]
        label = (
            f"{views[axis]} ({'xyz'[axis]} = {index})"
            + ("" if volume is None else f", volume {volume}")
        )
        panels = [
            (np.take(image, index, axis=axis), vmax, label),
            (np.take(signal_mask, index, axis=axis), 1, "Signal (white), noise (black)"),
        ]
        for row, (data, top, panel_title) in enumerate(panels):
            ax = axes[row, axis]
            ax.imshow(
                data.T,
                cmap="gray",
                vmin=0,
                vmax=top,
                origin="lower",
                interpolation="nearest",
                aspect=aspect,
            )
            ax.set_title(panel_title)
            ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=QA_DPI)
    plt.close(fig)


def calc_snr(
    im, metadata=None, bvals=None, max_volumes=5, voxel_size=None, figure_path=None
):
    """Estimate SNR as median(signal magnitude) / std(noise).

    Noise voxels come from find_noise_mask, and all other voxels are signal. For 4D
    images, signal and noise are sampled from all coils of at most max_volumes volumes.
    These are the volumes with the shortest echo times, or equally spaced volumes if
    echo times are not in the metadata (JSON sidecar). If bvals is given, the signal
    instead uses the volumes with the lowest b-values. The mask is made from the signal
    volumes only, because adding volumes with little signal makes the edges of the
    object look like noise.

    For complex images the noise std is that of the complex values, i.e. sqrt(2) times
    the std of the real or imaginary part. For magnitude images it is the std of the
    magnitude (Rayleigh-like) noise, so the two kinds of SNR are not comparable.

    The first three axes of im should be in the patient frame (RAS+), so that mask sizes
    and figure views are comparable between scans stored in different orientations.

    If voxel_size (mm) is given, the extent of the signal mask along each axis is also
    returned (see mask_size). Since ghosts are included in the signal mask, an unusually
    large extent can be a sign of ghosting.

    If figure_path is given, a figure is saved there of the signal volume with the
    highest median signal (magnitudes summed over coils), showing three orthogonal
    slices above the same slices of the mask (see save_mask_figure).
    """
    if im.ndim <= 3:
        im = im[..., np.newaxis]
    else:
        im = im.reshape(*im.shape[:3], -1)
    n_images = im.shape[-1]
    images, echo_times = group_coils(n_images, metadata or {})
    n_coils, n_volumes = images.shape

    if echo_times is not None:
        noise_volumes = lowest_indices(echo_times, max_volumes)
    else:
        noise_volumes = spaced_indices(n_volumes, max_volumes)
    if bvals is None:
        signal_volumes = noise_volumes
    elif len(bvals) == n_images:
        signal_volumes = lowest_indices(np.asarray(bvals)[images[0]], max_volumes)
    else:
        raise RuntimeError(f"Found {len(bvals)} b-values for {n_images} images.")

    signal_im = im[..., images[:, signal_volumes].ravel()]
    noise_mask, thresh = find_noise_mask(signal_im if n_images > 1 else im[..., 0])
    if noise_mask.all() or not noise_mask.any():
        raise RuntimeError("Cannot separate noise from signal.")

    noise = im[..., images[:, noise_volumes].ravel()][noise_mask]
    noise_std = float(np.std(noise, dtype=np.result_type(noise, np.float64)).real)
    if noise_std == 0:
        raise RuntimeError("Noise region has no variation (masked background?).")
    signal_median = float(np.median(np.abs(signal_im[~noise_mask])))

    if figure_path is not None:
        medians = [
            np.median(np.abs(im[..., images[:, v]])[~noise_mask]) for v in signal_volumes
        ]
        volume = int(signal_volumes[int(np.argmax(medians))])
        image = np.abs(im[..., images[:, volume]]).sum(axis=-1)
        save_mask_figure(
            image,
            ~noise_mask,
            figure_path,
            title=f"{Path(figure_path).stem}: SNR {signal_median / noise_std:.1f}",
            volume=volume if n_volumes > 1 else None,
            voxel_size=voxel_size,
        )

    results = {
        "snr": signal_median / noise_std,
        "signal_median": signal_median,
        "noise_std": noise_std,
        "noise_threshold": float(thresh),
        "noise_fraction": float(noise_mask.mean()),
        "is_complex": bool(np.iscomplexobj(im)),
        "n_coils": n_coils,
        # Volume numbers start at 0 and count all coils of a volume as one
        "signal_volumes": signal_volumes.tolist(),
        "noise_volumes": noise_volumes.tolist(),
    }
    if voxel_size is not None:
        results["mask_size_mm"] = mask_size(~noise_mask, voxel_size)
    return results
