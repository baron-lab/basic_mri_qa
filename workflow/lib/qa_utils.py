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


def save_mask_figure(image, signal_mask, path, title="", volume=None):
    """Save a slice of a 3D image beside the same slice of its mask.

    The slice (along the 3rd axis) is the one with the most signal in the mask.
    """
    z = int(np.argmax(signal_mask.sum(axis=(0, 1))))
    vmax = np.percentile(image[signal_mask], 99) if signal_mask.any() else image.max()
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.5))
    slice_title = f"Slice {z}" + ("" if volume is None else f", volume {volume}")
    panels = [
        (image[:, :, z], vmax, slice_title),
        (signal_mask[:, :, z], 1, "Signal (white) and noise (black)"),
    ]
    for ax, (data, top, label) in zip(axes, panels):
        ax.imshow(
            data.T, cmap="gray", vmin=0, vmax=top, origin="lower", interpolation="nearest"
        )
        ax.set_title(label)
        ax.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=QA_DPI)
    plt.close(fig)


def calc_snr(im, metadata=None, bvals=None, max_volumes=5, figure_path=None):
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

    If figure_path is given, a figure is saved there of the signal volume with the
    highest median signal (magnitudes summed over coils), showing its slice with the
    most signal beside the mask.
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
        )

    return {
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
