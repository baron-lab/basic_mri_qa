# basic_mri_qa

A [Snakemake](https://snakemake.readthedocs.io) pipeline for basic quality assurance of
MRI data in a [BIDS](https://bids.org) dataset. It measures the signal-to-noise ratio
(SNR) of every scan and the size of the object in it, compares each scan with the same
scan type in all other sessions, and writes an HTML report that highlights unusual
values.

## Installation

The pipeline runs on Linux (x86-64), and its software is managed with
[pixi](https://pixi.sh). Clone this repository, then install the environment from the
repository root:

```bash
git clone https://github.com/baron-lab/basic_mri_qa.git
cd basic_mri_qa
pixi install
```

## Configuration

The defaults are in [config/config.yml](config/config.yml). Don't edit that file for a
study. Instead, create your own YAML file with only the settings you want to change. The
only required setting is the BIDS dataset:

```yaml
bids_dir: /path/to/bids
```

Optional settings:

| Setting | Default | Description |
|---|---|---|
| `participant_label` | `[]` (all) | Subjects to include, without the `sub-` prefix |
| `exclude_participant_label` | `[]` | Subjects to exclude |
| `filters` | `{}` | Restrict the images checked by BIDS entities (pybids names), e.g. `{datatype: [anat, dwi]}` |
| `exclude_suffix` | `[TB1map]` | Image types to skip, by BIDS suffix. Your list replaces the default list |
| `snr_outliers` | `mad_threshold: 3.5`, `min_percent: 15` | When an SNR is marked as unusual (see [The report](#the-report)) |
| `mask_size_outliers` | `mad_threshold: 3.5`, `min_percent: 15` | When a mask size is marked as unusual |
| `resources` | 2 threads, 8000 MB, 60 min | Resources for each subject/session job |

Quote numeric subject labels (e.g. `["001"]`) so that leading zeros are kept. Anything
in the dataset's `derivatives/` folder is ignored.

## Running

From the repository root, run on the local machine with:

```bash
pixi run snakemake --cores all --configfile /path/to/userconfig.yml
```

On a slurm cluster, each subject/session can run as its own job:

```bash
pixi run snakemake --executor slurm --jobs 20 --configfile /path/to/userconfig.yml
```

Add any settings your cluster needs, e.g. `--default-resources slurm_account=<account>`.
Add `-n` to either command for a dry run, which lists the jobs without running them.

Running again only redoes what is out of date. Sessions that have already been checked
are skipped unless their images or the QA code have changed. The report is rebuilt
whenever any session's results change.

## Outputs

Results are written into the dataset, to
`<bids_dir>/derivatives/basic_mri_qa_v<version>`, where the version is the one in
[pixi.toml](pixi.toml):

```
basic_mri_qa_v0.1/
├── aggregate_report.html                 # summary of all sessions
├── logs/sub-<label>/ses-<label>/         # one log per session
└── sub-<label>/ses-<label>/
    ├── sub-<label>_ses-<label>_qa.json   # QA results for every scan in the session
    └── figures/snr/<scan>.png            # image and noise mask used for each SNR
```

Datasets without sessions use the same layout without the `ses-` folders.

## How SNR is measured

SNR is the median signal magnitude divided by the standard deviation of the noise.

- **Noise mask.** Background voxels are found from the histogram of the image, whose
  tallest peak is assumed to be the noise. A voxel is noise if the average magnitude of
  its 3×3×3 neighbourhood is below a threshold set from that peak. All other voxels are
  signal.
- **4D scans.** At most 5 volumes are used: those with the shortest echo times if the
  JSON sidecar has `EchoTimes`, otherwise equally spaced volumes. For diffusion scans
  with a `.bval` file, the signal comes from the 5 volumes with the lowest b-values.
  All coils of each volume are pooled; coil information comes from the sidecar's
  `VolumeLoopOrder` and `VolumeLoopSizes`.
- **Complex data.** If a scan has `part-real` and `part-imag` images, the noise standard
  deviation is that of the complex values. For magnitude-only scans it is that of the
  magnitude noise, which is about half as large. **SNRs from complex and magnitude scans
  are therefore not comparable**, and neither are SNRs from different scan types.

For each scan, a picture is saved showing sagittal, coronal and axial slices (each the
one with the most signal along its axis) above the same slices of its noise mask. A poor mask is the most likely cause of a wrong SNR, so check these
pictures for any scan that is flagged.

## Mask size

The size of the signal mask is measured along each axis of the patient frame:
left-right (x), posterior-anterior (y) and inferior-superior (z), in mm. Scans can be
stored with their voxel axes in different orders, so each image is first reoriented to
the closest RAS+ orientation from its NIfTI header (by flipping and swapping axes, with
no interpolation; oblique scans get the closest axes). The voxel sizes come from the
header too. It is the extent of the mask: the
distance between the 1st and 99th percentiles of the distances of the signal voxels
from the mask's center of mass along that axis, so that a few stray voxels do not
count. The field of view is treated as circular (periodic), as it is in MRI, so an
object that wraps around from one edge of the field of view to the other has the same
size as if it did not.

Ghosts are included in the signal mask, so an unusually large size can be a sign of
ghosting along that axis, usually a phase-encoding direction. A size that differs in
either direction can also mean a poor mask or a differently sized or positioned object.

## The report

`aggregate_report.html` groups the scans by type (the scan name without subject and
session) and compares each session's SNR and mask sizes with the median for that type.
A value is marked as unusual if it differs from the median by more than both of these,
set separately for SNR (`snr_outliers`) and mask size (`mask_size_outliers`):

- `mad_threshold` robust standard deviations (1.4826 × the median absolute deviation), and
- `min_percent` percent of the median.

Scan types with fewer than 4 sessions are not checked. The report contains:

- a list of scans to check: unusual values and scans whose SNR could not be measured;
- a chart of every SNR relative to the median of its scan type;
- a table of all SNRs, with sessions ordered by acquisition date, taken from each
  session's `_scans.tsv`;
- charts of the mask size along x, y and z relative to the median of each scan type.

Click an SNR in the table, or a mark in any chart, to open the picture of its mask.

## License

[MIT](LICENSE)
