"""Summarize the SNR of every scan in one html report, highlighting unusual values.

Called by the aggregate_report rule, which provides the `snakemake` object.
"""

import csv
import json
import os
import re
from collections import defaultdict
from html import escape
from pathlib import Path

import numpy as np

# With fewer sessions than this, there is not enough data to say what is unusual
MIN_SESSIONS = 4

STYLE = """
body { font-family: Arial, sans-serif; margin: 20px; background-color: #f5f5f5;
       color: #2c3e50; }
h1 { border-bottom: 3px solid #3498db; padding-bottom: 10px; }
h3 { color: #34495e; margin-bottom: 0; }
h2 { color: #34495e; border-bottom: 2px solid #95a5a6; padding-bottom: 5px;
     margin-top: 30px; }
.summary-box { background-color: white; padding: 15px; border-radius: 5px;
               box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin: 10px 0; }
.warning-box { background-color: #fdecea; border-left: 6px solid #e74c3c;
               padding: 15px; border-radius: 5px; margin: 10px 0; }
.ok-box { background-color: #eafaf1; border-left: 6px solid #27ae60;
          padding: 15px; border-radius: 5px; margin: 10px 0; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; background-color: white; }
th, td { border: 1px solid #ddd; padding: 6px 8px; text-align: right;
         font-size: 0.9em; }
th { background-color: #3498db; color: white; vertical-align: bottom; }
th:first-child, td:first-child { text-align: left; white-space: nowrap;
                                 position: sticky; left: 0; }
td:first-child { background-color: white; }
.date { white-space: nowrap; }
tr.reference td { background-color: #ecf0f1; white-space: nowrap; }
td a { color: inherit; }
.warn { color: #c0392b; background-color: #fdecea; font-weight: bold;
        white-space: nowrap; }
svg { width: 100%; max-width: 1100px; display: block; }
svg text { font-size: 12px; fill: #34495e; }
.hit { fill: transparent; cursor: pointer; }
.hit:hover { stroke: #2c3e50; stroke-width: 1.5; }
#tip { position: fixed; display: none; background: #2c3e50; color: white;
       padding: 6px 9px; border-radius: 4px; font-size: 0.85em; white-space: pre-line;
       pointer-events: none; }
"""

TOOLTIP_SCRIPT = """
const tip = document.getElementById('tip');
document.querySelectorAll('.hit').forEach(mark => {
  mark.addEventListener('mousemove', event => {
    tip.textContent = mark.dataset.tip;
    tip.style.display = 'block';
    const x = Math.min(event.clientX + 14, window.innerWidth - tip.offsetWidth - 8);
    tip.style.left = x + 'px';
    tip.style.top = (event.clientY + 14) + 'px';
  });
  mark.addEventListener('mouseleave', () => { tip.style.display = 'none'; });
});
"""


def load_results(summary_paths):
    """Return {session: path} and {scan type: {session: snr results}}.

    The scan type is the scan name without its subject and session. Figure paths in
    the results are made relative to the working directory.
    """
    sessions = {}
    scan_types = defaultdict(dict)
    for path in summary_paths:
        session = Path(path).name.removesuffix("_qa.json").replace("_", " ")
        sessions[session] = path
        for name, results in json.loads(Path(path).read_text()).items():
            scan_type = re.sub(r"^sub-[^_]+_(ses-[^_]+_)?", "", name)
            snr = results["snr"]
            if "figure" in snr:
                snr["figure"] = Path(path).parent / snr["figure"]
            scan_types[scan_type][session] = snr
    return sessions, dict(sorted(scan_types.items()))


def load_start_times(scans_tsvs):
    """Return {session: ISO time of its first scan}, from the BIDS scans.tsv files."""
    start_times = {}
    for path in scans_tsvs:
        with open(path, encoding="utf-8-sig", newline="") as file:
            rows = list(csv.DictReader(file, delimiter="\t"))
        times = [row.get("acq_time") for row in rows]
        times = [time for time in times if time and time != "n/a"]
        if times:
            session = Path(path).name.removesuffix("_scans.tsv").replace("_", " ")
            start_times[session] = min(times)
    return start_times


def figure_link(result, report_dir):
    """Return the escaped href of a result's figure, or None if it has none."""
    if "figure" not in result:
        return None
    return escape(os.path.relpath(result["figure"], report_dir), quote=True)


def compare_sessions(by_session, mad_threshold, min_percent):
    """Find the sessions with an unusual value of a metric, for one scan type.

    by_session is {session: value}. A value is unusual if its distance from the median
    exceeds both mad_threshold robust standard deviations (1.4826 * median absolute
    deviation) and min_percent of the median. Returns None if there are no values.
    """
    if not by_session:
        return None
    values = np.array(list(by_session.values()))
    median = float(np.median(values))
    limit = None
    if len(values) >= MIN_SESSIONS:
        robust_std = 1.4826 * float(np.median(np.abs(values - median)))
        limit = max(mad_threshold * robust_std, min_percent / 100 * median)
    return {
        "values": by_session,
        "median": median,
        "limit": limit,
        "percent": {s: 100 * (v / median - 1) for s, v in by_session.items()},
        "unusual": {
            s for s, v in by_session.items() if limit and abs(v - median) > limit
        },
    }


def compare_metric(scan_types, get_value, mad_threshold, min_percent):
    """Return {scan type: comparison} for the metric that get_value(result) returns.

    get_value returns None for results without the metric.
    """
    comparisons = {}
    for scan_type, results in scan_types.items():
        values = {s: get_value(r) for s, r in results.items() if "error" not in r}
        values = {s: v for s, v in values.items() if v is not None}
        comparisons[scan_type] = compare_sessions(values, mad_threshold, min_percent)
    return comparisons


class Metric:
    """A metric shown in the report, e.g. the SNR."""

    def __init__(self, name, comparisons, digits=1, unit=""):
        self.name = name
        self.comparisons = comparisons
        self.digits = digits
        self.unit = unit

    def format(self, value):
        return f"{value:.{self.digits}f}{self.unit}"


def make_warnings(scan_types, metrics, report_dir):
    """List failed scans and unusual values of every metric, one item per scan."""
    items = []
    for scan_type, results in scan_types.items():
        for session, result in results.items():
            scan = f"<b>{escape(session)}</b>, {escape(scan_type)}"
            if "error" in result:
                items.append(f"{scan}: SNR failed. {escape(result['error'])}")
                continue
            problems = []
            for metric in metrics:
                comparison = metric.comparisons[scan_type]
                if comparison and session in comparison["unusual"]:
                    percent = comparison["percent"][session]
                    problems.append(
                        f"{metric.name} "
                        f"{metric.format(comparison['values'][session])} is "
                        f"{abs(percent):.0f}% {'above' if percent > 0 else 'below'} "
                        f"the median of {metric.format(comparison['median'])}"
                    )
            if problems:
                link = figure_link(result, report_dir)
                items.append(
                    f"{scan}: "
                    + "; ".join(problems)
                    + (f" (<a href='{link}' target='_blank'>mask</a>)" if link else "")
                )
    if not items:
        return "<div class='ok-box'>No unusual values were found.</div>"
    return (
        f"<div class='warning-box'><b>Scans to check: {len(items)}</b><ul>"
        + "".join(f"<li>{item}</li>" for item in items)
        + "</ul></div>"
    )


def nice_step(span, target_ticks=8):
    """Return a round tick spacing (1, 2 or 5 times a power of 10) for an axis span."""
    raw = span / target_ticks
    power = 10 ** np.floor(np.log10(raw))
    return next(m * power for m in (1, 2, 5, 10) if m * power >= raw)


def make_chart(scan_types, metric, report_dir, absolute=False):
    """Plot each value of a metric, one row per scan type.

    The horizontal axis is the percent difference from the median of each scan type, or
    with absolute=True the value itself (in the metric's unit), with a tick marking the
    median of each row. Clicking a mark opens the mask figure of that scan.
    """
    comparisons = {k: c for k, c in metric.comparisons.items() if c}
    if not comparisons:
        return "<p>No values.</p>"
    left, right, row_height, top = 330, 1070, 30, 30
    bottom = top + row_height * len(comparisons)

    if absolute:
        # Axis covers all values and expected ranges
        ends = []
        for c in comparisons.values():
            ends += list(c["values"].values())
            ends += [c["median"] - (c["limit"] or 0), c["median"] + (c["limit"] or 0)]
        low, high = min(ends), max(ends)
        pad = 0.05 * (high - low) or 0.5
        step = nice_step(high - low + 2 * pad)
        axis_min = step * np.floor((low - pad) / step)
        axis_max = step * np.ceil((high + pad) / step)
        ticks = np.arange(axis_min, axis_max + step / 2, step)

        def position(c, value):
            return value

        def x(value):
            return left + (right - left) * (value - axis_min) / (axis_max - axis_min)

        tick_labels = [(t, f"{t:g}{metric.unit}", "#e3e7e8") for t in ticks]
    else:
        # Axis covers all points and limits, but stops at 100% so that one extreme
        # value does not squash the rest
        extent = [25.0]
        for c in comparisons.values():
            extent += [abs(p) for p in c["percent"].values()]
            extent.append(100 * (c["limit"] or 0) / c["median"])
        axis_max = min(100, 5 * np.ceil(max(extent) * 1.05 / 5))
        tick_step = 10 if axis_max <= 50 else 25

        def position(c, value):
            return 100 * (value / c["median"] - 1)

        def x(percent):
            clipped = np.clip(percent, -axis_max, axis_max)
            return left + (right - left) * (clipped + axis_max) / (2 * axis_max)

        tick_labels = [
            (t, "median" if t == 0 else f"{t:+d}%", "#7f8c8d" if t == 0 else "#e3e7e8")
            for t in range(-100, 101, tick_step)
            if abs(t) <= axis_max
        ]

    parts = []
    for tick, label, color in tick_labels:
        parts.append(
            f"<line x1='{x(tick):.1f}' x2='{x(tick):.1f}' y1='{top}' y2='{bottom}' "
            f"stroke='{color}'/><text x='{x(tick):.1f}' y='{top - 10}' "
            f"text-anchor='middle'>{escape(label)}</text>"
        )
    bands, marks = [], []
    for row, (scan_type, c) in enumerate(comparisons.items()):
        y = top + row_height * (row + 0.5)
        parts.append(
            f"<text x='{left - 12}' y='{y + 4}' text-anchor='end'>"
            f"{escape(scan_type)}</text>"
        )
        if c["limit"]:
            x0 = x(position(c, c["median"] - c["limit"]))
            x1 = x(position(c, c["median"] + c["limit"]))
            bands.append(
                f"<rect x='{x0:.1f}' width='{x1 - x0:.1f}' "
                f"y='{y - 10}' height='20' rx='4' fill='#e8eef2'/>"
            )
        if absolute:
            xm = x(c["median"])
            bands.append(
                f"<line x1='{xm:.1f}' x2='{xm:.1f}' y1='{y - 11}' y2='{y + 11}' "
                "stroke='#7f8c8d' stroke-width='2'/>"
            )
        # Unusual values last, so that they are drawn on top
        for session in sorted(c["values"], key=lambda s: s in c["unusual"]):
            percent = c["percent"][session]
            cx = x(position(c, c["values"][session]))
            if session in c["unusual"]:
                marks.append(
                    f"<path d='M{cx:.1f} {y - 8}l8 8l-8 8l-8 -8z' fill='#c0392b' "
                    "stroke='white' stroke-width='1.5'/>"
                )
            else:
                marks.append(
                    f"<circle cx='{cx:.1f}' cy='{y}' r='5' fill='#2980b9' "
                    "fill-opacity='0.75' stroke='white'/>"
                )
            link = figure_link(scan_types[scan_type][session], report_dir)
            tip = (
                f"{session}\n{scan_type}\n"
                f"{metric.name} {metric.format(c['values'][session])} "
                f"({percent:+.0f}% from median {metric.format(c['median'])})"
                + ("\nClick to see the mask" if link else "")
            )
            hit = (
                f"<circle class='hit' cx='{cx:.1f}' cy='{y}' r='9' "
                f"data-tip='{escape(tip, quote=True)}'/>"
            )
            marks.append(f"<a href='{link}' target='_blank'>{hit}</a>" if link else hit)
    relative = "" if absolute else " relative to the median of its scan type"
    return (
        f"<svg viewBox='0 0 1100 {bottom + 10}' role='img' "
        f"aria-label='{escape(metric.name, quote=True)} of each session{relative}'>"
        + "".join(bands + parts + marks)
        + "</svg>"
    )


def make_table(sessions, start_times, scan_types, comparisons, report_dir):
    """Table of SNRs, with sessions in order of date (those without a date are last)."""

    def row(cells, attributes=""):
        return f"<tr{attributes}>" + "".join(cells) + "</tr>"

    # <wbr> lets the long names wrap at underscores
    header = ["<th>Session</th>", "<th>Acquisition date</th>"] + [
        f"<th>{escape(name).replace('_', '_<wbr>')}</th>" for name in scan_types
    ]
    medians = ["<td>Median</td>", "<td></td>"]
    ranges = ["<td>Expected range</td>", "<td></td>"]
    for name in scan_types:
        c = comparisons[name]
        medians.append(f"<td>{c['median']:.1f}</td>" if c else "<td>-</td>")
        if c and c["limit"]:
            low, high = max(0, c["median"] - c["limit"]), c["median"] + c["limit"]
            ranges.append(f"<td>{low:.1f} - {high:.1f}</td>")
        else:
            ranges.append("<td>-</td>")

    rows = [row(header)]
    rows += [row(cells, " class='reference'") for cells in (medians, ranges)]
    for session in sorted(sessions, key=lambda s: (start_times.get(s, "9999"), s)):
        link = escape(os.path.relpath(sessions[session], report_dir), quote=True)
        date = start_times.get(session, "-")[:10]
        cells = [
            f"<td><a href='{link}'>{escape(session)}</a></td>",
            f"<td class='date'>{escape(date)}</td>",
        ]
        for name, results in scan_types.items():
            result = results.get(session)
            if result is None:
                cells.append("<td>-</td>")
            elif "error" in result:
                cells.append("<td class='warn'>failed</td>")
            else:
                value = f"{result['snr']:.1f}"
                link = figure_link(result, report_dir)
                if link:
                    value = (
                        f"<a href='{link}' target='_blank' "
                        f"title='Mask used for the SNR'>{value}</a>"
                    )
                if session in comparisons[name]["unusual"]:
                    arrow = "▲" if comparisons[name]["percent"][session] > 0 else "▼"
                    cells.append(f"<td class='warn'>{arrow} {value}</td>")
                else:
                    cells.append(f"<td>{value}</td>")
        rows.append(row(cells))
    return "<div class='scroll'><table>" + "".join(rows) + "</table></div>"


def mask_size_getter(axis):
    def get_value(result):
        sizes = result.get("mask_size_mm")
        return sizes[axis] if sizes else None

    return get_value


def main(summary_paths, scans_tsvs, report_path, version, snr_outliers, size_outliers):
    report_dir = Path(report_path).parent
    sessions, scan_types = load_results(summary_paths)
    start_times = load_start_times(scans_tsvs)
    snr = Metric(
        "SNR", compare_metric(scan_types, lambda r: r.get("snr"), **snr_outliers)
    )
    sizes = [
        Metric(
            f"Mask size {direction}",
            compare_metric(scan_types, mask_size_getter(i), **size_outliers),
            digits=2,
            unit=" mm",
        )
        for i, direction in enumerate(
            ["left-right (x)", "posterior-anterior (y)", "inferior-superior (z)"]
        )
    ]
    comparisons = snr.comparisons
    few = [n for n, c in comparisons.items() if c and c["limit"] is None]
    few_note = (
        f"<p>Not checked for unusual values, as fewer than {MIN_SESSIONS} sessions have "
        f"results: {escape(', '.join(few))}.</p>"
        if few
        else ""
    )
    size_charts = "".join(
        f"<h3>{escape(metric.name)}</h3>{make_chart(scan_types, metric, report_dir, absolute=True)}"
        for metric in sizes
    )
    title = "Basic MRI QA: aggregate report"
    html = f"""<!DOCTYPE html>
<html lang='en'><head><meta charset='utf-8'><title>{title}</title>
<style>{STYLE}</style></head><body>
<h1>{title}</h1>
{make_warnings(scan_types, [snr, *sizes], report_dir)}
<div class='summary-box'>{len(sessions)} sessions, {len(scan_types)} scan types,
basic_mri_qa v{escape(version)}.
<p>Each scan is compared with the same scan type in all other sessions. A value is
marked as unusual if it differs from the median by more than a minimum percentage and by
more than a number of robust standard deviations (from the median absolute deviation):
{snr_outliers['min_percent']:g}% and {snr_outliers['mad_threshold']:g} for SNR, and
{size_outliers['min_percent']:g}% and {size_outliers['mad_threshold']:g} for mask size.
Values should not be compared between scan types.</p>{few_note}</div>
<h2>SNR relative to the median of each scan type</h2>
<div class='summary-box'>
<p>Each mark is one session; hover for details, or click to see the mask used for
the SNR. Grey bands show the expected range, and
<span style='color:#c0392b'>&#9670;</span> marks unusual values outside it.</p>
{make_chart(scan_types, snr, report_dir)}</div>
<h2>SNR values</h2>
<p>Click an SNR to see three orthogonal slices of the scan above its mask.</p>
{make_table(sessions, start_times, scan_types, comparisons, report_dir)}
<h2>Mask size</h2>
<div class='summary-box'>
<p>The extent of the signal mask along each axis of the patient frame (from the NIfTI
header; for oblique scans, the closest image axis): the distance between the 1st and
99th percentiles of the distances of the signal voxels from the mask's center of mass
along that axis, so that a few stray voxels do not count. The field of view is treated
as circular, so an object that wraps around from one edge to the other is not counted
as larger. Ghosts are included in the signal mask, so an unusually large
size can be a sign of ghosting along that axis, usually a phase-encoding direction.
Each mark is one session; hover for details, or click to see the mask. Dark ticks show
the median of each scan type, grey bands the expected range, and
<span style='color:#c0392b'>&#9670;</span> marks unusual values outside it.</p>
{size_charts}</div>
<div id='tip'></div><script>{TOOLTIP_SCRIPT}</script>
</body></html>
"""
    Path(report_path).write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main(
        snakemake.input.summaries,
        snakemake.input.scans_tsvs,
        snakemake.output.report,
        snakemake.params.version,
        snakemake.params.snr_outliers,
        snakemake.params.mask_size_outliers,
    )
