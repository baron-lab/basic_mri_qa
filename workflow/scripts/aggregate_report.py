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


def compare_sessions(results, mad_threshold, min_percent):
    """Find the sessions with an unusual SNR for one scan type.

    An SNR is unusual if its distance from the median exceeds both mad_threshold robust
    standard deviations (1.4826 * median absolute deviation) and min_percent of the
    median. Returns None if no session has an SNR.
    """
    snrs = {session: r["snr"] for session, r in results.items() if "snr" in r}
    if not snrs:
        return None
    values = np.array(list(snrs.values()))
    median = float(np.median(values))
    limit = None
    if len(values) >= MIN_SESSIONS:
        robust_std = 1.4826 * float(np.median(np.abs(values - median)))
        limit = max(mad_threshold * robust_std, min_percent / 100 * median)
    return {
        "snrs": snrs,
        "median": median,
        "limit": limit,
        "percent": {s: 100 * (snr / median - 1) for s, snr in snrs.items()},
        "unusual": {
            s for s, snr in snrs.items() if limit and abs(snr - median) > limit
        },
    }


def make_warnings(scan_types, comparisons, report_dir):
    items = []
    for scan_type, results in scan_types.items():
        comparison = comparisons[scan_type]
        for session, result in results.items():
            scan = f"<b>{escape(session)}</b>, {escape(scan_type)}"
            if "error" in result:
                items.append(f"{scan}: SNR failed. {escape(result['error'])}")
            elif session in comparison["unusual"]:
                percent = comparison["percent"][session]
                link = figure_link(result, report_dir)
                items.append(
                    f"{scan}: SNR {result['snr']:.1f} is {abs(percent):.0f}% "
                    f"{'above' if percent > 0 else 'below'} the median of "
                    f"{comparison['median']:.1f}"
                    + (f" (<a href='{link}' target='_blank'>mask</a>)" if link else "")
                )
    if not items:
        return "<div class='ok-box'>No unusual SNRs were found.</div>"
    return (
        f"<div class='warning-box'><b>Scans to check: {len(items)}</b><ul>"
        + "".join(f"<li>{item}</li>" for item in items)
        + "</ul></div>"
    )


def make_chart(scan_types, comparisons, report_dir):
    """Plot each SNR relative to the median of its scan type, one row per type.

    Clicking a mark opens the mask figure of that scan.
    """
    comparisons = {k: c for k, c in comparisons.items() if c}
    left, right, row_height, top = 330, 1070, 30, 30
    bottom = top + row_height * len(comparisons)

    # Axis covers all points and limits, but stops at 100% so that one extreme value
    # does not squash the rest
    extent = [25.0]
    for c in comparisons.values():
        extent += [abs(p) for p in c["percent"].values()]
        extent.append(100 * (c["limit"] or 0) / c["median"])
    axis_max = min(100, 5 * np.ceil(max(extent) * 1.05 / 5))
    tick_step = 10 if axis_max <= 50 else 25

    def x(percent):
        clipped = np.clip(percent, -axis_max, axis_max)
        return left + (right - left) * (clipped + axis_max) / (2 * axis_max)

    parts = []
    for tick in range(-100, 101, tick_step):
        if abs(tick) > axis_max:
            continue
        color = "#7f8c8d" if tick == 0 else "#e3e7e8"
        label = "median" if tick == 0 else f"{tick:+d}%"
        parts.append(
            f"<line x1='{x(tick):.1f}' x2='{x(tick):.1f}' y1='{top}' y2='{bottom}' "
            f"stroke='{color}'/><text x='{x(tick):.1f}' y='{top - 10}' "
            f"text-anchor='middle'>{label}</text>"
        )
    bands, marks = [], []
    for row, (scan_type, c) in enumerate(comparisons.items()):
        y = top + row_height * (row + 0.5)
        parts.append(
            f"<text x='{left - 12}' y='{y + 4}' text-anchor='end'>"
            f"{escape(scan_type)}</text>"
        )
        if c["limit"]:
            limit = 100 * c["limit"] / c["median"]
            bands.append(
                f"<rect x='{x(-limit):.1f}' width='{x(limit) - x(-limit):.1f}' "
                f"y='{y - 10}' height='20' rx='4' fill='#e8eef2'/>"
            )
        # Unusual values last, so that they are drawn on top
        for session in sorted(c["snrs"], key=lambda s: s in c["unusual"]):
            percent = c["percent"][session]
            cx = x(percent)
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
                f"{session}\n{scan_type}\nSNR {c['snrs'][session]:.1f} "
                f"({percent:+.0f}% from median {c['median']:.1f})"
                + ("\nClick to see the mask" if link else "")
            )
            hit = (
                f"<circle class='hit' cx='{cx:.1f}' cy='{y}' r='9' "
                f"data-tip='{escape(tip, quote=True)}'/>"
            )
            marks.append(f"<a href='{link}' target='_blank'>{hit}</a>" if link else hit)
    return (
        f"<svg viewBox='0 0 1100 {bottom + 10}' role='img' "
        "aria-label='SNR of each session relative to the median of its scan type'>"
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


def main(
    summary_paths, scans_tsvs, report_path, version, mad_threshold, min_percent
):
    report_dir = Path(report_path).parent
    sessions, scan_types = load_results(summary_paths)
    start_times = load_start_times(scans_tsvs)
    comparisons = {
        name: compare_sessions(results, mad_threshold, min_percent)
        for name, results in scan_types.items()
    }
    few = [n for n, c in comparisons.items() if c and c["limit"] is None]
    few_note = (
        f"<p>Not checked for unusual values, as fewer than {MIN_SESSIONS} sessions have "
        f"an SNR: {escape(', '.join(few))}.</p>"
        if few
        else ""
    )
    title = "Basic MRI QA: aggregate report"
    html = f"""<!DOCTYPE html>
<html lang='en'><head><meta charset='utf-8'><title>{title}</title>
<style>{STYLE}</style></head><body>
<h1>{title}</h1>
{make_warnings(scan_types, comparisons, report_dir)}
<div class='summary-box'>{len(sessions)} sessions, {len(scan_types)} scan types,
basic_mri_qa v{escape(version)}.
<p>Each scan is compared with the same scan type in all other sessions. An SNR is marked
as unusual if it differs from the median by more than {min_percent:g}% and by more than
{mad_threshold:g} robust standard deviations (from the median absolute deviation).
SNRs should not be compared between scan types.</p>{few_note}</div>
<h2>SNR relative to the median of each scan type</h2>
<div class='summary-box'>
<p>Each mark is one session; hover for details, or click to see the mask used for
the SNR. Grey bands show the expected range, and
<span style='color:#c0392b'>&#9670;</span> marks unusual values outside it.</p>
{make_chart(scan_types, comparisons, report_dir)}</div>
<h2>SNR values</h2>
<p>Click an SNR to see the slice of the scan with the most signal beside its mask.</p>
{make_table(sessions, start_times, scan_types, comparisons, report_dir)}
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
        **snakemake.params.snr_outliers,
    )
