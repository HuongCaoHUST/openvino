#!/usr/bin/env python3

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
CLOCK_PREFIX_RE = re.compile(r"^(\d+):(\d+):(\d+(?:\.\d+)?)\s")


def parse_clock_prefix(text):
    match = CLOCK_PREFIX_RE.match(text)
    if not match:
        return None
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600.0 + int(minutes) * 60.0 + float(seconds)


def parse_gst_time(value):
    value = value.strip()
    sign = 1.0
    if value.startswith("-"):
        sign = -1.0
        value = value[1:]
    parts = value.split(":")
    if len(parts) != 3:
        return None
    try:
        return sign * (int(parts[0]) * 3600.0 + int(parts[1]) * 60.0 + float(parts[2]))
    except ValueError:
        return None


def parse_locale_float(value):
    return float(value.replace(",", "."))


def parse_log_file(log_path):
    data = {
        "proctime": [],
        "cpuusage": [],
        "framerate": [],
        "interlatency": [],
        "scheduletime": [],
        "unknown": 0,
    }
    with log_path.open("r", errors="replace") as handle:
        for raw_line in handle:
            line = ANSI_RE.sub("", raw_line).strip()
            if "GST_TRACER" not in line or "::" not in line:
                continue
            timestamp = parse_clock_prefix(line)
            if timestamp is None:
                continue
            marker = "::"
            tracer_part = line.split(marker, 1)[1].strip()
            if "," not in tracer_part:
                continue
            tracer_name = tracer_part.split(",", 1)[0].strip()

            if tracer_name == "proctime":
                m = re.search(r"element=\(string\)([^,]+),\s*time=\(string\)([^;]+)", tracer_part)
                if m:
                    sec = parse_gst_time(m.group(2))
                    if sec is not None:
                        data["proctime"].append((timestamp, m.group(1).strip(), sec * 1000.0))
                continue
            if tracer_name == "cpuusage":
                m = re.search(r"number=\(uint\)(\d+),\s*load=\(double\)([0-9.,]+)", tracer_part)
                if m:
                    data["cpuusage"].append(
                        (timestamp, int(m.group(1)), parse_locale_float(m.group(2)))
                    )
                continue
            if tracer_name == "framerate":
                m = re.search(r"pad=\(string\)([^,]+),\s*fps=\(uint\)(\d+)", tracer_part)
                if m:
                    data["framerate"].append((timestamp, m.group(1).strip(), int(m.group(2))))
                continue
            if tracer_name == "interlatency":
                m = re.search(
                    r"from_pad=\(string\)([^,]+),\s*to_pad=\(string\)([^,]+),\s*"
                    r"time=\(string\)([^;]+)",
                    tracer_part,
                )
                if m:
                    sec = parse_gst_time(m.group(3))
                    if sec is not None:
                        data["interlatency"].append(
                            (timestamp, m.group(1).strip(), m.group(2).strip(), sec * 1000.0)
                        )
                continue
            if tracer_name == "scheduletime":
                m = re.search(r"pad=\(string\)([^,]+),\s*time=\(string\)([^;]+)", tracer_part)
                if m:
                    sec = parse_gst_time(m.group(2))
                    if sec is not None:
                        data["scheduletime"].append((timestamp, m.group(1).strip(), sec * 1000.0))
                continue
            data["unknown"] += 1
    return data


def stats(values):
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return None
    return {
        "count": int(arr.size),
        "avg": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(np.max(arr)),
        "min": float(np.min(arr)),
    }


def aggregate_by_key(records, key_index, value_index):
    grouped = defaultdict(list)
    for record in records:
        grouped[record[key_index]].append(record[value_index])
    return {key: stats(vals) for key, vals in grouped.items()}


def aggregate_pairs(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[(record[1], record[2])].append(record[3])
    return {key: stats(vals) for key, vals in grouped.items()}


def print_table(title, headers, rows, column_widths=None):
    print(f"\n{title}")
    if not rows:
        print("  (no data)")
        return
    all_rows = [headers] + rows
    widths = column_widths
    if widths is None:
        widths = [max(len(str(row[i])) for row in all_rows) for i in range(len(headers))]
    for index, row in enumerate(all_rows):
        line = "  ".join(str(row[i]).ljust(widths[i]) for i in range(len(row)))
        print(line)
        if index == 0:
            print("  ".join("-" * widths[i] for i in range(len(row))))


def build_summary(data, log_path):
    lines = []
    lines.append(f"GstShark log: {log_path}")
    all_times = [record[0] for records in data.values() if isinstance(records, list) for record in records]
    if all_times:
        lines.append(f"Time range: {min(all_times):.2f}s .. {max(all_times):.2f}s")

    proctime = aggregate_by_key(data["proctime"], 1, 2)
    framerate = aggregate_by_key(data["framerate"], 1, 2)
    schedul = aggregate_by_key(data["scheduletime"], 1, 2)
    interl = aggregate_pairs(data["interlatency"])

    cpu_by_core = defaultdict(list)
    cpu_samples = []
    for ts, core, load in data["cpuusage"]:
        cpu_by_core[core].append(load)
        cpu_samples.append((ts, core, load))

    if cpu_samples:
        overall_cpu = [load for _, _, load in cpu_samples]
        lines.append(
            f"CPU usage: avg={np.mean(overall_cpu):.1f}% max={np.max(overall_cpu):.1f}%"
        )
        for core in sorted(cpu_by_core):
            vals = cpu_by_core[core]
            lines.append(f"  core {core}: avg={np.mean(vals):.1f}% max={np.max(vals):.1f}%")

    if proctime:
        lines.append("Proctime per element (ms):")
        for element, st in sorted(proctime.items(), key=lambda item: -item[1]["avg"]):
            lines.append(
                f"  {element}: n={st['count']} avg={st['avg']:.3f} "
                f"median={st['median']:.3f} p95={st['p95']:.3f} max={st['max']:.3f}"
            )
    if framerate:
        lines.append("Framerate per pad:")
        for pad, st in sorted(framerate.items()):
            lines.append(f"  {pad}: n={st['count']} avg={st['avg']:.1f} max={st['max']:.1f}")
    if interl:
        lines.append("Interlatency top pairs (ms):")
        for (from_pad, to_pad), st in sorted(interl.items(), key=lambda item: -item[1]["avg"])[:15]:
            lines.append(
                f"  {from_pad} -> {to_pad}: n={st['count']} avg={st['avg']:.3f} "
                f"p95={st['p95']:.3f} max={st['max']:.3f}"
            )
    if schedul:
        lines.append("Scheduletime per pad (ms):")
        for pad, st in sorted(schedul.items(), key=lambda item: -item[1]["avg"])[:15]:
            lines.append(
                f"  {pad}: n={st['count']} avg={st['avg']:.3f} p95={st['p95']:.3f} max={st['max']:.3f}"
            )
    lines.append(f"Unknown tracer records: {data['unknown']}")
    return "\n".join(lines), proctime, framerate, schedul, interl, cpu_by_core, cpu_samples


def save_bar_plot(path, title, labels, values_avg, values_p95, xlabel):
    if not labels:
        return
    fig_height = max(3.5, 0.35 * len(labels) + 1.2)
    fig, ax = plt.subplots(figsize=(10, fig_height))
    y = np.arange(len(labels))
    height = 0.38
    ax.barh(y - height / 2, values_avg, height, label="avg", color="#2b7bba")
    ax.barh(y + height / 2, values_p95, height, label="p95", color="#f0a030")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(True, axis="x", alpha=0.3)
    ax.legend()
    for i, value in enumerate(values_avg):
        ax.text(value, i - height / 2, f" {value:.2f}", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_proctime(path, proctime):
    items = sorted(proctime.items(), key=lambda item: -item[1]["avg"])[:12]
    if not items:
        return
    labels = [item[0] for item in items]
    avg_vals = [item[1]["avg"] for item in items]
    p95_vals = [item[1]["p95"] for item in items]
    save_bar_plot(path, "Proctime per element", labels, avg_vals, p95_vals, "milliseconds")


def plot_proctime_timeline(path, records):
    if not records:
        return
    by_element = defaultdict(list)
    for ts, element, ms in records:
        by_element[element].append((ts, ms))
    top_elements = sorted(
        by_element.items(), key=lambda item: -len(item[1])
    )[:6]
    if not top_elements:
        return
    duration = max(ts for _, element, _ in records) - min(ts for _, element, _ in records)
    bucket = max(0.5, duration / 40.0) if duration > 0 else 1.0
    start = min(ts for _, element, _ in records)
    fig, ax = plt.subplots(figsize=(11, 5))
    for element, values in top_elements:
        buckets = defaultdict(list)
        for ts, ms in values:
            buckets[int((ts - start) / bucket)].append(ms)
        xs = sorted(buckets)
        ys = [float(np.mean(buckets[x])) for x in xs]
        ax.plot([start + x * bucket for x in xs], ys, marker="o", markersize=3, label=element)
    ax.set_title("Proctime timeline")
    ax.set_xlabel("Log time (s)")
    ax.set_ylabel("Mean proctime (ms)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_framerate(path, records):
    if not records:
        return
    by_pad = defaultdict(list)
    for ts, pad, fps in records:
        by_pad[pad].append((ts, fps))
    fig, ax = plt.subplots(figsize=(11, 5))
    for pad, values in sorted(by_pad.items()):
        values.sort()
        xs = [v[0] for v in values]
        ys = [v[1] for v in values]
        ax.plot(xs, ys, marker=".", markersize=3, label=pad)
    ax.set_title("Framerate per pad")
    ax.set_xlabel("Log time (s)")
    ax.set_ylabel("FPS")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def cpu_cycles(records):
    if not records:
        return [], [], [], defaultdict(list)
    ordered = sorted(records, key=lambda item: item[0])
    cycles = []
    current = []
    last_ts = None
    for record in ordered:
        ts, core, load = record
        if last_ts is not None and ts - last_ts > 0.05:
            cycles.append(current)
            current = []
        current.append((ts, core, load))
        last_ts = ts
    if current:
        cycles.append(current)
    times = []
    overall = []
    per_core_series = defaultdict(list)
    for cycle in cycles:
        times.append(float(np.mean([item[0] for item in cycle])))
        overall.append(float(np.mean([item[2] for item in cycle])))
        for ts, core, load in cycle:
            per_core_series[core].append((float(np.mean([item[0] for item in cycle])), load))
    return times, overall, cycles, per_core_series


def plot_cpuusage(path, records):
    times, overall, _, per_core = cpu_cycles(records)
    if not times:
        return
    fig, ax = plt.subplots(figsize=(11, 5))
    for core, values in sorted(per_core.items()):
        xs = [v[0] for v in values]
        ys = [v[1] for v in values]
        ax.plot(xs, ys, linewidth=0.7, alpha=0.35, label=f"core {core}")
    ax.plot(times, overall, linewidth=2.2, color="black", marker="o", label="overall avg")
    ax.set_title("CPU usage")
    ax.set_xlabel("Log time (s)")
    ax.set_ylabel("Load (%)")
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_interlatency(path, interl):
    if not interl:
        return
    items = sorted(interl.items(), key=lambda item: -item[1]["avg"])[:12]
    labels = [f"{key[0]} -> {key[1]}" for key, _ in items]
    avg_vals = [st["avg"] for _, st in items]
    p95_vals = [st["p95"] for _, st in items]
    save_bar_plot(path, "Interlatency top pairs", labels, avg_vals, p95_vals, "milliseconds")


def plot_scheduletime(path, schedul):
    if not schedul:
        return
    items = sorted(schedul.items(), key=lambda item: -item[1]["avg"])[:12]
    labels = [item[0] for item in items]
    avg_vals = [item[1]["avg"] for item in items]
    p95_vals = [item[1]["p95"] for item in items]
    save_bar_plot(path, "Scheduletime per pad", labels, avg_vals, p95_vals, "milliseconds")


def plot_dashboard(path, proctime, framerate, interl, cpu_records):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("GstShark dashboard")

    ax = axes[0][0]
    items = sorted(proctime.items(), key=lambda item: -item[1]["avg"])[:10]
    if items:
        labels = [item[0] for item in items]
        vals = [item[1]["avg"] for item in items]
        ax.barh(range(len(labels)), vals, color="#2b7bba")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        for i, value in enumerate(vals):
            ax.text(value, i, f" {value:.2f}", va="center", fontsize=8)
    ax.set_title("Proctime avg per element (ms)")
    ax.grid(True, axis="x", alpha=0.3)

    ax = axes[0][1]
    times, overall, _, _ = cpu_cycles(cpu_records)
    if times:
        ax.plot(times, overall, marker="o", color="#d62728")
        ax.set_ylim(0, 100)
    ax.set_title("CPU usage overall (%)")
    ax.set_xlabel("Log time (s)")
    ax.grid(True, alpha=0.3)

    ax = axes[1][0]
    if framerate:
        labels = list(sorted(framerate))
        vals = [framerate[label]["avg"] for label in labels]
        ax.bar(labels, vals, color="#2ca02c")
        ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.set_title("Framerate avg per pad (FPS)")
    ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1][1]
    items = sorted(interl.items(), key=lambda item: -item[1]["avg"])[:10]
    if items:
        labels = [f"{key[0]} -> {key[1]}" for key, _ in items]
        vals = [item["avg"] for _, item in items]
        ax.barh(range(len(labels)), vals, color="#9467bd")
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=7)
        ax.invert_yaxis()
    ax.set_title("Interlatency avg top pairs (ms)")
    ax.grid(True, axis="x", alpha=0.3)

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def resolve_input(path_arg, project_dir):
    if path_arg is None:
        roots = sorted(
            (project_dir / "gstshark_logs").glob("*"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for candidate in roots:
            log_file = candidate / "gst_trace.log"
            if log_file.is_file():
                return log_file
        raise SystemExit("No gst_trace.log found under gstshark_logs/")
    path = Path(path_arg).expanduser().resolve()
    if path.is_file():
        return path
    if path.is_dir():
        log_file = path / "gst_trace.log"
        if log_file.is_file():
            return log_file
        candidates = sorted(
            (p for p in path.glob("*/gst_trace.log") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if candidates:
            return candidates[0]
    raise SystemExit(f"Cannot find gst_trace.log in: {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize GstShark gst_trace.log: summary tables and PNG charts."
    )
    parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help="GstShark log directory or gst_trace.log file (default: latest under gstshark_logs/)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output directory for plots (default: <log dir>/visualization)",
    )
    args = parser.parse_args()

    project_dir = Path(__file__).resolve().parent
    log_file = resolve_input(args.path, project_dir)
    output_dir = Path(args.output).expanduser().resolve() if args.output else log_file.parent / "visualization"
    output_dir.mkdir(parents=True, exist_ok=True)

    data = parse_log_file(log_file)
    summary_text, proctime, framerate, schedul, interl, _, _ = build_summary(data, log_file)
    print(summary_text)

    plot_proctime(output_dir / "proctime.png", proctime)
    plot_proctime_timeline(output_dir / "proctime_timeline.png", data["proctime"])
    plot_framerate(output_dir / "framerate.png", data["framerate"])
    plot_cpuusage(output_dir / "cpuusage.png", data["cpuusage"])
    plot_interlatency(output_dir / "interlatency.png", interl)
    plot_scheduletime(output_dir / "scheduletime.png", schedul)
    plot_dashboard(
        output_dir / "dashboard.png",
        proctime,
        framerate,
        interl,
        data["cpuusage"],
    )
    (output_dir / "summary.txt").write_text(summary_text + "\n")
    print(f"\nSaved charts to: {output_dir}")


if __name__ == "__main__":
    main()
