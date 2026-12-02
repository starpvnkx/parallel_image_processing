#!/usr/bin/env python3
"""
Reads the program outputs in results/*.txt (made by run_benchmarks.sh) and
writes results/summary.md with one table per operation and method.

Each cell shows: median time in ms, the range (min - max), and the speedup
compared with the sequential version.

Uses only the Python standard library.

Usage (from the project folder):
    python3 summarize_results.py
"""
import re
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"
IMAGES = ["portrait_512", "landscape_512", "portrait_1024", "landscape_1024"]
OPERATIONS = [
    ("sharpen", "Laplacian sharpen"),
    ("nearest_x0.5", "Nearest neighbor, 0.5× (shrink)"),
    ("nearest_x2.0", "Nearest neighbor, 2.0× (enlarge)"),
]

# A number like 12.345
NUM = r"([\d.]+)"


def read_openmp(path):
    """Returns {row label: (median, min, max, speedup)} for an OpenMP output file."""
    rows = {}
    for line in path.read_text().splitlines():
        m = re.match(rf"Sequential\s+{NUM}\s+{NUM} -\s+{NUM}", line)
        if m:
            rows["Sequential"] = (*map(float, m.groups()), 1.0)
        m = re.match(rf"OpenMP (static|dynamic)\s+(\d+) threads?\s+{NUM}\s+{NUM} -\s+{NUM}\s+{NUM}x", line)
        if m:
            schedule, threads = m.group(1), m.group(2)
            rows[f"OpenMP {schedule}, {threads} thr"] = tuple(map(float, m.groups()[2:]))
    return rows


def read_cuda(path):
    """Returns {row label: (median, min, max, speedup)} for a CUDA output file."""
    rows = {}
    block = None
    for line in path.read_text().splitlines():
        m = re.match(rf"Sequential \(CPU\): median {NUM} ms\s+range {NUM} - {NUM}", line)
        if m:
            rows["Sequential (CPU)"] = (*map(float, m.groups()), 1.0)
        m = re.match(rf"(\d+x\d+)\s+kernel only\s+{NUM}\s+{NUM} -\s+{NUM}\s+{NUM}x", line)
        if m:
            block = m.group(1)
            rows[f"CUDA {block}, kernel only"] = tuple(map(float, m.groups()[1:]))
        m = re.match(rf"\s+with transfers\s+{NUM}\s+{NUM} -\s+{NUM}\s+{NUM}x", line)
        if m and block:
            rows[f"CUDA {block}, with transfers"] = tuple(map(float, m.groups()))
    return rows


def make_table(method, op_key, reader):
    """Builds one markdown table: rows are configurations, columns are images."""
    data = {}
    for image in IMAGES:
        path = RESULTS / f"{method}_{op_key}_{image}.txt"
        if not path.exists():
            return f"_Missing {path.name}. Run ./run_benchmarks.sh first._\n"
        data[image] = reader(path)

    row_labels = list(data[IMAGES[0]].keys())
    header = "| Configuration | " + " | ".join(IMAGES) + " |"
    divider = "|---|" + "---|" * len(IMAGES)
    lines = [header, divider]
    for label in row_labels:
        cells = []
        for image in IMAGES:
            median, low, high, speedup = data[image][label]
            cells.append(f"{median:.3f} ({low:.3f}–{high:.3f}) **{speedup:.2f}×**")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    out = ["# Benchmark results", ""]
    system = RESULTS / "system.txt"
    if system.exists():
        out += ["Machine:", "", "```", system.read_text().strip(), "```", ""]
    out += [
        "Each cell: **median ms (min–max) speedup**, over 5 timed runs after 1 warm-up.",
        "Speedup = sequential median ÷ this median. Loading and saving images are not timed.",
        "",
    ]
    for op_key, title in OPERATIONS:
        out += [f"## {title}", "", "### OpenMP", "", make_table("openmp", op_key, read_openmp),
                "### CUDA", "", make_table("cuda", op_key, read_cuda)]

    summary = RESULTS / "summary.md"
    summary.write_text("\n".join(out))
    print(f"Wrote {summary}")


if __name__ == "__main__":
    main()
