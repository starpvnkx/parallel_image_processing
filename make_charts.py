#!/usr/bin/env python3
"""
Makes the charts for the report from results/*.txt (made by run_benchmarks.sh).
It reuses the readers in summarize_results.py, so both scripts read the
program output the same way.

Writes three PNG files to results/charts/:
  1. openmp_speedup.png     OpenMP speedup vs threads (static vs dynamic, 512 vs 1024)
  2. cuda_speedup.png       CUDA speedup, kernel only vs with transfers (16x16 blocks)
  3. cuda_block_size.png    CUDA kernel-only time, 16x16 vs 32x32 blocks

Charts use the median times. The ranges are in results/summary.md.

Needs matplotlib. On this machine it is installed in the project's .venv:
    .venv/bin/python make_charts.py
"""
import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt

from summarize_results import IMAGES, OPERATIONS, RESULTS, read_cuda, read_openmp

CHARTS = RESULTS / "charts"
THREADS = [1, 2, 4, 8]
RESOLUTIONS = {"512": ["portrait_512", "landscape_512"],
               "1024": ["portrait_1024", "landscape_1024"]}

# Colors (validated categorical palette) and text colors.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.size": 10,
    "axes.edgecolor": MUTED,
    "axes.labelcolor": TEXT,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def load(method, op_key, reader):
    """Returns {image: {row label: (median, min, max, speedup)}}."""
    return {image: reader(RESULTS / f"{method}_{op_key}_{image}.txt") for image in IMAGES}


def mean(values):
    return sum(values) / len(values)


def openmp_speedup_chart():
    """Speedup vs threads. Each point is the average of the portrait and
    landscape speedups at that resolution."""
    fig, axes = plt.subplots(1, len(OPERATIONS), figsize=(13, 4.2), sharey=True)
    styles = {
        ("static", "512"): dict(color=BLUE, linestyle="--", marker="o"),
        ("static", "1024"): dict(color=BLUE, linestyle="-", marker="o"),
        ("dynamic", "512"): dict(color=ORANGE, linestyle="--", marker="s"),
        ("dynamic", "1024"): dict(color=ORANGE, linestyle="-", marker="s"),
    }

    for ax, (op_key, title) in zip(axes, OPERATIONS):
        data = load("openmp", op_key, read_openmp)
        ax.plot(THREADS, THREADS, color=MUTED, linestyle=":", linewidth=1.5, label="Ideal (speedup = threads)")
        for (schedule, res), style in styles.items():
            speedups = [mean([data[img][f"OpenMP {schedule}, {t} thr"][3] for img in RESOLUTIONS[res]])
                        for t in THREADS]
            ax.plot(THREADS, speedups, linewidth=2, markersize=6,
                    label=f"{schedule}, {res}×{res}", **style)
        ax.set_title(title)
        ax.set_xlabel("Threads")
        ax.set_xticks(THREADS)
        ax.set_xlim(0.5, 8.5)
        ax.set_ylim(0, 9)

    axes[0].set_ylabel("Speedup vs sequential (×)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle("OpenMP speedup (median, average of portrait and landscape)",
                 y=1.13, fontweight="bold", color=TEXT)
    fig.savefig(CHARTS / "openmp_speedup.png")
    plt.close(fig)


def grouped_bars(ax, groups, series, colors, width=0.38):
    """Draws grouped bars: one group per image, one bar per series."""
    n = len(series)
    for i, (label, values) in enumerate(series.items()):
        offsets = [g + (i - (n - 1) / 2) * width for g in range(len(groups))]
        ax.bar(offsets, values, width=width * 0.92, color=colors[i], label=label)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g.replace("_", "\n") for g in groups], fontsize=8.5)


def cuda_speedup_chart():
    """Kernel-only vs with-transfers speedup, 16x16 blocks, log scale."""
    fig, axes = plt.subplots(1, len(OPERATIONS), figsize=(13, 4.2), sharey=True)
    for ax, (op_key, title) in zip(axes, OPERATIONS):
        data = load("cuda", op_key, read_cuda)
        series = {
            "Kernel only": [data[img]["CUDA 16x16, kernel only"][3] for img in IMAGES],
            "With transfers": [data[img]["CUDA 16x16, with transfers"][3] for img in IMAGES],
        }
        grouped_bars(ax, IMAGES, series, [BLUE, ORANGE])
        ax.axhline(1, color=TEXT, linewidth=1.2, label="1× (same speed as the CPU)")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.grid(axis="x", visible=False)

    axes[0].set_ylabel("Speedup vs sequential CPU (×, log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle("CUDA speedup with 16×16 blocks (median). Below 1× the GPU is slower than the CPU",
                 y=1.13, fontweight="bold", color=TEXT)
    fig.savefig(CHARTS / "cuda_speedup.png")
    plt.close(fig)


def cuda_block_size_chart():
    """Kernel-only time for 16x16 vs 32x32 blocks."""
    fig, axes = plt.subplots(1, len(OPERATIONS), figsize=(13, 4.2))
    for ax, (op_key, title) in zip(axes, OPERATIONS):
        data = load("cuda", op_key, read_cuda)
        series = {
            "16×16 blocks": [data[img]["CUDA 16x16, kernel only"][0] for img in IMAGES],
            "32×32 blocks": [data[img]["CUDA 32x32, kernel only"][0] for img in IMAGES],
        }
        grouped_bars(ax, IMAGES, series, [BLUE, AQUA])
        ax.set_title(title)
        ax.set_ylim(bottom=0)
        ax.grid(axis="x", visible=False)

    axes[0].set_ylabel("Kernel-only time (ms, median)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle("CUDA kernel time by block size (lower is better)",
                 y=1.13, fontweight="bold", color=TEXT)
    fig.savefig(CHARTS / "cuda_block_size.png")
    plt.close(fig)


def main():
    CHARTS.mkdir(exist_ok=True)
    openmp_speedup_chart()
    cuda_speedup_chart()
    cuda_block_size_chart()
    for png in sorted(CHARTS.glob("*.png")):
        print(f"Wrote {png}")


if __name__ == "__main__":
    main()
