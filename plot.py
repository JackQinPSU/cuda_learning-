#!/usr/bin/env python3
"""Draw results/gflops.png from the results/*.csv files the GEMM programs write.

Left panel:  GFLOPS vs matrix size, one line per version, cuBLAS dashed.
Right panel: each version as a percentage of cuBLAS at the same size.
"""
import csv
import glob
import os
import re
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
OUT = os.path.join(RESULTS, "gflops.png")

# Fixed categorical order: version NN always gets slot NN, so a version keeps
# its color no matter which other versions are on the chart.
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600",
         "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
REF = "#666666"        # cuBLAS reference line
INK = "#191919"        # primary text
INK2 = "#666666"       # secondary text, ticks
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def load():
    """{kernel: {size: gflops}} from every CSV in results/."""
    data = {}
    for path in sorted(glob.glob(os.path.join(RESULTS, "*.csv"))):
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                data.setdefault(row["kernel"], {})[int(row["size"])] = float(row["gflops"])
    return data


def color_for(name):
    m = re.match(r"(\d+)", name)
    n = int(m.group(1)) if m else 0
    if 1 <= n <= len(SLOTS):
        return SLOTS[n - 1]
    print(f"note: {name} has no color slot (only versions 01-{len(SLOTS):02d} do), drawing it gray")
    return "#9c9c9c"


def gpu_name():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip().splitlines()[0]
    except Exception:
        return ""


def style(ax, sizes, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.set_xscale("log", base=2)
    # label powers of two only; in-between sizes (1536, 3072) would collide
    ax.set_xticks([s for s in sizes if s & (s - 1) == 0])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(round(v))}"))
    # extra room on the right for the end-of-line labels
    ax.set_xlim(min(sizes) / 1.25, max(sizes) * 2.2)
    ax.set_xlabel("matrix size (M = N = K)", fontsize=9, color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="x", colors=INK2, labelsize=9, length=3, color=AXIS)
    ax.tick_params(axis="y", colors=INK2, labelsize=9, length=0)


def end_labels(ax, fig, items, min_gap_pt=12):
    """Label each line at its last point, nudged apart so labels never overlap.
    items: list of (text, x, y)."""
    to_pt = 72.0 / fig.dpi
    placed = []
    for text, x, y in items:
        y_pt = ax.transData.transform((x, y))[1] * to_pt
        placed.append([y_pt, y_pt, text, x, y])
    placed.sort()
    for i in range(1, len(placed)):                      # push up
        placed[i][1] = max(placed[i][1], placed[i - 1][1] + min_gap_pt)
    for i in range(len(placed) - 2, -1, -1):             # settle back down if pushed past the top one
        placed[i][1] = min(placed[i][1], placed[i + 1][1] - min_gap_pt)
    for y_pt, want_pt, text, x, y in placed:
        ax.annotate(text, (x, y), xytext=(7, want_pt - y_pt), textcoords="offset points",
                    va="center", ha="left", fontsize=9, color=INK)


def main():
    data = load()
    if "cublas" not in data:
        raise SystemExit("no results/cublas.csv yet: run ./bench.sh first")
    cublas = data.pop("cublas")
    versions = sorted(data)
    sizes = sorted(set(cublas) | {s for v in versions for s in data[v]})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.2), dpi=150)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.07, right=0.98, top=0.76, bottom=0.12, wspace=0.22)

    gpu = gpu_name()
    fig.text(0.07, 0.955, "SGEMM: my kernels vs cuBLAS", fontsize=14,
             fontweight="bold", color=INK)
    fig.text(0.07, 0.905, (gpu + "  ·  " if gpu else "") +
             "square FP32 matrices  ·  higher is better", fontsize=10, color=INK2)

    marker = dict(marker="o", markersize=4.5, markeredgecolor="white", markeredgewidth=1.2)
    direct = len(versions) + 1 <= 4          # direct labels only while it stays readable

    # left: GFLOPS
    style(ax1, sizes, "Throughput (GFLOPS)")
    xs = sorted(cublas)
    ax1.plot(xs, [cublas[s] for s in xs], color=REF, linewidth=2, linestyle=(0, (4, 3)),
             zorder=2, **marker)
    labels1 = [("cuBLAS  " + f"{cublas[xs[-1]]:,.0f}", xs[-1], cublas[xs[-1]])]
    for v in versions:
        xs = sorted(data[v])
        ax1.plot(xs, [data[v][s] for s in xs], color=color_for(v), linewidth=2, zorder=3, **marker)
        labels1.append((f"{v}  {data[v][xs[-1]]:,.0f}", xs[-1], data[v][xs[-1]]))
    top = max([max(cublas.values())] + [max(data[v].values()) for v in versions])
    ax1.set_ylim(0, top * 1.08)
    ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))

    # right: percent of cuBLAS
    style(ax2, sizes, "Share of cuBLAS speed")
    ax2.axhline(100, color=REF, linewidth=2, linestyle=(0, (4, 3)), zorder=2)
    ax2.text(min(sizes) / 1.2, 101.5, "cuBLAS = 100%", fontsize=8.5, color=INK2, va="bottom")
    labels2 = []
    top_pct = 100
    for v in versions:
        xs = [s for s in sorted(data[v]) if s in cublas]
        pct = [100 * data[v][s] / cublas[s] for s in xs]
        if not xs:
            continue
        ax2.plot(xs, pct, color=color_for(v), linewidth=2, zorder=3, **marker)
        labels2.append((f"{v}  {pct[-1]:.0f}%", xs[-1], pct[-1]))
        top_pct = max(top_pct, max(pct))
    ax2.set_ylim(0, top_pct * 1.12)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))

    if direct:
        end_labels(ax1, fig, labels1)
        end_labels(ax2, fig, labels2)

    # legend in one row above both panels (identity never by color alone)
    handles = [Line2D([], [], color=REF, linewidth=2, linestyle=(0, (4, 3)), **marker)]
    names = ["cuBLAS"]
    for v in versions:
        handles.append(Line2D([], [], color=color_for(v), linewidth=2, **marker))
        names.append(v)
    fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.065, 0.885),
               ncol=len(names), frameon=False, fontsize=8.5, labelcolor=INK,
               handlelength=1.8, handletextpad=0.5, columnspacing=1.1)

    os.makedirs(RESULTS, exist_ok=True)
    fig.savefig(OUT, facecolor="white")
    print(f"saved {os.path.relpath(OUT, HERE)}")

    # summary at the largest size every version reached, ready for the README table
    common = [s for s in sizes if s in cublas and all(s in data[v] for v in versions)]
    if common:
        n = common[-1]
        print(f"\nat {n} x {n} x {n}:")
        print(f"  {'version':<16}{'GFLOPS':>10}{'% of cuBLAS':>14}")
        print(f"  {'cuBLAS':<16}{cublas[n]:>10,.0f}{100:>13.0f}%")
        for v in versions:
            print(f"  {v:<16}{data[v][n]:>10,.0f}{100 * data[v][n] / cublas[n]:>13.0f}%")


if __name__ == "__main__":
    main()
