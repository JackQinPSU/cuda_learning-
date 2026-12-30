#!/usr/bin/env python3
"""Draw the README figures that do not come from results/*.csv:
results/warp_tiling.png  how the 256 threads of a block are split into warps
results/profile.png      Nsight Compute numbers for 08_bk16 at 4096 (typed in below)
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
BLUE, GRAY = "#257de0", "#c2c2c2"
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"

# Nsight Compute 2022.4, 08_bk16, M = N = K = 4096
BUSY = [("Compute (SM busy)", 41), ("GPU memory bandwidth", 13)]
# average cycles a warp spends in each state per instruction
STATES = [
    ("Waiting for global memory", 4.77),     # long scoreboard
    ("Ready, another warp's turn", 1.52),    # not selected
    ("Issuing an instruction", 1.00),        # selected
    ("Fixed instruction delay", 0.77),       # wait
    ("Waiting for shared memory", 0.71),     # short scoreboard
    ("Waiting at __syncthreads", 0.30),      # barrier
    ("Other", 0.58),
]


def bars(ax, rows, title, fmt, xmax, highlight=()):
    names = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    ys = range(len(rows))
    ax.barh(ys, vals, height=0.55, color=[BLUE if n in highlight else GRAY for n in names])
    for y, v in zip(ys, vals):
        ax.text(v + xmax * 0.015, y, fmt(v), va="center", fontsize=10, color=INK)
    ax.set_yticks(list(ys), names, fontsize=10, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax)
    ax.set_xticks([])
    ax.tick_params(length=0)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK, pad=10)
    for s in ("top", "right", "bottom"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(GRAY)


def profile():
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.6), dpi=150,
                               gridspec_kw=dict(width_ratios=[1, 1.5]))
    bars(a, BUSY, "Neither limit is reached (% of peak)", lambda v: f"{v}%", 100)
    a.set_ylim(2.6, -0.6)
    total = sum(v for _, v in STATES)
    bars(b, [(n, 100 * v / total) for n, v in STATES],
         "What a warp does with its time", lambda v: f"{v:.0f}%", 60,
         highlight=("Waiting for global memory",))
    fig.tight_layout(w_pad=3)
    fig.savefig(os.path.join(RESULTS, "profile.png"), facecolor="white")


def tiling():
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.9), dpi=150)
    for ax, wm, wn, name in ((axes[0], 16, 128, "06: warp = 16 x 128"),
                             (axes[1], 32, 64, "07: warp = 32 x 64")):
        ax.add_patch(Rectangle((0, 0), wn, wm, color=BLUE, alpha=0.25, lw=0))
        ax.add_patch(Rectangle((0, 0), 8, 8, color=BLUE, lw=0))
        for i in range(0, 129, 8):
            ax.plot([0, 128], [i, i], color=GRID, lw=0.6, zorder=1)
            ax.plot([i, i], [0, 128], color=GRID, lw=0.6, zorder=1)
        for r in range(0, 128, wm):
            for c in range(0, 128, wn):
                ax.add_patch(Rectangle((c, r), wn, wm, fill=False, ec=INK2, lw=1.3, zorder=3))
        ax.set_xlim(-1, 129)
        ax.set_ylim(129, -1)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(name, loc="left", fontsize=11, fontweight="bold", color=INK)
        ax.text(0, 134, f"floats needed per k: {wm} from A + {wn} from B = {wm + wn}",
                fontsize=10, color=INK, va="top")
    fig.text(0.5, 0.03, "One 128 x 128 block of C.  Dark: one thread (8 x 8).  Light: one warp (32 threads).",
             ha="center", fontsize=9.5, color=INK2)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.92, bottom=0.14, wspace=0.08)
    fig.savefig(os.path.join(RESULTS, "warp_tiling.png"), facecolor="white")


if __name__ == "__main__":
    profile()
    tiling()
