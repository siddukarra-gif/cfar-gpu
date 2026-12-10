"""make_diagrams.py - draws the two explanatory diagrams used in the report.

Usage:  python scripts/make_diagrams.py results/figures
Writes: fig01_cfar_window_geometry.png, fig02_processing_pipeline.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "results/figures")
OUT.mkdir(parents=True, exist_ok=True)
TEXT, MUTED = "#1f1f1f", "#6b6b6b"
BLUE, BLUE_L, GREY, ORANGE = "#257de0", "#d6e6fa", "#d9d9d9", "#f47230"
plt.rcParams.update({"font.size": 10, "text.color": TEXT, "savefig.dpi": 220, "savefig.bbox": "tight"})

# ---------------------------------------------------------------- window geometry
fig, ax = plt.subplots(figsize=(7.2, 4.4))
n, c = 11, 5
for r in range(n):
    for col in range(n):
        dr, dc = abs(r - c), abs(col - c)
        if dr == 0 and dc == 0:
            face = ORANGE
        elif dr <= 1 and dc <= 1:
            face = GREY
        else:
            face = BLUE_L
        ax.add_patch(Rectangle((col, n - 1 - r), 1, 1, facecolor=face, edgecolor="white", linewidth=1.6))
ax.text(c + 0.5, c + 0.5, "CUT", ha="center", va="center", fontsize=7, color="white", fontweight="bold")
ax.annotate("", xy=(0, -0.45), xytext=(n, -0.45), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1))
ax.text(n / 2, -1.0, "11 Doppler bins", ha="center", va="center", color=MUTED, fontsize=9)
ax.annotate("", xy=(-0.45, 0), xytext=(-0.45, n), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1))
ax.text(-1.0, n / 2, "11 range bins", ha="center", va="center", rotation=90, color=MUTED, fontsize=9)
legend = [(ORANGE, "Cell under test (CUT), 1 cell"),
          (GREY, "Guard cells, 3 x 3 block minus CUT (8 cells)"),
          (BLUE_L, "Training cells, N = 121 - 9 = 112")]
for i, (fc, lab) in enumerate(legend):
    y = 8.6 - i * 1.25
    ax.add_patch(Rectangle((12.4, y), 0.8, 0.8, facecolor=fc, edgecolor="#9a9a9a", linewidth=0.6))
    ax.text(13.5, y + 0.4, lab, va="center", fontsize=9.5)
rules = ["CA-CFAR:  Z = mean of the 112 training cells",
         "OS-CFAR:  Z = 84th smallest training cell (k = ceil(0.75 N))",
         "Detect if  x_CUT  >  alpha * Z     (strict)",
         "alpha_CA = 7.12523,  alpha_OS = 5.27813  at Pfa = 1e-3"]
for i, t in enumerate(rules):
    ax.text(12.4, 4.2 - i * 0.95, t, va="center", fontsize=9.5)
ax.set_xlim(-1.6, 25.5); ax.set_ylim(-1.5, 11.3); ax.set_aspect("equal"); ax.axis("off")
fig.savefig(OUT / "fig01_cfar_window_geometry.png"); plt.close(fig)
print("wrote", OUT / "fig01_cfar_window_geometry.png")

# ---------------------------------------------------------------- processing pipeline
fig, ax = plt.subplots(figsize=(10.5, 4.3))
ax.set_xlim(0, 112); ax.set_ylim(0, 44); ax.axis("off")


def box(x, y, w, h, title, sub, fc="#f4f7fb", ec="#9fb7d6"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", facecolor=fc, edgecolor=ec, linewidth=1.1))
    ax.text(x + w / 2, y + h - 2.8, title, ha="center", va="center", fontsize=9.5, fontweight="bold")
    ax.text(x + w / 2, y + (h - 4.5) / 2, sub, ha="center", va="center", fontsize=8, color=MUTED, linespacing=1.4)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color="#7a7a7a", lw=1.2, shrinkA=0, shrinkB=0))


mid = 22
box(1, mid - 8.5, 19, 17, "Scenario generator", "noise, isolated,\nmasking, clutter\nSplitMix64 hash per cell\nparallel with OpenMP")
box(24, mid - 8.5, 17, 17, "Map + truth", "float power map\ntruth.csv: position,\nSNR and role\nvalidateMap() check")
bx, bw, bh = 45.5, 22, 7.2
labels = [("Sequential C++", "reference version"), ("OpenMP", "rows split over 16 threads"),
          ("CUDA naive", "one thread per cell"), ("CUDA tiled (CA only)", "shared-memory tile + halo")]
for i, (t, sub) in enumerate(labels):
    y = 34.5 - i * 8.6
    gpu = i >= 2
    ax.add_patch(FancyBboxPatch((bx, y), bw, bh, boxstyle="round,pad=0.25,rounding_size=1",
                                facecolor="#e6f6f1" if gpu else "#eaf2fd", edgecolor="#7cc8ae" if gpu else "#9fb7d6", linewidth=1.0))
    ax.text(bx + bw / 2, y + bh - 2.3, t, ha="center", va="center", fontsize=9, fontweight="bold")
    ax.text(bx + bw / 2, y + 2.0, sub, ha="center", va="center", fontsize=7.8, color=MUTED)
ax.text(bx + bw / 2, 43.6, "CA-CFAR and OS-CFAR backends", ha="center", va="center", fontsize=9, color=MUTED)
box(71, mid - 8.5, 17, 17, "Detection mask", "1 byte per cell\n0 tested, 1 detection,\n2 untested\nsame on every backend")
box(92, 25.5, 19, 13, "Evaluate", "Pd per target role\nmeasured Pfa\noverlay images")
box(92, 5.5, 19, 13, "Timing", "CUDA events:\nH2D, kernel, D2H\nmedian of runs")
arrow(20.6, mid, 23.4, mid); arrow(41.6, mid, 44.9, mid); arrow(68.1, mid, 70.9, mid)
arrow(88.1, mid + 3, 91.4, 31); arrow(88.1, mid - 3, 91.4, 12)
ax.text(56, 1.5, "timing.csv and quality.csv  \u2192  plot_results.py  \u2192  report figures", ha="center", fontsize=8.5, color=MUTED, style="italic")
fig.savefig(OUT / "fig02_processing_pipeline.png"); plt.close(fig)
print("wrote", OUT / "fig02_processing_pipeline.png")
