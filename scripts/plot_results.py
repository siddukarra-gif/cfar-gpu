"""plot_results.py - turns the experiment CSVs into the report figures.

Usage:  python scripts/plot_results.py results/raw results/figures
Needs:  Python 3 with pandas and matplotlib.

Figures are written to results/figures with the same number they carry in the
final report (fig03_..., fig04_...). Summary tables go to results/summary.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAW = Path(sys.argv[1] if len(sys.argv) > 1 else "results/raw")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "results/figures")
OUT.mkdir(parents=True, exist_ok=True)
SUM = OUT.parent / "summary"
SUM.mkdir(parents=True, exist_ok=True)

# Fixed colour per entity (never by rank), each also with its own marker shape.
STYLE = {
    "seq":     dict(color="#257de0", marker="o", label="Sequential CPU"),
    "omp":     dict(color="#f47230", marker="s", label="OpenMP (16 threads)"),
    "cuda":    dict(color="#00b894", marker="^", label="CUDA"),
    "tiled16": dict(color="#f2a600", marker="D", label="CUDA tiled 16x16"),
    "tiled32": dict(color="#ee7fac", marker="v", label="CUDA tiled 32x8"),
}
METHOD = {"ca": dict(color="#257de0", marker="o", label="CA-CFAR"),
          "os": dict(color="#f47230", marker="s", label="OS-CFAR")}
TEXT, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
    "lines.markersize": 6, "savefig.dpi": 200, "savefig.bbox": "tight",
})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# ------------------------------------------------------------------ E1 scaling
e1 = pd.read_csv(RAW / "e1_scaling.csv")
e1["cells"] = e1["rows"] * e1["cols"]
seq = e1[e1.backend == "seq"].set_index(["method", "rows"])["median_ms"]
e1["speedup"] = e1.apply(lambda r: seq.get((r.method, r.rows), np.nan) / r.median_ms, axis=1)
e1.to_csv(SUM / "e1_with_speedup.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, method, title in zip(axes, ["ca", "os"], ["CA-CFAR", "OS-CFAR"]):
    d = e1[e1.method == method]
    for b, st in STYLE.items():
        s = d[d.backend == b].sort_values("rows")
        if s.empty:
            continue
        ax.plot(s.rows, s.median_ms, color=st["color"], marker=st["marker"], label=st["label"])
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks([256, 512, 1024, 2048, 4096, 8192])
    ax.set_xticklabels(["256²", "512²", "1024²", "2048²", "4096²", "8192²"])
    ax.set_title(f"{title}: time per map (copies included for GPU)")
    ax.set_xlabel("Map size (cells)")
axes[0].set_ylabel("Median time (ms, log scale)")
axes[1].legend(loc="upper left", fontsize=9)
save(fig, "fig03_runtime_vs_map_size")

# Speedup over sequential, 256..4096
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
for ax, method, title in zip(axes, ["ca", "os"], ["CA-CFAR", "OS-CFAR"]):
    d = e1[(e1.method == method) & (e1.backend != "seq") & e1.speedup.notna()]
    for b, st in STYLE.items():
        s = d[d.backend == b].sort_values("rows")
        if s.empty:
            continue
        ax.plot(s.rows, s.speedup, color=st["color"], marker=st["marker"], label=st["label"])
        last = s.iloc[-1]
        if b not in ("omp", "tiled32") and not (method == "os" and b == "cuda"):
            continue
        ax.annotate(f"{last.speedup:.0f}x", (last.rows, last.speedup), textcoords="offset points",
                    xytext=(6, 0), va="center", fontsize=8, color=TEXT)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks([256, 512, 1024, 2048, 4096]); ax.set_xticklabels(["256²", "512²", "1024²", "2048²", "4096²"])
    ax.set_title(f"{title}: speedup over sequential CPU"); ax.set_xlabel("Map size (cells)")
axes[0].set_ylabel("Speedup (x, log scale)")
axes[0].legend(loc="upper left", fontsize=9)
save(fig, "fig04_speedup_vs_map_size")

# GPU time split: H2D / kernel / D2H as share of total (research question A)
parts = [("h2d_ms", "Copy to GPU", "#257de0"), ("kernel_ms", "Kernel", "#f47230"), ("d2h_ms", "Copy back", "#00b894")]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, (method, backend, title) in zip(axes, [("ca", "tiled32", "CA-CFAR (tiled 32x8)"), ("os", "cuda", "OS-CFAR (CUDA)")]):
    d = e1[(e1.method == method) & (e1.backend == backend)].sort_values("rows")
    total = d[[p[0] for p in parts]].sum(axis=1).values
    x = np.arange(len(d)); bottom = np.zeros(len(d))
    for col, lab, colr in parts:
        share = 100 * d[col].values / total
        ax.bar(x, share, bottom=bottom, color=colr, label=lab, width=0.7, edgecolor="white", linewidth=2)
        bottom += share
    for xi, kshare in zip(x, 100 * d["kernel_ms"].values / total):
        ax.text(xi, 102, f"{kshare:.0f}%", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x); ax.set_xticklabels([f"{r}²" for r in d.rows], fontsize=8)
    ax.set_ylim(0, 112); ax.set_title(f"{title}: where GPU time goes"); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Share of GPU time (%)  [label = kernel share]")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.06))
save(fig, "fig05_gpu_time_breakdown")

# Tiling: kernel-only time, naive vs tiled (research question C)
d = e1[(e1.method == "ca") & e1.backend.isin(["cuda", "tiled16", "tiled32"])]
piv = d.pivot(index="rows", columns="backend", values="kernel_ms")
fig, ax = plt.subplots(figsize=(7, 3.8))
x = np.arange(len(piv)); w = 0.26
for i, b in enumerate(["cuda", "tiled16", "tiled32"]):
    ax.bar(x + (i - 1) * w, piv[b].values / piv["cuda"].values, w - 0.03, color=STYLE[b]["color"],
           label=STYLE[b]["label"], edgecolor="white", linewidth=1)
ax.axhline(1, color=MUTED, linewidth=1)
ax.set_xticks(x); ax.set_xticklabels([f"{r}²" for r in piv.index])
ax.set_ylabel("Kernel time relative to naive CUDA"); ax.set_ylim(0, 1.15)
ax.set_title("CA-CFAR: shared-memory tiling, kernel time only (lower is better)")
for i, r in enumerate(piv.index):
    ax.text(i + w, piv.loc[r, "tiled32"] / piv.loc[r, "cuda"] + 0.02,
            f"-{100 * (1 - piv.loc[r, 'tiled32'] / piv.loc[r, 'cuda']):.0f}%", ha="center", fontsize=8)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8); ax.grid(axis="x", visible=False)
save(fig, "fig06_tiled_vs_naive_ca_kernel")

# ------------------------------------------------------------------ E2 threads
e2 = pd.read_csv(RAW / "e2_threads.csv")
fig, ax = plt.subplots(figsize=(6, 4))
for m, st in METHOD.items():
    s = e2[e2.method == m].sort_values("threads")
    sp = s.median_ms.iloc[0] / s.median_ms
    ax.plot(s.threads, sp, color=st["color"], marker=st["marker"], label=st["label"])
    ax.annotate(f"{sp.iloc[-1]:.1f}x", (16, sp.iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8)
ax.plot([1, 16], [1, 16], color=MUTED, linestyle="--", linewidth=1, label="Ideal (linear)")
ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8, 16]); ax.set_xticklabels(["1", "2", "4", "8", "16"])
ax.set_xlabel("OpenMP threads"); ax.set_ylabel("Speedup vs 1 thread")
ax.set_title("OpenMP scaling, 2048² map"); ax.legend(fontsize=9)
save(fig, "fig07_openmp_thread_scaling")

# ------------------------------------------------------------------ E3 Pfa
e3 = pd.read_csv(RAW / "e3_pfa.csv")
g = e3.groupby(["method", "pfa"]).pfa_measured.agg(["mean", "min", "max"]).reset_index()
g.to_csv(SUM / "e3_summary.csv", index=False)
# 95% confidence interval treating each map as one measurement (t, 4 degrees of freedom for 5 maps).
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 8: 2.365, 10: 2.262}
ci = e3.groupby(["method", "pfa"]).agg(mean=("pfa_measured", "mean"), sd=("pfa_measured", "std"), n=("pfa_measured", "size"),
                                       false_alarms=("false_alarms", "sum"), tested=("tested_cells", "sum")).reset_index()
half = ci.apply(lambda r: T95.get(int(r.n), 1.96) * r.sd / np.sqrt(r.n), axis=1)
ci["ci_lo"], ci["ci_hi"] = ci["mean"] - half, ci["mean"] + half
ci["err_pct"] = (ci["mean"] / ci["pfa"] - 1) * 100
ci[["method", "pfa", "mean", "ci_lo", "ci_hi", "false_alarms", "tested", "err_pct"]].to_csv(SUM / "e3_confidence.csv", index=False)
fig, ax = plt.subplots(figsize=(5.5, 4.5))
ax.plot([5e-5, 2e-2], [5e-5, 2e-2], color=MUTED, linestyle="--", linewidth=1, label="Measured = design")
for i, (m, st) in enumerate(METHOD.items()):
    s = g[g.method == m]
    off = 0.93 if i == 0 else 1.07
    ax.errorbar(s.pfa * off, s["mean"], yerr=[s["mean"] - s["min"], s["max"] - s["mean"]], color=st["color"],
                marker=st["marker"], linestyle="none", capsize=3, label=f"{st['label']} (5 maps, min-max)")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("Design false-alarm probability"); ax.set_ylabel("Measured false-alarm rate")
ax.set_title("Calibration check, 2048² noise maps"); ax.legend(fontsize=8)
save(fig, "fig12_pfa_calibration")

# ------------------------------------------------------------------ E4 Pd vs SNR
e4 = pd.read_csv(RAW / "e4_snr.csv")
e4 = e4[e4.group.str.startswith("snr_")].copy()
e4["snr"] = e4.group.str[4:].astype(float)
agg = e4.groupby(["method", "snr"]).agg(det=("detected", "sum"), tot=("total", "sum"),
                                         lo=("rate", "min"), hi=("rate", "max")).reset_index()
agg["pd"] = agg.det / agg.tot
agg.to_csv(SUM / "e4_summary.csv", index=False)
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for m, st in METHOD.items():
    s = agg[agg.method == m]
    ax.fill_between(s.snr, s.lo, s.hi, color=st["color"], alpha=0.15, linewidth=0)
    ax.plot(s.snr, s.pd, color=st["color"], marker=st["marker"], label=st["label"])
ax.set_xlabel("Target SNR (dB)"); ax.set_ylabel("Probability of detection")
ax.set_ylim(-0.02, 1.05); ax.set_title("Detection vs SNR, clean noise (10 maps, band = min-max)")
ax.legend(loc="upper left", fontsize=9)
save(fig, "fig13_pd_vs_snr")

# ------------------------------------------------------------------ E5 masking
e5 = pd.read_csv(RAW / "e5_masking.csv")
w5 = e5[e5.group == "weak"].groupby(["method", "mask_offset"]).agg(det=("detected", "sum"), tot=("total", "sum")).reset_index()
w5["pd"] = w5.det / w5.tot
w5.to_csv(SUM / "e5_summary.csv", index=False)
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.axvspan(0.5, 1.5, color="#efefef", linewidth=0); ax.axvspan(1.5, 5.5, color="#fde6d8", linewidth=0)
ax.text(1, 0.5, "guard\ncell", ha="center", fontsize=8, color=MUTED)
ax.text(3.5, 0.5, "training cells", ha="center", fontsize=8, color=MUTED)
ax.text(6.5, 0.5, "outside\nwindow", ha="center", fontsize=8, color=MUTED)
for m, st in METHOD.items():
    s = w5[w5.method == m]
    ax.plot(s.mask_offset, s.pd, color=st["color"], marker=st["marker"], label=st["label"], markersize=8)
ax.set_xticks(range(1, 8)); ax.set_xlabel("Distance from weak (13 dB) to strong (25 dB) target, in bins")
ax.set_ylabel("Weak-target detection rate"); ax.set_ylim(-0.03, 1.08)
ax.set_title("Masking: 5,120 weak targets per point"); ax.legend(loc="lower right", bbox_to_anchor=(1.0, 0.12), fontsize=9, frameon=True, facecolor="white", edgecolor="none")
save(fig, "fig14_masking_vs_distance")

# ------------------------------------------------------------------ E6 clutter edge
e6 = pd.read_csv(RAW / "e6_clutter.csv")
w6 = e6[e6.group == "edge_out"].groupby(["method", "cnr_db"]).agg(det=("detected", "sum"), tot=("total", "sum")).reset_index()
w6["pd"] = w6.det / w6.tot
fa = e6[e6.group == "all"].groupby(["method", "cnr_db"]).agg(fa_clutter=("false_alarms_clutter", "mean"), pfa=("pfa_measured", "mean")).reset_index()
w6.merge(fa, on=["method", "cnr_db"]).to_csv(SUM / "e6_summary.csv", index=False)
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for m, st in METHOD.items():
    s = w6[w6.method == m]
    ax.plot(s.cnr_db, s.pd, color=st["color"], marker=st["marker"], label=st["label"], markersize=8)
ax.set_xlabel("Clutter-to-noise ratio of the clutter block (dB)")
ax.set_ylabel("Detection rate, targets 2 bins outside the edge")
ax.set_ylim(-0.03, 1.08); ax.set_xticks([0, 5, 10, 15, 20, 25])
ax.set_title("Clutter edge: 13 dB targets just outside the clutter (155 per point)")
ax.legend(loc="upper right", fontsize=9)
save(fig, "fig15_clutter_edge_vs_cnr")
print("done")
