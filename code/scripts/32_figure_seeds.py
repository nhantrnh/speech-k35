"""Paper Figure 1: per-seed pooled-UA differences with 95% speaker-bootstrap intervals.

Reads code/results/step5_seed_pairs.csv (script 29) and step5_fusion_seed_pairs.csv (script 30,
heads trained on the training speakers). One row per comparison, one panel per view (all data,
without speaker 0, folds 0, 2, 3, 4); each seed is a dot with its interval. Seeds are told apart by
colour and marker shape. Writes paper/figures/fig1_seed_differences.{pdf,png}.
Run: python code/scripts/32_figure_seeds.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS = os.path.join(ROOT, "code", "results")
OUT = os.path.join(ROOT, "paper", "figures")
SEEDS = [42, 1, 2]
STYLE = {42: ("#257de0", "o"), 1: ("#f47230", "s"), 2: ("#00b894", "^")}  # validated, light mode
VIEWS = [("all", "All data"), ("no_spk0", "Without speaker 0"), ("folds0234", "Folds 0, 2, 3, 4")]
ROWS = [("B1", "B0", "B1 − B0  masking, ExHuBERT"),
        ("B2", "B0'", "B2 − B0'  unpadded, wav2vec2-vi"),
        ("B3", "B2", "B3 − B2  averaging vs stronger single"),
        ("B4", "H-vi", "B4 − H-vi  fusion vs matched head"),
        ("B4", "B3r", "B4 − B3r  fusion vs averaging")]

pairs = pd.concat([pd.read_csv(os.path.join(RESULTS, "step5_seed_pairs.csv")),
                   pd.read_csv(os.path.join(RESULTS, "step5_fusion_seed_pairs.csv")).query("train_on == 'train'")])

plt.rcParams.update({"font.size": 7.5, "axes.edgecolor": "#9c9c9c", "axes.linewidth": 0.6,
                     "xtick.color": "#555555", "ytick.color": "#222222", "xtick.major.width": 0.6,
                     "ytick.major.size": 0, "font.family": "DejaVu Sans"})
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.5), sharey=True)
for ax, (view, title) in zip(axes, VIEWS):
    ax.axvline(0, color="#9c9c9c", lw=0.8, zorder=0)
    for i, (a, b, _) in enumerate(ROWS):
        r = pairs[(pairs.system == a) & (pairs.reference == b)]
        assert len(r) == 1, (a, b)
        r = r.iloc[0]
        for j, s in enumerate(SEEDS):
            y = i + (j - 1) * 0.22
            d, lo, hi = r[f"diff_{view}_seed{s}"], r[f"diff_{view}_seed{s}_lo"], r[f"diff_{view}_seed{s}_hi"]
            color, marker = STYLE[s]
            ax.plot([lo, hi], [y, y], color=color, lw=1.2, solid_capstyle="round", zorder=2)
            ax.plot(d, y, marker=marker, ms=4.5, color=color, mec="white", mew=0.6, zorder=3,
                    label=f"seed {s}" if (i == 0 and view == "all") else None)
    ax.set_title(title, fontsize=8, color="#222222")
    ax.set_xlim(-0.032, 0.054)
    ax.set_xticks([-0.02, 0, 0.02, 0.04])
    ax.set_xticklabels(["−0.02", "0", "+0.02", "+0.04"])
    ax.grid(axis="x", color="#e6e6e6", lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Δ pooled UA")
axes[0].set_yticks(range(len(ROWS)))
axes[0].set_yticklabels([t for _, _, t in ROWS])
axes[0].invert_yaxis()
fig.legend(loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.62, 1.02), fontsize=7.5,
           handletextpad=0.3, columnspacing=1.2)
fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=0.8)
os.makedirs(OUT, exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(OUT, f"fig1_seed_differences.{ext}"), dpi=300, bbox_inches="tight")
print("wrote", OUT)
