"""Render the report-only figures (report/build/charts/): confusion matrices for Part 4.1.

Reads code/results/exhubert_finetune_preds.csv and ensemble_exhubert_w2v2vi_preds.csv (5 folds by
speaker, seed 42), pools all folds and writes cm.png: row-normalised confusion matrices (%) of
ExHuBERT fine-tune and of the ExHuBERT + wav2vec2-vi probability average. The slide charts come from
make_charts.py.
Run: python report/build/make_report_figures.py   (needs pandas, matplotlib)
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "..", "code", "results")
OUT = os.path.join(HERE, "charts")
CLASSES = ["angry", "happy", "neutral", "sad"]
SYSTEMS = [("ExHuBERT fine-tune", "exhubert_finetune_preds.csv"),
           ("Bản ghép ExHuBERT + wav2vec2-vi", "ensemble_exhubert_w2v2vi_preds.csv")]
plt.rcParams.update({"font.family": "Arial", "font.size": 12})


def confusion(path):
    df = pd.read_csv(os.path.join(RESULTS, path))
    m = pd.crosstab(df.emotion, df.pred).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    return 100 * m.to_numpy() / m.to_numpy().sum(axis=1, keepdims=True)


fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained")
for ax, (title, path) in zip(axes, SYSTEMS):
    m = confusion(path)
    ax.imshow(m, cmap="Blues", vmin=0, vmax=100)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{m[i, j]:.1f}".replace(".", ","), ha="center", va="center",
                    color="white" if m[i, j] > 55 else "#1B2333", fontweight="bold" if i == j else None)
    ax.set_xticks(range(4), CLASSES)
    ax.set_yticks(range(4), CLASSES)
    ax.set_xlabel("Model đoán")
    ax.set_ylabel("Nhãn thật")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.tick_params(length=0)
os.makedirs(OUT, exist_ok=True)
fig.savefig(os.path.join(OUT, "cm.png"), dpi=200, facecolor="white")
print("wrote", os.path.join(OUT, "cm.png"), np.round(confusion(SYSTEMS[0][1]).diagonal(), 1))
