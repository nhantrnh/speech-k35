"""Ensemble of the fine-tuned ExHuBERT and wav2vec2-base-vi: mean of their class probabilities.

Both inputs are out-of-fold predictions on the same speaker folds, so the ensemble is too.
No weights or training: the pair was chosen after seeing test results (report 3a.7).
Run: python code/scripts/21_ensemble.py   (CPU, seconds)
Writes code/results/ensemble_exhubert_w2v2vi_preds.csv (report 3a.7, Part 4).
"""
import os

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score as ua

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
CLASSES = ["angry", "happy", "neutral", "sad"]
P = [f"p_{c}" for c in CLASSES]

a = pd.read_csv(os.path.join(RESULTS, "exhubert_finetune_preds.csv")).set_index("idx").sort_index()
b = pd.read_csv(os.path.join(RESULTS, "w2v2_vi_finetune_preds.csv")).set_index("idx").sort_index()
assert a.index.equals(b.index) and (a.fold == b.fold).all() and (a.emotion == b.emotion).all()

probs = (a[P].values + b[P].values) / 2
e = a[["speaker_id", "emotion", "gender", "accent", "fold"]].copy()
e["pred"] = np.array(CLASSES)[probs.argmax(1)]
e[P] = probs
e["best_val_UA"] = np.nan  # no validation of its own
e.reset_index().to_csv(os.path.join(RESULTS, "ensemble_exhubert_w2v2vi_preds.csv"), index=False)

for name, d in [("exhubert", a), ("w2v2_vi", b), ("ensemble", e)]:
    per_fold = [ua(g.emotion, g.pred) for _, g in d.groupby("fold")]
    print(f"{name:9s} UA per fold {np.round(per_fold, 3).tolist()}  mean {np.mean(per_fold):.3f}")
