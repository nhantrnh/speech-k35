"""5-fold speaker-independent evaluation of the emotion2vec linear probe.

Reports WA (accuracy), UA (mean per-class recall), macro-F1 as mean ± std
over folds, plus per-gender and per-accent breakdowns (ablation A6) and the
binary angry-vs-rest task used by the app v1.
"""
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(CODE_DIR), "data")
NPZ = os.path.join(DATA_DIR, "embeddings", "emotion2vec_base.npz")
OUT_CSV = os.path.join(CODE_DIR, "results", "cv_predictions.csv")
N_FOLDS = 5
SEED = 42

data = np.load(NPZ, allow_pickle=True)
X = data["embeddings"]
y = data["emotion"].astype(str)
groups = data["speaker_id"]
gender = data["gender"].astype(str)
accent = data["accent"].astype(str)


def make_clf():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))


def scores(y_true, y_pred):
    return {
        "WA": accuracy_score(y_true, y_pred),
        "UA": balanced_accuracy_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred, average="macro"),
    }


def run_cv(labels, name):
    cv = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    preds = np.empty(len(labels), dtype=object)
    fold_ids = np.empty(len(labels), dtype=int)
    rows = []
    for k, (tr, te) in enumerate(cv.split(X, labels, groups)):
        assert not set(groups[tr]) & set(groups[te])
        clf = make_clf().fit(X[tr], labels[tr])
        preds[te] = clf.predict(X[te])
        fold_ids[te] = k
        rows.append(scores(labels[te], preds[te]))
    df = pd.DataFrame(rows)
    print(f"\n=== {name}: {N_FOLDS}-fold speaker-independent ===")
    for m in ["WA", "UA", "F1"]:
        print(f"  {m}: {df[m].mean() * 100:.2f} ± {df[m].std() * 100:.2f}")
    return preds, fold_ids


# 4-class task
pred4, folds = run_cv(y, "4 classes")

print("\n=== A6: breakdown by gender / accent (4 classes, pooled over folds) ===")
for col_name, col in [("gender", gender), ("accent", accent)]:
    for v in sorted(set(col)):
        m = col == v
        s = scores(y[m], pred4[m])
        print(f"  {col_name}={v:7s} n={m.sum():5d}  WA={s['WA'] * 100:.2f}  UA={s['UA'] * 100:.2f}  F1={s['F1'] * 100:.2f}")

# Binary angry vs rest (app v1)
y_bin = np.where(y == "angry", "angry", "other")
pred_bin, _ = run_cv(y_bin, "angry vs other")

os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
pd.DataFrame(
    {
        "speaker_id": groups,
        "gender": gender,
        "accent": accent,
        "fold": folds,
        "emotion": y,
        "pred4": pred4,
        "pred_bin": pred_bin,
    }
).to_csv(OUT_CSV, index=False)
print(f"\nSaved per-utterance predictions to {OUT_CSV}")
