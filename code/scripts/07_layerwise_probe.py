"""Ablation A3: linear probe on each transformer block of emotion2vec+base.

Same 5-fold speaker-independent protocol as 04_cv_eval.py. Also reports the
mean over all blocks and a concatenation of the best two blocks.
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
NPZ = os.path.join(DATA_DIR, "embeddings", "emotion2vec_base_layers.npz")
OUT_CSV = os.path.join(CODE_DIR, "results", "layerwise_probe.csv")

data = np.load(NPZ, allow_pickle=True)
L = data["layers"][:, :8]  # blocks 1..8; index 8 (final output) equals block 8
y = data["emotion"].astype(str)
g = data["speaker_id"]
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(L[:, 0], y, g))


def cv(X):
    rows = []
    for tr, te in folds:
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1, class_weight="balanced"))
        p = clf.fit(X[tr], y[tr]).predict(X[te])
        rows.append([accuracy_score(y[te], p), balanced_accuracy_score(y[te], p), f1_score(y[te], p, average="macro")])
    r = np.array(rows) * 100
    return r.mean(0), r.std(0, ddof=1)


results = []
for k in range(L.shape[1]):
    m, s = cv(L[:, k])
    results.append(dict(feature=f"block {k + 1}", WA=m[0], WA_std=s[0], UA=m[1], UA_std=s[1], F1=m[2], F1_std=s[2]))
    print(f"block {k + 1}: WA {m[0]:.2f}±{s[0]:.2f}  UA {m[1]:.2f}±{s[1]:.2f}  F1 {m[2]:.2f}±{s[2]:.2f}", flush=True)

df = pd.DataFrame(results)
best2 = df.nlargest(2, "UA").index.tolist()
for name, X in [("mean of blocks 1-8", L.mean(axis=1)),
                (f"concat blocks {best2[0] + 1}+{best2[1] + 1}", np.concatenate([L[:, best2[0]], L[:, best2[1]]], axis=1))]:
    m, s = cv(X)
    results.append(dict(feature=name, WA=m[0], WA_std=s[0], UA=m[1], UA_std=s[1], F1=m[2], F1_std=s[2]))
    print(f"{name}: WA {m[0]:.2f}±{s[0]:.2f}  UA {m[1]:.2f}±{s[1]:.2f}  F1 {m[2]:.2f}±{s[2]:.2f}")

os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
pd.DataFrame(results).round(2).to_csv(OUT_CSV, index=False)
print("Saved", OUT_CSV)
