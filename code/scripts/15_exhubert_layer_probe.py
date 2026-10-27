"""Linear probe on ExHuBERT hidden states (output of script 14).

Layer sweep uses the same setup as 07_layerwise_probe.py (emotion2vec, A3):
5-fold speaker-independent, StandardScaler + LogisticRegression(C=0.1,
class_weight="balanced"), so the two models are directly comparable.
The best layer, the mean of all layers and the head projection are then
also scored on arousal and angry-vs-rest.

Needs the scikit-learn version from code/requirements.txt (fold split check).
"""
import os
import subprocess
from datetime import date

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(CODE_DIR), "data")
NPZ = os.path.join(DATA_DIR, "embeddings", "exhubert_layers.npz")
OUT_CSV = os.path.join(CODE_DIR, "results", "exhubert_layer_probe.csv")
SEED = 42

data = np.load(NPZ, allow_pickle=True)
L = data["layers"].astype(np.float32)
P = data["proj"]
y = data["emotion"].astype(str)
g = data["speaker_id"]
folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(L[:, 0], y, g))
sizes = [len(te) for _, te in folds]
print(f"scikit-learn {sklearn.__version__}, test fold sizes {sizes}")
if sizes[0] != 2217 or min(sizes) < 400:
    raise SystemExit("fold split differs from the project protocol; "
                     "install scikit-learn from code/requirements.txt and rerun")

try:
    COMMIT = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                     cwd=CODE_DIR, text=True).strip()
except Exception:
    COMMIT = "unknown"
rows = []


def cv(X, target, task, name):
    """5-fold CV; appends one row per fold and returns mean UA."""
    uas = []
    for fold, (tr, te) in enumerate(folds):
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(max_iter=3000, C=0.1, class_weight="balanced"))
        p = clf.fit(X[tr], target[tr]).predict(X[te])
        keep = g[te] != 0
        ua = balanced_accuracy_score(target[te], p)
        uas.append(ua)
        rows.append({
            "experiment": f"exhubert_probe_{task}", "config": name,
            "backbone": "amiriparian/ExHuBERT", "layer_mode": name,
            "features": "mean_pool", "classifier": "LR_C0.1_balanced", "seed": SEED,
            "fold": fold, "n_test": len(te), "UA": ua,
            "WA": accuracy_score(target[te], p), "F1": f1_score(target[te], p, average="macro"),
            "UA_no_spk0": balanced_accuracy_score(target[te][keep], p[keep]) if keep.any() else np.nan,
            "script": "15_exhubert_layer_probe.py", "git_commit": COMMIT,
            "date": date.today().isoformat(),
        })
    return np.mean(uas), np.std(uas, ddof=1)


names = ["embedding"] + [f"pair {k}" for k in range(1, 24)] + ["final"]
for k, name in enumerate(names):
    m, s = cv(L[:, k], y, "4class", name)
    print(f"{name:>10}: UA {m:.3f} ± {s:.3f}", flush=True)

sweep = pd.DataFrame(rows).groupby("config").UA.mean()
best = sweep.idxmax()
y_ar = np.isin(y, ["angry", "happy"])
y_ang = y == "angry"
extra = {best: L[:, names.index(best)], "mean of layers": L.mean(axis=1), "head proj 256": P}
print()
for name, X in extra.items():
    if name != best:
        cv(X, y, "4class", name)
    for task, target in [("arousal", y_ar), ("angry_vs_rest", y_ang)]:
        cv(X, target, task, name)

res = pd.DataFrame(rows)
res.to_csv(OUT_CSV, index=False)
summary = (res.groupby(["config", "experiment"]).UA.agg(["mean", "std"])
              .apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f}", axis=1)
              .unstack())
summary = summary.reindex([best, "mean of layers", "head proj 256"]).rename(index={best: f"best ({best})"})
print(summary.to_string())
print("\nreference: emotion2vec+base 4-class UA 0.502 (block 8) / 0.518 (best, block 7) "
      "/ 0.529 (mean of 8 blocks), same C=0.1 setup; angry vs rest 0.738. ExHuBERT calibrated zero-shot: 4-class 0.424, angry 0.746")
print(f"saved {OUT_CSV}")
