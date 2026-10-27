"""Calibrate ExHuBERT's zero-shot outputs for Vietnamese (ViSEC).

Input: code/results/exhubert_zeroshot.csv from script 12 (N_PER_CLASS=0, all
5,280 utterances). The model is not re-run; every method works on the six
output probabilities, used as log-probabilities L.

Methods (5-fold speaker-independent, protocol TASKS.md §6):
  raw            zero-shot 6 -> 4 mapping, no change
  center_global  label-free: subtract the mean L of the train-fold utterances
                 (the model's average bias on Vietnamese speech)
  center_spk     label-free, transductive: subtract each speaker's own mean L
                 (like asking an app user for a few seconds of speech first)
  lr             supervised: LogisticRegression on L
  lr_spk         supervised: LogisticRegression on speaker-centred L

Tasks: 4-class, arousal (angry/happy vs sad/neutral), angry vs rest.
"""
import os
import subprocess
from datetime import date

import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN_CSV = os.path.join(CODE_DIR, "results", "exhubert_zeroshot.csv")
OUT_CSV = os.path.join(CODE_DIR, "results", "exhubert_calibration.csv")
N_FOLDS = 5
SEED = 42
EPS = 1e-6

HEADS = ["lowA_neg", "lowA_neu", "lowA_pos", "highA_neg", "highA_neu", "highA_pos"]
MAP4 = {"angry": [3], "happy": [2, 5], "sad": [0], "neutral": [1, 4]}
CLASSES = sorted(MAP4)
HIGH_A = {"angry", "happy"}

df = pd.read_csv(IN_CSV)
if len(df) < 5000:
    print(f"WARNING: only {len(df)} utterances; run script 12 with N_PER_CLASS=0 first")
L = np.log(np.clip(df[HEADS].to_numpy(), EPS, 1.0))
y = df.emotion.astype(str).to_numpy()
spk = df.speaker_id.to_numpy()

# speaker-centred log-probs (no labels used)
L_spk = L - pd.DataFrame(L).groupby(spk).transform("mean").to_numpy()


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def map_scores(Lc):
    """6-cell log-probs -> 4-class probabilities, arousal prob, angry score."""
    p = softmax(Lc)
    s4 = np.stack([p[:, MAP4[c]].sum(axis=1) for c in CLASSES], axis=1)
    return s4, p[:, 3:].sum(axis=1), p[:, 3]


def make_clf():
    pipe = make_pipeline(StandardScaler(),
                         LogisticRegression(class_weight="balanced", max_iter=3000))
    return GridSearchCV(pipe, {"logisticregression__C": [0.01, 0.1, 1]},
                        cv=3, scoring="balanced_accuracy")


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=CODE_DIR, text=True).strip()
    except Exception:
        return "unknown"


rows, pooled = [], []
commit, today = git_commit(), date.today().isoformat()
skf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
folds = list(skf.split(L, y, groups=spk))

# Fold assignment depends on the scikit-learn version. Other experiments use
# the pinned version (fold 0 = speaker 0, 2,217 utterances); stop if it differs.
sizes = [len(te) for _, te in folds]
print(f"scikit-learn {sklearn.__version__}, test fold sizes {sizes}")
if sizes[0] != 2217 or min(sizes) < 400:
    raise SystemExit("fold split differs from the project protocol; "
                     "install scikit-learn from code/requirements.txt and rerun")

for fold, (tr, te) in enumerate(folds):
    preds = {}
    for name, feats in [("raw", L), ("center_global", L - L[tr].mean(axis=0)),
                        ("center_spk", L_spk)]:
        s4, pa, sa = map_scores(feats[te])
        preds[name] = (np.array(CLASSES)[s4.argmax(axis=1)], pa > 0.5, sa,
                       np.array(CLASSES)[s4.argmax(axis=1)] == "angry")

    for name, feats in [("lr", L), ("lr_spk", L_spk)]:
        y4 = make_clf().fit(feats[tr], y[tr]).predict(feats[te])
        ya = make_clf().fit(feats[tr], np.isin(y[tr], list(HIGH_A))).predict(feats[te])
        ang = make_clf().fit(feats[tr], y[tr] == "angry")
        sa = ang.predict_proba(feats[te])[:, 1]
        preds[name] = (y4, ya, sa, ang.predict(feats[te]))

    yt = y[te]
    keep = spk[te] != 0
    for name, (y4, ya, sa, yang) in preds.items():
        for task, true, pred, score in [
            ("4class", yt, y4, None),
            ("arousal", np.isin(yt, list(HIGH_A)), ya, None),
            ("angry_vs_rest", yt == "angry", yang, sa),
        ]:
            rows.append({
                "experiment": f"exhubert_calib_{task}", "config": name,
                "backbone": "amiriparian/ExHuBERT", "layer_mode": "output_head",
                "features": "log_probs_6", "classifier": "LR" if name.startswith("lr") else "none",
                "seed": SEED, "fold": fold, "n_test": len(te),
                "UA": balanced_accuracy_score(true, pred), "WA": accuracy_score(true, pred),
                "F1": f1_score(true, pred, average="macro"),
                "UA_no_spk0": balanced_accuracy_score(true[keep], pred[keep]) if keep.any() else np.nan,
                "AUC": roc_auc_score(true, score) if score is not None else np.nan,
                "script": "13_exhubert_calibration.py", "git_commit": commit, "date": today,
            })
        pooled.append(pd.DataFrame({"config": name, "fold": fold, "speaker_id": spk[te],
                                    "gender": df.gender.to_numpy()[te],
                                    "accent": df.accent.to_numpy()[te],
                                    "true": yt, "pred4": y4}))

res = pd.DataFrame(rows)
res.to_csv(OUT_CSV, index=False)
print(f"saved {OUT_CSV}\n")

order = ["raw", "center_global", "center_spk", "lr", "lr_spk"]
for task in ["4class", "arousal", "angry_vs_rest"]:
    sub = res[res.experiment == f"exhubert_calib_{task}"]
    agg = sub.groupby("config")[["UA", "WA", "F1", "UA_no_spk0", "AUC"]].agg(["mean", "std"])
    agg = agg.reindex(order)
    table = pd.DataFrame({m: agg[m]["mean"].map("{:.3f}".format) + " ± " + agg[m]["std"].map("{:.3f}".format)
                          for m in ["UA", "WA", "F1", "UA_no_spk0"]})
    if task == "angry_vs_rest":
        table["AUC"] = agg["AUC"]["mean"].map("{:.3f}".format)
    print(f"== {task}")
    print(table.to_string(), "\n")

print("reference (emotion2vec+base, same folds): 4-class UA 0.489 (last layer), "
      "0.529 (mean 8 layers); angry vs rest UA 0.738")

allp = pd.concat(pooled)
allp["correct"] = allp.pred4 == allp.true
print("\n4-class recall per emotion, pooled over folds:")
print(allp.groupby(["config", "true"]).correct.mean().unstack().reindex(order).round(3).to_string())
print("\n4-class UA by accent / gender, pooled over folds:")
for col in ["accent", "gender"]:
    ua = {k: balanced_accuracy_score(g.true, g.pred4) for k, g in allp.groupby(["config", col])}
    print(pd.Series(ua).unstack().reindex(order).round(3).to_string(), "\n")
