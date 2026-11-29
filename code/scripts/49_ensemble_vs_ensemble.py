"""Ensemble against ensemble on ViSEC, 5 seeds (post hoc, after the Draft 5 review). CPU, ~2 min.

Why: the pre-registered Delta (47_delta.py, paper/PLAN_C.md) measures each ensemble against the
better of its two members. For two runs of one encoder the better member is the luckier run
(E[max of two runs] - mean single run: ExHuBERT +0.002, wav2vec2-vi +0.009), so the same-encoder
gain is pulled down and Delta is inflated. Comparing ensembles of equal size directly avoids the
asymmetric reference:
  cross       = ExHuBERT seed s + wav2vec2-vi seed s (5 pairs)
  cross_diff  = ExHuBERT seed s + wav2vec2-vi seed t, s != t (20 pairs)
  same_vi     = wav2vec2-vi seed s + seed t, s < t (10 pairs); same_ex likewise
Each statistic is the mean pooled UA over its pairs; differences get a 95% CI by speaker bootstrap
(1,000 resamples, np.unique speakers, default_rng(0), one resample shared by all statistics of a
view), on the three views (all; without speaker 0; folds 0, 2, 3, 4).
Reads the masked_mean/unpadded prediction files of seeds 42, 1, 2, 3, 4 in code/results/.
Writes code/results/ensemble_vs_ensemble.md.
Run: python code/scripts/49_ensemble_vs_ensemble.py
"""
import itertools as it
import os

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score as UA

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
C = np.array(["angry", "happy", "neutral", "sad"])
S = [42, 1, 2, 3, 4]
STEM = {"ex": "exhubert_finetune_pool_masked_mean_last", "vi": "w2v2_vi_finetune_pool_masked_mean_last"}


def load(e, s):
    return pd.read_csv(os.path.join(RES, f"{STEM[e]}{'' if s == 42 else f'_seed{s}'}_preds.csv")).set_index("idx").sort_index()


P = {(e, s): load(e, s) for e in STEM for s in S}
ref = P[("ex", 42)]
for k, d in P.items():
    assert d.index.equals(ref.index) and (d.emotion == ref.emotion).all(), k
y, spk, fold = ref.emotion.to_numpy(), ref.speaker_id.to_numpy(), ref.fold.to_numpy()
prob = {k: d[[f"p_{c}" for c in C]].to_numpy() for k, d in P.items()}


def preds(pairs):
    return [C[((prob[a] + prob[b]) / 2).argmax(1)] for a, b in pairs]


SYS = {"cross": preds([(("ex", s), ("vi", s)) for s in S]),
       "cross_diff": preds([(("ex", s), ("vi", t)) for s in S for t in S if s != t]),
       "same_vi": preds([(("vi", s), ("vi", t)) for s, t in it.combinations(S, 2)]),
       "same_ex": preds([(("ex", s), ("ex", t)) for s, t in it.combinations(S, 2)]),
       "single_vi": [C[prob[("vi", s)].argmax(1)] for s in S]}
DIFFS = [("cross", "same_vi"), ("cross_diff", "same_vi"), ("cross", "single_vi"), ("same_vi", "single_vi")]
VIEWS = {"toàn bộ": np.ones(len(y), bool), "bỏ speaker 0": spk != 0, "fold 0, 2, 3, 4": fold != 1}


def means(rows):
    return {k: np.mean([UA(y[rows], p[rows]) for p in v]) for k, v in SYS.items()}


f = lambda v: f"{v:+.4f}".replace(".", ",").replace("-", "−")  # noqa: E731
lines = ["# ViSEC 5 seed: so bản ghép với bản ghép cùng cỡ (hậu kiểm)", "",
         "Nguồn: [49_ensemble_vs_ensemble.py](../scripts/49_ensemble_vs_ensemble.py). Lý do và định nghĩa: docstring. "
         "Mốc \"model tốt hơn trong cặp\" của Δ chốt trước (47) ưu ái ghép khác encoder; ở đây mọi hệ thống đều là trung bình xác suất của 2 model.", "",
         "| Góc nhìn | " + " | ".join(f"{a} − {b} [KTC 95%]" for a, b in DIFFS) + " |", "|---|" + "---|" * len(DIFFS)]
rng = np.random.default_rng(0)
for name, m in VIEWS.items():
    base = means(np.flatnonzero(m))
    sp = np.unique(spk[m])
    groups = {s: np.flatnonzero(m & (spk == s)) for s in sp}
    boots = []
    for _ in range(1000):
        rows = np.concatenate([groups[s] for s in rng.choice(sp, len(sp))])
        mm = means(rows)
        boots.append([mm[a] - mm[b] for a, b in DIFFS])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    cells = [f"{f(base[a] - base[b])} [{f(l)}; {f(h)}]" for (a, b), l, h in zip(DIFFS, lo, hi)]
    lines.append(f"| {name} | " + " | ".join(cells) + " |")
lines += ["", "UA gộp trung bình (toàn bộ): " + ", ".join(f"{k} {v:.4f}".replace(".", ",") for k, v in means(np.arange(len(y))).items())]
with open(os.path.join(RES, "ensemble_vs_ensemble.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines))
