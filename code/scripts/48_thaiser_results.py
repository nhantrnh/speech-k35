"""THAI-SER fine-tune results on the session/situation-disjoint split (paper/PLAN_C.md). CPU, < 1 min.

Reads, for every seed whose two merged files exist (script 45):
  exhubert_finetune_pool_masked_mean_thaiser_cross_last_nohold[_seed<s>]_preds.csv   (B1)
  w2v2_en_finetune_pool_masked_mean_thaiser_cross_last_nohold[_seed<s>]_preds.csv    (EN)
plus folds_thaiser.csv (agreement, scripted/improvised) and the THAI-SER manifest written by
41 (duration; THAISER_MANIFEST, default code/results/thaiser_manifest.csv).
Reports, per seed:
  - pooled UA of B1 and EN on the union of the 5 test sets, and the PLAN_C stopping check
    (each must be >= 0.626 - 0.05 = 0.576)
  - B3-en = equal-weight probability average; g_cross = UA(B3-en) - UA(better of B1, EN), with a
    95% CI by speaker bootstrap (1,000 resamples, np.unique speakers, default_rng(0), better model
    re-chosen in every resample, as PLAN_C)
  - descriptive only (PLAN_C): the same on scripted and on improvised test utterances, UA by
    listener-agreement bin, and a duration-only baseline (logistic regression on log duration and
    its square, trained on each fold's training set)
Writes code/results/thaiser_results.md.
Run: python code/scripts/48_thaiser_results.py
"""
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as UA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
C = ["angry", "happy", "neutral", "sad"]
STEM = {"B1": "exhubert_finetune_pool_masked_mean_thaiser_cross_last_nohold",
        "EN": "w2v2_en_finetune_pool_masked_mean_thaiser_cross_last_nohold"}
STOP = 0.626 - 0.05
B = 1000

cross = pd.read_csv(os.path.join(RES, "folds_thaiser_cross.csv")).set_index("idx")
meta = pd.read_csv(os.path.join(RES, "folds_thaiser.csv")).set_index("idx")
manifest = pd.read_csv(os.environ.get("THAISER_MANIFEST", os.path.join(RES, "thaiser_manifest.csv"))).set_index("idx")
assert manifest.index.equals(meta.index) and (manifest.emotion == meta.emotion).all()
kind = pd.Series(np.where(cross.cpart == -1, "kịch bản", "ứng tác"), index=cross.index)


def path(sys_, s):
    return os.path.join(RES, f"{STEM[sys_]}{'' if s == 42 else f'_seed{s}'}_preds.csv")


def fmt(v):
    return f"{v:+.3f}".replace(".", ",").replace("-", "−") if v < 0 or v > 0 else "0,000"


def u(v):
    return f"{v:.3f}".replace(".", ",")


seeds = [s for s in (42, 1, 2, 3, 4) if all(os.path.exists(path(k, s)) for k in STEM)]
assert seeds, "no merged THAI-SER prediction files"
lines = ["# THAI-SER: kết quả fine-tune trên cách chia tách session và tình huống", "",
         f"Nguồn: [48_thaiser_results.py](../scripts/48_thaiser_results.py). Seed có đủ file: {seeds}. "
         "UA gộp trên hợp 5 tập test (4.735 câu: 3.796 kịch bản, 939 ứng tác).", ""]
for s in seeds:
    P = {k: pd.read_csv(path(k, s)).set_index("idx").sort_index() for k in STEM}
    idx = P["B1"].index
    assert P["EN"].index.equals(idx) and (P["EN"].emotion == P["B1"].emotion).all()
    y = P["B1"].emotion.to_numpy()
    prob = {k: d[[f"p_{c}" for c in C]].to_numpy() for k, d in P.items()}
    prob["B3-en"] = (prob["B1"] + prob["EN"]) / 2
    pred = {k: np.array(C)[p.argmax(1)] for k, p in prob.items()}
    spk = P["B1"].speaker_id.to_numpy()
    kd = kind.loc[idx].to_numpy()

    def gain(m):
        a, b, e = (UA(y[m], pred[k][m]) for k in ("B1", "EN", "B3-en"))
        return e - max(a, b)

    lines += [f"## Seed {s}", "", "| Tập câu test | B1 (ExHuBERT) | EN (wav2vec2-base) | B3-en (trung bình xác suất) | "
              "g_cross = B3-en − model tốt hơn [KTC 95%] |", "|---|---|---|---|---|"]
    rng = np.random.default_rng(0)
    for name, m in [("toàn bộ", np.ones(len(y), bool)), ("kịch bản (mô tả)", kd == "kịch bản"),
                    ("ứng tác (mô tả)", kd == "ứng tác")]:
        sp = np.unique(spk[m])
        boots = []
        for _ in range(B):
            take = rng.choice(sp, len(sp), replace=True)
            rows = np.concatenate([np.flatnonzero(m & (spk == t)) for t in take])
            yy, pp = y[rows], {k: v[rows] for k, v in pred.items()}
            a, b, e = (UA(yy, pp[k]) for k in ("B1", "EN", "B3-en"))
            boots.append(e - max(a, b))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        lines.append(f"| {name} ({int(m.sum())} câu) | {u(UA(y[m], pred['B1'][m]))} | {u(UA(y[m], pred['EN'][m]))} | "
                     f"{u(UA(y[m], pred['B3-en'][m]))} | {fmt(gain(m))} [{fmt(lo)}; {fmt(hi)}] |")
    ok = all(UA(y, pred[k]) >= STOP for k in STEM)
    lines += ["", f"- Điểm dừng PLAN_C (B1 và EN đều ≥ {u(STOP)}): **{'đạt' if ok else 'KHÔNG đạt'}**.",
              f"- UA từng fold, B1: " + " / ".join(u(UA(g.emotion, g.pred)) for _, g in P["B1"].groupby("fold"))
              + "; EN: " + " / ".join(u(UA(g.emotion, g.pred)) for _, g in P["EN"].groupby("fold")) + "."]
    ag = meta.loc[idx, "agreement"].to_numpy()
    lines += ["", "UA của B1 theo độ đồng thuận người nghe (mô tả):", "", "| Loại | 0,71–0,8 | 0,8–0,9 | 0,9–1 |", "|---|---|---|---|"]
    for k_ in ("kịch bản", "ứng tác"):
        cells = []
        for lo_, hi_ in ((0.70, 0.8), (0.8, 0.9), (0.9, 1.0001)):
            m = (kd == k_) & (ag > lo_) & (ag <= hi_)
            cells.append(f"{u(UA(y[m], pred['B1'][m]))} (n={int(m.sum())})")
        lines.append(f"| {k_} | " + " | ".join(cells) + " |")
    lines.append("")

# duration-only baseline (no audio content), same train/test per fold as finetune_common SPLIT=cross
dur = np.log(manifest.duration)
ys, ps, ks = [], [], []
for k in range(5):
    tr = cross.index[(cross.sfold != k) & ((cross.cpart == -1) | (cross.cpart != k))]
    te = cross.index[(cross.sfold == k) & ((cross.cpart == -1) | (cross.cpart == k))]
    X = lambda ix: np.c_[dur.loc[ix], dur.loc[ix] ** 2]  # noqa: E731
    m = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced")).fit(X(tr), meta.loc[tr, "emotion"])
    ys += list(meta.loc[te, "emotion"]); ps += list(m.predict(X(te))); ks += list(kind.loc[te])
ys, ps, ks = map(np.array, (ys, ps, ks))
lines += ["## Baseline chỉ dùng thời lượng câu (không nghe nội dung)", "",
          f"UA toàn bộ {u(UA(ys, ps))}; kịch bản {u(UA(ys[ks == 'kịch bản'], ps[ks == 'kịch bản']))}; "
          f"ứng tác {u(UA(ys[ks == 'ứng tác'], ps[ks == 'ứng tác']))}."]
out = os.path.join(RES, "thaiser_results.md")
with open(out, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines))
