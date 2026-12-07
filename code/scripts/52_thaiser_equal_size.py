"""THAI-SER equal-size ensemble comparison, exactly as fixed in paper/PLAN_C.md on 29/11 before seeds
1 and 2 were run ("Phép so bản ghép cùng cỡ cho THAI-SER"). CPU, a few seconds.

Systems (pooled UA on the union of the 5 test sets of the session/situation-disjoint split):
  single  B1_s (ExHuBERT), EN_s (wav2vec2-base), s in {42, 1, 2}
  cross_s = equal-weight probability average of B1_s and EN_s            (3 systems)
  same_EN = EN_s + EN_t, same_B1 = B1_s + B1_t, s < t                     (3 pairs each)
Each family's UA is the mean over its members.
  - main quantity  D_TH = cross - same_M, M = the encoder with the higher mean 3-seed UA (fixed
    on the full test set and kept in every resample); also cross - same of the other encoder
  - verdict: "cross-encoder beats two runs of the stronger encoder" only if D_TH > 0 and its 95% CI
    on the full test set lies above 0; otherwise "not distinguishable"
  - the old pre-registered Delta (PLAN_C, same-encoder rule): mean g_cross - mean g_same, where
    g_cross(s) = cross_s - max(B1_s, EN_s) and g_same(e, s, t) = same_e(s,t) - max(e_s, e_t) over
    both encoders' pairs; the better member is re-chosen in every resample
  - descriptive: same_M - single M (what any two-run ensemble gains), scripted / improvised subsets
Uncertainty: speaker bootstrap, 1,000 resamples, np.unique speakers, default_rng(0), every system on
the same resample. UA per resample is computed exactly from per-speaker per-class counts.
Writes code/results/thaiser_equal_size.md and thaiser_equal_size.csv.
Run: python code/scripts/52_thaiser_equal_size.py
"""
import itertools
import os

import numpy as np
import pandas as pd

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
C = ["angry", "happy", "neutral", "sad"]
STEM = {"B1": "exhubert_finetune_pool_masked_mean_thaiser_cross_last_nohold",
        "EN": "w2v2_en_finetune_pool_masked_mean_thaiser_cross_last_nohold"}
SEEDS = (42, 1, 2)
PAIRS = list(itertools.combinations(SEEDS, 2))
B = 1000


def path(e, s):
    return os.path.join(RES, f"{STEM[e]}{'' if s == 42 else f'_seed{s}'}_preds.csv")


P = {(e, s): pd.read_csv(path(e, s)).set_index("idx").sort_index() for e in STEM for s in SEEDS}
ref = P[("B1", 42)]
for d in P.values():
    assert d.index.equals(ref.index) and (d.emotion == ref.emotion).all() and (d.speaker_id == ref.speaker_id).all()
y = ref.emotion.map({c: i for i, c in enumerate(C)}).to_numpy()
spk = ref.speaker_id.to_numpy()
cross_folds = pd.read_csv(os.path.join(RES, "folds_thaiser_cross.csv")).set_index("idx")
scripted = (cross_folds.loc[ref.index, "cpart"] == -1).to_numpy()
prob = {k: d[[f"p_{c}" for c in C]].to_numpy() for k, d in P.items()}

# every system's argmax prediction
pred = {}
for e in STEM:
    for s in SEEDS:
        pred[f"{e}_{s}"] = prob[(e, s)].argmax(1)
    for s, t in PAIRS:
        pred[f"same{e}_{s}_{t}"] = ((prob[(e, s)] + prob[(e, t)]) / 2).argmax(1)
for s in SEEDS:
    pred[f"cross_{s}"] = ((prob[("B1", s)] + prob[("EN", s)]) / 2).argmax(1)
names = list(pred)


def run(mask, rng):
    """Point UA of every system and its speaker-bootstrap draws on the rows in mask."""
    sp, inv = np.unique(spk[mask], return_inverse=True)
    yy = y[mask]
    tot = np.zeros((len(sp), len(C)))
    np.add.at(tot, (inv, yy), 1)
    cor = {n: np.zeros((len(sp), len(C))) for n in names}
    for n in names:
        ok = pred[n][mask] == yy
        np.add.at(cor[n], (inv[ok], yy[ok]), 1)
    point = {n: (cor[n].sum(0) / tot.sum(0)).mean() for n in names}
    W = np.stack([np.bincount(rng.choice(len(sp), len(sp), replace=True), minlength=len(sp)) for _ in range(B)])
    T = W @ tot
    boot = {n: ((W @ cor[n]) / T).mean(1) for n in names}
    return point, boot


def quantities(u):
    """All reported contrasts from a dict of UA values (scalars or bootstrap vectors)."""
    m = lambda keys: np.mean([u[k] for k in keys], axis=0)  # noqa: E731
    single = {e: m([f"{e}_{s}" for s in SEEDS]) for e in STEM}
    same = {e: m([f"same{e}_{s}_{t}" for s, t in PAIRS]) for e in STEM}
    cross = m([f"cross_{s}" for s in SEEDS])
    g_cross = [u[f"cross_{s}"] - np.maximum(u[f"B1_{s}"], u[f"EN_{s}"]) for s in SEEDS]
    g_same = [u[f"same{e}_{s}_{t}"] - np.maximum(u[f"{e}_{s}"], u[f"{e}_{t}"]) for e in STEM for s, t in PAIRS]
    q = {"cross": cross, **{f"single {e}": single[e] for e in STEM}, **{f"same {e}": same[e] for e in STEM},
         **{f"cross - same {e}": cross - same[e] for e in STEM},
         **{f"same {e} - single {e}": same[e] - single[e] for e in STEM},
         "mean g_cross": np.mean(g_cross, axis=0), "mean g_same": np.mean(g_same, axis=0)}
    q["Delta (old rule)"] = q["mean g_cross"] - q["mean g_same"]
    return q


def f3(v):
    return f"{v:+.3f}".replace(".", ",").replace("-", "−")


def u3(v):
    return f"{v:.3f}".replace(".", ",")


views = [("toàn bộ", np.ones(len(y), bool)), ("kịch bản (mô tả)", scripted), ("ứng tác (mô tả)", ~scripted)]
rng = np.random.default_rng(0)
res = {}
for vname, mask in views:
    point, boot = run(mask, rng)
    res[vname] = (point, quantities(point), quantities(boot))

point_all, q_all, b_all = res["toàn bộ"]
M = max(STEM, key=lambda e: q_all[f"single {e}"])
other = [e for e in STEM if e != M][0]
D, (lo, hi) = q_all[f"cross - same {M}"], np.percentile(b_all[f"cross - same {M}"], [2.5, 97.5])
verdict = ("ghép khác encoder hơn ghép hai lần chạy của encoder mạnh hơn" if D > 0 and lo > 0
           else "không phân biệt được")

L = ["# THAI-SER: phép so bản ghép cùng cỡ (chốt trong PLAN_C ngày 29/11, trước seed 1, 2)", "",
     "Nguồn: [52_thaiser_equal_size.py](../scripts/52_thaiser_equal_size.py). Seed 42, 1, 2; UA gộp trên hợp 5 tập test "
     f"({len(y)} câu, {len(np.unique(spk))} người nói); KTC 95% bootstrap theo người nói (1.000 lần, default_rng(0)). "
     "KTC có điều kiện trên các checkpoint đã train và cách chia fold cố định.", "",
     f"- Encoder mạnh hơn M (UA đơn trung bình 3 seed cao hơn, toàn bộ tập test): **{M}** "
     f"({u3(q_all[f'single {M}'])} so với {other} {u3(q_all[f'single {other}'])}).",
     f"- **D_TH = cross − same_{M} = {f3(D)} [{f3(lo)}; {f3(hi)}] → {verdict}.**", "",
     "## UA từng hệ thống (toàn bộ)", "", "| Hệ thống | " + " | ".join(str(s) for s in SEEDS) + " | TB |", "|---|---|---|---|---|"]
for e in STEM:
    v = [point_all[f"{e}_{s}"] for s in SEEDS]
    L.append(f"| {e} (một lần chạy) | " + " | ".join(u3(x) for x in v) + f" | {u3(np.mean(v))} |")
v = [point_all[f"cross_{s}"] for s in SEEDS]
L.append("| B1 ⊕ EN (cùng seed) | " + " | ".join(u3(x) for x in v) + f" | {u3(np.mean(v))} |")
L += ["", "| Hệ thống | " + " | ".join(f"{s}+{t}" for s, t in PAIRS) + " | TB |", "|---|---|---|---|---|"]
for e in STEM:
    v = [point_all[f"same{e}_{s}_{t}"] for s, t in PAIRS]
    L.append(f"| {e} ⊕ {e} | " + " | ".join(u3(x) for x in v) + f" | {u3(np.mean(v))} |")

rows = []
L += ["", "## Các đại lượng [KTC 95%]", "", "| Đại lượng | " + " | ".join(v for v, _ in views) + " |", "|---|---|---|---|"]
for k in ["cross - same " + M, "cross - same " + other, "same " + M + " - single " + M,
          "same " + other + " - single " + other, "mean g_cross", "mean g_same", "Delta (old rule)"]:
    cells = []
    for vname, _ in views:
        _, q, b = res[vname]
        a, z = np.percentile(b[k], [2.5, 97.5])
        cells.append(f"{f3(q[k])} [{f3(a)}; {f3(z)}]")
        rows.append(dict(quantity=k, view=vname, point=q[k], lo=a, hi=z))
    L.append(f"| {k} | " + " | ".join(cells) + " |")
L += ["", "Ghi chú: `cross − same M` là đại lượng chính (D_TH); `Delta (old rule)` là Δ theo quy tắc đã chốt trước "
      "(so với model tốt hơn trong cặp), báo như đã chốt; mốc đó bị lệch vì model tốt hơn trong hai lần chạy cùng "
      "encoder là lần may mắn hơn (PLAN_C, phát hiện sau review Draft 5). Phần kịch bản và ứng tác chỉ mô tả."]
with open(os.path.join(RES, "thaiser_equal_size.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(L) + "\n")
pd.DataFrame(rows).to_csv(os.path.join(RES, "thaiser_equal_size.csv"), index=False)
print("\n".join(L))
