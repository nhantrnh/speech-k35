"""Matched control for the same-encoder ensemble (post hoc, CPU, a few seconds).

Why: run_cv draws the validation speakers with default_rng(seed), so two seeds of one encoder
train on different speaker subsets, while a cross-encoder pair at the same seed trains on the
same subset. To compare like with like, also ensemble ExHuBERT seed s with wav2vec2 seed s'
(s != s'): both members then differ in training data too.

Reads the masked_mean / unpadded 3-seed prediction files in code/results/ (seeds 42, 1, 2):
  exhubert_finetune_pool_masked_mean_last[_seed<s>]_preds.csv
  w2v2_vi_finetune_pool_masked_mean_last[_seed<s>]_preds.csv
  w2v2_en_finetune_pool_masked_mean_last[_seed<s>]_preds.csv
For every pair: equal-weight probability average, pooled UA minus the pooled UA of the better
member on the same utterances, on three views (all; without speaker 0; folds 0, 2, 3, 4).
Section 2: the padding fix (masked/unpadded minus padded) by utterance length, per seed.
Writes code/results/matched_control.md. Point estimates only (no bootstrap).
Run: python code/scripts/35_matched_control.py
"""
import itertools as it
import os

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
CLASSES = ["angry", "happy", "neutral", "sad"]
SEEDS = [42, 1, 2]
STEM = {"ExHuBERT": "exhubert_finetune_pool_masked_mean_last",
        "wav2vec2-vi": "w2v2_vi_finetune_pool_masked_mean_last",
        "wav2vec2-en": "w2v2_en_finetune_pool_masked_mean_last"}


def load(enc, seed):
    tag = "" if seed == 42 else f"_seed{seed}"
    return pd.read_csv(os.path.join(RES, f"{STEM[enc]}{tag}_preds.csv")).set_index("idx").sort_index()


P = {(e, s): load(e, s) for e in STEM for s in SEEDS}
ref = P[("ExHuBERT", 42)]
for k, d in P.items():  # align by utterance id and check labels, never by row position
    assert d.index.equals(ref.index) and (d.emotion == ref.emotion).all(), k
y = ref.emotion.to_numpy()
VIEWS = {"toàn bộ": np.ones(len(ref), bool), "bỏ speaker 0": (ref.speaker_id != 0).to_numpy(),
         "fold 0, 2, 3, 4": (ref.fold != 1).to_numpy()}
prob = {k: d[[f"p_{c}" for c in CLASSES]].to_numpy() for k, d in P.items()}


def ua(p, m):
    return balanced_accuracy_score(y[m], np.array(CLASSES)[p[m].argmax(1)])


def gain(a, b, m):
    return ua((prob[a] + prob[b]) / 2, m) - max(ua(prob[a], m), ua(prob[b], m))


groups = []
for e in STEM:
    groups.append((f"cùng {e}, khác seed", [((e, s), (e, t)) for s, t in it.combinations(SEEDS, 2)]))
for a, b in [("ExHuBERT", "wav2vec2-vi"), ("ExHuBERT", "wav2vec2-en"), ("wav2vec2-vi", "wav2vec2-en")]:
    groups.append((f"{a} + {b}, cùng seed", [((a, s), (b, s)) for s in SEEDS]))
    groups.append((f"{a} + {b}, khác seed", [((a, s), (b, t)) for s in SEEDS for t in SEEDS if s != t]))

f = lambda v: f"{v:+.3f}".replace(".", ",").replace("-", "−")  # noqa: E731
lines = ["# Đối chứng ngang hàng cho ensemble cùng encoder (hậu kiểm)", "",
         "Nguồn: [35_matched_control.py](../scripts/35_matched_control.py). Mức tăng = UA gộp của trung bình "
         "xác suất − UA gộp của thành phần tốt hơn, trên cùng tập câu của góc nhìn. 3 seed (42, 1, 2), gộp frame "
         "đã sửa. Chỉ có ước lượng điểm.", "",
         "| Kiểu ghép | Số cặp | " + " | ".join(f"{v}: TB [min; max]" for v in VIEWS) + " |",
         "|---|---|" + "---|" * len(VIEWS)]
for name, pairs in groups:
    cells = []
    for m in VIEWS.values():
        g = [gain(a, b, m) for a, b in pairs]
        cells.append(f"{f(np.mean(g))} [{f(min(g))}; {f(max(g))}]")
    lines.append(f"| {name} | {len(pairs)} | " + " | ".join(cells) + " |")
lines += ["", "- *Cùng seed*: hai thành phần train trên cùng tập người nói (validation chọn bằng cùng seed). "
          "*Khác seed*: tập train khác nhau, ngang hàng với ghép cùng encoder khác seed."]
# 2. Padding fix by utterance length (cited in report 4.2): clips longer than 3 s are never padded,
# so their change measures retraining noise; compare it with the change on clips <= 1.5 s.
man = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(RES)), "data", "manifest.csv")).set_index("idx").sort_index()
assert man.index.equals(ref.index)
dur = man.duration.to_numpy()
BINS = {"≤ 1,5 giây": dur <= 1.5, "1,5–3 giây": (dur > 1.5) & (dur <= 3), "> 3 giây": dur > 3}
PAD = {"ExHuBERT (mask − không mask)": ("exhubert_finetune_pool_masked_mean_last", "exhubert_finetune_last"),
       "wav2vec2-vi (không đệm − đệm)": ("w2v2_vi_finetune_pool_masked_mean_last", "w2v2_vi_finetune_last")}
lines += ["", "## 2. Sửa phần đệm: chênh UA gộp theo nhóm độ dài câu", "",
          "Câu dài hơn 3 giây không bị đệm, nên chênh lệch ở nhóm này chỉ phản ánh nhiễu do train lại.", "",
          "| So sánh | Nhóm độ dài | Số câu | Seed 42 / 1 / 2 |", "|---|---|---|---|"]
for name, (new, old) in PAD.items():
    for b_name, m in BINS.items():
        d = []
        for s in SEEDS:
            tag = "" if s == 42 else f"_seed{s}"
            pn, po = (pd.read_csv(os.path.join(RES, f"{x}{tag}_preds.csv")).set_index("idx").sort_index()
                      for x in (new, old))
            assert pn.index.equals(ref.index) and po.index.equals(ref.index)
            d.append(ua(pn[[f"p_{c}" for c in CLASSES]].to_numpy(), m) - ua(po[[f"p_{c}" for c in CLASSES]].to_numpy(), m))
        lines.append(f"| {name} | {b_name} | {int(m.sum())} | " + " / ".join(f(v) for v in d) + " |")
out = os.path.join(RES, "matched_control.md")
with open(out, "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines))
