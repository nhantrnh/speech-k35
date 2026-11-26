"""Paper step 4: paired comparisons for the frozen-encoder fusion (B4, B4-en), PROPOSAL 4.

Reads the predictions written by 27_fusion.py for both choices of training rows
(train = main result, val = sensitivity analysis) and the recomputed step-3 heads and
ensembles (B1r, B2r, B3r, from the same fp16 checkpoints as the embeddings).
Same statistics as 25_step3_compare.py: pooled UA difference with a paired speaker-bootstrap
95% CI (1,000 resamples, seed 0) on all data, without speaker 0 and on folds 0, 2, 3, 4
(fold 1 fixed the epoch counts), difference per fold, recall difference per class.
Run: python code/scripts/28_step4_compare.py   (CPU, under a minute)
Writes code/results/step4_pairs.csv.
"""
import os

import numpy as np
import pandas as pd

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
CLASSES = ["angry", "happy", "neutral", "sad"]
B, SELECTION_FOLD = 1000, 1


def load(name):
    return pd.read_csv(os.path.join(RESULTS, f"{name}_preds.csv")).set_index("idx").sort_index()


systems = {f"{s}r": load(f"fusion_recomputed_{s}r") for s in ("B1", "B2", "B3")}
for t in ("train", "val"):
    for s in ("H_ex", "H_vi", "H_en", "B4", "B4_en"):
        systems[f"{s.replace('_', '-')} [{t}]"] = load(f"fusion_{t}_{s}")
ref = systems["B3r"]
for k, d in systems.items():
    assert d.index.equals(ref.index) and (d.fold == ref.fold).all() and len(d) == 5280, k

PAIRS = []
for t in ("train", "val"):
    PAIRS += [(f"B4 [{t}]", "B3r", "feature fusion vs probability averaging"),
              (f"B4 [{t}]", "B2r", "fusion vs the stronger single model (step-3 head)"),
              (f"B4 [{t}]", f"H-vi [{t}]", "fusion vs wav2vec2-vi head trained the same way"),
              (f"B4 [{t}]", f"H-ex [{t}]", "fusion vs ExHuBERT head trained the same way"),
              (f"B4 [{t}]", f"B4-en [{t}]", "Vietnamese vs English partner, feature fusion"),
              (f"H-vi [{t}]", "B2r", "retrained head vs step-3 head, wav2vec2-vi")]

y = ref.emotion.map(CLASSES.index).values
spk, fold = ref.speaker_id.values, ref.fold.values
pred = {k: d.pred.map(CLASSES.index).values for k, d in systems.items()}


def ua(rows, p):
    yy, pp = y[rows], p[rows]
    n = np.bincount(yy, minlength=4)
    hit = np.bincount(yy[pp == yy], minlength=4)
    return (hit[n > 0] / n[n > 0]).mean()


subsets = {"all": np.unique(spk), "no_spk0": np.unique(spk[spk != 0]),
           "folds0234": np.unique(spk[fold != SELECTION_FOLD])}
by_spk = {s: np.where(spk == s)[0] for s in np.unique(spk)}
rng = np.random.default_rng(0)
boot = {n: [np.concatenate([by_spk[s] for s in rng.choice(sp, len(sp))]) for _ in range(B)]
        for n, sp in subsets.items()}
rows_of = {n: np.concatenate([by_spk[s] for s in sp]) for n, sp in subsets.items()}

print("pooled UA:", "  ".join(f"{k} {ua(np.arange(len(y)), p):.3f}" for k, p in pred.items()), "\n")
out = []
for a, b, q in PAIRS:
    pa, pb = pred[a], pred[b]
    r = {"system": a, "reference": b, "question": q}
    for n in subsets:
        d = np.array([ua(i, pa) - ua(i, pb) for i in boot[n]])
        r[f"diff_{n}"] = ua(rows_of[n], pa) - ua(rows_of[n], pb)
        r[f"diff_{n}_lo"], r[f"diff_{n}_hi"] = np.percentile(d, [2.5, 97.5])
    fd = [ua(np.where(fold == f)[0], pa) - ua(np.where(fold == f)[0], pb) for f in range(5)]
    r.update({f"diff_fold{f}": fd[f] for f in range(5)})
    r["folds_won"] = int(sum(v > 0 for v in fd))
    r["folds_won_0234"] = int(sum(fd[f] > 0 for f in range(5) if f != SELECTION_FOLD))
    for i, c in enumerate(CLASSES):
        r[f"recall_diff_{c}"] = (pa[y == i] == i).mean() - (pb[y == i] == i).mean()
    out.append(r)
    ci = lambda n: f"{r[f'diff_{n}']:+.3f} [{r[f'diff_{n}_lo']:+.3f}; {r[f'diff_{n}_hi']:+.3f}]"
    print(f"{a} vs {b}: {q}")
    print(f"   all {ci('all')}   no spk0 {ci('no_spk0')}   folds 0,2,3,4 {ci('folds0234')}")
    print("   per fold " + " ".join(f"{v:+.3f}" for v in fd)
          + f"  won {r['folds_won']}/5 ({r['folds_won_0234']}/4 without fold 1)   recall "
          + " ".join(f"{c[:3]} {r[f'recall_diff_{c}']:+.3f}" for c in CLASSES))
pd.DataFrame(out).to_csv(os.path.join(RESULTS, "step4_pairs.csv"), index=False)
