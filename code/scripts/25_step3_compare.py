"""Paper step 3: padding/pooling ablation and probability-averaging ensembles (PROPOSAL 3.1, 4).

Inputs: the five fixed-epoch, last-epoch runs (KEEP=last, seed 42) in code/results:
  B0  exhubert_finetune_last                    ExHuBERT, mean over padded frames, 4 epochs
  B1  exhubert_finetune_pool_masked_mean_last   ExHuBERT, masked mean (real frames only)
  B0' w2v2_vi_finetune_last                     wav2vec2-base-vi, mean over padded frames, 9 epochs
  B2  w2v2_vi_finetune_pool_masked_mean_last    wav2vec2-base-vi, masked mean (no padding)
  EN  w2v2_en_finetune_pool_masked_mean_last    wav2vec2-base (English), as B2, 9 epochs
Ensembles (mean of class probabilities, no weights): B2' = B0 + B0', B3 = B1 + B2, B3-en = B1 + EN.
Each is written as code/results/ensemble_*_preds.csv.

Every system: pooled UA with a speaker-bootstrap CI, fold mean ± SD, UA per fold, speaker 0 alone,
pooled UA without speaker 0, pooled UA on folds 0, 2, 3, 4 (fold 1 took part in choosing the
epoch counts, PROPOSAL 3.3), recall per class.
Every pair: pooled difference with a paired speaker-bootstrap CI on all data, without speaker 0
and on folds 0, 2, 3, 4; difference per fold; recall difference per class; share of utterances
only one system gets right.
Run: python code/scripts/25_step3_compare.py   (CPU, about a minute)
Writes code/results/step3_systems.csv and code/results/step3_pairs.csv.
"""
import os

import numpy as np
import pandas as pd

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
CLASSES = ["angry", "happy", "neutral", "sad"]
P = [f"p_{c}" for c in CLASSES]
B = 1000
SELECTION_FOLD = 1  # used to fix the epoch counts

RUNS = {
    "B0": "exhubert_finetune_last",
    "B1": "exhubert_finetune_pool_masked_mean_last",
    "B0'": "w2v2_vi_finetune_last",
    "B2": "w2v2_vi_finetune_pool_masked_mean_last",
    "EN": "w2v2_en_finetune_pool_masked_mean_last",
}
ENSEMBLES = {
    "B2'": ("B0", "B0'", "ensemble_exhubert_w2v2vi_last"),
    "B3": ("B1", "B2", "ensemble_exhubert_w2v2vi_masked_mean_last"),
    "B3-en": ("B1", "EN", "ensemble_exhubert_w2v2en_masked_mean_last"),
}
PAIRS = [  # (system, reference, question)
    ("B1", "B0", "masked mean vs padded mean, ExHuBERT"),
    ("B2", "B0'", "no padding vs padded mean, wav2vec2-vi"),
    ("B2'", "B0", "ensemble vs ExHuBERT, padded"),
    ("B2'", "B0'", "ensemble vs wav2vec2-vi, padded"),
    ("B3", "B1", "ensemble vs ExHuBERT, masked"),
    ("B3", "B2", "ensemble vs wav2vec2-vi, masked"),
    ("B3", "B2'", "masked vs padded, ensemble"),
    ("B3-en", "B1", "English ensemble vs ExHuBERT, masked"),
    ("B3", "B3-en", "Vietnamese vs English partner, masked"),
    ("B2", "EN", "wav2vec2 vi vs en pretraining, masked"),
]


def load(name):
    return pd.read_csv(os.path.join(RESULTS, f"{name}_preds.csv")).set_index("idx").sort_index()


sys_df = {k: load(v) for k, v in RUNS.items()}
ref = sys_df["B0"]
for k, d in sys_df.items():
    assert d.index.equals(ref.index) and (d.fold == ref.fold).all() and (d.emotion == ref.emotion).all(), k
for k, (a, b, out) in ENSEMBLES.items():
    probs = (sys_df[a][P].values + sys_df[b][P].values) / 2
    e = ref[["speaker_id", "emotion", "gender", "accent", "fold"]].copy()
    e["pred"] = np.array(CLASSES)[probs.argmax(1)]
    e[P] = probs
    e["best_val_UA"] = np.nan
    e.reset_index().to_csv(os.path.join(RESULTS, f"{out}_preds.csv"), index=False)
    sys_df[k] = e

y = ref.emotion.map(CLASSES.index).values
spk = ref.speaker_id.values
fold = ref.fold.values
pred = {k: d.pred.map(CLASSES.index).values for k, d in sys_df.items()}
counts = np.bincount(y, minlength=4)


def ua(mask_idx, p):
    """Unweighted accuracy (mean recall over classes) on the rows in mask_idx (index array)."""
    yy, pp = y[mask_idx], p[mask_idx]
    n = np.bincount(yy, minlength=4)
    hit = np.bincount(yy[pp == yy], minlength=4)
    ok = n > 0
    return (hit[ok] / n[ok]).mean()


everything = np.arange(len(y))
subsets = {
    "all": np.unique(spk),
    "no_spk0": np.unique(spk[spk != 0]),
    "folds0234": np.unique(spk[fold != SELECTION_FOLD]),
}
by_spk = {s: np.where(spk == s)[0] for s in np.unique(spk)}
rng = np.random.default_rng(0)
boot = {name: [np.concatenate([by_spk[s] for s in rng.choice(sp, len(sp))]) for _ in range(B)]
        for name, sp in subsets.items()}
rows_of = {name: np.concatenate([by_spk[s] for s in sp]) for name, sp in subsets.items()}

sys_rows = []
for k, p in pred.items():
    per_fold = np.array([ua(np.where(fold == f)[0], p) for f in range(5)])
    bs = np.array([ua(i, p) for i in boot["all"]])
    sys_rows.append({
        "system": k, "file": RUNS.get(k) or ENSEMBLES[k][2],
        "UA_pooled": ua(everything, p), "UA_pooled_lo": np.percentile(bs, 2.5),
        "UA_pooled_hi": np.percentile(bs, 97.5),
        "UA_mean_fold": per_fold.mean(), "UA_sd_fold": per_fold.std(ddof=1),
        **{f"UA_fold{f}": per_fold[f] for f in range(5)},
        "UA_spk0": ua(by_spk[0], p), "UA_no_spk0": ua(rows_of["no_spk0"], p),
        "UA_folds0234": ua(rows_of["folds0234"], p),
        **{f"recall_{c}": ((p == i) & (y == i)).sum() / counts[i] for i, c in enumerate(CLASSES)},
    })
systems = pd.DataFrame(sys_rows)
systems.to_csv(os.path.join(RESULTS, "step3_systems.csv"), index=False)

pair_rows = []
for a, b, q in PAIRS:
    pa, pb = pred[a], pred[b]
    row = {"system": a, "reference": b, "question": q}
    for name in subsets:
        d = np.array([ua(i, pa) - ua(i, pb) for i in boot[name]])
        row[f"diff_{name}"] = ua(rows_of[name], pa) - ua(rows_of[name], pb)
        row[f"diff_{name}_lo"], row[f"diff_{name}_hi"] = np.percentile(d, [2.5, 97.5])
    fd = [ua(np.where(fold == f)[0], pa) - ua(np.where(fold == f)[0], pb) for f in range(5)]
    row.update({f"diff_fold{f}": fd[f] for f in range(5)})
    row["folds_won"] = int(sum(v > 0 for v in fd))
    row["folds_won_0234"] = int(sum(fd[f] > 0 for f in range(5) if f != SELECTION_FOLD))
    for i, c in enumerate(CLASSES):
        m = y == i
        row[f"recall_diff_{c}"] = ((pa[m] == i).mean() - (pb[m] == i).mean())
    ra, rb = pa == y, pb == y
    row["only_system_right"], row["only_reference_right"] = (ra & ~rb).mean(), (~ra & rb).mean()
    row["either_right"] = (ra | rb).mean()
    pair_rows.append(row)
pairs = pd.DataFrame(pair_rows)
pairs.to_csv(os.path.join(RESULTS, "step3_pairs.csv"), index=False)

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)
print("Systems (fold 1 took part in choosing the epoch counts)\n")
print(systems.drop(columns="file").round(3).to_string(index=False))
print("\nPairs: pooled UA difference [95% speaker-bootstrap CI]\n")
for r in pair_rows:
    ci = lambda n: f"{r[f'diff_{n}']:+.3f} [{r[f'diff_{n}_lo']:+.3f}; {r[f'diff_{n}_hi']:+.3f}]"
    print(f"{r['system']:>5} vs {r['reference']:<5} {r['question']}")
    print(f"      all {ci('all')}   no spk0 {ci('no_spk0')}   folds 0,2,3,4 {ci('folds0234')}")
    print("      per fold " + " ".join(f"{r[f'diff_fold{f}']:+.3f}" for f in range(5))
          + f"  won {r['folds_won']}/5 ({r['folds_won_0234']}/4 without fold 1)"
          + "   recall " + " ".join(f"{c[:3]} {r[f'recall_diff_{c}']:+.3f}" for c in CLASSES)
          + f"   only-sys {r['only_system_right']:.3f} only-ref {r['only_reference_right']:.3f}"
          + f" either {r['either_right']:.3f}")
