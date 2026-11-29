"""Merge per-fold ViSEC prediction files from one-fold-per-kernel runs (seeds 3 and 4, 29/11/2026).

Each Kaggle kernel ran one fold and wrote, for each system, a *_preds.csv with only that fold.
Usage: python code/scripts/46_merge_visec_folds.py <kernel_out_dir_fold0> ... <kernel_out_dir_fold4>
       (the directories in fold order; each holds results/<name>_preds.csv)
For every file name found in all five directories, checks before writing code/results/<name>:
  each file holds exactly its directory's fold; folds 0-4 all present; no idx twice; each fold's idx
  set equals that fold in code/results/folds_visec.csv; emotion and speaker match the manifest;
  probabilities finite and sum to 1; pred = argmax of the probabilities. Refuses to overwrite an
  existing file unless FORCE=1.
"""
import os
import sys

import numpy as np
import pandas as pd

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(CODE, "results")
CLASSES = ["angry", "happy", "neutral", "sad"]
dirs = sys.argv[1:]
assert len(dirs) == 5, "give the five kernel output directories, fold 0 to fold 4"
folds = pd.read_csv(os.path.join(RES, "folds_visec.csv")).set_index("idx")
man = pd.read_csv(os.path.join(os.path.dirname(CODE), "data", "manifest.csv")).set_index("idx")
names = set.intersection(*[set(f for f in os.listdir(os.path.join(d, "results")) if f.endswith("_preds.csv"))
                           for d in dirs])
assert names, "no prediction file common to all five directories"
for name in sorted(names):
    parts = []
    for k, d in enumerate(dirs):
        p = pd.read_csv(os.path.join(d, "results", name))
        assert set(p.fold) == {k}, f"{d}/{name}: folds {sorted(set(p.fold))}, expected [{k}]"
        assert set(p.idx) == set(folds.index[folds.fold == k]), f"{d}/{name}: idx differ from fold {k}"
        parts.append(p)
    m = pd.concat(parts, ignore_index=True)
    assert m.idx.is_unique and len(m) == len(folds), name
    m = m.sort_values("idx").reset_index(drop=True)
    ref = man.loc[m.idx]
    assert (m.emotion.values == ref.emotion.values).all() and (m.speaker_id.values == ref.speaker_id.values).all(), name
    P = m[[f"p_{c}" for c in CLASSES]].to_numpy()
    assert np.isfinite(P).all() and np.allclose(P.sum(1), 1, atol=1e-3), name
    assert (np.array(CLASSES)[P.argmax(1)] == m.pred.values).all(), name
    out = os.path.join(RES, name)
    if os.path.exists(out) and os.environ.get("FORCE") != "1":
        sys.exit(f"{out} exists (FORCE=1 to overwrite)")
    m.to_csv(out, index=False)
    print(f"wrote {name}: {len(m)} rows")
