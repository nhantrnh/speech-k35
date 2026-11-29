"""Merge the per-fold prediction files of THAI-SER SPLIT=cross runs (one Kaggle kernel per fold).

usage: python code/scripts/45_merge_folds.py <preds file name> <dir fold-kernel 1> ... <dir 5>
  e.g. exhubert_finetune_pool_masked_mean_thaiser_cross_last_nohold_preds.csv  ~/k/f0 ... ~/k/f4
Each directory holds one kernel's output with that file name. Checked before anything is written:
  - every file has one config (cfg column) and all five configs are identical, with split=cross
    and folds_md5 equal to the md5 of code/results/folds_thaiser_cross.csv here
  - every file holds exactly one fold, the five folds are {0, 1, 2, 3, 4}, no idx appears twice
  - the idx set of fold k is exactly the test set of fold k computed from folds_thaiser_cross.csv
    (sfold == k and (cpart == -1 or cpart == k), as finetune_common.py)
  - emotion and speaker_id agree with folds_thaiser_cross.csv for every row
Writes code/results/<preds file name> (rows sorted by idx); refuses to overwrite an existing file
unless FORCE=1.
"""
import hashlib
import os
import sys

import pandas as pd

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
FOLDS = os.path.join(RES, "folds_thaiser_cross.csv")
K = 5

name, dirs = sys.argv[1], sys.argv[2:]
assert name.endswith("_preds.csv") and "_thaiser_cross" in name, name
assert len(dirs) == K, f"expected {K} directories, got {len(dirs)}"
folds = pd.read_csv(FOLDS).set_index("idx")
md5 = hashlib.md5(open(FOLDS, "rb").read()).hexdigest()

parts, cfgs = [], set()
for d in dirs:
    p = pd.read_csv(os.path.join(d, name))
    c = set(p.cfg)
    assert len(c) == 1, f"{d}: {len(c)} configs in one file"
    cfgs |= c
    k = set(p.fold)
    assert len(k) == 1, f"{d}: folds {sorted(k)} in one file (expected one)"
    parts.append(p)
assert len(cfgs) == 1, "configs differ between kernels:\n" + "\n".join(sorted(cfgs))
cfg = cfgs.pop()
assert " split=cross " in f" {cfg} ", cfg
assert f"folds_md5={md5}" in cfg, f"folds file differs from the one the runs used ({md5}): {cfg}"
res = pd.concat(parts, ignore_index=True)
assert set(res.fold) == set(range(K)), f"folds {sorted(set(res.fold))}"
assert res.idx.is_unique, "an utterance appears twice"
for k in range(K):
    test = folds.index[(folds.sfold == k) & ((folds.cpart == -1) | (folds.cpart == k))]
    got = res.idx[res.fold == k]
    assert set(got) == set(test), f"fold {k}: {len(set(test) - set(got))} missing, {len(set(got) - set(test))} extra"
ref = folds.loc[res.idx]
for col in ("emotion", "speaker_id"):
    assert (res[col].values == ref[col].values).all(), f"{col} differs from folds_thaiser_cross.csv"
out = os.path.join(RES, name)
if os.path.exists(out) and os.environ.get("FORCE") != "1":
    sys.exit(f"{out} exists (FORCE=1 to overwrite)")
res.sort_values("idx").to_csv(out, index=False)
print(f"wrote {out}: {len(res)} utterances, folds {res.groupby('fold').size().to_dict()}\nconfig: {cfg}")
