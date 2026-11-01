"""Compare fine-tuned systems on ViSEC with the project protocol (TASKS.md section 6).

For every *_preds.csv in code/results that holds speaker-independent folds:
  UA per fold, mean ± std, UA without speaker 0, pooled UA with a 95% bootstrap CI
  (1,000 resamples of speakers), and a paired comparison with the reference system
  (per-fold UA difference, folds won, and a speaker-bootstrap CI of the pooled difference).
Run: python code/scripts/20_compare_finetune.py [reference_csv_name]
Writes code/results/finetune_comparison.csv.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score as ua

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
REF = sys.argv[1] if len(sys.argv) > 1 else "exhubert_finetune_preds.csv"
rng = np.random.default_rng(0)
B = 1000


def load(path):
    d = pd.read_csv(path)
    return d.set_index("idx").sort_index() if "pred" in d and "speaker_id" in d else None


systems = {}
for f in sorted(glob.glob(os.path.join(RESULTS, "*_preds.csv"))):
    name = os.path.basename(f)
    d = load(f)
    if d is None or "finetune_utt" in name or d.fold.nunique() < 5:
        continue  # skip utterance-level splits and unfinished runs
    systems[name] = d

ref = systems[REF]
speakers = ref.speaker_id.unique()
by_spk = {s: np.where(ref.speaker_id.values == s)[0] for s in speakers}
boot_idx = [np.concatenate([by_spk[s] for s in rng.choice(speakers, len(speakers))]) for _ in range(B)]

rows = []
for name, d in systems.items():
    assert (d.index == ref.index).all(), f"{name}: different utterances from the reference"
    per_fold = d.groupby("fold").apply(lambda g: ua(g.emotion, g.pred), include_groups=False)
    ref_fold = ref.groupby("fold").apply(lambda g: ua(g.emotion, g.pred), include_groups=False)
    y, p, pr = d.emotion.values, d.pred.values, ref.pred.values
    boot = np.array([ua(y[i], p[i]) for i in boot_idx])
    diff = np.array([ua(y[i], p[i]) - ua(y[i], pr[i]) for i in boot_idx])
    keep = d.speaker_id.values != 0
    rows.append({
        "system": name.replace("_preds.csv", ""),
        "UA_mean": per_fold.mean(), "UA_std": per_fold.std(ddof=1),
        "UA_per_fold": " / ".join(f"{v:.3f}" for v in per_fold),
        "UA_pooled": ua(y, p), "UA_pooled_lo": np.percentile(boot, 2.5),
        "UA_pooled_hi": np.percentile(boot, 97.5), "UA_no_spk0": ua(y[keep], p[keep]),
        "diff_vs_ref_mean_fold": (per_fold - ref_fold).mean(),
        "folds_won": int(((per_fold - ref_fold) > 0).sum()),
        "diff_pooled_lo": np.percentile(diff, 2.5), "diff_pooled_hi": np.percentile(diff, 97.5),
        **{f"recall_{c}": (p[y == c] == c).mean() for c in sorted(set(y))},
        **{f"UA_{a}": ua(y[d.accent.values == a], p[d.accent.values == a]) for a in sorted(d.accent.unique())},
    })

res = pd.DataFrame(rows).sort_values("UA_mean", ascending=False)
res.to_csv(os.path.join(RESULTS, "finetune_comparison.csv"), index=False)
pd.set_option("display.width", 250)
cols = ["system", "UA_mean", "UA_std", "UA_pooled", "UA_pooled_lo", "UA_pooled_hi", "UA_no_spk0",
        "diff_vs_ref_mean_fold", "folds_won", "diff_pooled_lo", "diff_pooled_hi"]
print(f"reference: {REF}\n")
print(res[cols].round(3).to_string(index=False))
print("\nrecall / accent:")
print(res[["system"] + [c for c in res if c.startswith(("recall_", "UA_n", "UA_s", "UA_m"))
                        and c not in ("UA_no_spk0", "UA_mean")]].round(3).to_string(index=False))
