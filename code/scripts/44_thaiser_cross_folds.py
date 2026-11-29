"""THAI-SER folds: sessions apart, and improvisation situations apart (paper/PLAN_C.md, "Cách chia,
chốt 29/11 ... chỉ tách nội dung cho phần ứng tác").

Why: the 15 improvisation situations (30 roles, `situation_desc`) recur across sessions and each
role nearly fixes the emotion, so session folds leave the content of improvised test utterances in
train (code/results/thaiser_leakage.md). The scripted part is 3 sentences (`script_sent`), each
read with every emotion, so its words carry no label and it is not split by content.
  sfold   the existing column `fold` of folds_thaiser.csv (5 session groups)
  cpart   part 0..4 of the utterance's improvisation situation (impro1..impro15 in audio_id);
          -1 for scripted utterances
  fold k  test  = sfold == k and (cpart == -1 or cpart == k)
          train = sfold != k and (cpart == -1 or cpart != k);  the rest is not used in fold k
Train and test share no speaker, session or improvisation situation; scripted sentences are on
both sides. The five test sets are disjoint (an utterance is in the test set of fold sfold at most).
Assignment of the 15 situations to 5 parts, using only labels and metadata, before any THAI-SER
fine-tuning: 10,000 valid random assignments (np.random.default_rng(0); each situation to a part
drawn uniformly by rng.integers(0, 5, 15); a draw leaving a part empty is discarded and drawn
again, so 10,000 valid ones are compared). Chosen: the largest "smallest class count in a test set,
minimum over the 5 folds"; ties: the largest "smallest training set over the 5 folds"; remaining
ties: the first drawn.
Reads   code/results/folds_thaiser.csv
Writes  code/results/folds_thaiser_cross.csv  idx, audio_id, session_id, speaker_id, emotion,
        content_group (script1-3 | impro1-15), sfold, cpart (row order of folds_thaiser.csv)
Run: python code/scripts/44_thaiser_cross_folds.py   (CPU, a few seconds)
"""
import os

import numpy as np
import pandas as pd

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
CLASSES = ["angry", "happy", "neutral", "sad"]
K, TRIALS = 5, 10_000

f = pd.read_csv(os.path.join(RES, "folds_thaiser.csv"))
f["content_group"] = f.audio_id.str.extract(r"_((?:script|impro)\d+)_")[0]
assert f.content_group.notna().all()
is_impro = f.content_group.str.startswith("impro").to_numpy()
assert (is_impro == (f.turn_type == "impro").to_numpy()).all()
sits = sorted(f.content_group[is_impro].unique(), key=lambda g: int(g[5:]))
assert len(sits) == 15, sits
si = f.content_group.map({g: i for i, g in enumerate(sits)}).fillna(-1).astype(int).to_numpy()
sfold = f.fold.to_numpy()
lab = f.emotion.map(CLASSES.index).to_numpy()
# imp[s, g, c]: improvised utterances of session group s, situation g, class c; scr[s, c]: scripted
imp = np.zeros((K, len(sits), len(CLASSES)), dtype=np.int64)
np.add.at(imp, (sfold[is_impro], si[is_impro], lab[is_impro]), 1)
scr = np.zeros((K, len(CLASSES)), dtype=np.int64)
np.add.at(scr, (sfold[~is_impro], lab[~is_impro]), 1)


def score(part):
    """(min over folds of the smallest test class count, min over folds of the train size)."""
    min_cls, min_train = [], []
    for k in range(K):
        in_k, other = part == k, np.arange(K) != k
        min_cls.append((scr[k] + imp[k, in_k].sum(axis=0)).min())
        min_train.append(scr[other].sum() + imp[other][:, ~in_k].sum())
    return min(min_cls), min(min_train)


rng = np.random.default_rng(0)
best, best_score, discarded, n = None, None, 0, 0
while n < TRIALS:
    part = rng.integers(0, K, len(sits))
    if len(np.unique(part)) < K:
        discarded += 1
        continue
    n += 1
    sc = score(part)
    if best_score is None or sc > best_score:  # tuple order: class count first, then train size
        best, best_score = part.copy(), sc
print(f"{TRIALS} valid assignments compared ({discarded} draws discarded for an empty part); "
      f"best: smallest test class count {best_score[0]}, smallest train set {best_score[1]}")
for k in range(K):
    print(f"  part {k}: {[g for g, p in zip(sits, best) if p == k]}")

f["sfold"] = sfold
f["cpart"] = np.where(is_impro, best[np.maximum(si, 0)], -1)
out = f[["idx", "audio_id", "session_id", "speaker_id", "emotion", "content_group", "sfold", "cpart"]]


def fold_masks(c, k):
    test = (c.sfold == k) & ((c.cpart == -1) | (c.cpart == k))
    train = (c.sfold != k) & ((c.cpart == -1) | (c.cpart != k))
    return train, test


rows, tests = [], []
for k in range(K):
    trm, tem = fold_masks(out, k)
    tr, te = out[trm], out[tem]
    tests.append(set(te.idx))
    for col in ("speaker_id", "session_id"):
        assert not set(tr[col]) & set(te[col]), f"fold {k}: train and test share a {col}"
    tr_sit, te_sit = set(tr.content_group[tr.cpart >= 0]), set(te.content_group[te.cpart >= 0])
    assert not tr_sit & te_sit, f"fold {k}: train and test share an improvisation situation"
    cls = te.emotion.value_counts()
    rows.append({"fold": k, "train": len(tr), "train scr": int((tr.cpart == -1).sum()),
                 "train imp": int((tr.cpart >= 0).sum()), "test": len(te),
                 "test scr": int((te.cpart == -1).sum()), "test imp": int((te.cpart >= 0).sum()),
                 "unused": len(out) - len(tr) - len(te), "test classes": int((cls > 0).sum()),
                 **{f"test {c[0].upper()}": int(cls.get(c, 0)) for c in CLASSES},
                 "spk tr/te": f"{tr.speaker_id.nunique()}/{te.speaker_id.nunique()}",
                 "sess tr/te": f"{tr.session_id.nunique()}/{te.session_id.nunique()}",
                 "sit tr/te": f"{len(tr_sit)}/{len(te_sit)}"})
for a in range(K):
    for b in range(a + 1, K):
        assert not tests[a] & tests[b], f"test sets of folds {a} and {b} overlap"
table = pd.DataFrame(rows)
if table["test classes"].min() < len(CLASSES):
    print("WARNING: a test set lacks a class")
print(table.to_string(index=False))
union = out.idx.isin(set().union(*tests))
print(f"union of the 5 test sets: {int(union.sum())} utterances ({union.mean():.1%}; scripted "
      f"{int((union & (out.cpart == -1)).sum())}, improvised {int((union & (out.cpart >= 0)).sum())}); "
      f"class counts {out[union].emotion.value_counts().to_dict()}")
out.to_csv(os.path.join(RES, "folds_thaiser_cross.csv"), index=False)
print("wrote", os.path.join(RES, "folds_thaiser_cross.csv"))
