"""Paper step 4: feature fusion on the frozen fold encoders (B4, B4-en) and matched controls.

Input: code/results/features/feat_<encoder>_fold<k>.npz from script 26 (pooled embeddings and
head probabilities of the step-3 fold checkpoints, every utterance). CPU only.

Per fold k, a small head is trained on embeddings only; the encoders never change:
  H-ex   ExHuBERT embedding alone        (control: what retraining a head does by itself)
  H-vi   wav2vec2-vi embedding alone     (control)
  H-en   wav2vec2-en embedding alone     (control)
  B4     [ExHuBERT ; wav2vec2-vi]        concatenation + MLP
  B4-en  [ExHuBERT ; wav2vec2-en]        concatenation + MLP
and, from the saved head probabilities (same fp16 weights as the embeddings):
  B1r, B2r, ENr   the step-3 heads;   B3r = mean(B1r, B2r);   B3r-en = mean(B1r, ENr)

Training rows (TRAIN_ON):
  train  the fold's training speakers, i.e. the utterances the encoders were fine-tuned on
         (in-sample embeddings; the same data the step-3 heads were trained on)
  val    the 15% validation speakers held out from fine-tuning (out-of-sample, 191-473
         utterances per fold)
The validation speakers are drawn exactly as run_cv in finetune_common.py does.

Head: z-score per encoder (fitted on the training rows), concatenate, Linear(d, 256) - ReLU -
Dropout(0.3) - Linear(256, 4); class-weighted cross-entropy, AdamW (lr 1e-3, weight decay
1e-2), batch 64, a fixed number of epochs, seed 42.

SELECT=1: fold 1 only, TRAIN_ON=train, prints validation UA per epoch for every head and no
test numbers; used once to fix EPOCHS (PROPOSAL 3.3) before any 5-fold run.

RUN_SEED (default 42) selects the fine-tuning run (seed 42, 1 or 2; PROPOSAL 5.5): its
features (feat_<encoder>_fold<k>[_seed<s>].npz), its validation speakers (run_cv draws them
with that seed) and the seed of the fusion head. Heads whose encoders have no features for
that run are skipped (seeds 1 and 2 have no wav2vec2-en). EPOCHS stays as fixed on seed 42.

Env: TRAIN_ON train (default) | val;  EPOCHS (required unless SELECT=1);  SELECT;
     FEAT_DIR (default code/results/features);  RUN_SEED (default 42)
Writes code/results/fusion_<TRAIN_ON>_<system>[_seed<s>]_preds.csv for every head and the
recomputed ensembles, in the format of the other *_preds.csv files.
"""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from finetune_common import CLASSES, DATA_DIR, RESULTS, env_int

FEAT_DIR = os.environ.get("FEAT_DIR", os.path.join(RESULTS, "features"))
TRAIN_ON = os.environ.get("TRAIN_ON", "train")
SELECT = os.environ.get("SELECT") == "1"
SEED = env_int("RUN_SEED", 42)
TAG = "" if SEED == 42 else f"_seed{SEED}"
assert TRAIN_ON in ("train", "val")
EPOCHS = 60 if SELECT else env_int("EPOCHS", 0)
assert EPOCHS > 0, "set EPOCHS (fixed with SELECT=1 first)"
HEADS = {"H-ex": ["exhubert"], "H-vi": ["vi"], "H-en": ["en"],
         "B4": ["exhubert", "vi"], "B4-en": ["exhubert", "en"]}
PROB_SYSTEMS = {"B1r": ["exhubert"], "B2r": ["vi"], "ENr": ["en"],
                "B3r": ["exhubert", "vi"], "B3r-en": ["exhubert", "en"]}
have = {e for e in ("exhubert", "vi", "en") if os.path.exists(os.path.join(FEAT_DIR, f"feat_{e}_fold0{TAG}.npz"))}
HEADS = {k: v for k, v in HEADS.items() if set(v) <= have}
PROB_SYSTEMS = {k: v for k, v in PROB_SYSTEMS.items() if set(v) <= have}
assert "B4" in HEADS, f"no features for run seed {SEED} in {FEAT_DIR}"
torch.set_num_threads(2)  # keep the laptop responsive

man = pd.read_csv(os.path.join(DATA_DIR, "manifest.csv"))
folds = pd.read_csv(os.path.join(RESULTS, "folds_visec.csv"))
assert (folds.idx.values == man.idx.values).all()
man["fold"] = folds.fold.values
man["label"] = man.emotion.map(CLASSES.index)
man = man.set_index("idx", drop=False)


def val_speakers(fold, seed=SEED):
    """Exactly the draw in finetune_common.run_cv with the run's seed."""
    rng = np.random.default_rng(seed)
    train_all = man[man.fold != fold]
    spk = train_all.speaker_id.unique()
    return set(rng.choice(spk, size=max(1, int(0.15 * len(spk))), replace=False))


def ua(y, p):
    return np.mean([(p[y == c] == c).mean() for c in np.unique(y)])


def load(enc, fold):
    z = np.load(os.path.join(FEAT_DIR, f"feat_{enc}_fold{fold}{TAG}.npz"))
    s = pd.Index(z["idx"])
    return s, z["emb"].astype(np.float32), z["probs"]


class Head(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 4))

    def forward(self, x):
        return self.net(x)


def fit(x_tr, y_tr, x_eval, epochs, x_val=None, y_val=None):
    """Train the head; returns eval probabilities (and validation UA per epoch if given)."""
    torch.manual_seed(SEED)
    g = torch.Generator().manual_seed(SEED)
    model = Head(x_tr.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    counts = np.bincount(y_tr, minlength=4)
    w = torch.tensor(len(y_tr) / (4 * np.maximum(counts, 1)), dtype=torch.float32)
    xt, yt = torch.from_numpy(x_tr), torch.from_numpy(y_tr)
    curve = []
    for _ in range(epochs):
        model.train()
        for b in torch.randperm(len(yt), generator=g).split(64):
            loss = F.cross_entropy(model(xt[b]), yt[b], weight=w)
            opt.zero_grad()
            loss.backward()
            opt.step()
        if x_val is not None:
            model.eval()
            with torch.no_grad():
                curve.append(ua(y_val, model(torch.from_numpy(x_val)).argmax(1).numpy()))
    model.eval()
    with torch.no_grad():
        probs = F.softmax(model(torch.from_numpy(x_eval)), dim=1).numpy()
    return probs, curve


def features(encs, fold, rows, fit_rows):
    """Concatenated embeddings of `rows`, each encoder z-scored with statistics of `fit_rows`."""
    parts = []
    for enc in encs:
        idx, emb, _ = load(enc, fold)
        e = pd.DataFrame(emb, index=idx)
        mu, sd = e.loc[fit_rows].mean(), e.loc[fit_rows].std() + 1e-6
        parts.append(((e.loc[rows] - mu) / sd).to_numpy(dtype=np.float32, copy=True))
    return np.concatenate(parts, axis=1)


def rows_of(fold):
    test = man[man.fold == fold]
    rest = man[man.fold != fold]
    is_val = rest.speaker_id.isin(val_speakers(fold))
    return test, rest[~is_val], rest[is_val]


if SELECT:
    test, tr, val = rows_of(1)
    print(f"fold 1 selection: train {len(tr)}  val {len(val)} ({val.speaker_id.nunique()} spk); "
          f"no test numbers")
    for name, encs in HEADS.items():
        x_tr = features(encs, 1, tr.idx, tr.idx)
        x_val = features(encs, 1, val.idx, tr.idx)
        _, curve = fit(x_tr, tr.label.values, x_val, EPOCHS, x_val, val.label.values)
        print(f"{name:6s} " + " ".join(f"{e + 1}:{v:.3f}" for e, v in enumerate(curve)
                                       if (e + 1) % 5 == 0 or e < 3), flush=True)
    raise SystemExit

out = {k: [] for k in list(HEADS) + list(PROB_SYSTEMS)}
for fold in range(5):
    test, tr, val = rows_of(fold)
    fit_rows = tr if TRAIN_ON == "train" else val
    print(f"fold {fold}: fit on {TRAIN_ON} {len(fit_rows)} ({fit_rows.speaker_id.nunique()} spk), "
          f"test {len(test)}", flush=True)
    meta = test[["idx", "speaker_id", "emotion", "gender", "accent", "fold"]].copy()
    for name, encs in HEADS.items():
        x_fit = features(encs, fold, fit_rows.idx, fit_rows.idx)
        x_test = features(encs, fold, test.idx, fit_rows.idx)
        probs, _ = fit(x_fit, fit_rows.label.values, x_test, EPOCHS)
        out[name].append((meta, probs))
    head_probs = {}
    for e in {e for encs in PROB_SYSTEMS.values() for e in encs}:
        idx, _, probs = load(e, fold)
        head_probs[e] = pd.DataFrame(probs, index=idx).loc[test.idx].values
    for name, encs in PROB_SYSTEMS.items():
        out[name].append((meta, np.mean([head_probs[e] for e in encs], axis=0)))

for name, parts in out.items():
    frames = []
    for meta, probs in parts:
        d = meta.copy()
        d["pred"] = np.array(CLASSES)[probs.argmax(1)]
        for k, c in enumerate(CLASSES):
            d[f"p_{c}"] = probs[:, k]
        d["best_val_UA"] = np.nan
        frames.append(d)
    d = pd.concat(frames).reset_index(drop=True).sort_values("idx")
    fname = f"fusion_{TRAIN_ON}_{name.replace('-', '_')}{TAG}_preds.csv" if name in HEADS else \
        f"fusion_recomputed_{name.replace('-', '_')}{TAG}_preds.csv"
    d.to_csv(os.path.join(RESULTS, fname), index=False)
    per_fold = [ua(g.emotion.map(CLASSES.index).values, g.pred.map(CLASSES.index).values)
                for _, g in d.groupby("fold")]
    y, p = d.emotion.map(CLASSES.index).values, d.pred.map(CLASSES.index).values
    print(f"{name:7s} pooled UA {ua(y, p):.3f}  per fold " + " ".join(f"{v:.3f}" for v in per_fold))
