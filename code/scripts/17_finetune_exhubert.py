"""Fine-tune ExHuBERT on ViSEC (4 classes), the transfer recipe of the paper.

The 24 original HuBERT layers stay frozen (model.freeze_og_encoder()); the 24
extension layers, the projector and a new 4-class head are trained. Folds come
from code/results/folds_visec.csv (script 16) so they match every other
experiment. Inside each training fold, 15% of the speakers are held out to pick
the best epoch; the test fold is only used once, at the end.

SPLIT=utt switches to the utterance-level folds (fold_utt), the kind of split
published ViSEC results use; validation is then 10% of the training utterances.

Env vars:
  FOLDS   comma-separated folds to run (default 0,1,2,3,4)
  EPOCHS  default 4;  BATCH default 8;  LR (extension layers) default 2e-5
  LIMIT   use only the first N utterances (smoke test)
  SPLIT   speaker (default) or utt
Writes code/results/exhubert_finetune_preds.csv (exhubert_finetune_utt_preds.csv
for SPLIT=utt), one row per test utterance, after every fold. Needs a GPU (T4: roughly 10-20 min per fold).
"""
import os
import time

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from transformers import Wav2Vec2FeatureExtractor

from exhubert_common import SR, load_exhubert

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(CODE_DIR), "data")
FOLDS_CSV = os.path.join(CODE_DIR, "results", "folds_visec.csv")
SPLIT = os.environ.get("SPLIT", "speaker")
assert SPLIT in ("speaker", "utt"), SPLIT
OUT_CSV = os.path.join(CODE_DIR, "results",
                       "exhubert_finetune_preds.csv" if SPLIT == "speaker"
                       else "exhubert_finetune_utt_preds.csv")
FOLDS = [int(f) for f in os.environ.get("FOLDS", "0,1,2,3,4").split(",")]
EPOCHS = int(os.environ.get("EPOCHS", 4))
BATCH = int(os.environ.get("BATCH", 8))
LR = float(os.environ.get("LR", 2e-5))
HEAD_LR = 1e-3
LIMIT = int(os.environ.get("LIMIT", 0))
SEED = 42
CROP = 3 * SR
CLASSES = ["angry", "happy", "neutral", "sad"]

torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# fp16 overflows inside ExHuBERT (hidden states reach ~1e3 and grow through the
# skip connections), giving NaN loss from the first epoch; train in fp32.
use_amp = os.environ.get("AMP", "0") == "1" and device.type == "cuda"

man = pd.read_csv(os.path.join(DATA_DIR, "manifest.csv"))
folds = pd.read_csv(FOLDS_CSV)
assert (folds.idx.values == man.idx.values).all(), "folds file does not match manifest"
man["fold"] = (folds.fold if SPLIT == "speaker" else folds.fold_utt).values
if LIMIT:
    man = man.head(LIMIT)
man["label"] = man.emotion.map(CLASSES.index)

fe = Wav2Vec2FeatureExtractor.from_pretrained("facebook/hubert-base-ls960")
print(f"device={device}  split={SPLIT}  folds={FOLDS}  epochs={EPOCHS}  batch={BATCH}  lr={LR}", flush=True)

wav_cache = {}


def load_wav(path):
    if path not in wav_cache:
        wav, _ = librosa.load(os.path.join(DATA_DIR, path), sr=SR)
        wav_cache[path] = fe(wav, sampling_rate=SR)["input_values"][0].astype(np.float32)
    return wav_cache[path]


def train_batch(rows):
    """Random 3 s crop (zero-pad shorter clips), as the model card expects."""
    out = np.zeros((len(rows), CROP), dtype=np.float32)
    for j, p in enumerate(rows.wav_path):
        w = load_wav(p)
        if len(w) > CROP:
            s = rng.integers(0, len(w) - CROP + 1)
            w = w[s:s + CROP]
        out[j, :len(w)] = w
    return torch.from_numpy(out)


def predict(model, rows):
    """Whole utterance, padded to at least 3 s, one at a time."""
    model.eval()
    probs = []
    with torch.no_grad():
        for p in rows.wav_path:
            w = load_wav(p)
            if len(w) < CROP:
                w = np.pad(w, (0, CROP - len(w)))
            x = torch.from_numpy(w).reshape(1, -1).to(device)
            with torch.autocast(device.type, enabled=use_amp):
                probs.append(F.softmax(model(x).logits.float(), dim=1)[0].cpu().numpy())
    return np.stack(probs)


def build_model():
    _, model = load_exhubert("cpu")
    model.classifier = nn.Linear(model.config.classifier_proj_size, len(CLASSES))
    model.freeze_og_encoder()
    model.freeze_feature_encoder()
    return model.to(device)


all_preds = []
if os.path.exists(OUT_CSV) and not LIMIT:
    all_preds.append(pd.read_csv(OUT_CSV))
    FOLDS = [f for f in FOLDS if f not in set(all_preds[0].fold)]
    print(f"resuming, folds left: {FOLDS}")

for fold in FOLDS:
    t0 = time.time()
    test = man[man.fold == fold]
    train_all = man[man.fold != fold]
    if SPLIT == "speaker":
        spk = train_all.speaker_id.unique()
        val_spk = set(rng.choice(spk, size=max(1, int(0.15 * len(spk))), replace=False))
        is_val = train_all.speaker_id.isin(val_spk)
    else:
        is_val = train_all.index.isin(train_all.groupby("label").sample(frac=0.1, random_state=SEED).index)
    val = train_all[is_val]
    train = train_all[~is_val]
    print(f"\n=== fold {fold}: train {len(train)}  val {len(val)} ({val.speaker_id.nunique()} spk)  "
          f"test {len(test)}", flush=True)

    model = build_model()
    head = list(model.projector.parameters()) + list(model.classifier.parameters())
    head_ids = {id(p) for p in head}
    body = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    opt = torch.optim.AdamW([{"params": body, "lr": LR}, {"params": head, "lr": HEAD_LR}],
                            weight_decay=0.01)
    steps = EPOCHS * int(np.ceil(len(train) / BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[LR, HEAD_LR], total_steps=steps,
                                                pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=use_amp)
    counts = np.bincount(train.label, minlength=len(CLASSES))
    weight = torch.tensor(len(train) / (len(CLASSES) * np.maximum(counts, 1)),
                          dtype=torch.float32, device=device)

    best_ua, best_state = -1.0, None
    for epoch in range(EPOCHS):
        model.train()
        order = rng.permutation(len(train))
        losses = []
        for b in range(0, len(order), BATCH):
            rows = train.iloc[order[b:b + BATCH]]
            x = train_batch(rows).to(device)
            yb = torch.tensor(rows.label.values, device=device)
            with torch.autocast(device.type, enabled=use_amp):
                loss = F.cross_entropy(model(x).logits.float(), yb, weight=weight)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss at fold {fold} epoch {epoch + 1} step {b // BATCH}")
            losses.append(loss.item())
        val_ua = balanced_accuracy_score(val.label, predict(model, val).argmax(axis=1))
        print(f"fold {fold} epoch {epoch + 1}: loss {np.mean(losses):.3f}  val UA {val_ua:.3f}  "
              f"{time.time() - t0:.0f}s", flush=True)
        if val_ua > best_ua:
            best_ua = val_ua
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                          if v.dtype.is_floating_point}

    model.load_state_dict(best_state, strict=False)
    probs = predict(model, test)
    pred = probs.argmax(axis=1)
    ua = balanced_accuracy_score(test.label, pred)
    print(f"fold {fold} TEST UA {ua:.3f}  (best val UA {best_ua:.3f})  {time.time() - t0:.0f}s",
          flush=True)
    out = test[["idx", "speaker_id", "emotion", "gender", "accent", "fold"]].copy()
    out["pred"] = [CLASSES[k] for k in pred]
    for k, c in enumerate(CLASSES):
        out[f"p_{c}"] = probs[:, k]
    out["best_val_UA"] = best_ua
    all_preds.append(out)
    if not LIMIT:
        os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
        pd.concat(all_preds).to_csv(OUT_CSV, index=False)
    del model, opt, best_state
    if device.type == "cuda":
        torch.cuda.empty_cache()

res = pd.concat(all_preds)
per_fold = res.groupby("fold").apply(lambda g: balanced_accuracy_score(g.emotion, g.pred),
                                     include_groups=False)
print("\nTEST UA per fold:", per_fold.round(3).to_dict())
print(f"UA {per_fold.mean():.3f} ± {per_fold.std(ddof=1) if len(per_fold) > 1 else 0:.3f}")
