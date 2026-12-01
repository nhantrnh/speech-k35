"""Report 4.5, feature fusion (B4, B4-en): utterance embeddings from the frozen fold encoders of script 25.

For each fold k and encoder, rebuild the masked_mean model of script 17 or 19, load the
fold's trainable weights (<run>_fold{k}.pt, saved in fp16 by SAVE_FOLDS) and run every
utterance whole, exactly as at test time (finetune_common.Data.one). Saves the pooled vector
the classification head sees and the head's class probabilities:
  exhubert  B1, exhubert_finetune_pool_masked_mean_last   projector output, masked mean
  vi        B2, w2v2_vi_finetune_pool_masked_mean_last    last hidden state, unpadded mean
  en        w2v2_en_finetune_pool_masked_mean_last        as vi
Output: OUT_DIR/feat_<encoder>_fold<k>.npz with idx, emb (float16), probs (float32), for all
5,280 utterances (train, validation and test speakers of that fold).

Check first: the test fold runs before the other utterances, and its argmax must agree with
the step-3 predictions (code/results/<run>_preds.csv) on at least 99% of utterances. The
weights were stored in fp16 after the test pass, so the probabilities differ slightly; the
fusion analysis recomputes B3 from the probabilities saved here, so B3 and B4 share weights.

Env: RUN_SEED (default 42): which step-3/5 run to load (<run>_seed<s>_fold{k}.pt, output
feat_<encoder>_fold<k>_seed<s>.npz; seeds 1 and 2 exist for exhubert and vi only);
FOLDS (default 0,1,2,3,4); ENCODERS (default exhubert,vi,en); CKPT_DIR (default
/kaggle/input, searched recursively); OUT_DIR (default code/results/features); LIMIT (smoke
test: first N utterances only). GPU: roughly 15 min per fold on a T4.
"""
import glob
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from exhubert_common import load_exhubert
from finetune_common import CLASSES, RESULTS, Data, env_int
from pooled_models import ExHuBERTPooled, W2V2Pooled

RUNS = {
    "exhubert": "exhubert_finetune_pool_masked_mean_last",
    "vi": "w2v2_vi_finetune_pool_masked_mean_last",
    "en": "w2v2_en_finetune_pool_masked_mean_last",
}
W2V2 = {"vi": "nguyenvulebinh/wav2vec2-base-vi", "en": "facebook/wav2vec2-base"}
FOLDS = [int(f) for f in os.environ.get("FOLDS", "0,1,2,3,4").split(",")]
ENCODERS = os.environ.get("ENCODERS", "exhubert,vi,en").split(",")
CKPT_DIR = os.environ.get("CKPT_DIR", "/kaggle/input")
OUT_DIR = os.environ.get("OUT_DIR", os.path.join(RESULTS, "features"))
LIMIT = env_int("LIMIT", 0)
RUN_SEED = env_int("RUN_SEED", 42)
TAG = "" if RUN_SEED == 42 else f"_seed{RUN_SEED}"
RUNS = {k: v + TAG for k, v in RUNS.items()}
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build(enc):
    """Same modules as build() in script 17 (POOL=masked_mean) or 19; returns (model, fe)."""
    if enc == "exhubert":
        fe, base = load_exhubert("cpu")
        base.classifier = nn.Linear(base.config.classifier_proj_size, len(CLASSES))
        model = ExHuBERTPooled(base, "masked_mean", len(CLASSES))
    else:
        fe = Wav2Vec2FeatureExtractor.from_pretrained(W2V2[enc])
        model = W2V2Pooled(Wav2Vec2Model.from_pretrained(W2V2[enc]), "masked_mean", len(CLASSES))
    return model, fe


def load_fold(model, enc, fold):
    hits = glob.glob(os.path.join(CKPT_DIR, "**", f"{RUNS[enc]}_fold{fold}.pt"), recursive=True)
    assert len(hits) == 1, f"{enc} fold {fold}: expected one checkpoint, found {hits}"
    state = torch.load(hits[0], map_location="cpu")
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not unexpected, f"unexpected keys: {unexpected[:5]}"
    assert {"head.weight", "head.bias"} <= set(state), "checkpoint has no head"
    # tensors not in the checkpoint were frozen during fine-tuning and keep pretrained values
    print(f"  {os.path.basename(hits[0])}: {len(state)} tensors loaded, "
          f"{len(missing)} left at pretrained values", flush=True)
    return model.to(device).eval()


@torch.no_grad()
def embed(model, enc, batch):
    """Pooled vector and logits, the same computation as the model's forward."""
    x, lens = batch["x"], batch["len"]
    if enc == "exhubert":
        enc_mod = model.base.hubert
        am = (torch.arange(x.shape[1], device=x.device)[None, :] < lens[:, None]).long()
        h = enc_mod(x, attention_mask=am, return_dict=True).last_hidden_state
        mask = enc_mod._get_feature_vector_attention_mask(h.shape[1], am).bool()
        z = model.pool(model.base.projector(h), mask)
    else:
        h = model.encoder(x[:, :int(lens[0])]).last_hidden_state
        z = model.pool(h, torch.ones(h.shape[:2], dtype=torch.bool, device=h.device))
    return z, model.head(z)


def run(model, enc, data, rows):
    embs, probs = [], []
    for path, idx in zip(rows.wav_path, rows.idx):
        z, logits = embed(model, enc, data.one(path, idx, device))
        embs.append(z[0].float().cpu().numpy())
        probs.append(torch.softmax(logits.float(), dim=1)[0].cpu().numpy())
    return np.stack(embs), np.stack(probs)


os.makedirs(OUT_DIR, exist_ok=True)
print(f"device={device}  run_seed={RUN_SEED}  folds={FOLDS}  encoders={ENCODERS}  ckpt_dir={CKPT_DIR}  limit={LIMIT}",
      flush=True)
for enc in ENCODERS:
    ref = pd.read_csv(os.path.join(RESULTS, f"{RUNS[enc]}_preds.csv")).set_index("idx")
    model, fe = build(enc)
    data = Data(fe, limit=LIMIT)
    man = data.man
    for fold in FOLDS:
        t0 = time.time()
        print(f"\n=== {enc} fold {fold}", flush=True)
        model = load_fold(model, enc, fold)
        test, rest = man[man.fold == fold], man[man.fold != fold]
        e_test, p_test = run(model, enc, data, test)
        old = ref.loc[test.idx, [f"p_{c}" for c in CLASSES]].values
        agree = (p_test.argmax(1) == old.argmax(1)).mean()
        print(f"  test fold: {len(test)} utterances, argmax agreement with step 3 {agree:.4f}, "
              f"max |dp| {np.abs(p_test - old).max():.4f}  {time.time() - t0:.0f}s", flush=True)
        n_diff = int((p_test.argmax(1) != old.argmax(1)).sum())
        assert n_diff <= max(2, 0.01 * len(test)), f"{enc} fold {fold}: does not reproduce step 3"
        e_rest, p_rest = run(model, enc, data, rest)
        idx = np.concatenate([test.idx.values, rest.idx.values])
        order = np.argsort(idx)
        np.savez_compressed(os.path.join(OUT_DIR, f"feat_{enc}_fold{fold}{TAG}.npz"), idx=idx[order],
                            emb=np.concatenate([e_test, e_rest])[order].astype(np.float16),
                            probs=np.concatenate([p_test, p_rest])[order].astype(np.float32))
        print(f"  saved feat_{enc}_fold{fold}{TAG}.npz: {len(idx)} x {e_test.shape[1]}  "
              f"{time.time() - t0:.0f}s", flush=True)
    del model, data
    if device.type == "cuda":
        torch.cuda.empty_cache()
print("done", sorted(os.listdir(OUT_DIR)))
