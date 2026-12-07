"""Train wav2vec 2.0 base to complement a frozen partner, using the partner's out-of-fold predictions
(paper/METHOD_PLAN.md, 07/12/2026). Same loop, folds, crops and recipe as script 19 (B2:
POOL=masked_mean, unpadded, KEEP=last, EPOCHS=9); only the loss and the output change.

Partner: a merged out-of-fold prediction file in code/results (PARTNER, the file name), e.g. ExHuBERT
B1 of the same seed (method A->B) or wav2vec2 of another seed (control B->B). For every utterance the
file holds p_partner from the fold model that did not train on it; z_P = log p_partner (clipped at
1e-6). The file must cover every utterance of the manifest, with the same emotion and the same fold.

  MODE=resid   logits = z_B + ALPHA * z_P, trained with the usual class-weighted cross-entropy and
               used as such at test time (the partner term is part of the model's output; z_B alone
               is log p_out - ALPHA * z_P up to a constant, so it can be recovered offline)
  MODE=jtt     logits = z_B; each utterance's class-weighted cross-entropy is multiplied by
               w = (1 - p_P(y))**GAMMA / mean over all utterances of (1 - p_P(y))**GAMMA; the output
               is B alone, to be averaged with the partner offline
ALPHA=0 (resid) trains exactly as script 19 with the same settings (a check, not a system).

Env vars: BACKBONE vi | en (required), PARTNER (required), PTAG short partner tag for the output name
  (required, e.g. exh or vi_s1), MODE resid | jtt (required), ALPHA (default 1), GAMMA (default 1),
  EPOCHS (default 9), POOL (default masked_mean), FOLDS, BATCH, LR, LIMIT, SEED, KEEP, HOLDOUT, SCORE
  as in finetune_common.py.
Writes code/results/w2v2_<backbone>_<MODE>_<PTAG>_<a|g><value>_pool_<POOL><run_tag>_preds.csv.
GPU (T4: about the time of script 19, 9 epochs).
"""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from finetune_common import CLASSES, KEEP, RESULTS, SEED, Data, env_int, run_cv, run_tag
from pooled_models import POOLS, W2V2Pooled

MODELS = {"vi": "nguyenvulebinh/wav2vec2-base-vi", "en": "facebook/wav2vec2-base"}
BACKBONE, PARTNER, PTAG, MODE = (os.environ[k] for k in ("BACKBONE", "PARTNER", "PTAG", "MODE"))
assert MODE in ("resid", "jtt") and PTAG.replace("_", "").isalnum()
ALPHA, GAMMA = float(os.environ.get("ALPHA", 1)), float(os.environ.get("GAMMA", 1))
MODEL_ID = MODELS[BACKBONE]
FOLDS = [int(f) for f in os.environ.get("FOLDS", "0,1,2,3,4").split(",")]
EPOCHS, BATCH, LIMIT = env_int("EPOCHS", 9), env_int("BATCH", 8), env_int("LIMIT", 0)
LR, HEAD_LR = float(os.environ.get("LR", 2e-5)), 1e-3
POOL = os.environ.get("POOL", "masked_mean")
assert POOL in POOLS and POOL != "mean", "B2 recipe: unpadded masked pool"
os.environ["POOL"] = POOL  # stored in the run config by run_cv
knob = f"a{ALPHA:g}" if MODE == "resid" else f"g{GAMMA:g}"
OUT_CSV = os.path.join(RESULTS, f"w2v2_{BACKBONE}_{MODE}_{PTAG}_{knob}_pool_{POOL}{run_tag()}_preds.csv")
assert os.path.basename(PARTNER) != os.path.basename(OUT_CSV)

torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

fe = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_ID)
data = Data(fe, limit=LIMIT)

# partner table, indexed by manifest idx; checked against the manifest before any training
part = pd.read_csv(os.path.join(RESULTS, os.path.basename(PARTNER))).set_index("idx")
assert part.index.is_unique, "partner file has duplicate idx"
man = data.man.set_index("idx")
missing = man.index.difference(part.index)
assert not len(missing), f"partner file lacks {len(missing)} utterances (no out-of-fold prediction)"
p = part.loc[man.index]
assert (p.emotion == man.emotion).all(), "partner emotion differs from the manifest"
assert (p.fold == man.fold).all(), "partner fold differs from the manifest: not out-of-fold for this split"
P = np.clip(part[[f"p_{c}" for c in CLASSES]].to_numpy(np.float64), 1e-6, 1.0)
P /= P.sum(1, keepdims=True)
pos = {i: r for r, i in enumerate(part.index)}
zP_all = torch.tensor(np.log(P), dtype=torch.float32, device=device)
y_part = part.emotion.map(CLASSES.index).to_numpy()
w_all = (1.0 - P[np.arange(len(P)), y_part]) ** GAMMA
w_all = torch.tensor(w_all / w_all.mean(), dtype=torch.float32, device=device)


def rows_of(batch):
    return torch.tensor([pos[int(i)] for i in batch["idx"]], device=device)


def build():
    encoder = Wav2Vec2Model.from_pretrained(MODEL_ID)
    encoder.freeze_feature_encoder()
    model = W2V2Pooled(encoder, POOL, len(CLASSES)).to(device)
    head = list(model.pool.parameters()) + list(model.head.parameters())
    body = [q for q in model.encoder.parameters() if q.requires_grad]
    return model, body, head


def forward(model, batch):
    z = model(batch["x"], batch["len"])
    if MODE == "resid" and ALPHA != 0:
        z = z + ALPHA * zP_all[rows_of(batch)]
    return z


def loss_jtt(logits, y, batch, weight):
    ce = F.cross_entropy(logits, y, weight=weight, reduction="none")  # = weight[y] * nll
    w = w_all[rows_of(batch)]
    return (w * ce).sum() / weight[y].sum()  # = the default mean when every w is 1


cfg_extra = f"method={MODE} partner={os.path.basename(PARTNER)} " + (f"alpha={ALPHA:g}" if MODE == "resid"
                                                                      else f"gamma={GAMMA:g}")
print(f"device={device}  backbone={MODEL_ID}  mode={MODE}  partner={PARTNER}  alpha={ALPHA}  gamma={GAMMA}  "
      f"folds={FOLDS}  epochs={EPOCHS}  batch={BATCH}  lr={LR}  pool={POOL}  keep={KEEP}  seed={SEED}", flush=True)
run_cv(build, forward, data, FOLDS, OUT_CSV, rng, device, EPOCHS, BATCH, LR, HEAD_LR,
       loss_fn=loss_jtt if MODE == "jtt" else None, cfg_extra=cfg_extra)
