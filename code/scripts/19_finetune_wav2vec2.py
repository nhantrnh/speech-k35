"""Fine-tune a wav2vec 2.0 base model on ViSEC: does Vietnamese pre-training help? (ablation #6)

Same loop, folds and recipe as script 17 (finetune_common.py). Two backbones with the
same architecture (95M) and different pre-training language:
  vi  nguyenvulebinh/wav2vec2-base-vi  (13k h Vietnamese YouTube; baseline of the
      original ViSEC paper; CC-BY-NC-4.0)
  en  facebook/wav2vec2-base           (LibriSpeech 960 h, English)
The CNN feature encoder is frozen; all transformer layers and a mean-pool + linear
head are trained.

Env vars: BACKBONE vi | en (required); FOLDS, EPOCHS (default 6), BATCH (8), LR (2e-5), LIMIT
  SPLIT       speaker (default) | cross (THAI-SER, finetune_common.py; "_cross" in the output name)
  POOL        mean (default, the head above) | masked_mean | attn (paper proposal B0'/B2):
              the masked ones run every clip unpadded (see pooled_models.py)
  SAVE_FOLDS  directory: also save each fold's trainable weights there
  KEEP        best (default) | last (paper protocol: fixed epochs);  SEED (default 42)
              non-default values add _last / _seed<SEED> to the output name
Writes code/results/w2v2_<backbone>_finetune[_pool_<POOL>]_preds.csv.
GPU advised (~10-15 min per fold on T4 with POOL=mean).
"""
import os

import numpy as np
import torch
import torch.nn as nn
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from finetune_common import CLASSES, KEEP, RESULTS, SEED, Data, env_int, run_cv, run_tag
from pooled_models import POOLS, W2V2Pooled

MODELS = {"vi": "nguyenvulebinh/wav2vec2-base-vi", "en": "facebook/wav2vec2-base"}
BACKBONE = os.environ["BACKBONE"]
MODEL_ID = MODELS[BACKBONE]
FOLDS = [int(f) for f in os.environ.get("FOLDS", "0,1,2,3,4").split(",")]
EPOCHS, BATCH, LIMIT = env_int("EPOCHS", 6), env_int("BATCH", 8), env_int("LIMIT", 0)
LR, HEAD_LR = float(os.environ.get("LR", 2e-5)), 1e-3
POOL = os.environ.get("POOL", "mean")
assert POOL in POOLS
OUT_CSV = os.path.join(RESULTS, f"w2v2_{BACKBONE}_finetune{f'_pool_{POOL}' if POOL != 'mean' else ''}{run_tag()}_preds.csv")

torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Wav2Vec2Model.from_pretrained(MODEL_ID)
        self.encoder.freeze_feature_encoder()
        self.head = nn.Linear(self.encoder.config.hidden_size, len(CLASSES))

    def forward(self, x):
        return self.head(self.encoder(x).last_hidden_state.mean(dim=1))


def build():
    if POOL == "mean":
        model = Classifier().to(device)
        head = list(model.head.parameters())
    else:
        encoder = Wav2Vec2Model.from_pretrained(MODEL_ID)
        encoder.freeze_feature_encoder()
        model = W2V2Pooled(encoder, POOL, len(CLASSES)).to(device)
        head = list(model.pool.parameters()) + list(model.head.parameters())
    body = [p for p in model.encoder.parameters() if p.requires_grad]
    return model, body, head


def forward(model, batch):
    if POOL != "mean":
        return model(batch["x"], batch["len"])
    return model(batch["x"])


fe = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_ID)
data = Data(fe, limit=LIMIT)
print(f"device={device}  backbone={MODEL_ID}  normalize={fe.do_normalize}  folds={FOLDS}  "
      f"epochs={EPOCHS}  batch={BATCH}  lr={LR}  pool={POOL}  keep={KEEP}  seed={SEED}", flush=True)
run_cv(build, forward, data, FOLDS, OUT_CSV, rng, device, EPOCHS, BATCH, LR, HEAD_LR)
