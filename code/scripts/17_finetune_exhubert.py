"""Fine-tune ExHuBERT on ViSEC (4 classes), the transfer recipe of the paper.

The 24 original HuBERT layers stay frozen (model.freeze_og_encoder()); the 24
extension layers, the projector and a new 4-class head are trained. The loop
(folds, validation speakers, crops, loss) lives in finetune_common.py.

Optional pitch branch (ablation #1, after PCM, Interspeech 2025): a Praat F0
contour is embedded and used as the query of a cross-attention over ExHuBERT's
last hidden states; the attended vector is concatenated with the usual pooled
projection before the 4-class head.
  PITCH       none (default) | linear (whole contour -> one query, as PCM-le)
              | cnn (1-D conv -> one query per 20 ms, as PCM-cnn)
  PITCH_NORM  utt (z-score within the utterance, as PCM) | spk (octaves from the
              speaker's median F0)

Pooling (paper proposal B0/B1, see pooled_models.py):
  POOL        mean (default, the recipe above) | masked_mean | attn
              (masked ones pass an attention mask and ignore the zero-padding)

Env vars:
  FOLDS   comma-separated folds (default 0,1,2,3,4);  SPLIT speaker (default) | utt
          | cross (THAI-SER: no shared session or content, see finetune_common.py; "_cross" in the name)
  SAVE_FOLDS  directory: also save each fold's trainable weights there
  EPOCHS  default 4;  BATCH default 8;  LR (extension layers) default 2e-5
  KEEP    best (default: epoch with the best validation UA) | last (paper protocol: fixed epochs)
  SEED    default 42; KEEP=last and SEED != 42 add _last / _seed<SEED> to the output name
  LIMIT   use only the first N utterances (smoke test)
  FINAL=1 train on all speakers except 2 and 15 (the demo examples) and save the
          trainable weights to SAVE (default code/models/exhubert_finetuned.pt)
Writes code/results/exhubert_finetune[_utt][_pitch_<mode>_<norm>|_pool_<POOL>]_preds.csv.
Needs a GPU (T4: roughly 40-60 min per fold).
"""
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Wav2Vec2FeatureExtractor

from exhubert_common import load_exhubert
from finetune_common import CLASSES, CODE_DIR, KEEP, RESULTS, SEED, Data, env_int, run_cv, run_tag, train_final
from pooled_models import POOLS, ExHuBERTPooled

FOLDS = [int(f) for f in os.environ.get("FOLDS", "0,1,2,3,4").split(",")]
EPOCHS, BATCH, LIMIT = env_int("EPOCHS", 4), env_int("BATCH", 8), env_int("LIMIT", 0)
LR, HEAD_LR = float(os.environ.get("LR", 2e-5)), 1e-3
SPLIT = os.environ.get("SPLIT", "speaker")
PITCH = os.environ.get("PITCH", "none")
PITCH_NORM = os.environ.get("PITCH_NORM", "utt")
POOL = os.environ.get("POOL", "mean")
assert SPLIT in ("speaker", "utt", "cross") and PITCH in ("none", "linear", "cnn") and PITCH_NORM in ("utt", "spk")
assert POOL in POOLS and (POOL == "mean" or PITCH == "none"), "POOL and PITCH do not combine"
tag = f"_pitch_{PITCH}_{PITCH_NORM}" if PITCH != "none" else (f"_pool_{POOL}" if POOL != "mean" else "")
OUT_CSV = os.path.join(RESULTS, f"exhubert_finetune{'_utt' if SPLIT == 'utt' else ''}{tag}{run_tag()}_preds.csv")
SAVE = os.environ.get("SAVE", os.path.join(CODE_DIR, "models", "exhubert_finetuned.pt"))
CONTOUR = 300  # linear variant: contour resampled to 300 points (3 s at 10 ms)

torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PitchFusion(nn.Module):
    """ExHuBERT + pitch-query cross-attention (PCM-style)."""

    def __init__(self, base, mode):
        super().__init__()
        d, p = base.config.hidden_size, base.config.classifier_proj_size
        self.base, self.mode = base, mode
        if mode == "linear":
            self.embed = nn.Sequential(nn.Linear(2 * CONTOUR, d), nn.Linear(d, d))
        else:
            self.embed = nn.Sequential(nn.Conv1d(2, 128, 5, padding=2), nn.ReLU(),
                                       nn.Conv1d(128, d, 5, stride=2, padding=2))
            self.query = nn.Linear(d, d)
        self.attn = nn.MultiheadAttention(d, 8, batch_first=True)
        self.zproj = nn.Linear(d, p)
        self.head = nn.Linear(2 * p, len(CLASSES))

    def forward(self, x, f0):
        h = self.base.hubert(x, return_dict=True).last_hidden_state
        pooled = self.base.projector(h).mean(dim=1)
        f = f0.transpose(1, 2)  # (B, 2, frames)
        if self.mode == "linear":
            q = self.embed(F.interpolate(f, size=CONTOUR, mode="linear").flatten(1)).unsqueeze(1)
        else:
            q = self.query(self.embed(f).transpose(1, 2))
        z, _ = self.attn(q, h, h)
        return self.head(torch.cat([pooled, self.zproj(z.mean(dim=1))], dim=1))


def build():
    _, base = load_exhubert("cpu")
    base.classifier = nn.Linear(base.config.classifier_proj_size, len(CLASSES))
    base.freeze_og_encoder()
    base.freeze_feature_encoder()
    if POOL != "mean":
        base.classifier.requires_grad_(False)  # replaced by model.head
        model = ExHuBERTPooled(base, POOL, len(CLASSES)).to(device)
        head_mods = [base.projector, model.pool, model.head]
    else:
        model = base if PITCH == "none" else PitchFusion(base, PITCH)
        model = model.to(device)
        head_mods = [base.projector, base.classifier] if PITCH == "none" else \
            [base.projector] + [m for n, m in model.named_children() if n != "base"]
    head = [p for m in head_mods for p in m.parameters()]
    ids = {id(p) for p in head}
    body = [p for p in model.parameters() if p.requires_grad and id(p) not in ids]
    return model, body, head


def forward(model, batch):
    if POOL != "mean":
        return model(batch["x"], batch["len"])
    if PITCH == "none":
        return model(batch["x"]).logits
    return model(batch["x"], batch["f0"])


fe = Wav2Vec2FeatureExtractor.from_pretrained("facebook/hubert-base-ls960")
data = Data(fe, split=SPLIT, limit=LIMIT, pitch_norm=None if PITCH == "none" else PITCH_NORM)
print(f"device={device}  split={SPLIT}  pitch={PITCH}/{PITCH_NORM}  pool={POOL}  folds={FOLDS}  "
      f"epochs={EPOCHS}  batch={BATCH}  lr={LR}  keep={KEEP}  seed={SEED}  final={os.environ.get('FINAL', '0')}",
      flush=True)
if os.environ.get("FINAL") == "1":
    train_final(build, forward, data, rng, device, EPOCHS, BATCH, LR, HEAD_LR, SAVE)
else:
    run_cv(build, forward, data, FOLDS, OUT_CSV, rng, device, EPOCHS, BATCH, LR, HEAD_LR)
