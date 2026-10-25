"""Extract mean-pooled outputs of every transformer block of emotion2vec+base (ablation A3).

Forward hooks capture each block's output in a single forward pass per file.
Saves an array of shape (N, n_layers + 1, dim): blocks 1..L, then the final
normalized output (the same feature used by 02_extract_embeddings.py).
"""
import os
import time

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
from funasr import AutoModel

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(CODE_DIR), "data")
MANIFEST = os.path.join(DATA_DIR, "manifest.csv")
OUT_NPZ = os.path.join(DATA_DIR, "embeddings", "emotion2vec_base_layers.npz")

df = pd.read_csv(MANIFEST)
LIMIT = int(os.environ.get("LIMIT", 0))
if LIMIT:
    df = df.head(LIMIT)
    OUT_NPZ = OUT_NPZ.replace(".npz", "_test.npz")
auto = AutoModel(model="iic/emotion2vec_plus_base", disable_update=True)
m = auto.model
m.eval()
n_extra = m.modality_encoders["AUDIO"].modality_cfg.num_extra_tokens
print(f"blocks={len(m.blocks)} extra_tokens={n_extra} normalize={m.cfg.normalize}")

captured = []


def hook(_module, _inp, out):
    x = out[0] if isinstance(out, tuple) else out
    captured.append(x[:, n_extra:].mean(dim=1).squeeze(0).cpu().numpy())


for blk in m.blocks:
    blk.register_forward_hook(hook)

feats = []
t0 = time.time()
with torch.no_grad():
    for i, row in df.iterrows():
        wav, sr = sf.read(os.path.join(DATA_DIR, row["wav_path"]), dtype="float32")
        assert sr == 16000
        src = torch.from_numpy(wav).view(1, -1)
        if m.cfg.normalize:
            src = F.layer_norm(src, src.shape)
        captured.clear()
        out = m.extract_features(src, padding_mask=None)
        final = out["x"].mean(dim=1).squeeze(0).cpu().numpy()
        feats.append(np.stack(captured + [final]))
        if (i + 1) % 500 == 0:
            rate = (i + 1) / (time.time() - t0)
            print(f"  {i + 1}/{len(df)}  ({rate:.1f} it/s, ETA {(len(df) - i - 1) / rate / 60:.1f} min)", flush=True)

feats = np.stack(feats).astype(np.float32)
print("shape:", feats.shape)
np.savez(
    OUT_NPZ,
    layers=feats,
    emotion=df["emotion"].to_numpy(),
    speaker_id=df["speaker_id"].to_numpy(),
    gender=df["gender"].to_numpy(),
    accent=df["accent"].to_numpy(),
)
print("Saved", OUT_NPZ)
