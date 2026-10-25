"""Extract emotion2vec+base utterance embeddings for every ViSEC wav file."""
import os
import time

import numpy as np
import pandas as pd
from funasr import AutoModel

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(CODE_DIR), "data")
MANIFEST = os.path.join(DATA_DIR, "manifest.csv")
OUT_NPZ = os.path.join(DATA_DIR, "embeddings", "emotion2vec_base.npz")

df = pd.read_csv(MANIFEST)
print(f"Loaded manifest: {len(df)} rows")

model = AutoModel(model="iic/emotion2vec_plus_base", disable_update=True)
print("Model loaded.")

embs = []
t0 = time.time()
for i, row in df.iterrows():
    res = model.generate(
        os.path.join(DATA_DIR, row["wav_path"]), granularity="utterance", extract_embedding=True
    )
    emb = res[0]["feats"]
    embs.append(emb)
    if (i + 1) % 200 == 0:
        elapsed = time.time() - t0
        rate = (i + 1) / elapsed
        eta = (len(df) - i - 1) / rate
        print(f"  {i + 1}/{len(df)}  ({rate:.1f} it/s, ETA {eta / 60:.1f} min)")

embs = np.stack(embs)
print("Embeddings shape:", embs.shape)

np.savez(
    OUT_NPZ,
    embeddings=embs,
    idx=df["idx"].to_numpy(),
    emotion=df["emotion"].to_numpy(),
    emotion_id=df["emotion_id"].to_numpy(),
    speaker_id=df["speaker_id"].to_numpy(),
    accent=df["accent"].to_numpy(),
    gender=df["gender"].to_numpy(),
)
print(f"Saved to {OUT_NPZ}")
