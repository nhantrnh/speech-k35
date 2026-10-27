"""Extract mean-pooled ExHuBERT hidden states for every ViSEC utterance.

ExHuBERT has 48 encoder layers: original HuBERT layers (even index) interleaved
with the zero-initialised extension layers (odd index), with a skip connection
added after each pair. We keep the state after every pair:
  layers[:, 0]      embedding (input to the encoder)
  layers[:, k]      after k pairs (k original + k extension layers), k = 1..23
  layers[:, 24]     final output after the encoder layer norm
plus `proj`, the 256-d mean-pooled projector output that the 6-class head uses.

Audio is not padded (padding would add silence to the mean pool).
Run on a GPU (Kaggle T4: about 10 minutes); the output is about 270 MB.
"""
import os
import time

import librosa
import numpy as np
import pandas as pd
import torch

from exhubert_common import SR, load_exhubert

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(CODE_DIR), "data")
OUT_NPZ = os.path.join(DATA_DIR, "embeddings", "exhubert_layers.npz")
LIMIT = int(os.environ.get("LIMIT", 0))

man = pd.read_csv(os.path.join(DATA_DIR, "manifest.csv"))
if LIMIT:
    man = man.head(LIMIT)
    OUT_NPZ = OUT_NPZ.replace(".npz", "_test.npz")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
fe, model = load_exhubert(device)
KEEP = list(range(0, 48, 2)) + [48]  # indices into hidden_states (49 entries)
print(f"device={device}  utterances={len(man)}", flush=True)

layers = np.zeros((len(man), len(KEEP), model.config.hidden_size), dtype=np.float16)
proj = np.zeros((len(man), model.config.classifier_proj_size), dtype=np.float32)
t0 = time.time()
for i, r in enumerate(man.itertuples()):
    wav, _ = librosa.load(os.path.join(DATA_DIR, r.wav_path), sr=SR)
    x = fe(wav, sampling_rate=SR)["input_values"][0]
    x = torch.from_numpy(np.asarray(x, dtype=np.float32)).reshape(1, -1).to(device)
    with torch.no_grad():
        hs = model.hubert(x, output_hidden_states=True, return_dict=True).hidden_states
        layers[i] = torch.stack([hs[k][0].mean(dim=0) for k in KEEP]).cpu().numpy()
        proj[i] = model.projector(hs[48][0]).mean(dim=0).cpu().numpy()
    if (i + 1) % 250 == 0:
        print(f"{i + 1}/{len(man)}  {time.time() - t0:.0f}s", flush=True)

if not np.isfinite(layers).all():
    print("WARNING: float16 overflow in hidden states; store float32 instead")
os.makedirs(os.path.dirname(OUT_NPZ), exist_ok=True)
np.savez(OUT_NPZ, layers=layers, proj=proj, idx=man.idx.to_numpy(),
         speaker_id=man.speaker_id.to_numpy(), emotion=man.emotion.to_numpy(),
         gender=man.gender.to_numpy(), accent=man.accent.to_numpy())
print(f"saved {OUT_NPZ}  layers {layers.shape}  proj {proj.shape}  "
      f"{(time.time() - t0) / len(man):.2f}s/utt")
