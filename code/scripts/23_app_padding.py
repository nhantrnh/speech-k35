"""Should the app zero-pad clips shorter than the ExHuBERT window? (report 3b.6)

The app's fine-tuned ExHuBERT (code/models/exhubert_finetuned.pt) never saw speakers 2 and 15.
Every clip of theirs shorter than 3 s is scored twice through app.exhubert_probs: zero-padded
to 3 s (the app before 03/11) and as it is (the app now). One run, no bootstrap.
Run: python code/scripts/23_app_padding.py   (CPU, a few minutes; needs the .pt file)
Writes code/results/app_padding_spk2_15.csv (one row per clip).
"""
import os
import sys

import librosa
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score as ua

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(os.path.dirname(CODE), "data")
sys.path.insert(0, CODE)
import app  # noqa: E402

win = int(3.0 * app.SR)
man = pd.read_csv(os.path.join(DATA, "manifest.csv"))
clips = man[man.speaker_id.isin([2, 15]) & (man.duration < 3.0)]
rows = []
for r in clips.itertuples():
    wav, _ = librosa.load(os.path.join(DATA, r.wav_path), sr=app.SR, mono=True)
    padded = app.exhubert_probs([np.pad(wav, (0, win - len(wav)))])[0]
    unpadded = app.exhubert_probs([wav])[0]
    rows.append(dict(idx=r.idx, speaker_id=r.speaker_id, duration=r.duration, emotion=r.emotion,
                     pred_padded=app.EXHUBERT_CLASSES[padded.argmax()],
                     pred_unpadded=app.EXHUBERT_CLASSES[unpadded.argmax()]))

out = pd.DataFrame(rows)
out.to_csv(os.path.join(CODE, "results", "app_padding_spk2_15.csv"), index=False)
print(len(out), "clips", out.emotion.value_counts().to_dict())
for col in ("pred_padded", "pred_unpadded"):
    print(f"{col:14s} UA {ua(out.emotion, out[col]):.3f}  acc {(out.emotion == out[col]).mean():.3f}  "
          f"{out[col].value_counts().to_dict()}")
