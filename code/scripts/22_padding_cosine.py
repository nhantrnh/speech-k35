"""How much zero-padding changes the pooled representation of a short clip (report 4.3).

3 random ViSEC clips of 1.0-1.5 s, pretrained (not fine-tuned) ExHuBERT and wav2vec2-base-vi.
Each clip is encoded unpadded and zero-padded to 3 s; the cosine between the mean-pooled
vectors is reported for: mean over all frames (what scripts 17/19 do), mean over the real
frames only, and attention mask + mean over the real frames.
Run: python code/scripts/22_padding_cosine.py   (CPU, ~1-2 min; downloads both models once)
Writes code/results/padding_cosine.csv.
"""
import os

import librosa
import pandas as pd
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

from exhubert_common import load_exhubert

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(os.path.dirname(CODE), "data")
SR, FULL = 16000, 48000
torch.set_num_threads(4)

man = pd.read_csv(os.path.join(DATA, "manifest.csv"))
clips = man[(man.duration > 1.0) & (man.duration < 1.5)].sample(3, random_state=0)
fe_ex, ex = load_exhubert("cpu")
fe_vi = Wav2Vec2FeatureExtractor.from_pretrained("nguyenvulebinh/wav2vec2-base-vi")
vi = Wav2Vec2Model.from_pretrained("nguyenvulebinh/wav2vec2-base-vi").eval()
encoders = [("ExHuBERT", fe_ex, ex.hubert), ("w2v2-vi", fe_vi, vi)]


def cos(u, v):
    return torch.nn.functional.cosine_similarity(u, v, dim=-1).item()


rows = []
for r in clips.itertuples():
    w, _ = librosa.load(os.path.join(DATA, r.wav_path), sr=SR)
    for name, fe, enc in encoders:
        x = torch.tensor(fe(w, sampling_rate=SR)["input_values"][0]).unsqueeze(0)
        xp = torch.zeros(1, FULL)
        xp[:, : x.shape[1]] = x
        m = torch.zeros(1, FULL, dtype=torch.long)
        m[:, : x.shape[1]] = 1
        T = int(enc._get_feat_extract_output_lengths(torch.tensor(x.shape[1])))  # real frames
        with torch.no_grad():
            a = enc(x).last_hidden_state
            b = enc(xp).last_hidden_state
            c = enc(xp, attention_mask=m).last_hidden_state
        rows.append(dict(idx=r.idx, duration=round(r.duration, 2), encoder=name,
                         pad_mean_all=cos(b.mean(1), a.mean(1)),
                         pad_mean_real=cos(b[:, :T].mean(1), a.mean(1)),
                         pad_mask_mean_real=cos(c[:, :T].mean(1), a.mean(1))))

out = pd.DataFrame(rows)
out.to_csv(os.path.join(CODE, "results", "padding_cosine.csv"), index=False)
print(out.round(3).to_string(index=False))
