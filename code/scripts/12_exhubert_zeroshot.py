"""Zero-shot ExHuBERT (Interspeech 2024) on ViSEC.

ExHuBERT outputs 6 cells: arousal (low/high) x valence (neg/neu/pos). Each
ViSEC emotion is scored as the sum of its matching cells (MAP4), so this is a
zero-shot cross-lingual test with no training on Vietnamese.

Env vars:
  N_PER_CLASS  utterances sampled per emotion (default 50; 0 = all 5,280)
"""
import os
import sys
import time

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForAudioClassification, Wav2Vec2FeatureExtractor

# ExHuBERT's remote code imports transformers.deepspeed, removed in transformers 5
try:
    import transformers.deepspeed  # noqa: F401
except ImportError:
    import transformers.integrations.deepspeed as _ds
    sys.modules["transformers.deepspeed"] = _ds

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(CODE_DIR), "data")
OUT_CSV = os.path.join(CODE_DIR, "results", "exhubert_zeroshot.csv")
N_PER_CLASS = int(os.environ.get("N_PER_CLASS", 50))
SEED = 42
MODEL = "amiriparian/ExHuBERT"
REVISION = "b158d45ed8578432468f3ab8d46cbe5974380812"  # pinned in the model card
SR = 16000
MIN_LEN = 3 * SR  # model card: pad to 3 s

HEADS = ["lowA_neg", "lowA_neu", "lowA_pos", "highA_neg", "highA_neu", "highA_pos"]
MAP4 = {"angry": [3], "happy": [2, 5], "sad": [0], "neutral": [1, 4]}

man = pd.read_csv(os.path.join(DATA_DIR, "manifest.csv"))
if N_PER_CLASS > 0:
    man = (man.groupby("emotion", group_keys=False)
              .apply(lambda g: g.sample(min(N_PER_CLASS, len(g)), random_state=SEED))
              .reset_index(drop=True))


def patch_attention(model):
    """Make ExHuBERT's remote code work with the refactored HubertAttention.

    Newer transformers read self.config._attn_implementation inside attention
    and return (out, weights); ExHuBERT builds attention without a config and
    unpacks three values. Older transformers return three values already.
    """
    from transformers.models.hubert.modeling_hubert import HubertAttention

    model.config._attn_implementation = "eager"  # same math as the original
    for m in model.modules():
        if isinstance(m, HubertAttention) and getattr(m, "config", 1) is None:
            m.config = model.config
            orig = m.forward

            def forward(*args, _orig=orig, **kwargs):
                out = _orig(*args, **kwargs)
                return (*out, None) if len(out) == 2 else out

            m.forward = forward
    return model


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
fe = Wav2Vec2FeatureExtractor.from_pretrained("facebook/hubert-base-ls960")
model = AutoModelForAudioClassification.from_pretrained(
    MODEL, trust_remote_code=True, revision=REVISION)
model = patch_attention(model).to(device).eval()
print(f"device={device}  utterances={len(man)}", flush=True)

rows = []
t0 = time.time()
for i, r in man.iterrows():
    wav, _ = librosa.load(os.path.join(DATA_DIR, r.wav_path), sr=SR)
    x = fe(wav, sampling_rate=SR, padding="max_length", max_length=MIN_LEN)["input_values"][0]
    x = torch.from_numpy(np.asarray(x, dtype=np.float32)).reshape(1, -1).to(device)
    with torch.no_grad():
        p = F.softmax(model(x).logits, dim=1)[0].cpu().numpy()
    s4 = {k: p[v].sum() for k, v in MAP4.items()}
    rows.append({**r.to_dict(), **dict(zip(HEADS, p)),
                 "pred6": HEADS[p.argmax()], "pred4": max(s4, key=s4.get)})
    if (i + 1) % 50 == 0:
        print(f"{i + 1}/{len(man)}  {time.time() - t0:.0f}s", flush=True)

res = pd.DataFrame(rows)
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
res.to_csv(OUT_CSV, index=False)
print(f"\nsaved {OUT_CSV}")
print(f"time per utterance: {(time.time() - t0) / len(res):.2f}s on {device}")

recall = res.groupby("emotion").apply(lambda g: (g.pred4 == g.emotion).mean())
print("\n4-class recall per emotion (zero-shot):")
print(recall.round(3).to_string())
print(f"UA = {recall.mean():.3f}   (chance 0.25; emotion2vec+base linear probe 0.489)")

res["true_highA"] = res.emotion.isin(["angry", "happy"])
res["pred_highA"] = res[HEADS[3:]].sum(axis=1) > 0.5
arousal = res.groupby("true_highA").apply(lambda g: (g.pred_highA == g.true_highA).mean())
print(f"arousal UA (angry/happy = high, sad/neutral = low): {arousal.mean():.3f}")

print("\ntrue emotion x ExHuBERT argmax:")
print(pd.crosstab(res.emotion, res.pred6).reindex(columns=HEADS, fill_value=0).to_string())
print("\ntrue emotion x mapped 4-class:")
print(pd.crosstab(res.emotion, res.pred4).to_string())
print("\nmean probability per cell:")
print(res.groupby("emotion")[HEADS].mean().round(2).to_string())
