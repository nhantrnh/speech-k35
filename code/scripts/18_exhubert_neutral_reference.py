"""Does zero-shot ExHuBERT hear neutral *read* Vietnamese as aroused? (task E1)

Zero-shot ExHuBERT puts 61% of ViSEC utterances in the high-arousal-negative
cell. If that is a property of Vietnamese speech (tones) rather than of ViSEC's
emotional clips, neutral read Vietnamese should show the same shift. Sets:
  vivos     VIVOS test (Vietnamese read speech, 19 speakers, CC-BY-NC-SA-4.0)
  fleurs_*  FLEURS dev, the same sentences read in Vietnamese, English (the
            model's dominant training language) and Mandarin (tonal, and in
            ExHuBERT's training data); CC-BY-4.0
FLEURS clips are ~10 s while ViSEC clips are ~2 s, so every clip is scored
twice: whole utterance (padded to 3 s, as script 12) and a centred 3 s crop.

Env vars: N_PER_SET (default 400 per FLEURS language; VIVOS test is used whole)
Writes code/results/exhubert_neutral_reference.csv. Needs internet; GPU advised.
"""
import csv
import io
import os
import tarfile
import time

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

from exhubert_common import HEADS, SR, load_exhubert

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(CODE_DIR), "data", "neutral_ref")
OUT_CSV = os.path.join(CODE_DIR, "results", "exhubert_neutral_reference.csv")
N_PER_SET = int(os.environ.get("N_PER_SET", 400))
SEED = 42
CROP = 3 * SR
FLEURS = {"fleurs_vi": "vi_vn", "fleurs_en": "en_us", "fleurs_cmn": "cmn_hans_cn"}


def fleurs_clips():
    """Recordings of the sentences present in all three languages (several readers per sentence)."""
    meta = {}
    for name, lang in FLEURS.items():
        tsv = hf_hub_download("google/fleurs", f"data/{lang}/dev.tsv", repo_type="dataset")
        meta[name] = pd.read_csv(tsv, sep="\t", header=None, quoting=csv.QUOTE_NONE,
                                 usecols=[0, 1], names=["sid", "file"])
    common = set.intersection(*(set(m.sid) for m in meta.values()))
    print(f"FLEURS dev: {len(common)} sentences in all 3 languages", flush=True)
    for name, lang in FLEURS.items():
        df = meta[name][meta[name].sid.isin(common)]
        df = df.sample(n=min(N_PER_SET, len(df)), random_state=SEED)
        want = dict(zip(df.file, df.sid))
        tgz = hf_hub_download("google/fleurs", f"data/{lang}/audio/dev.tar.gz", repo_type="dataset")
        with tarfile.open(tgz) as tf:
            for m in tf:
                base = os.path.basename(m.name)
                if base in want:
                    wav, _ = librosa.load(io.BytesIO(tf.extractfile(m).read()), sr=SR)
                    yield name, f"{want[base]}/{base}", wav


def vivos_clips():
    tgz = hf_hub_download("AILAB-VNUHCM/vivos", "data/vivos.tar.gz", repo_type="dataset")
    with tarfile.open(tgz) as tf:
        for m in tf:
            if "/test/waves/" in m.name and m.name.endswith(".wav"):
                wav, _ = librosa.load(io.BytesIO(tf.extractfile(m).read()), sr=SR)
                yield "vivos", os.path.basename(m.name), wav


def score(fe, model, device, wav):
    x = fe(wav, sampling_rate=SR, padding="max_length", max_length=CROP)["input_values"][0]
    x = torch.from_numpy(np.asarray(x, dtype=np.float32)).reshape(1, -1).to(device)
    with torch.no_grad():
        return F.softmax(model(x).logits, dim=1)[0].cpu().numpy()


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
fe, model = load_exhubert(device)
rows, t0 = [], time.time()
for src in (vivos_clips(), fleurs_clips()):
    for name, clip, wav in src:
        if len(wav) < SR // 2:
            continue
        s = max(0, (len(wav) - CROP) // 2)
        for cond, w in (("full", wav), ("crop3s", wav[s:s + CROP])):
            p = score(fe, model, device, w)
            rows.append({"set": name, "clip": clip, "cond": cond, "duration": len(wav) / SR,
                         **dict(zip(HEADS, p)), "pred6": HEADS[p.argmax()]})
        if len(rows) % 200 == 0:
            print(f"{len(rows) // 2} clips  {time.time() - t0:.0f}s", flush=True)

res = pd.DataFrame(rows)
os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
res.to_csv(OUT_CSV, index=False)
res["P_highA"] = res[HEADS[3:]].sum(axis=1)
summary = res.groupby(["set", "cond"]).agg(
    n=("clip", "size"), dur=("duration", "median"),
    pct_highA_neg=("pred6", lambda s: (s == "highA_neg").mean()),
    pct_highA=("P_highA", lambda s: (s > 0.5).mean()),
    mean_P_highA=("P_highA", "mean"))
print(f"\nsaved {OUT_CSV}  ({time.time() - t0:.0f}s)\n")
print(summary.round(3).to_string())
