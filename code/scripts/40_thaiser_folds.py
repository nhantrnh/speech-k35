"""THAI-SER (paper/PLAN_C.md): select the utterances and fix the folds, from metadata only.

Protocol of the THAI-SER paper (arXiv 2507.09618, section 5): the 80 studio sessions (no Zoom),
label = majority_emo (listeners' majority), agreement >= 0.71, the four basic emotions.
Utterances are sorted by audio_id and numbered (idx); 41_thaiser_prepare.py writes the audio in
the same order.
Folds:
  fold        our protocol: 5-fold StratifiedGroupKFold by session (2 actors per session, each
              actor in one session), shuffle, random_state 42, stratified on the label
  paper_fold  the paper's 8 folds: block k = studios 80-10k-9 .. 80-10k; in a block, the first
              five studios are validation (paper_role "val"), the last five test ("test")
Reads only the metadata columns of the parquet files (no audio). Network, no GPU.
Run: python code/scripts/40_thaiser_folds.py   -> code/results/folds_thaiser.csv
"""
import os

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from sklearn.model_selection import StratifiedGroupKFold

REPO, REVISION = "airesearch/thai-ser", "382232b5d45cbca5da82efe841e66e2b213713ae"
LABELS = {"Neutral": "neutral", "Angry": "angry", "Happy": "happy", "Sad": "sad"}
MIN_AGREEMENT = 0.71
COLS = ["audio_id", "assigned_emo", "majority_emo", "agreement", "session_id", "room_type", "actor_id",
        "actor_gender", "turn_type"]
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "folds_thaiser.csv")

fs = HfFileSystem()
files = sorted(fs.glob(f"datasets/{REPO}@{REVISION}/data/*.parquet"))
assert len(files) == 29, files
meta = []
for f in files:
    with fs.open(f, "rb") as fh:
        meta.append(pq.ParquetFile(fh).read(columns=COLS).to_pandas())
meta = pd.concat(meta, ignore_index=True)
assert len(meta) == 27854 and meta.audio_id.is_unique

d = meta[(meta.room_type != "zoom") & (meta.agreement >= MIN_AGREEMENT) & meta.majority_emo.isin(LABELS)]
d = d.sort_values("audio_id").reset_index(drop=True)
d.insert(0, "idx", np.arange(len(d)))
d["emotion"] = d.majority_emo.map(LABELS)
d["speaker_id"] = d.actor_id.astype(int)
assert d.session_id.str.fullmatch(r"studio\d{3}").all()
assert (d.groupby("speaker_id").session_id.nunique() == 1).all(), "an actor appears in two sessions"

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
d["fold"] = -1
for k, (_, te) in enumerate(sgkf.split(d, d.emotion, groups=d.session_id)):
    d.loc[te, "fold"] = k
studio = d.session_id.str[-3:].astype(int)
d["paper_fold"] = (80 - studio) // 10
d["paper_role"] = np.where((studio - 1) % 10 < 5, "val", "test")

out = d[["idx", "audio_id", "session_id", "speaker_id", "actor_gender", "turn_type", "agreement",
         "assigned_emo", "emotion", "fold", "paper_fold", "paper_role"]]
out.to_csv(OUT, index=False)
print(f"{len(out)} utterances, {out.speaker_id.nunique()} actors, {out.session_id.nunique()} sessions")
print(out.emotion.value_counts().to_dict())
print(pd.crosstab(out.fold, out.emotion, margins=True))
print("sessions per fold", out.groupby("fold").session_id.nunique().to_dict())
print("paper folds: test studios", {k: sorted(set(g.session_id.str[-3:].astype(int)))[::4]
                                    for k, g in out[out.paper_role == "test"].groupby("paper_fold")})
