"""Train the classifiers used by the web app on ViSEC and save them.

- angry_vs_other.joblib: app mode "Angry / không angry (v1)"
- four_class.joblib:     app mode "4 cảm xúc (v1)", the app's default
Both: last-layer emotion2vec embedding, StandardScaler + LogisticRegression(C=0.1, balanced).

Speakers 2 and 15 are held out so the demo clips in examples/ are unseen by the app models.
"""
import os

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(CODE_DIR), "data")
NPZ = os.path.join(DATA_DIR, "embeddings", "emotion2vec_base.npz")
OUT_DIR = os.path.join(CODE_DIR, "models")
os.makedirs(OUT_DIR, exist_ok=True)

data = np.load(NPZ, allow_pickle=True)
HOLDOUT_SPEAKERS = [2, 15]  # demo speakers: 2 = success case, 15 = failure case
keep = ~np.isin(data["speaker_id"], HOLDOUT_SPEAKERS)
X = data["embeddings"][keep]
y = data["emotion"].astype(str)[keep]
print(f"training on {keep.sum()} utterances (held out speakers {HOLDOUT_SPEAKERS})")

y_bin = np.where(y == "angry", "angry", "other")
binary = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=3000, C=0.1, class_weight="balanced")
).fit(X, y_bin)
joblib.dump(binary, os.path.join(OUT_DIR, "angry_vs_other.joblib"))
print("binary classes:", binary.classes_)

four = make_pipeline(
    StandardScaler(), LogisticRegression(max_iter=3000, C=0.1, class_weight="balanced")
).fit(X, y)
joblib.dump(four, os.path.join(OUT_DIR, "four_class.joblib"))
print("4-class classes:", four.classes_)
print("Saved to", OUT_DIR)
