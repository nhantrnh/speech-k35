"""Train a linear-probe classifier on emotion2vec+base embeddings for ViSEC.

Split is done by speaker_id (GroupShuffleSplit) so the same speaker never
appears in both train and test — otherwise accuracy would be inflated by
the classifier just recognizing voices instead of emotions.
"""
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(CODE_DIR), "data")
NPZ = os.path.join(DATA_DIR, "embeddings", "emotion2vec_base.npz")

data = np.load(NPZ, allow_pickle=True)
X = data["embeddings"]
y = data["emotion"]
groups = data["speaker_id"]

print("X shape:", X.shape)
print("Classes:", sorted(set(y.tolist())))
print("N speakers:", len(set(groups.tolist())))

# Speaker-independent split: 80% speakers train, 20% speakers test
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(gss.split(X, y, groups))

X_train, X_test = X[train_idx], X[test_idx]
y_train, y_test = y[train_idx], y[test_idx]

print(f"\nTrain: {len(train_idx)} samples, {len(set(groups[train_idx].tolist()))} speakers")
print(f"Test:  {len(test_idx)} samples, {len(set(groups[test_idx].tolist()))} speakers")
overlap = set(groups[train_idx].tolist()) & set(groups[test_idx].tolist())
print(f"Speaker overlap between train/test: {len(overlap)} (must be 0)")

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

clf = LogisticRegression(max_iter=2000, C=1.0)
clf.fit(X_train_s, y_train)

y_pred = clf.predict(X_test_s)

acc = accuracy_score(y_test, y_pred)
f1_macro = f1_score(y_test, y_pred, average="macro")
f1_weighted = f1_score(y_test, y_pred, average="weighted")

print("\n=== RESULTS (speaker-independent test split) ===")
print(f"Accuracy:      {acc:.4f}")
print(f"F1 (macro):    {f1_macro:.4f}")
print(f"F1 (weighted): {f1_weighted:.4f}")
print()
print("Classification report:")
print(classification_report(y_test, y_pred, digits=3))
print("Confusion matrix (rows=true, cols=pred), labels order:")
labels = sorted(set(y.tolist()))
print(labels)
print(confusion_matrix(y_test, y_pred, labels=labels))

# Also report chance-level baseline for comparison
most_common = pd_series_mode = max(set(y_train.tolist()), key=list(y_train).count)
baseline_acc = (y_test == most_common).mean()
print(f"\nMajority-class baseline accuracy (always predict '{most_common}'): {baseline_acc:.4f}")
