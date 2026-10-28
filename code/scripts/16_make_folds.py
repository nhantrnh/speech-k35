"""Write the project's 5-fold splits to a CSV.

  fold      speaker-independent (StratifiedGroupKFold by speaker), the project protocol
  fold_utt  utterance-level (StratifiedKFold), the kind of split published ViSEC
            results use (same speaker in train and test); for comparison only

StratifiedGroupKFold's assignment depends on the scikit-learn version, so
scripts that run elsewhere (Kaggle) read this file instead of re-splitting.
Run with the scikit-learn pinned in code/requirements.txt.
"""
import os

import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

CODE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(os.path.dirname(CODE_DIR), "data")
OUT_CSV = os.path.join(CODE_DIR, "results", "folds_visec.csv")

man = pd.read_csv(os.path.join(DATA_DIR, "manifest.csv"))
skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
man["fold"] = -1
for fold, (_, te) in enumerate(skf.split(man, man.emotion, groups=man.speaker_id)):
    man.loc[te, "fold"] = fold
man["fold_utt"] = -1
for fold, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(man, man.emotion)):
    man.loc[te, "fold_utt"] = fold

sizes = man.fold.value_counts().sort_index().tolist()
print(f"scikit-learn {sklearn.__version__}, test fold sizes {sizes}")
if sizes[0] != 2217:
    raise SystemExit("fold 0 is not speaker 0; use the pinned scikit-learn")
man[["idx", "speaker_id", "emotion", "fold", "fold_utt"]].to_csv(OUT_CSV, index=False)
print(f"saved {OUT_CSV}")
