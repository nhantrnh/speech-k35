"""Score the team's own microphone recordings with every app mode (report 3b.6).

The recordings are personal and stay out of git; pass them as label=path pairs
(label "?" when unknown). Each mode is run with the silent-window skip off (the app
before 03/11) and on (the app now).
Run: python code/scripts/24_app_recordings.py "?=.../73.mp3" "happy=.../75.mp3" "sad=.../76.mp3"
Writes code/results/app_recordings.csv (one row per file, mode and setting).
"""
import os
import sys

import librosa
import numpy as np
import pandas as pd

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, CODE)
import app  # noqa: E402

rows = []
for arg in sys.argv[1:]:
    label, path = arg.split("=", 1)
    wav, _ = librosa.load(path, sr=app.SR, mono=True)
    for mode in app.MODES:
        for skip_silence, min_speech in ((False, 0.0), (True, 0.4)):
            app.MIN_SPEECH = min_speech
            _, probs, overall, classes, _, n_scored, n_win = app.emotion_timeline(wav, mode)
            windows = [classes[i] for i in np.nanargmax(np.nan_to_num(probs[1:-1], nan=-1), axis=1)]
            rows.append(dict(file=os.path.basename(path), label=label, duration=round(len(wav) / app.SR, 1),
                             mode=mode, skip_silence=skip_silence, pred=classes[int(np.argmax(overall))],
                             **{f"p_{c}": round(float(p), 3) for c, p in zip(classes, overall)},
                             windows_scored=f"{n_scored}/{n_win}", window_preds="".join(c[0] for c in windows)))

out = pd.DataFrame(rows)
out.to_csv(os.path.join(CODE, "results", "app_recordings.csv"), index=False)
print(out.drop(columns="window_preds").to_string(index=False))
