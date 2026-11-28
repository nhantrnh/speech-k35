"""Score the team's own microphone recordings with every app mode (report 3b.6).

The recordings are personal and stay out of git; pass them as label=path pairs
(label "?" when unknown). Each mode is run with the silent-window skip off (the app
before 03/11: every window scored) and on (the app now).
window_preds: one letter per window after the app's 3-window smoothing (first letter of
the class), "-" for a window that was not scored. Before 29/11 unscored windows were
written as the first class ("a" = angry): the committed app_recordings.csv still has
that bug and the absolute speech gate of 29/11 (SPEECH_MIN_DB) did not exist yet.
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

SETTINGS = ((False, 0.0, -np.inf), (True, app.MIN_SPEECH, app.SPEECH_MIN_DB))  # skip off / as in the app
rows = []
for arg in sys.argv[1:]:
    label, path = arg.split("=", 1)
    wav, _ = librosa.load(path, sr=app.SR, mono=True)
    for mode in app.MODES:
        for skip_silence, min_speech, min_db in SETTINGS:
            app.MIN_SPEECH, app.SPEECH_MIN_DB = min_speech, min_db
            row = dict(file=os.path.basename(path), label=label, duration=round(len(wav) / app.SR, 1),
                       mode=mode, skip_silence=skip_silence)
            try:
                _, probs, overall, classes, _, n_scored, n_win, relaxed = app.emotion_timeline(wav, mode)
            except app.NoSpeech:
                rows.append(dict(row, pred="-", windows_scored="0", window_preds=""))
                continue
            # probs[1:-1]: one row per window (the first / last rows only hold values out to the edges)
            windows = ["-" if np.isnan(p[0]) else classes[int(np.argmax(p))][0] for p in probs[1:-1]]
            rows.append(dict(row, pred=classes[int(np.argmax(overall))],
                             **{f"p_{c}": round(float(p), 3) for c, p in zip(classes, overall)},
                             windows_scored=f"{n_scored}/{n_win}" + (" relaxed" if relaxed else ""),
                             window_preds="".join(windows)))

out = pd.DataFrame(rows)
out.to_csv(os.path.join(CODE, "results", "app_recordings.csv"), index=False)
print(out.drop(columns="window_preds").to_string(index=False))
