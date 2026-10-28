"""Score the 13 research directions of screened_2024_2026.csv with fixed, written-down rules.

Replaces the earlier hand-picked "keep / drop" list for choosing which directions the reading
list must cover. The reading list has two parts (see top5_methods.md):
  Part A, "how the world solves SER best today": picked from external evidence only
          (challenge leaderboard, fastest-growing direction), not scored here;
  Part B, "what addresses our Vietnamese problem": the top directions by the score below.

Score = P + A + R, each in [0, 1]:
  P  prevalence: number of 2024-2026 papers in the direction / largest direction;
  A  applicability to ViSEC data (audio only, one categorical label per utterance, speaker id,
     gender, accent; collected from YouTube): 1 = needs nothing ViSEC lacks,
     0.5 = needs something obtainable automatically (ASR transcript, multi-label smoothing),
     0 = needs data ViSEC cannot provide, or is not a recognition method;
  R  addresses a failure observed in our own ViSEC experiments (code/EXHUBERT.md): 1 or 0.
The A and R tables state their reason next to each value. Run: python3 literature/scripts/08_score_directions.py
"""
import os

import pandas as pd

LIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

APPLICABLE = {
    "T1": (1, "audio + label"),
    "T2": (1, "audio + label (compute aside)"),
    "T3": (0.5, "core methods need several annotators' labels; ViSEC has one label"),
    "T4": (1, "ViSEC as unlabeled target corpus"),
    "T5": (1, "ViSEC is a low-resource language"),
    "T6": (1, "ViSEC has gender and accent labels"),
    "T7": (1, "ViSEC is YouTube audio; noise augmentation applies"),
    "T8": (1, "pitch extracted from audio"),
    "T9": (0, "benchmark / survey, not a recognition method"),
    "T10": (0.5, "needs transcript; ViSEC has none, ASR can produce one"),
    "T11": (1, "audio + label"),
    "T12": (0, "needs arousal/valence ratings; ViSEC has none"),
    "T13": (1, "ViSEC has speaker ids"),
}
OBSERVED = {  # failures seen in our ViSEC results
    "T1": (1, "backbone choice dominates: probe 0.545 vs fine-tune 0.595 vs emotion2vec 0.529"),
    "T4": (1, "zero-shot ExHuBERT predicts angry for 61% of utterances (domain shift)"),
    "T5": (1, "same failure: English-trained model on Vietnamese"),
    "T6": (1, "accent gap: south 0.555 vs north 0.609 / central 0.619"),
    "T8": (1, "tonal language; tone vs emotion pitch confound is our main hypothesis (D2)"),
    "T13": (1, "one speaker holds 42% of data; speaker-independent UA 0.595 vs utterance split 0.694"),
}

d = pd.read_csv(os.path.join(LIT, "screened_2024_2026.csv"))
d = d[d.included == True]  # noqa: E712
d["key"] = d.theme.str.split().str[0]
n = d.groupby("key").size()
recent = d[d.year >= 2025].groupby("key").size().reindex(n.index, fill_value=0)
rows = []
for k, cnt in n.items():
    a, a_why = APPLICABLE[k]
    r, r_why = OBSERVED.get(k, (0, "-"))
    p = cnt / n.max()
    rows.append({"key": k, "theme": d[d.key == k].theme.iloc[0], "papers": cnt,
                 "share_2025_26": round(recent[k] / cnt, 2), "P": round(p, 2), "A": a, "R": r,
                 "score": round(p + a + r, 2), "A_reason": a_why, "R_reason": r_why})
res = pd.DataFrame(rows).sort_values(["score", "papers"], ascending=False)
pd.set_option("display.width", 250, "display.max_colwidth", 70)
print(res.drop(columns="key").to_string(index=False))
print("\nfastest-growing (share of papers from 2025-2026):",
      res.sort_values("share_2025_26", ascending=False).head(3)[["theme", "share_2025_26"]].values.tolist())
