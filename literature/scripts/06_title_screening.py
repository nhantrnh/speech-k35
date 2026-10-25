"""Title-level screening of 2024–2026 candidates (manual decisions, recorded here for audit).

Scope: speech emotion recognition where audio is the main input (audio-only, or
multimodal with speech as a core stream). IEEE Access / EURASIP JASMP excluded.

Each included paper (by `sid` of the sorted 2024–2026 list) is mapped to one
primary theme. Themes were grouped after reading all 466 titles, not chosen in
advance. Everything not listed is excluded (ERC graph models that are text-led,
facial/EEG/music-only, other paralinguistic tasks, human perception studies, TTS).
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

THEMES = {
    "T1 SSL / foundation-model representations": [137, 228, 262, 112, 290, 331, 338, 339, 444, 405, 358, 269, 154, 47, 157, 166, 169],
    "T2 Audio/Speech LLMs (captioning, reasoning, judges)": [1, 71, 121, 310, 315, 326, 332, 101, 22, 376, 379, 402, 404, 403, 355, 350, 323, 64],
    "T3 Label ambiguity / subjectivity / uncertainty": [143, 144, 146, 155, 203, 188, 276, 286, 271, 330, 371, 129, 95, 60, 308, 365, 327, 191, 223, 80, 421, 356, 168, 85],
    "T4 Cross-corpus / domain adaptation & generalisation": [161, 115, 116, 126, 266, 275, 285, 288, 215, 299, 249, 279, 340, 43, 46, 51, 86, 417, 447, 189],
    "T5 Cross-lingual / multilingual / low-resource languages": [260, 383, 384, 268, 292, 278, 313, 325, 342, 375, 176, 23, 314, 57, 457, 45, 361, 458, 119, 442, 181, 368, 15],
    "T6 Fairness / bias / privacy / federated": [263, 289, 294, 306, 206, 373, 400, 186, 102, 319, 392, 398, 92, 252],
    "T7 Robustness: noise, in-the-wild, naturalistic": [298, 335, 303, 311, 317, 318, 329, 128, 173, 270, 272, 293, 67, 131, 42, 63, 274, 58, 148, 357, 422, 105, 76, 410, 416],
    "T8 Prosody / acoustic cues / explainability": [324, 382, 439, 136, 437, 304, 320, 395, 412, 345, 177, 103, 454, 40, 41, 446],
    "T9 Benchmarks, replication, surveys": [224, 282, 218, 284, 255, 445, 78],
    "T10 Speech + text (acoustic–linguistic) fusion": [118, 61, 120, 196, 238, 261, 343, 333, 465, 452, 455, 456, 90, 197, 463, 93, 49, 53, 54],
    "T11 Efficiency / compression / data distillation": [322, 280, 444],
    "T12 Dimensional / continuous / ordinal emotion": [217, 372, 259, 328],
    "T13 Speaker-aware / personalised SER": [159, 316, 321, 407, 106, 440, 187],
}

if __name__ == "__main__":
    import sys
    src = sys.argv[1]  # the sorted 2024–2026 list with `sid`
    d = pd.read_csv(src)
    theme_of = {}
    for t, ids in THEMES.items():
        for i in ids:
            theme_of.setdefault(i, t)  # first theme wins if listed twice
    ranks = pd.read_csv(os.path.join(HERE, "venue_ranks.csv"))[["venue", "rank", "certainty"]]
    d = d.drop(columns=["rank"]).merge(ranks, on="venue", how="left")
    d["included"] = d.sid.isin(theme_of)
    d["theme"] = d.sid.map(theme_of)
    cols = ["sid", "included", "theme", "venue", "rank", "certainty", "year", "cited", "title", "doi", "openalex", "abstract"]
    d[cols].to_csv(os.path.join(HERE, "screened_2024_2026.csv"), index=False)
    inc = d[d.included]
    print(f"screened {len(d)} | included {len(inc)} audio-centric SER papers | excluded {len(d) - len(inc)}")
    tab = inc.pivot_table(index="theme", columns="year", values="sid", aggfunc="count", fill_value=0)
    tab["total"] = tab.sum(axis=1)
    print(tab.sort_values("total", ascending=False).to_string())
    print("\nincluded papers by venue rank:")
    print(inc.groupby(["rank", "venue", "certainty"]).size().reset_index(name="n").sort_values(["rank", "n"], ascending=[True, False]).to_string(index=False))
