"""Shortlist per research direction: most-cited 2021–2024 (influence) + most-cited 2025–2026 (recent).

Caution venues (IEEE Access, EURASIP JASMP) are excluded from the shortlist.
"""
import os
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
df = pd.read_csv(os.path.join(HERE, "candidates.csv"))
df = df[~df["rank"].str.contains("caution")]
meta = ["venue", "rank", "year", "cited", "title", "doi", "openalex", "abstract"]
dirs = [c for c in df.columns if c not in meta]
rows = []
for d in dirs:
    sub = df[df[d] == True]
    old = sub[sub.year <= 2024].nlargest(3, "cited")
    new = sub[sub.year >= 2025].nlargest(2, "cited")
    for _, r in pd.concat([old, new]).iterrows():
        rows.append(dict(direction=d, **{k: r[k] for k in meta}))
sl = pd.DataFrame(rows)
sl.to_csv(os.path.join(HERE, "shortlist.csv"), index=False)
for d, g in sl.groupby("direction", sort=False):
    print(f"\n## {d}")
    for _, r in g.iterrows():
        c = "" if pd.isna(r.cited) else int(r.cited)
        print(f"  {r.year} | {r.venue[:26]:26s} | c={c!s:>4} | {r.title[:110]}")
print("\nunique papers in shortlist:", sl.title.nunique())
