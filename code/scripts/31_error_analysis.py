"""Paper: error analysis of the complementarity result (PROPOSAL 3.6: seed 42 for the detailed
analysis, with the mean over seeds 42, 1, 2 next to it so a seed-42 artefact is visible).

Systems (same fp16 fold checkpoints, from 27_fusion.py with TRAIN_ON=train):
  B1r ExHuBERT, B2r wav2vec2-vi (step-3 heads), B3r = mean(B1r, B2r), H-vi, B4.
Reports, used to explain the gain of combining over the stronger single model, not to prove a
mechanism:
  1. recall per class (UA is their mean) and the difference to B2r;
  2. where B1r and B2r disagree: how often, who is right, what B3r and B4 do there, oracle;
  3. confusion matrices of B2r and B3r (seed 42);
  4. per speaker: change in correct utterances, B3r and B4 vs B2r; how concentrated the net
     gain is (speaker 0 alone, the top 5 speakers);
  5. UA by gender and accent.
Run: python code/scripts/31_error_analysis.py   (CPU, seconds)
Writes code/results/error_analysis_classes.csv, error_analysis_class_ci.csv, error_analysis_speakers.csv.
"""
import os

import numpy as np
import pandas as pd

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
CLASSES = ["angry", "happy", "neutral", "sad"]
SEEDS = [42, 1, 2]
SYSTEMS = ["B1r", "B2r", "B3r", "H-vi", "B4"]


def load(system, seed):
    tag = "" if seed == 42 else f"_seed{seed}"
    stem = f"fusion_recomputed_{system}" if system.endswith("r") else f"fusion_train_{system}"
    return pd.read_csv(os.path.join(RESULTS, f"{stem.replace('-', '_')}{tag}_preds.csv")).set_index("idx").sort_index()


meta = load("B3r", 42)
y = meta.emotion.map(CLASSES.index).values
for k in SYSTEMS:  # every file must cover the same utterances with the same labels
    for s in SEEDS:
        d = load(k, s)
        assert d.index.equals(meta.index) and (d.emotion == meta.emotion).all(), (k, s)
pred = {(k, s): load(k, s).pred.map(CLASSES.index).values for k in SYSTEMS for s in SEEDS}


def recall(p, rows=slice(None)):
    yy, pp = y[rows], p[rows]
    return np.array([(pp[yy == c] == c).mean() if (yy == c).any() else np.nan for c in range(4)])


def ua(p, rows=slice(None)):
    return np.nanmean(recall(p, rows))


# 1. recall per class
print("1. Recall per class: seed 42 | mean over seeds 42, 1, 2")
rows = []
for k in SYSTEMS:
    r42 = recall(pred[k, 42])
    rm = np.mean([recall(pred[k, s]) for s in SEEDS], axis=0)
    rows.append({"system": k, **{f"{c}_seed42": v for c, v in zip(CLASSES, r42)},
                 **{f"{c}_mean": v for c, v in zip(CLASSES, rm)}})
    print(f"  {k:5s} " + " ".join(f"{c} {a:.3f}" for c, a in zip(CLASSES, r42))
          + "  |  " + " ".join(f"{a:.3f}" for a in rm))
cls = pd.DataFrame(rows).set_index("system")
for k in ("B3r", "B4"):
    d42 = [cls.loc[k, f"{c}_seed42"] - cls.loc["B2r", f"{c}_seed42"] for c in CLASSES]
    dm = [cls.loc[k, f"{c}_mean"] - cls.loc["B2r", f"{c}_mean"] for c in CLASSES]
    per_seed = np.array([recall(pred[k, s]) - recall(pred["B2r", s]) for s in SEEDS])
    pos = (per_seed > 0).sum(0)
    print(f"  {k} - B2r: " + " ".join(f"{c} {a:+.3f}" for c, a in zip(CLASSES, d42)) + "  |  "
          + " ".join(f"{a:+.3f} ({n}/3 >0)" for a, n in zip(dm, pos)))
cls.to_csv(os.path.join(RESULTS, "error_analysis_classes.csv"))

# 1b. per-class recall difference per seed with a paired speaker-bootstrap 95% CI (same resamples
# for both systems, 1,000 resamples of the 147 speakers, rng seed 0 as in scripts 29 and 30)
spk_all = meta.speaker_id.values
by_spk = {s: np.where(spk_all == s)[0] for s in np.unique(spk_all)}
rng0 = np.random.default_rng(0)
boot = [np.concatenate([by_spk[s] for s in rng0.choice(list(by_spk), len(by_spk))]) for _ in range(1000)]
ci_rows = []
print("\n1b. Recall difference per class, per seed [95% speaker-bootstrap CI]")
for k in ("B3r", "B4"):
    for s in SEEDS:
        d = recall(pred[k, s]) - recall(pred["B2r", s])
        bs = np.array([recall(pred[k, s], r) - recall(pred["B2r", s], r) for r in boot])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        ci_rows += [{"system": k, "reference": "B2r", "seed": s, "class": c, "diff": d[i], "lo": lo[i], "hi": hi[i]}
                    for i, c in enumerate(CLASSES)]
        print(f"  {k} - B2r seed {s:2d}: " + "  ".join(f"{c} {d[i]:+.3f} [{lo[i]:+.3f}; {hi[i]:+.3f}]"
                                                    for i, c in enumerate(CLASSES)))
pd.DataFrame(ci_rows).to_csv(os.path.join(RESULTS, "error_analysis_class_ci.csv"), index=False)

# 2. disagreement between the two encoders
print("\n2. B1r vs B2r disagreement (accuracy on the subset)")
for s in SEEDS:
    p1, p2, p3, p4 = pred["B1r", s], pred["B2r", s], pred["B3r", s], pred["B4", s]
    dis = p1 != p2
    c1, c2 = (p1 == y), (p2 == y)
    print(f"  seed {s:2d}: disagree {dis.mean():.3f} ({dis.sum()}); on it B1r {c1[dis].mean():.3f}, "
          f"B2r {c2[dis].mean():.3f}, neither {(~c1 & ~c2)[dis].mean():.3f}, "
          f"B3r {(p3 == y)[dis].mean():.3f}, B4 {(p4 == y)[dis].mean():.3f}; "
          f"agree: both wrong {(~c1 & ~c2 & ~dis).sum()} | "
          f"oracle (either right) accuracy {(c1 | c2).mean():.3f} vs B2r {c2.mean():.3f}, B3r {(p3 == y).mean():.3f}")
    # where does the ensemble change B2r's answer
    ch = p3 != p2
    print(f"           B3r changes B2r on {ch.sum()}: fixes {((p3 == y) & ch).sum()}, breaks {((p2 == y) & ch).sum()}, "
          f"wrong->wrong {(ch & (p3 != y) & (p2 != y)).sum()}")

# 3. confusion matrices, seed 42
print("\n3. Confusion (rows true, cols pred, row-normalised), seed 42")
for k in ("B2r", "B3r", "B4"):
    m = pd.crosstab(pd.Categorical(np.array(CLASSES)[y], CLASSES), pd.Categorical(np.array(CLASSES)[pred[k, 42]], CLASSES),
                    normalize="index", dropna=False)
    print(f"  {k}\n" + "\n".join("    " + f"{c:8s} " + " ".join(f"{v:.2f}" for v in m.loc[c]) for c in CLASSES))
for k in ("B3r", "B4"):
    d = []
    for s in SEEDS:
        a = pd.crosstab(y, pred[k, s], normalize="index").reindex(index=range(4), columns=range(4), fill_value=0).values
        b = pd.crosstab(y, pred["B2r", s], normalize="index").reindex(index=range(4), columns=range(4), fill_value=0).values
        d.append(a - b)
    d = np.mean(d, 0)
    off = [(abs(d[i, j]), CLASSES[i], CLASSES[j], d[i, j]) for i in range(4) for j in range(4) if i != j]
    print(f"  {k} - B2r, largest off-diagonal changes (mean over seeds): "
          + ", ".join(f"{t}->{p} {v:+.3f}" for _, t, p, v in sorted(off, reverse=True)[:4]))

# 4. per speaker
print("\n4. Net change in correct utterances per speaker, vs B2r")
spk = meta.speaker_id.values
sp_rows = []
for k in ("B3r", "B4"):
    for s in SEEDS:
        gain = pd.Series((pred[k, s] == y).astype(int) - (pred["B2r", s] == y).astype(int)).groupby(spk).sum()
        n = pd.Series(spk).value_counts().sort_index()
        net = gain.sum()
        top5 = gain.sort_values(ascending=False).head(5).sum()
        print(f"  {k} seed {s:2d}: net {net:+d} utterances; speakers better {int((gain > 0).sum())}, "
              f"worse {int((gain < 0).sum())}, same {int((gain == 0).sum())}; speaker 0 {gain.loc[0]:+d} "
              f"(of 2217); top-5 speakers {top5:+d}; net without speaker 0 {net - gain.loc[0]:+d}")
        sp_rows += [{"system": k, "seed": s, "speaker_id": i, "n": n.loc[i], "net_correct_vs_B2r": g}
                    for i, g in gain.items()]
pd.DataFrame(sp_rows).to_csv(os.path.join(RESULTS, "error_analysis_speakers.csv"), index=False)

# 5. gender, accent. Speaker 0 (2,217 utterances) is labelled female and south, so it dominates
# those groups; each group is also shown without it. Speakers 25 and 63 carry both gender labels.
print("\n5. UA by group: B2r / B3r / B4, mean over seeds (n utterances, n speakers)")
for col in ("gender", "accent"):
    for g in sorted(meta[col].unique()):
        for label, r in (("all", (meta[col] == g).values), ("no spk0", ((meta[col] == g) & (spk != 0)).values)):
            v = [np.mean([ua(pred[k, s], r) for s in SEEDS]) for k in ("B2r", "B3r", "B4")]
            d = [ua(pred["B3r", s], r) - ua(pred["B2r", s], r) for s in SEEDS]
            print(f"  {col:6s} {g:6s} {label:7s} ({r.sum():4d}, {meta.speaker_id[r].nunique():3d} spk): "
                  + " / ".join(f"{x:.3f}" for x in v) + "   B3r - B2r per seed "
                  + " / ".join(f"{x:+.3f}" for x in d) + f", mean {np.mean(d):+.3f}")

# Post-hoc (not fixed in advance): is the gain of B3r over B2r larger for male speakers?
# Speaker bootstrap within each gender, without speaker 0 and the two mixed-label speakers.
print("\n   Post-hoc: (B3r - B2r on male) - (B3r - B2r on female), without speakers 0, 25, 63")
keep = ~np.isin(spk, [0, 25, 63])
rows_g = {g: [np.where(keep & (spk == i))[0] for i in np.unique(spk[keep & (meta.gender.values == g)])]
          for g in ("male", "female")}
rng = np.random.default_rng(0)
for s in SEEDS:
    def gap(m_rows, f_rows):
        rm, rf = np.concatenate(m_rows), np.concatenate(f_rows)
        return (ua(pred["B3r", s], rm) - ua(pred["B2r", s], rm)) - (ua(pred["B3r", s], rf) - ua(pred["B2r", s], rf))
    bs = [gap([rows_g["male"][i] for i in rng.integers(0, len(rows_g["male"]), len(rows_g["male"]))],
              [rows_g["female"][i] for i in rng.integers(0, len(rows_g["female"]), len(rows_g["female"]))])
          for _ in range(1000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"   seed {s:2d}: {gap(rows_g['male'], rows_g['female']):+.3f} [{lo:+.3f}; {hi:+.3f}]  "
          f"({len(rows_g['male'])} male, {len(rows_g['female'])} female speakers)")
