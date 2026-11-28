"""Paper steps 4-5: frozen-encoder fusion (B4) over the seed 42, 1 and 2 runs, PROPOSAL 3.6.

Reads code/results/fusion_<TRAIN_ON>_<system>[_seed<s>]_preds.csv and
fusion_recomputed_<system>[_seed<s>]_preds.csv written by 27_fusion.py (RUN_SEED=42, 1, 2;
EPOCHS=1 as fixed on fold 1 of seed 42). For each pair and each choice of training rows
(train = main, val = sensitivity): pooled UA difference per seed with its speaker-bootstrap
95% CI on all data, without speaker 0 and on folds 0, 2, 3, 4; mean ± SD over seeds; and the
"A beats B" rule of 3.6 (positive in every seed on all three views).
Run: python code/scripts/30_step4_seeds.py   (CPU, about a minute)
Writes code/results/step5_fusion_seed_pairs.csv and step5_fusion_seed_systems.csv (UA per system,
seed and view).
"""
import os

import numpy as np
import pandas as pd

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
CLASSES = ["angry", "happy", "neutral", "sad"]
SEEDS = [42, 1, 2]
B, SELECTION_FOLD = 1000, 1
PAIRS = [("B4", "B3r", "feature fusion vs probability averaging"),
         ("B4", "B2r", "fusion vs wav2vec2-vi, step-3 head"),
         ("B4", "H-vi", "fusion vs wav2vec2-vi head trained the same way"),
         ("B4", "H-ex", "fusion vs ExHuBERT head trained the same way"),
         ("B3r", "B2r", "probability averaging vs wav2vec2-vi (recomputed, fp16 weights)"),
         ("H-vi", "B2r", "retrained head vs step-3 head, wav2vec2-vi")]


def load(system, train_on, seed):
    tag = "" if seed == 42 else f"_seed{seed}"
    stem = f"fusion_recomputed_{system}" if system.endswith("r") else f"fusion_{train_on}_{system}"
    path = os.path.join(RESULTS, f"{stem.replace('-', '_')}{tag}_preds.csv")
    return pd.read_csv(path).set_index("idx").sort_index()


ref = load("B3r", "train", 42)
y = ref.emotion.map(CLASSES.index).values
spk, fold = ref.speaker_id.values, ref.fold.values


def ua(rows, p):
    yy, pp = y[rows], p[rows]
    n = np.bincount(yy, minlength=4)
    hit = np.bincount(yy[pp == yy], minlength=4)
    return (hit[n > 0] / n[n > 0]).mean()


subsets = {"all": np.unique(spk), "no_spk0": np.unique(spk[spk != 0]),
           "folds0234": np.unique(spk[fold != SELECTION_FOLD])}
by_spk = {s: np.where(spk == s)[0] for s in np.unique(spk)}
rng = np.random.default_rng(0)
boot = {n: [np.concatenate([by_spk[s] for s in rng.choice(sp, len(sp))]) for _ in range(B)]
        for n, sp in subsets.items()}
rows_of = {n: np.concatenate([by_spk[s] for s in sp]) for n, sp in subsets.items()}

out, sys_out = [], []
for train_on in ("train", "val"):
    pred = {}
    for s in SEEDS:
        for name in {x for p in PAIRS for x in p[:2]} | {"B1r"}:
            d = load(name, train_on, s)
            assert d.index.equals(ref.index) and (d.fold == ref.fold).all(), (name, s)
            pred[name, s] = d.pred.map(CLASSES.index).values
    print(f"\n===== fusion heads trained on {train_on} speakers")
    for name in ("B1r", "B2r", "B3r", "H-ex", "H-vi", "B4"):
        if train_on == "val" and name.endswith("r"):
            continue
        r = {"train_on": train_on, "system": name}
        for n in subsets:
            v = [ua(rows_of[n], pred[name, s]) for s in SEEDS]
            r.update({f"UA_{n}_seed{s}": x for s, x in zip(SEEDS, v)})
            r[f"UA_{n}_mean"], r[f"UA_{n}_sd"] = np.mean(v), np.std(v, ddof=1)
        sys_out.append(r)
        print(f"  {name:5s} pooled UA " + " / ".join(f"{r[f'UA_all_seed{s}']:.3f}" for s in SEEDS)
              + f"  = {r['UA_all_mean']:.3f} ± {r['UA_all_sd']:.3f}"
              + f"   no spk0 {r['UA_no_spk0_mean']:.3f} ± {r['UA_no_spk0_sd']:.3f}"
              + f"   folds 0,2,3,4 {r['UA_folds0234_mean']:.3f} ± {r['UA_folds0234_sd']:.3f}")
    for a, b, q in PAIRS:
        if train_on == "val" and a.endswith("r") and b.endswith("r"):
            continue  # does not depend on the training rows; printed once
        r = {"train_on": train_on, "system": a, "reference": b, "question": q}
        print(f"\n{a} - {b}: {q}")
        for n in subsets:
            diffs, cis = [], []
            for s in SEEDS:
                pa, pb = pred[a, s], pred[b, s]
                diffs.append(ua(rows_of[n], pa) - ua(rows_of[n], pb))
                cis.append(tuple(np.percentile([ua(i, pa) - ua(i, pb) for i in boot[n]], [2.5, 97.5])))
                r.update({f"diff_{n}_seed{s}": diffs[-1], f"diff_{n}_seed{s}_lo": cis[-1][0],
                          f"diff_{n}_seed{s}_hi": cis[-1][1]})
            r[f"diff_{n}_mean"], r[f"diff_{n}_sd"] = np.mean(diffs), np.std(diffs, ddof=1)
            r[f"diff_{n}_positive_seeds"] = int(sum(d > 0 for d in diffs))
            r[f"diff_{n}_ci_above0_seeds"] = int(sum(lo > 0 for lo, _ in cis))
            print(f"  {n:9s} " + "  ".join(f"{d:+.3f} [{lo:+.3f}; {hi:+.3f}]" for d, (lo, hi) in zip(diffs, cis))
                  + f"   mean {np.mean(diffs):+.3f} ± {np.std(diffs, ddof=1):.3f}"
                  + f"   positive {r[f'diff_{n}_positive_seeds']}/3, CI > 0 in {r[f'diff_{n}_ci_above0_seeds']}/3")
        r["beats"] = all(r[f"diff_{n}_seed{s}"] > 0 for n in subsets for s in SEEDS)
        print(f"  'A beats B' by the PROPOSAL 3.6 rule: {r['beats']}")
        out.append(r)
pd.DataFrame(out).to_csv(os.path.join(RESULTS, "step5_fusion_seed_pairs.csv"), index=False)
pd.DataFrame(sys_out).to_csv(os.path.join(RESULTS, "step5_fusion_seed_systems.csv"), index=False)
