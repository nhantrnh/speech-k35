"""Report 4.5: the script-25 comparisons over three seeds (42, 1, 2), with the all-seeds-positive rule.

A seed changes the head initialisation, the batch order and the validation speakers
(run_cv draws them with the seed), so it also changes the training speakers.
Per seed: B0, B1, B0', B2 from code/results/*_last[_seed<s>]_preds.csv, and the
probability-averaging ensembles B2' = B0 + B0', B3 = B1 + B2.
Reported, as fixed before running:
  - pooled UA of every system per seed, mean ± SD over seeds;
  - for every pair, the pooled UA difference per seed with its speaker-bootstrap 95% CI
    (uncertainty over speakers, 1,000 resamples), on all data, without speaker 0 and on
    folds 0, 2, 3, 4; mean ± SD of the difference over seeds (training uncertainty).
  "A beats B" only if the difference is positive in every seed, on folds 0, 2, 3, 4 and
  without speaker 0. Seeds whose CI excludes 0 are counted as a description, not a test.
Run: python code/scripts/29_seeds_compare.py   (CPU, about a minute)
Writes code/results/step5_seed_systems.csv and code/results/step5_seed_pairs.csv.
"""
import os

import numpy as np
import pandas as pd

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
CLASSES = ["angry", "happy", "neutral", "sad"]
P = [f"p_{c}" for c in CLASSES]
# env SEEDS (default "42,1,2", the set the course report and draft cite); other seed sets write
# step5_seed_*_s<seeds>.csv so the 3-seed tables are never overwritten
SEEDS = [int(x) for x in os.environ.get("SEEDS", "42,1,2").split(",")]
SUFFIX = "" if SEEDS == [42, 1, 2] else "_s" + "-".join(map(str, SEEDS))
B, SELECTION_FOLD = 1000, 1
RUNS = {"B0": "exhubert_finetune_last", "B1": "exhubert_finetune_pool_masked_mean_last",
        "B0'": "w2v2_vi_finetune_last", "B2": "w2v2_vi_finetune_pool_masked_mean_last"}
ENSEMBLES = {"B2'": ("B0", "B0'"), "B3": ("B1", "B2")}
PAIRS = [("B1", "B0", "padding fix, ExHuBERT (layer norm)"),
         ("B2", "B0'", "padding fix, wav2vec2-vi (group norm)"),
         ("B3", "B2'", "padding fix, ensemble"),
         ("B2'", "B0'", "ensemble vs stronger single, padded"),
         ("B3", "B2", "ensemble vs stronger single, masked"),
         ("B3", "B1", "ensemble vs weaker single, masked"),
         ("B2", "B1", "wav2vec2-vi vs ExHuBERT, masked")]


def load(name, seed):
    tag = "" if seed == 42 else f"_seed{seed}"
    return pd.read_csv(os.path.join(RESULTS, f"{name}{tag}_preds.csv")).set_index("idx").sort_index()


preds, ref = {}, None
for s in SEEDS:
    d = {k: load(v, s) for k, v in RUNS.items()}
    ref = d["B0"] if ref is None else ref
    for k, x in d.items():
        assert x.index.equals(ref.index) and (x.fold == ref.fold).all() and (x.emotion == ref.emotion).all()
    for k, (a, b) in ENSEMBLES.items():
        d[k] = pd.DataFrame({"pred": np.array(CLASSES)[((d[a][P].values + d[b][P].values) / 2).argmax(1)]},
                            index=ref.index)
    preds[s] = {k: x.pred.map(CLASSES.index).values for k, x in d.items()}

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

sys_rows = []
for k in list(RUNS) + list(ENSEMBLES):
    r = {"system": k}
    for n in subsets:
        v = [ua(rows_of[n], preds[s][k]) for s in SEEDS]
        r.update({f"UA_{n}_seed{s}": x for s, x in zip(SEEDS, v)})
        r[f"UA_{n}_mean"], r[f"UA_{n}_sd"] = np.mean(v), np.std(v, ddof=1)
    sys_rows.append(r)
systems = pd.DataFrame(sys_rows)
systems.to_csv(os.path.join(RESULTS, f"step5_seed_systems{SUFFIX}.csv"), index=False)
print("Pooled UA per seed (42 / 1 / 2), mean ± SD")
for r in sys_rows:
    print(f"  {r['system']:4s}  all " + " / ".join(f"{r[f'UA_all_seed{s}']:.3f}" for s in SEEDS)
          + f"  = {r['UA_all_mean']:.3f} ± {r['UA_all_sd']:.3f}   no spk0 {r['UA_no_spk0_mean']:.3f}"
          + f"   folds 0,2,3,4 {r['UA_folds0234_mean']:.3f}")

pair_rows = []
print("\nPairs: pooled UA difference per seed [95% speaker-bootstrap CI]; mean ± SD over seeds")
for a, b, q in PAIRS:
    r = {"system": a, "reference": b, "question": q}
    print(f"\n{a} - {b}: {q}")
    for n in subsets:
        diffs, cis = [], []
        for s in SEEDS:
            pa, pb = preds[s][a], preds[s][b]
            d = ua(rows_of[n], pa) - ua(rows_of[n], pb)
            lo, hi = np.percentile([ua(i, pa) - ua(i, pb) for i in boot[n]], [2.5, 97.5])
            r.update({f"diff_{n}_seed{s}": d, f"diff_{n}_seed{s}_lo": lo, f"diff_{n}_seed{s}_hi": hi})
            diffs.append(d)
            cis.append((lo, hi))
        r[f"diff_{n}_mean"], r[f"diff_{n}_sd"] = np.mean(diffs), np.std(diffs, ddof=1)
        r[f"diff_{n}_positive_seeds"] = int(sum(d > 0 for d in diffs))
        r[f"diff_{n}_ci_above0_seeds"] = int(sum(lo > 0 for lo, _ in cis))
        print(f"  {n:9s} " + "  ".join(f"{d:+.3f} [{lo:+.3f}; {hi:+.3f}]" for d, (lo, hi) in zip(diffs, cis))
              + f"   mean {np.mean(diffs):+.3f} ± {np.std(diffs, ddof=1):.3f}"
              + f"   positive {r[f'diff_{n}_positive_seeds']}/{len(SEEDS)}, CI > 0 in {r[f'diff_{n}_ci_above0_seeds']}/{len(SEEDS)}")
    fd = [[ua(np.where(fold == f)[0], preds[s][a]) - ua(np.where(fold == f)[0], preds[s][b])
           for f in range(5)] for s in SEEDS]
    r.update({f"diff_fold{f}_mean": np.mean([x[f] for x in fd]) for f in range(5)})
    print("  per fold, mean over seeds " + " ".join(f"{r[f'diff_fold{f}_mean']:+.3f}" for f in range(5)))
    r["beats"] = all(r[f"diff_{n}_seed{s}"] > 0 for n in ("all", "no_spk0", "folds0234") for s in SEEDS)
    print(f"  'A beats B' by the all-seeds-positive rule: {r['beats']}")
    pair_rows.append(r)
pd.DataFrame(pair_rows).to_csv(os.path.join(RESULTS, f"step5_seed_pairs{SUFFIX}.csv"), index=False)
