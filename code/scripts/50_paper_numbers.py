"""Every number of paper/draft.md (Draft 7) that no other file in code/results/ gives. CPU, ~1 min.

Why: Draft 6 cited several numbers computed by throw-away scripts (Δ_en with its CI, A⊕EN − A⊕A,
b_E, disagreement rates, Table 1 rows for the same-encoder ensembles, the single-seed count). This
script recomputes them from the prediction files, checks them against the files that already give
some of them (47_delta.py, 49_ensemble_vs_ensemble.py, step5_seed_*_s42-1-2-3-4.csv) and writes
one table the draft can point to.

Conventions (same as 47 and 49, so the bootstrap resamples are the same draws):
  - prediction files aligned on idx; labels, folds and speakers asserted equal; stored pred = argmax
  - pooled UA; views: all data, without speaker 0, folds 0, 2, 3, 4 (fold 1 chose the epochs)
  - 95% CI: speaker bootstrap, 1,000 resamples, speakers in np.unique order, one default_rng(0)
    drawn in turn for the three views; every system of a view is scored on the same resamples
  - "better member" quantities (g_cross, g_same, Δ, b_E) re-pick the better member on every
    resample, as Sec. 3.4 of the draft says; the "fixed B" variant is also reported
Notation (draft): A = ExHuBERT (masked mean), B = wav2vec2-base-vi (unpadded), EN = wav2vec2-base
English (unpadded, seeds 42, 1, 2 only), X ⊕ Y = equal-weight probability average.
  g_cross(s)        = U(A_s ⊕ B_s) − max{U(A_s), U(B_s)}
  g_same(E; s, t)   = U(E_s ⊕ E_t) − max{U(E_s), U(E_t)},  s < t
  Δ                 = mean_s g_cross − mean over the 20 pairs {A: 10, B: 10} of g_same
  Δ_en              = mean_{s in 42,1,2} g_cross(A, EN; s) − mean over 6 pairs {A: 3, EN: 3} of g_same
  D                 = mean_s U(A_s ⊕ B_s) − mean_{s<t} U(B_s ⊕ B_t)
  D_en              = mean_s U(A_s ⊕ EN_s) − mean_{s<t} U(A_s ⊕ A_t)   (seeds 42, 1, 2)
  b_E               = mean_{s<t} max{U(E_s), U(E_t)} − mean_s U(E_s)
  identity          Δ = D + b_B − ½[g_same(A) − g_same(B)]   if B is the better member in every seed
                    (and Δ_en = D_en + b_A − ½[g_same(EN) − g_same(A)] if A beats EN in every seed)
Single-seed verdicts (7 comparisons of step5_seed_pairs_s42-1-2-3-4.csv), two criteria, each
applied identically to one seed and to all five (post hoc):
  sign   "+" if the difference is > 0 on every view, "−" if < 0 on every view, else "mixed";
         one seed: the three views of that seed; five seeds: the 15 seed × view values
  CI     "+" if the all-data 95% CI is above 0, "−" if below, else "0"; one seed: the CI of that
         seed in the CSV (script 29); five seeds: the CI of the mean difference over the 5 seeds
         (this script's bootstrap)
  also the Draft 6 count (one-seed CI vs five-seed sign), which mixes the two criteria
Reads   code/results/{exhubert_finetune_pool_masked_mean_last, w2v2_vi_finetune_pool_masked_mean_last,
        w2v2_en_finetune_pool_masked_mean_last, exhubert_finetune_last, w2v2_vi_finetune_last}
        [_seed<s>]_preds.csv; step5_seed_pairs/systems_s42-1-2-3-4.csv; step5_fusion_seed_pairs.csv;
        pilot_ab_pairs.csv; folds_thaiser.csv; folds_thaiser_cross.csv; data/manifest.csv
Writes  code/results/paper_numbers.md, code/results/paper_numbers.csv
Run: .venv/bin/python code/scripts/50_paper_numbers.py
"""
import itertools as it
import os

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score as UA

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "code", "results")
CLASSES = ["angry", "happy", "neutral", "sad"]
PC = [f"p_{c}" for c in CLASSES]
K, N_BOOT, SELECTION_FOLD = 4, 1000, 1
S5, S3 = [42, 1, 2, 3, 4], [42, 1, 2]
STEM = {"A": "exhubert_finetune_pool_masked_mean_last", "B": "w2v2_vi_finetune_pool_masked_mean_last",
        "EN": "w2v2_en_finetune_pool_masked_mean_last",
        "A_pad": "exhubert_finetune_last", "B_pad": "w2v2_vi_finetune_last"}
SEEDS_OF = {"A": S5, "B": S5, "EN": S3, "A_pad": S5, "B_pad": S5}
VIEWS = ["all", "no_spk0", "folds0234"]
VNAME = {"all": "all data", "no_spk0": "w/o speaker 0", "folds0234": "folds 0, 2, 3, 4"}


def load(e, s):
    tag = "" if s == 42 else f"_seed{s}"
    return pd.read_csv(os.path.join(RES, f"{STEM[e]}{tag}_preds.csv")).set_index("idx").sort_index()


DF = {(e, s): load(e, s) for e, ss in SEEDS_OF.items() for s in ss}
ref = DF[("A", 42)]
for k, d in DF.items():
    assert d.index.equals(ref.index), k
    for col in ("emotion", "fold", "speaker_id"):
        assert (d[col].to_numpy() == ref[col].to_numpy()).all(), (k, col)
PROB = {k: d[PC].to_numpy(float) for k, d in DF.items()}
for k, d in DF.items():
    assert (d.pred.map(CLASSES.index).to_numpy() == PROB[k].argmax(1)).all(), k
y = ref.emotion.map(CLASSES.index).to_numpy()
spk, fold = ref.speaker_id.to_numpy(), ref.fold.to_numpy()
SPK = np.unique(spk)
code = np.searchsorted(SPK, spk)
NC = np.zeros((len(SPK), K))
np.add.at(NC, (code, y), 1)
assert all(len(np.unique(fold[spk == s])) == 1 for s in SPK)

# bootstrap weights, exactly as 47_delta.py (and the same draws as 49_ensemble_vs_ensemble.py)
subsets = {"all": np.unique(spk), "no_spk0": np.unique(spk[spk != 0]),
           "folds0234": np.unique(spk[fold != SELECTION_FOLD])}
rng = np.random.default_rng(0)
W = {}
for v, sp in subsets.items():
    w = np.zeros((1 + N_BOOT, len(SPK)))
    w[0, np.searchsorted(SPK, sp)] = 1
    for b in range(N_BOOT):
        np.add.at(w[b + 1], np.searchsorted(SPK, rng.choice(sp, len(sp))), 1)
    W[v] = w
MASK = {"all": np.ones(len(y), bool), "no_spk0": spk != 0, "folds0234": fold != SELECTION_FOLD}
_cache = {}


def ua_of(pred, key):
    """{view: array (1 + N_BOOT,)} of pooled UA; index 0 = the view itself."""
    if key not in _cache:
        H = np.zeros((len(SPK), K))
        ok = pred == y
        np.add.at(H, (code[ok], y[ok]), 1)
        out = {}
        for v in VIEWS:
            n, h = W[v] @ NC, W[v] @ H
            out[v] = np.nanmean(np.where(n > 0, h / np.where(n > 0, n, 1), np.nan), axis=1)
        _cache[key] = out
    return _cache[key]


def single(e, s):
    return ua_of(PROB[(e, s)].argmax(1), ("1", e, s))


def ens_pred(a, b):
    return ((PROB[a] + PROB[b]) / 2).argmax(1)


def ens(a, b):
    return ua_of(ens_pred(a, b), ("2",) + a + b)


def op(fn, *ds):
    return {v: fn(*[d[v] for d in ds]) for v in VIEWS}


def mean_of(ds):
    return {v: np.mean([d[v] for d in ds], axis=0) for v in VIEWS}


def sub(a, b):
    return op(lambda x, z: x - z, a, b)


def gain(a, b):
    return op(lambda e, x, z: e - np.maximum(x, z), ens(a, b), single(*a), single(*b))


pairs = lambda ss: list(it.combinations(ss, 2))  # noqa: E731

# ------------------------------------------------------------------ systems (Table 1)
SYS = {  # name -> list of per-run/per-pair UA dicts
    "A (5 seeds)": [single("A", s) for s in S5],
    "B (5 seeds)": [single("B", s) for s in S5],
    "A (seeds 42,1,2)": [single("A", s) for s in S3],
    "B (seeds 42,1,2)": [single("B", s) for s in S3],
    "EN (seeds 42,1,2)": [single("EN", s) for s in S3],
    "A⊕B (5 seeds)": [ens(("A", s), ("B", s)) for s in S5],
    "A⊕B (seeds 42,1,2)": [ens(("A", s), ("B", s)) for s in S3],
    "A⊕B, different seeds (20 pairs)": [ens(("A", s), ("B", t)) for s in S5 for t in S5 if s != t],
    "B⊕B (10 pairs)": [ens(("B", s), ("B", t)) for s, t in pairs(S5)],
    "A⊕A (10 pairs)": [ens(("A", s), ("A", t)) for s, t in pairs(S5)],
    "A⊕A (3 pairs of 42,1,2)": [ens(("A", s), ("A", t)) for s, t in pairs(S3)],
    "EN⊕EN (3 pairs)": [ens(("EN", s), ("EN", t)) for s, t in pairs(S3)],
    "A⊕EN (seeds 42,1,2)": [ens(("A", s), ("EN", s)) for s in S3],
}
M = {k: mean_of(v) for k, v in SYS.items()}


def bmax(e, ss):  # mean over pairs of the better run, minus the mean run
    return sub(mean_of([op(np.maximum, single(e, s), single(e, t)) for s, t in pairs(ss)]),
               mean_of([single(e, s) for s in ss]))


gc5 = [gain(("A", s), ("B", s)) for s in S5]
gsA5 = [gain(("A", s), ("A", t)) for s, t in pairs(S5)]
gsB5 = [gain(("B", s), ("B", t)) for s, t in pairs(S5)]
gcEN = [gain(("A", s), ("EN", s)) for s in S3]
gsA3 = [gain(("A", s), ("A", t)) for s, t in pairs(S3)]
gsEN = [gain(("EN", s), ("EN", t)) for s, t in pairs(S3)]
gcross_diff = [gain(("A", s), ("B", t)) for s in S5 for t in S5 if s != t]
Q = {}  # name -> {view: array}; every one gets a CI
Q["mean g_cross (A⊕B − better member, re-picked)"] = mean_of(gc5)
Q["A⊕B − B (B fixed; = 49 cross − single_vi)"] = sub(M["A⊕B (5 seeds)"], M["B (5 seeds)"])
Q["B⊕B − B (2 runs − 1 run, vi)"] = sub(M["B⊕B (10 pairs)"], M["B (5 seeds)"])
Q["A⊕A − A (2 runs − 1 run, ExHuBERT)"] = sub(M["A⊕A (10 pairs)"], M["A (5 seeds)"])
Q["EN⊕EN − EN (2 runs − 1 run, English, 3 seeds)"] = sub(M["EN⊕EN (3 pairs)"], M["EN (seeds 42,1,2)"])
Q["D = A⊕B − B⊕B"] = sub(M["A⊕B (5 seeds)"], M["B⊕B (10 pairs)"])
Q["D, A and B from different seeds"] = sub(M["A⊕B, different seeds (20 pairs)"], M["B⊕B (10 pairs)"])
Q["A⊕B − A⊕A"] = sub(M["A⊕B (5 seeds)"], M["A⊕A (10 pairs)"])
Q["mean g_same(A), 10 pairs"] = mean_of(gsA5)
Q["mean g_same(B), 10 pairs"] = mean_of(gsB5)
Q["Δ (Eq. 2, pre-registered; g_same over A 10 + B 10 pairs)"] = sub(mean_of(gc5), mean_of(gsA5 + gsB5))
Q["Δ, cross pairs from different seeds (20)"] = sub(mean_of(gcross_diff), mean_of(gsA5 + gsB5))
Q["b_B (vi, 5 seeds)"] = bmax("B", S5)
Q["b_A (ExHuBERT, 5 seeds)"] = bmax("A", S5)
Q["b_EN (English, 3 seeds)"] = bmax("EN", S3)
Q["b_A (ExHuBERT, seeds 42,1,2)"] = bmax("A", S3)
Q["mean g_cross(A, EN), 3 seeds"] = mean_of(gcEN)
Q["mean g_same(A), 3 pairs of 42,1,2"] = mean_of(gsA3)
Q["mean g_same(EN), 3 pairs"] = mean_of(gsEN)
Q["Δ_en (Eq. 2; g_same over A 3 + EN 3 pairs, seeds 42,1,2)"] = sub(mean_of(gcEN), mean_of(gsA3 + gsEN))
Q["D_en = A⊕EN − A⊕A (seeds 42,1,2)"] = sub(M["A⊕EN (seeds 42,1,2)"], M["A⊕A (3 pairs of 42,1,2)"])
Q["A⊕EN − EN⊕EN (seeds 42,1,2)"] = sub(M["A⊕EN (seeds 42,1,2)"], M["EN⊕EN (3 pairs)"])
Q["B − A (5 seeds)"] = sub(M["B (5 seeds)"], M["A (5 seeds)"])
Q["B − EN (seeds 42,1,2)"] = sub(M["B (seeds 42,1,2)"], M["EN (seeds 42,1,2)"])
Q["A⊕B − A⊕EN (seeds 42,1,2)"] = sub(M["A⊕B (seeds 42,1,2)"], M["A⊕EN (seeds 42,1,2)"])

# ------------------------------------------------------------------ checks against existing files
checks = []
e49 = {"all": (0.0035, -0.0043, 0.0205), "no_spk0": (0.0099, -0.0014, 0.0224), "folds0234": (0.0047, -0.0013, 0.0204)}
for v, (p, lo, hi) in e49.items():
    x = Q["D = A⊕B − B⊕B"][v]
    got = (round(x[0], 4), *np.round(np.percentile(x[1:], [2.5, 97.5]), 4))
    assert got == (p, lo, hi), (v, got)
checks.append("D and its CI equal ensemble_vs_ensemble.md (script 49) on all three views (4 decimals).")
x = Q["A⊕B − B (B fixed; = 49 cross − single_vi)"]["all"]
assert (round(x[0], 4), *np.round(np.percentile(x[1:], [2.5, 97.5]), 4)) == (0.0127, 0.0049, 0.0289)
x = Q["Δ (Eq. 2, pre-registered; g_same over A 10 + B 10 pairs)"]["all"]
assert (round(x[0], 3), *np.round(np.percentile(x[1:], [2.5, 97.5]), 3)) == (0.010, 0.004, 0.024)
x = Q["mean g_cross (A⊕B − better member, re-picked)"]["all"]
assert (round(x[0], 3), *np.round(np.percentile(x[1:], [2.5, 97.5]), 3)) == (0.013, 0.005, 0.025)
checks.append("Δ = +0.010 [+0.004, +0.024] and mean g_cross = +0.013 [+0.005, +0.025] equal delta_5seeds.md (script 47); "
              "A⊕B − B (B fixed) = +0.0127 [+0.0049, +0.0289] equals script 49.")
de = Q["Δ_en (Eq. 2; g_same over A 3 + EN 3 pairs, seeds 42,1,2)"]
assert [round(de[v][0], 3) for v in VIEWS] == [0.005, 0.020, 0.001]
checks.append("Δ_en point estimates (+0.005 / +0.020 / +0.001) equal delta_5seeds.md §3.")
ss5 = pd.read_csv(os.path.join(RES, "step5_seed_systems_s42-1-2-3-4.csv")).set_index("system")
for e, name in (("A", "B1"), ("B", "B2")):
    for s in S5:
        for v in VIEWS:
            assert abs(single(e, s)[v][0] - ss5.loc[name, f"UA_{v}_seed{s}"]) < 1e-12
checks.append("Single-run UA of A and B equal step5_seed_systems_s42-1-2-3-4.csv (B1, B2), 5 seeds × 3 views.")

# identity Δ = D + b_B − ½[g_same(A) − g_same(B)]
ident = []
for v in VIEWS:
    b_better = all(single("B", s)[v][0] > single("A", s)[v][0] for s in S5)
    lhs = Q["Δ (Eq. 2, pre-registered; g_same over A 10 + B 10 pairs)"][v][0]
    rhs = (Q["D = A⊕B − B⊕B"][v][0] + Q["b_B (vi, 5 seeds)"][v][0]
           - 0.5 * (Q["mean g_same(A), 10 pairs"][v][0] - Q["mean g_same(B), 10 pairs"][v][0]))
    a_better = all(single("A", s)[v][0] > single("EN", s)[v][0] for s in S3)
    lhs_en = de[v][0]
    rhs_en = (Q["D_en = A⊕EN − A⊕A (seeds 42,1,2)"][v][0] + Q["b_A (ExHuBERT, seeds 42,1,2)"][v][0]
              - 0.5 * (Q["mean g_same(EN), 3 pairs"][v][0] - Q["mean g_same(A), 3 pairs of 42,1,2"][v][0]))
    if b_better:
        assert abs(lhs - rhs) < 1e-12, v
    if a_better:
        assert abs(lhs_en - rhs_en) < 1e-12, v
    ident.append((v, b_better, lhs, rhs, Q["D = A⊕B − B⊕B"][v][0], Q["b_B (vi, 5 seeds)"][v][0],
                  Q["mean g_same(A), 10 pairs"][v][0], Q["mean g_same(B), 10 pairs"][v][0],
                  a_better, lhs_en, rhs_en))

# ------------------------------------------------------------------ disagreement and error overlap (all data)
P1 = {k: PROB[k].argmax(1) for k in PROB}


def pair_stats(a, b):
    pa, pb = P1[a], P1[b]
    ea, eb = (pa != y).astype(float), (pb != y).astype(float)
    return dict(disagree=np.mean(pa != pb), both_wrong=np.mean(ea * eb), phi=np.corrcoef(ea, eb)[0, 1])


DIS = {"B runs (10 pairs)": [pair_stats(("B", s), ("B", t)) for s, t in pairs(S5)],
       "A runs (10 pairs)": [pair_stats(("A", s), ("A", t)) for s, t in pairs(S5)],
       "EN runs (3 pairs)": [pair_stats(("EN", s), ("EN", t)) for s, t in pairs(S3)],
       "A vs B, same seed (5)": [pair_stats(("A", s), ("B", s)) for s in S5],
       "A vs B, different seeds (20)": [pair_stats(("A", s), ("B", t)) for s in S5 for t in S5 if s != t],
       "A vs EN, same seed (3)": [pair_stats(("A", s), ("EN", s)) for s in S3]}


def flows(e_pred, base):  # utterances whose answer changes, corrected, broken (vs base run)
    ch = e_pred != P1[base]
    return ch.sum(), (ch & (e_pred == y)).sum(), (ch & (P1[base] == y)).sum()


FLOW_X = [flows(ens_pred(("A", s), ("B", s)), ("B", s)) for s in S5]
FLOW_S = [flows(ens_pred(("B", s), ("B", t)), m) for s, t in pairs(S5) for m in (("B", s), ("B", t))]

# ------------------------------------------------------------------ single-seed verdicts
sp5 = pd.read_csv(os.path.join(RES, "step5_seed_pairs_s42-1-2-3-4.csv"))
ALIAS = {"B0": "A_pad", "B1": "A", "B0'": "B_pad", "B2": "B"}


def sys_ua(name, s):
    if name in ALIAS:
        return single(ALIAS[name], s)
    a, b = {"B2'": ("A_pad", "B_pad"), "B3": ("A", "B")}[name]
    return ens((a, s), (b, s))


def sign3(vals):
    vals = np.asarray(vals)
    return "+" if (vals > 0).all() else ("−" if (vals < 0).all() else "mixed")


def ci3(lo, hi):
    return "+" if lo > 0 else ("−" if hi < 0 else "0")


SS = []  # per comparison
for _, r in sp5.iterrows():
    diffs = [sub(sys_ua(r.system, s), sys_ua(r.reference, s)) for s in S5]
    for s, d in zip(S5, diffs):
        for v in VIEWS:
            assert abs(d[v][0] - r[f"diff_{v}_seed{s}"]) < 1e-9, (r.system, r.reference, s, v)
    md = mean_of(diffs)["all"]
    mlo, mhi = np.percentile(md[1:], [2.5, 97.5])
    multi_sign = sign3([r[f"diff_{v}_seed{s}"] for s in S5 for v in VIEWS])
    assert (multi_sign == "+") == bool(r.beats)
    row = dict(comparison=f"{r.system} − {r.reference}", question=r.question, multi_sign=multi_sign,
               multi_ci=ci3(mlo, mhi), multi_mean=md[0], multi_lo=mlo, multi_hi=mhi)
    for s in S5:
        row[f"sign_{s}"] = sign3([r[f"diff_{v}_seed{s}"] for v in VIEWS])
        row[f"ci_{s}"] = ci3(r[f"diff_all_seed{s}_lo"], r[f"diff_all_seed{s}_hi"])
        row[f"d6_{s}"] = ("+" if r[f"diff_all_seed{s}_lo"] > 0 else "0") != ("+" if r.beats else "0")
    SS.append(row)
SS = pd.DataFrame(SS)

# ------------------------------------------------------------------ data facts
man = pd.read_csv(os.path.join(ROOT, "data", "manifest.csv")).set_index("idx").sort_index()
assert man.index.equals(ref.index) and (man.speaker_id.to_numpy() == spk).all() and (man.emotion.to_numpy() == ref.emotion.to_numpy()).all()
n_cls = ref.groupby("speaker_id").emotion.nunique()
FACTS = [("ViSEC utterances", len(y)), ("ViSEC speakers", len(SPK)),
         ("ViSEC total hours", man.duration.sum() / 3600),
         ("class counts", dict(ref.emotion.value_counts().sort_index())),
         ("speaker 0 utterances", int((spk == 0).sum())), ("speaker 0 share of data", np.mean(spk == 0)),
         ("speaker 0 share of angry", np.mean(spk[y == 0] == 0)),
         ("speakers with a single class", int((n_cls == 1).sum())),
         ("fold shares", {int(k): round(v, 4) for k, v in pd.Series(fold).value_counts(normalize=True).sort_index().items()}),
         ("fold 0 speakers", sorted(np.unique(spk[fold == 0]).tolist()))]

# THAI-SER: test composition of the content-disjoint split and no-audio sentence baselines (scripted)
cr = pd.read_csv(os.path.join(RES, "folds_thaiser_cross.csv"))
pf = pd.read_csv(os.path.join(RES, "folds_thaiser.csv"))
assert (cr.idx.values == pf.idx.values).all() and (cr.emotion.values == pf.emotion.values).all()
scripted = (cr.cpart == -1).to_numpy()
test_any = np.zeros(len(cr), bool)
for k in range(5):
    test_any |= ((cr.sfold == k) & (scripted | (cr.cpart == k))).to_numpy()
FACTS += [("THAI-SER utterances", len(cr)), ("THAI-SER scripted / improvised", (int(scripted.sum()), int((~scripted).sum()))),
          ("THAI-SER test union", int(test_any.sum())),
          ("THAI-SER test scripted / improvised", (int((test_any & scripted).sum()), int((test_any & ~scripted).sum()))),
          ("THAI-SER scripted share of test", (test_any & scripted).sum() / test_any.sum())]
ty = cr.emotion.to_numpy()
sent = cr.content_group.to_numpy()
assert set(sent[scripted]) == {"script1", "script2", "script3"}


def sentence_baselines(folds):
    """Pooled UA on scripted test utterances: majority label of the sentence in train, and the
    class-frequency-corrected version argmax_c n(sentence, c) / n(c) (n over scripted train)."""
    yt, pm, pc = [], [], []
    for trm, tem in folds:
        tr, te = trm & scripted, tem & scripted
        tab = pd.crosstab(sent[tr], ty[tr])
        maj = tab.idxmax(axis=1)
        cor = (tab / tab.sum(axis=0)).idxmax(axis=1)
        yt += list(ty[te])
        pm += list(maj.loc[sent[te]])
        pc += list(cor.loc[sent[te]])
    return UA(yt, pm), UA(yt, pc), len(yt)


paper = [((pf.paper_fold != k).to_numpy(), ((pf.paper_fold == k) & (pf.paper_role == "test")).to_numpy()) for k in range(8)]
cross = [(((cr.sfold != k) & (scripted | (cr.cpart != k))).to_numpy(),
          ((cr.sfold == k) & (scripted | (cr.cpart == k))).to_numpy()) for k in range(5)]
BASE = {"paper's 8 session folds": sentence_baselines(paper), "content-disjoint split (5 folds)": sentence_baselines(cross)}

# ------------------------------------------------------------------ fusion / combiners (already in results; pulled here)
fu = pd.read_csv(os.path.join(RES, "step5_fusion_seed_pairs.csv"))
ab = pd.read_csv(os.path.join(RES, "pilot_ab_pairs.csv"))
FUS = []
for _, r in fu.iterrows():
    FUS.append((f"{r.system} − {r.reference} ({r.train_on})", r.question, r.diff_all_mean, r.diff_all_sd,
                [r[f"diff_all_seed{s}"] for s in S3], int(r.diff_all_positive_seeds), int(r.diff_no_spk0_positive_seeds),
                int(r.diff_folds0234_positive_seeds)))
for _, r in ab.drop_duplicates(["system", "reference"]).iterrows():
    FUS.append((f"{r.system} − {r.reference} (pilot_ab)", "", r.diff_all_mean, r.diff_all_sd,
                [r[f"diff_all_seed{s}"] for s in S3], None, None, None))

# ------------------------------------------------------------------ write
fx = lambda x, d=4: f"{x:+.{d}f}".replace("-", "−")  # noqa: E731
fu_ = lambda x, d=3: f"{x:.{d}f}"  # noqa: E731


def fci(x, d=4):
    lo, hi = np.percentile(x[1:], [2.5, 97.5])
    return f"{fx(x[0], d)} [{fx(lo, d)}, {fx(hi, d)}]"


csv = []
L = ["# Numbers for paper/draft.md (Draft 7)", "",
     "Source: [50_paper_numbers.py](../scripts/50_paper_numbers.py) (definitions in its docstring). Decimal point as in the paper. "
     "A = ExHuBERT, B = wav2vec2-base-vi, EN = wav2vec2-base (English), ⊕ = equal-weight probability average. "
     "CI = 95% speaker bootstrap, 1,000 resamples, default_rng(0), np.unique speakers, the same resamples for every system of a view "
     "(identical draws to scripts 47 and 49). Quantities using a 'better member' re-pick it on every resample.", "",
     "## 1. Systems (Table 1): pooled UA, mean ± SD over seeds or seed pairs", "",
     "| System | n | " + " | ".join(VNAME[v] for v in VIEWS) + " |", "|---|---|---|---|---|"]
for k, lst in SYS.items():
    cells = []
    for v in VIEWS:
        vals = [d[v][0] for d in lst]
        cells.append(f"{fu_(np.mean(vals))} ± {fu_(np.std(vals, ddof=1))} ({fu_(min(vals))}–{fu_(max(vals))})")
        csv.append(dict(section="system", quantity=k, view=v, point=np.mean(vals), sd=np.std(vals, ddof=1), lo=np.nan, hi=np.nan))
    L.append(f"| {k} | {len(lst)} | " + " | ".join(cells) + " |")
L += ["", "Per-seed UA of B (all data): " + ", ".join(f"{s}: {fu_(single('B', s)['all'][0])}" for s in S5), "",
      "## 2. Differences with 95% CI", "", "| Quantity | " + " | ".join(VNAME[v] for v in VIEWS) + " |", "|---|---|---|---|"]
for k, q in Q.items():
    L.append(f"| {k} | " + " | ".join(fci(q[v]) for v in VIEWS) + " |")
    for v in VIEWS:
        lo, hi = np.percentile(q[v][1:], [2.5, 97.5])
        csv.append(dict(section="difference", quantity=k, view=v, point=q[v][0], sd=np.nan, lo=lo, hi=hi))
L += ["", "Per-seed g_cross (all data): " + " / ".join(fx(g["all"][0], 3) for g in gc5)
      + "; positive on every view in every seed: " + str(all(g[v][0] > 0 for g in gc5 for v in VIEWS)),
      "Per-seed g_cross(A, EN) (all data): " + " / ".join(fx(g["all"][0], 3) for g in gcEN),
      "Per-pair B⊕B − mean of its two runs is not used; B⊕B − B above is mean over pairs minus mean over runs.",
      "Fraction of the cross-encoder gain over B (fixed) reached by B⊕B: "
      f"{Q['B⊕B − B (2 runs − 1 run, vi)']['all'][0] / Q['A⊕B − B (B fixed; = 49 cross − single_vi)']['all'][0]:.2f} (all data).", "",
      "## 3. Identity Δ = D + b_B − ½[g_same(A) − g_same(B)] (point estimates)", "",
      "Holds exactly when B is the better member in every seed (asserted to 1e−12 where that is true). "
      "English control: Δ_en = D_en + b_A − ½[g_same(EN) − g_same(A)], with A the better member (seeds 42, 1, 2).", "",
      "| View | B better in all 5 seeds | Δ | D + b_B − ½[g_A − g_B] | D | b_B | g_same(A) | g_same(B) | A better than EN in all 3 seeds | Δ_en | D_en + b_A − ½[g_EN − g_A] |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for v, bb, lhs, rhs, d, b, ga, gb, ab_, le, re in ident:
    L.append(f"| {VNAME[v]} | {bb} | {fx(lhs)} | {fx(rhs)} | {fx(d)} | {fx(b)} | {fx(ga)} | {fx(gb)} | {ab_} | {fx(le)} | {fx(re)} |")
L += ["", "## 4. Disagreement and error overlap between two runs (all data, 5,280 utterances)", "",
      "disagree = share of utterances with different argmax; both wrong = share wrong in both; phi = correlation of the two error indicators.", "",
      "| Pair type | disagree mean (min–max) | both wrong mean | phi mean (min–max) |", "|---|---|---|---|"]
for k, lst in DIS.items():
    d = [x["disagree"] for x in lst]
    bw = [x["both_wrong"] for x in lst]
    ph = [x["phi"] for x in lst]
    L.append(f"| {k} | {np.mean(d):.3f} ({min(d):.3f}–{max(d):.3f}) | {np.mean(bw):.3f} | {np.mean(ph):.3f} ({min(ph):.3f}–{max(ph):.3f}) |")
    csv.append(dict(section="disagreement", quantity=k, view="all", point=np.mean(d), sd=np.nan, lo=min(d), hi=max(d)))
    csv.append(dict(section="error_phi", quantity=k, view="all", point=np.mean(ph), sd=np.nan, lo=min(ph), hi=max(ph)))
L += ["", "Answers changed by averaging, relative to one run of B (all data): "
      "A_s⊕B_s vs B_s, per seed (changed / corrected / broken): " + "; ".join(f"{s}: {c}/{a}/{b}" for s, (c, a, b) in zip(S5, FLOW_X))
      + f". B_s⊕B_t vs each member (20): changed {np.mean([x[0] for x in FLOW_S]):.0f} "
      f"({min(x[0] for x in FLOW_S)}–{max(x[0] for x in FLOW_S)}), corrected {np.mean([x[1] for x in FLOW_S]):.0f}, "
      f"broken {np.mean([x[2] for x in FLOW_S]):.0f}.", "",
      "## 5. What one seed would conclude (7 comparisons of step5_seed_pairs_s42-1-2-3-4.csv; post hoc)", "",
      "Criteria (docstring): **sign** (\"+\" if > 0 on every view, \"−\" if < 0 on every view, else mixed; one seed: its 3 views; "
      "five seeds: all 15 values) and **CI** (all-data 95% CI above / below / containing 0; one seed: the CSV's CI; five seeds: "
      "CI of the 5-seed mean difference). A one-seed verdict 'differs' when it is not equal to the five-seed verdict under the same criterion.", "",
      "| Comparison | question | 5-seed sign | sign per seed 42/1/2/3/4 | 5-seed CI verdict (mean [CI]) | CI per seed 42/1/2/3/4 |",
      "|---|---|---|---|---|---|"]
for _, r in SS.iterrows():
    L.append(f"| {r.comparison} | {r.question} | {r.multi_sign} | " + " / ".join(r[f"sign_{s}"] for s in S5)
             + f" | {r.multi_ci} ({fx(r.multi_mean, 3)} [{fx(r.multi_lo, 3)}, {fx(r.multi_hi, 3)}]) | " + " / ".join(r[f"ci_{s}"] for s in S5) + " |")
L += ["", "| Seed | differs, sign criterion | differs, CI criterion | differs, Draft 6 count (one-seed CI vs five-seed sign) |", "|---|---|---|---|"]
tot = [0, 0, 0]
for s in S5:
    a = [r.comparison for _, r in SS.iterrows() if r[f"sign_{s}"] != r.multi_sign]
    b = [r.comparison for _, r in SS.iterrows() if r[f"ci_{s}"] != r.multi_ci]
    c = [r.comparison for _, r in SS.iterrows() if r[f"d6_{s}"]]
    tot = [tot[0] + len(a), tot[1] + len(b), tot[2] + len(c)]
    L.append(f"| {s} | {len(a)}/7: {', '.join(a) or '–'} | {len(b)}/7: {', '.join(b) or '–'} | {len(c)}/7: {', '.join(c) or '–'} |")
    csv += [dict(section="single_seed", quantity=f"differs_sign_seed{s}", view="", point=len(a), sd=np.nan, lo=np.nan, hi=np.nan),
            dict(section="single_seed", quantity=f"differs_ci_seed{s}", view="", point=len(b), sd=np.nan, lo=np.nan, hi=np.nan)]
L += [f"| total | {tot[0]}/35 | {tot[1]}/35 | {tot[2]}/35 |", "",
      "## 6. Data facts", ""]
for k, v in FACTS:
    L.append(f"- {k}: {fu_(v, 4) if isinstance(v, float) else v}")
L += ["", "THAI-SER no-audio baselines on scripted test utterances (sentence = content_group script1–3):", ""]
for k, (m, c, n) in BASE.items():
    L.append(f"- {k}: {n} scripted test utterances; majority label of the sentence UA {m:.3f}; class-frequency-corrected "
             f"(argmax n(sentence, c) / n(c)) UA {c:.3f}")
    csv.append(dict(section="thaiser_baseline", quantity=f"scripted sentence, corrected, {k}", view="", point=c, sd=np.nan, lo=np.nan, hi=np.nan))
L += ["", "## 7. Combiners (copied from step5_fusion_seed_pairs.csv and pilot_ab_pairs.csv, seeds 42, 1, 2; all data)", "",
      "| Difference | question | mean ± SD | per seed 42/1/2 | positive seeds all / w/o spk 0 / folds 0234 |", "|---|---|---|---|---|"]
for name, qn, m, sd, per, p1, p2, p3 in FUS:
    pos = "" if p1 is None else f"{p1} / {p2} / {p3}"
    L.append(f"| {name} | {qn} | {fx(m, 3)} ± {sd:.3f} | " + " / ".join(fx(x, 3) for x in per) + f" | {pos} |")
L += ["", "## 8. Checks", ""] + [f"- {c}" for c in checks]
with open(os.path.join(RES, "paper_numbers.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(L) + "\n")
pd.DataFrame(csv).to_csv(os.path.join(RES, "paper_numbers.csv"), index=False)
print("\n".join(L))
