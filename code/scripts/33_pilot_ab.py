"""Report 4.5, other combiners (criteria fixed before running): can the two encoders be
combined better than by probability averaging (B3)?

A  cross-fitted combiners on the out-of-fold probabilities of B1 (ExHuBERT) and B2 (wav2vec2-vi):
   the combiner for fold k is fitted on the other four folds only.
   A1 weighted log-probability average, A2 stacking (logistic regression), A3 router on disagreements.
B  speaker normalisation (transductive, no labels):
   B-a subtract each speaker's mean log-probability (B1-sn, B2-sn, B3-sn);
   B-b subtract each speaker's mean embedding, then the heads of script 27 (H-ex, H-vi, B4 and
       their -sn versions, all retrained here so both use the same machine).
Seeds: every seed with both prediction files (42, 1, 2, and 3, 4 once downloaded); B-b only where
features exist. Evaluation as in report 4.5 (three seeds, three views).
Run: python code/scripts/33_pilot_ab.py   (CPU, a few minutes)
Writes code/results/pilot_ab_systems.csv and pilot_ab_pairs.csv.
"""
import os

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(CODE, "results")
FEAT = os.path.join(RESULTS, "features")
CLASSES = ["angry", "happy", "neutral", "sad"]
P = [f"p_{c}" for c in CLASSES]
B, SELECTION_FOLD, EPS = 1000, 1, 1e-6
RUNS = {"ex": "exhubert_finetune_pool_masked_mean_last", "vi": "w2v2_vi_finetune_pool_masked_mean_last"}
torch.set_num_threads(2)


def tag(s):
    return "" if s == 42 else f"_seed{s}"


# Fixed seed list (env SEEDS, default "42,1,2"): picking up whatever files exist would mix 5-seed and
# 3-seed tables once seeds 3 and 4 arrive, while script 34 labels the tables "seed 42 / 1 / 2".
SEEDS = [int(s) for s in os.environ.get("SEEDS", "42,1,2").split(",")]
for s in SEEDS:
    for r in RUNS.values():
        assert os.path.exists(os.path.join(RESULTS, f"{r}{tag(s)}_preds.csv")), f"missing {r}{tag(s)}"
man = pd.read_csv(os.path.join(os.path.dirname(CODE), "data", "manifest.csv")).set_index("idx").sort_index()
folds = pd.read_csv(os.path.join(RESULTS, "folds_visec.csv")).set_index("idx").sort_index()
man["fold"] = folds.fold
y = man.emotion.map(CLASSES.index).values
spk, fold = man.speaker_id.values, man.fold.values
logdur = np.log(man.duration.values)
n_cls_spk = man.groupby("speaker_id").emotion.nunique()
single = np.isin(spk, n_cls_spk[n_cls_spk == 1].index)


def ua(rows, p):
    yy, pp = y[rows], p[rows]
    n = np.bincount(yy, minlength=4)
    hit = np.bincount(yy[pp == yy], minlength=4)
    return (hit[n > 0] / n[n > 0]).mean()


def spk_center(x):
    """Subtract each speaker's mean (rows are in manifest order)."""
    df = pd.DataFrame(x)
    return (df - df.groupby(spk).transform("mean")).values


# ---------- A: cross-fitted combiners
def a1(lp_ex, lp_vi):
    out = np.zeros(len(y), dtype=int)
    for k in range(5):
        tr, te = fold != k, fold == k
        best = max(np.round(np.arange(0, 1.01, 0.1), 1),
                   key=lambda w: ua(np.where(tr)[0], (w * lp_ex + (1 - w) * lp_vi).argmax(1)))
        out[te] = (best * lp_ex + (1 - best) * lp_vi)[te].argmax(1)
    return out


def a2(lp_ex, lp_vi):
    x, out = np.hstack([lp_ex, lp_vi]), np.zeros(len(y), dtype=int)
    for k in range(5):
        tr, te = fold != k, fold == k
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(x[tr], y[tr])
        out[te] = m.predict(x[te])
    return out


def conf_feats(lp):
    p = np.exp(lp)
    s = np.sort(p, 1)
    return np.column_stack([lp, s[:, -1], -(p * lp).sum(1), s[:, -1] - s[:, -2]])


def a3(lp_ex, lp_vi):
    pe, pv = lp_ex.argmax(1), lp_vi.argmax(1)
    out = pv.copy()
    dis = pe != pv
    x = np.column_stack([conf_feats(lp_ex), conf_feats(lp_vi), logdur])
    target = (pe == y).astype(int)  # 1 = ExHuBERT right; trained only where exactly one model is right
    for k in range(5):
        tr = (fold != k) & dis & ((pe == y) | (pv == y))
        te = (fold == k) & dis
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(x[tr], target[tr])
        out[te] = np.where(m.predict(x[te]) == 1, pe[te], pv[te])
    return out


# ---------- B-b: heads of script 27 on (optionally speaker-centred) embeddings
def val_speakers(k, seed):
    rng = np.random.default_rng(seed)
    s = man[man.fold != k].speaker_id.unique()
    return set(rng.choice(s, size=max(1, int(0.15 * len(s))), replace=False))


def fit_head(x_tr, y_tr, x_te, seed):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    model = nn.Sequential(nn.Linear(x_tr.shape[1], 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, 4))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    w = torch.tensor(len(y_tr) / (4 * np.maximum(np.bincount(y_tr, minlength=4), 1)), dtype=torch.float32)
    xt, yt = torch.from_numpy(x_tr), torch.from_numpy(y_tr)
    model.train()
    for b in torch.randperm(len(yt), generator=g).split(64):  # 1 epoch, as fixed in step 4
        loss = F.cross_entropy(model(xt[b]), yt[b], weight=w)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        return model(torch.from_numpy(x_te)).argmax(1).numpy()


def heads(seed, center):
    out = {n: np.zeros(len(y), dtype=int) for n in ("H-ex", "H-vi", "B4")}
    for k in range(5):
        emb = {}
        for e, name in (("ex", "exhubert"), ("vi", "vi")):
            z = np.load(os.path.join(FEAT, f"feat_{name}_fold{k}{tag(seed)}.npz"))
            assert (z["idx"] == man.index.values).all()
            x = z["emb"].astype(np.float32)
            emb[e] = spk_center(x).astype(np.float32) if center else x
        te = fold == k
        tr = (fold != k) & ~np.isin(spk, list(val_speakers(k, seed)))
        for n, encs in (("H-ex", ["ex"]), ("H-vi", ["vi"]), ("B4", ["ex", "vi"])):
            parts_tr, parts_te = [], []
            for e in encs:
                mu, sd = emb[e][tr].mean(0), emb[e][tr].std(0, ddof=1) + 1e-6  # as pandas in script 27
                parts_tr.append((emb[e][tr] - mu) / sd)
                parts_te.append((emb[e][te] - mu) / sd)
            out[n][te] = fit_head(np.hstack(parts_tr).astype(np.float32), y[tr],
                                  np.hstack(parts_te).astype(np.float32), seed)
    return out


# ---------- run
pred, extra = {}, []
for s in SEEDS:
    d = {e: pd.read_csv(os.path.join(RESULTS, f"{r}{tag(s)}_preds.csv")).set_index("idx").sort_index()
         for e, r in RUNS.items()}
    for e in d:
        assert d[e].index.equals(man.index) and (d[e].emotion.values == man.emotion.values).all()
    lp = {e: np.log(d[e][P].values + EPS) for e in d}
    pe, pv = lp["ex"].argmax(1), lp["vi"].argmax(1)
    b3 = (np.exp(lp["ex"]) + np.exp(lp["vi"])).argmax(1)
    pred[s] = {"B1": pe, "B2": pv, "B3": b3, "A1": a1(lp["ex"], lp["vi"]), "A2": a2(lp["ex"], lp["vi"]),
               "A3": a3(lp["ex"], lp["vi"])}
    c = {e: spk_center(lp[e]) for e in lp}
    pred[s].update({"B1-sn": c["ex"].argmax(1), "B2-sn": c["vi"].argmax(1),
                    "B3-sn": (c["ex"] + c["vi"]).argmax(1)})
    if all(os.path.exists(os.path.join(FEAT, f"feat_{e}_fold{k}{tag(s)}.npz")) for e in ("exhubert", "vi")
           for k in range(5)):
        pred[s].update(heads(s, center=False))
        pred[s].update({f"{n}-sn": v for n, v in heads(s, center=True).items()})
    acc = {k: (v == y).mean() for k, v in pred[s].items()}
    oracle = ((pe == y) | (pv == y)).mean()
    extra.append({"seed": s, "oracle_acc": oracle, **{f"acc_{k}": v for k, v in acc.items()}})
    print(f"seed {s}: oracle acc {oracle:.3f}; acc " + " ".join(f"{k} {v:.3f}" for k, v in acc.items())
          + "; share of oracle gap recovered vs B3: "
          + " ".join(f"{k} {(acc[k] - acc['B3']) / (oracle - acc['B3']):+.2f}" for k in ("A1", "A2", "A3")), flush=True)

subsets = {"all": np.unique(spk), "no_spk0": np.unique(spk[spk != 0]),
           "folds0234": np.unique(spk[fold != SELECTION_FOLD])}
by_spk = {s: np.where(spk == s)[0] for s in np.unique(spk)}
rng = np.random.default_rng(0)
boot = {n: [np.concatenate([by_spk[s] for s in rng.choice(sp, len(sp))]) for _ in range(B)]
        for n, sp in subsets.items()}
rows_of = {n: np.concatenate([by_spk[s] for s in sp]) for n, sp in subsets.items()}
groups = {"single_class_spk": np.where(single)[0], "multi_class_spk": np.where(~single)[0]}

systems = sorted({k for s in SEEDS for k in pred[s]}, key=lambda k: list(pred[SEEDS[0]]).index(k)
                 if k in pred[SEEDS[0]] else 99)
sys_rows = []
print("\nPooled UA per seed (" + " / ".join(map(str, SEEDS)) + ")")
for k in systems:
    ss = [s for s in SEEDS if k in pred[s]]
    r = {"system": k, "seeds": ",".join(map(str, ss))}
    for n, rows in {**rows_of, **groups}.items():
        v = [ua(rows, pred[s][k]) for s in ss]
        r.update({f"UA_{n}_seed{s}": x for s, x in zip(ss, v)})
        r[f"UA_{n}_mean"] = np.mean(v)
    sys_rows.append(r)
    print(f"  {k:7s} " + " / ".join(f"{r[f'UA_all_seed{s}']:.3f}" for s in ss) + f"  mean {r['UA_all_mean']:.3f}"
          + f"   single-class spk {r['UA_single_class_spk_mean']:.3f}  multi-class {r['UA_multi_class_spk_mean']:.3f}")

PAIRS = [(a, "B3") for a in ("A1", "A2", "A3", "B3-sn", "B4-sn", "B4")] + \
        [(a, "B2") for a in ("A1", "A2", "A3", "B2-sn", "B3-sn")] + \
        [("B1-sn", "B1"), ("B2-sn", "B2"), ("B3-sn", "B3"), ("H-vi-sn", "H-vi"), ("B4-sn", "B4"), ("B4-sn", "H-vi-sn")]
pair_rows = []
print("\nPairs: pooled UA difference per seed [95% speaker-bootstrap CI]")
for a, b in PAIRS:
    ss = [s for s in SEEDS if a in pred[s] and b in pred[s]]
    if not ss:
        continue
    r = {"system": a, "reference": b, "seeds": ",".join(map(str, ss))}
    print(f"\n{a} - {b}")
    for n in subsets:
        diffs, cis = [], []
        for s in ss:
            pa, pb = pred[s][a], pred[s][b]
            diffs.append(ua(rows_of[n], pa) - ua(rows_of[n], pb))
            cis.append(tuple(np.percentile([ua(i, pa) - ua(i, pb) for i in boot[n]], [2.5, 97.5])))
            r.update({f"diff_{n}_seed{s}": diffs[-1], f"diff_{n}_seed{s}_lo": cis[-1][0],
                      f"diff_{n}_seed{s}_hi": cis[-1][1]})
        r[f"diff_{n}_mean"] = np.mean(diffs)
        r[f"diff_{n}_sd"] = np.std(diffs, ddof=1) if len(diffs) > 1 else np.nan
        r[f"diff_{n}_ci_above0_seeds"] = int(sum(lo > 0 for lo, _ in cis))
        print(f"  {n:9s} " + "  ".join(f"{d:+.3f} [{lo:+.3f}; {hi:+.3f}]" for d, (lo, hi) in zip(diffs, cis))
              + f"   mean {np.mean(diffs):+.3f}   CI > 0 in {r[f'diff_{n}_ci_above0_seeds']}/{len(ss)}")
    for g, rows in groups.items():
        r[f"diff_{g}_mean"] = np.mean([ua(rows, pred[s][a]) - ua(rows, pred[s][b]) for s in ss])
    r["all_positive"] = all(r[f"diff_{n}_seed{s}"] > 0 for n in subsets for s in ss)
    r["headline"] = r["all_positive"] and r["diff_all_mean"] >= 0.03 and b == "B3"
    print(f"  single-class spk {r['diff_single_class_spk_mean']:+.3f}, multi-class spk {r['diff_multi_class_spk_mean']:+.3f}"
          f"   positive everywhere: {r['all_positive']}   meets the +0.03 criterion vs B3: {r['headline']}")
    pair_rows.append(r)
pd.DataFrame(sys_rows).to_csv(os.path.join(RESULTS, "pilot_ab_systems.csv"), index=False)
pd.DataFrame(pair_rows).to_csv(os.path.join(RESULTS, "pilot_ab_pairs.csv"), index=False)
pd.DataFrame(extra).to_csv(os.path.join(RESULTS, "pilot_ab_accuracy.csv"), index=False)
