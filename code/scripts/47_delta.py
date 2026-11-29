"""The pre-registered quantity Δ of PLAN_C on ViSEC with 5 seeds (CPU, a few seconds).

Rule (paper/PLAN_C.md, "Quy tắc báo cáo đối chứng \"ensemble cùng encoder\"", fixed 29/11 before
seeds 3 and 4 were analysed), implemented as written:
  - g_cross(s): equal-weight probability average of ExHuBERT and wav2vec2-vi at the same seed s,
    pooled UA minus the pooled UA of the better member of the pair, on the utterances of each view;
  - g_same(e, s, s'): same for two seeds s < s' of one encoder e in {ExHuBERT, wav2vec2-vi}
    (10 pairs per encoder);
  - Δ = mean_s g_cross(s) − mean_{e,s,s'} g_same(e, s, s');
  - 95% CI: paired speaker bootstrap, 1,000 resamples, rng default_rng(0); every g_cross and g_same
    is recomputed on the same resample (the better member re-picked on it), then Δ; percentiles;
  - also reported: every g_cross(s) and min / median / max of g_same;
  - conclusion "khác encoder bổ sung hơn ensemble cùng encoder" only if Δ > 0 on every view and the
    95% CI of Δ on all data is above 0; otherwise "không phân biệt được".
Views (PROPOSAL 3.6): all data; without speaker 0; folds 0, 2, 3, 4 (fold 1 chose the epoch count).
Bootstrap convention = 29_seeds_compare.py and the 3-seed section of 34_report_recheck.py: speakers
in np.unique order, one default_rng(0) drawn in turn for the three views (all, no_spk0, folds0234),
rng.choice(speakers, n_speakers) per resample. Pooled UA on a resample is computed from per-speaker
integer counts weighted by how often each speaker was drawn, which equals concatenating the rows.

Post hoc (marked so in the output, not part of the rule):
  - Δ_matched = mean g_cross over different seeds (ExHuBERT seed s + wav2vec2-vi seed s', s != s',
    20 pairs) − mean g_same, same bootstrap. Why: run_cv draws the validation speakers with the seed,
    so two seeds of one encoder train on different speakers while a same-seed cross pair does not
    (code/results/matched_control.md, 35_matched_control.py).
Auxiliary control named in PLAN_C (wav2vec2-en has seeds 42, 1, 2 only), point estimates only:
  g_same(wav2vec2-en, s, s'), g_cross(ExHuBERT + wav2vec2-en, s), and Δ_en on those 3 seeds.

Reads code/results/ (aligned on idx, labels / folds / speakers asserted equal):
  exhubert_finetune_pool_masked_mean_last[_seed<s>]_preds.csv   s = 42 (no suffix), 1, 2, 3, 4
  w2v2_vi_finetune_pool_masked_mean_last[_seed<s>]_preds.csv    s = 42, 1, 2, 3, 4
  w2v2_en_finetune_pool_masked_mean_last[_seed<s>]_preds.csv    s = 42, 1, 2
  step5_seed_pairs_s42-1-2-3-4.csv (consistency check only)
Writes code/results/delta_5seeds.md and code/results/delta_5seeds.csv (every gain and Δ, per view,
point estimate and bootstrap CI where computed).
Checks (asserted): g_cross equals B3 − better member from step5_seed_pairs_s42-1-2-3-4.csv; the 3-seed
Δ (seeds 42, 1, 2) reproduces report_recheck.md (+0,013 [+0,005; +0,026], +0,017, +0,016).
Run: .venv/bin/python code/scripts/47_delta.py
"""
import itertools as it
import os

import numpy as np
import pandas as pd

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
CLASSES = ["angry", "happy", "neutral", "sad"]
PC = [f"p_{c}" for c in CLASSES]
K, N_BOOT, BOOT_SEED, SELECTION_FOLD = 4, 1000, 0, 1
SEEDS = [42, 1, 2, 3, 4]
SEEDS_EN = [42, 1, 2]
STEM = {"ExH": "exhubert_finetune_pool_masked_mean_last",
        "vi": "w2v2_vi_finetune_pool_masked_mean_last",
        "en": "w2v2_en_finetune_pool_masked_mean_last"}
NAME = {"ExH": "ExHuBERT", "vi": "wav2vec2-vi", "en": "wav2vec2-en"}
VIEWS = ["all", "no_spk0", "folds0234"]
VNAME = {"all": "toàn bộ", "no_spk0": "bỏ speaker 0", "folds0234": "fold 0, 2, 3, 4"}


def load(enc, s):
    tag = "" if s == 42 else f"_seed{s}"
    return pd.read_csv(os.path.join(RES, f"{STEM[enc]}{tag}_preds.csv")).set_index("idx").sort_index()


D = {(e, s): load(e, s) for e in ("ExH", "vi") for s in SEEDS}
D.update({("en", s): load("en", s) for s in SEEDS_EN})
ref = D[("ExH", 42)]
for k, d in D.items():
    assert d.index.equals(ref.index), k
    for col in ("emotion", "fold", "speaker_id"):
        assert (d[col].to_numpy() == ref[col].to_numpy()).all(), (k, col)
PROB = {k: d[PC].to_numpy(float) for k, d in D.items()}
for k, d in D.items():  # the stored prediction is the argmax of the stored probabilities
    assert (d.pred.map(CLASSES.index).to_numpy() == PROB[k].argmax(1)).all(), k

y = ref.emotion.map(CLASSES.index).to_numpy()
spk, fold = ref.speaker_id.to_numpy(), ref.fold.to_numpy()
SPK = np.unique(spk)
code = np.searchsorted(SPK, spk)
NC = np.zeros((len(SPK), K))
np.add.at(NC, (code, y), 1)  # utterances per speaker and class

# views and bootstrap exactly as 29_seeds_compare.py / 34_report_recheck.py
subsets = {"all": np.unique(spk), "no_spk0": np.unique(spk[spk != 0]),
           "folds0234": np.unique(spk[fold != SELECTION_FOLD])}
rng = np.random.default_rng(BOOT_SEED)
W = {}  # view -> (1 + N_BOOT, n_speakers) weights; row 0 = the view itself, rows 1.. = resamples
for v, sp in subsets.items():
    w = np.zeros((1 + N_BOOT, len(SPK)))
    w[0, np.searchsorted(SPK, sp)] = 1
    for b in range(N_BOOT):
        np.add.at(w[b + 1], np.searchsorted(SPK, rng.choice(sp, len(sp))), 1)
    W[v] = w
# a speaker in fold 1 has fold == 1 on every utterance, so the folds0234 view is a speaker set
assert all(len(np.unique(fold[spk == s])) == 1 for s in SPK)

_ua_cache = {}


def ua_vec(pred, key):
    """Pooled UA of a prediction vector for every view: {view: array (1 + N_BOOT,)}."""
    if key not in _ua_cache:
        H = np.zeros((len(SPK), K))
        np.add.at(H, (code[pred == y], y[pred == y]), 1)
        out = {}
        for v in VIEWS:
            n, h = W[v] @ NC, W[v] @ H
            out[v] = np.nanmean(np.where(n > 0, h / np.where(n > 0, n, 1), np.nan), axis=1)
        _ua_cache[key] = out
    return _ua_cache[key]


def single(k):
    return ua_vec(PROB[k].argmax(1), ("single",) + k)


def gain(a, b):
    """UA of the probability average of a and b minus the better member, per view, every resample."""
    ens = ua_vec(((PROB[a] + PROB[b]) / 2).argmax(1), ("ens",) + a + b)
    ua_a, ua_b = single(a), single(b)
    return {v: ens[v] - np.maximum(ua_a[v], ua_b[v]) for v in VIEWS}


def stack(gs):
    return {v: np.mean([g[v] for g in gs], axis=0) for v in VIEWS}


def ci(x):
    return np.percentile(x[1:], [2.5, 97.5])


def f(x, d=3, sign=True):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "−").replace(".", ",")


def fci(x):
    lo, hi = ci(x)
    return f"{f(x[0])} [{f(lo)}; {f(hi)}]"


def pairs_of(seeds):
    return [(a, b) for i, a in enumerate(seeds) for b in seeds[i + 1:]]


def delta_block(seeds):
    gc = {s: gain(("ExH", s), ("vi", s)) for s in seeds}
    gs = {(e, a, b): gain((e, a), (e, b)) for e in ("ExH", "vi") for a, b in pairs_of(seeds)}
    mc, ms = stack(list(gc.values())), stack(list(gs.values()))
    return gc, gs, mc, ms, {v: mc[v] - ms[v] for v in VIEWS}


# ---------------------------------------------------------------- main quantity, 5 seeds
gc, gs, mc, ms, delta = delta_block(SEEDS)
# post hoc: cross-encoder pairs at different seeds
gm = {(s, t): gain(("ExH", s), ("vi", t)) for s in SEEDS for t in SEEDS if s != t}
mm = stack(list(gm.values()))
delta_m = {v: mm[v] - ms[v] for v in VIEWS}
# auxiliary: wav2vec2-en, 3 seeds, point estimates
gs_en = {(a, b): gain(("en", a), ("en", b)) for a, b in pairs_of(SEEDS_EN)}
gc_en = {s: gain(("ExH", s), ("en", s)) for s in SEEDS_EN}
gs_exh3 = {(a, b): gain(("ExH", a), ("ExH", b)) for a, b in pairs_of(SEEDS_EN)}
delta_en = {v: np.mean([g[v][0] for g in gc_en.values()])
            - np.mean([g[v][0] for g in list(gs_exh3.values()) + list(gs_en.values())]) for v in VIEWS}

# ---------------------------------------------------------------- checks
checks = []
sp5 = pd.read_csv(os.path.join(RES, "step5_seed_pairs_s42-1-2-3-4.csv"))
ss5 = pd.read_csv(os.path.join(RES, "step5_seed_systems_s42-1-2-3-4.csv")).set_index("system")
for s in SEEDS:
    for v in VIEWS:
        better = "B2" if ss5.loc["B2", f"UA_{v}_seed{s}"] >= ss5.loc["B1", f"UA_{v}_seed{s}"] else "B1"
        r = sp5[(sp5.system == "B3") & (sp5.reference == better)].iloc[0]
        assert abs(r[f"diff_{v}_seed{s}"] - gc[s][v][0]) < 1e-9, (s, v)
checks.append("g_cross(s) = B3 − model tốt hơn trong `step5_seed_pairs_s42-1-2-3-4.csv` ở cả 5 seed × 3 góc nhìn "
              f"(chênh < 1e−9); ví dụ toàn bộ: seed 42 {f(gc[42]['all'][0])}, seed 3 {f(gc[3]['all'][0])}, "
              f"seed 4 {f(gc[4]['all'][0])}.")
_, _, _, _, d3 = delta_block(SEEDS_EN)
lo3, hi3 = ci(d3["all"])
assert (round(d3["all"][0], 3), round(lo3, 3), round(hi3, 3)) == (0.013, 0.005, 0.026), (d3["all"][0], lo3, hi3)
assert round(d3["no_spk0"][0], 3) == 0.017 and round(d3["folds0234"][0], 3) == 0.016
checks.append(f"Δ chỉ với seed 42, 1, 2: toàn bộ {fci(d3['all'])}, bỏ speaker 0 {f(d3['no_spk0'][0])}, fold 0, 2, 3, 4 "
              f"{f(d3['folds0234'][0])}, khớp `report_recheck.md` (+0,013 [+0,005; +0,026], +0,017, +0,016).")
gm3 = [gain(("ExH", s), ("vi", t))["all"][0] for s in SEEDS_EN for t in SEEDS_EN if s != t]
checks.append(f"3 seed, ExHuBERT + wav2vec2-vi khác seed (6 cặp), toàn bộ: TB {f(np.mean(gm3))}; "
              f"g_same(wav2vec2-en) TB {f(np.mean([g['all'][0] for g in gs_en.values()]))}; "
              f"g_cross(ExHuBERT + en) TB {f(np.mean([g['all'][0] for g in gc_en.values()]))} "
              "(so với `matched_control.md`: +0,014, +0,012, +0,012).")
assert round(np.mean(gm3), 3) == 0.014

# ---------------------------------------------------------------- csv
rows = []


def add(q, members, g):
    for v in VIEWS:
        lo, hi = ci(g[v])
        rows.append(dict(quantity=q, members=members, view=v, point=g[v][0], ci_lo=lo, ci_hi=hi))


for s in SEEDS:
    add("g_cross", f"ExH{s}+vi{s}", gc[s])
for (e, a, b), g in gs.items():
    add("g_same", f"{e}{a}+{e}{b}", g)
add("mean_g_cross", "5 seeds", mc)
add("mean_g_same", "20 pairs", ms)
add("delta", "PLAN_C", delta)
for (s, t), g in gm.items():
    add("g_cross_diffseed_posthoc", f"ExH{s}+vi{t}", g)
add("mean_g_cross_diffseed_posthoc", "20 pairs", mm)
add("delta_matched_posthoc", "post hoc", delta_m)
for (a, b), g in gs_en.items():
    add("g_same_en", f"en{a}+en{b}", g)
for s, g in gc_en.items():
    add("g_cross_exh_en", f"ExH{s}+en{s}", g)
csv = pd.DataFrame(rows)
aux = csv.quantity.isin(["g_same_en", "g_cross_exh_en"])
csv.loc[aux, ["ci_lo", "ci_hi"]] = np.nan  # auxiliary control: point estimates only
for v in VIEWS:
    csv.loc[len(csv)] = dict(quantity="delta_en_aux", members="3 seeds", view=v, point=delta_en[v],
                             ci_lo=np.nan, ci_hi=np.nan)
csv.to_csv(os.path.join(RES, "delta_5seeds.csv"), index=False)

# ---------------------------------------------------------------- md
positive_all = all(delta[v][0] > 0 for v in VIEWS)
ci_above = ci(delta["all"])[0] > 0
verdict = "khác encoder bổ sung hơn ensemble cùng encoder" if positive_all and ci_above else "không phân biệt được"
L = []
say = L.append


def table(head, body):
    say("| " + " | ".join(head) + " |")
    say("|" + "---|" * len(head))
    for r in body:
        say("| " + " | ".join(r) + " |")
    say("")


say("# Đại lượng Δ của PLAN_C trên ViSEC, 5 seed")
say("")
say("Nguồn: [47_delta.py](../scripts/47_delta.py). Quy tắc: `paper/PLAN_C.md`, mục \"Quy tắc báo cáo đối chứng "
    "'ensemble cùng encoder'\" (chốt 29/11, trước khi phân tích seed 3, 4), cài đúng như ghi. File: "
    "`exhubert_finetune_pool_masked_mean_last[_seed<s>]_preds.csv` và `w2v2_vi_finetune_pool_masked_mean_last"
    "[_seed<s>]_preds.csv`, seed 42, 1, 2, 3, 4, ghép theo `idx`. Mức tăng = UA gộp của trung bình xác suất (trọng "
    "số bằng nhau) − UA gộp của model tốt hơn trong cặp, trên đúng tập câu của góc nhìn. KTC 95%: bootstrap ghép cặp "
    "theo người nói, 1.000 lần, `default_rng(0)`, người nói theo `np.unique`, một rng lần lượt cho ba góc nhìn (như "
    "`29_seeds_compare.py`); mỗi lần lấy mẫu tính lại mọi mức tăng (chọn lại model tốt hơn) rồi mới tính Δ. KTC đo "
    "độ bất định do chọn người nói, không đo độ bất định do train lại.")
say("")
say("## 1. Đại lượng chính")
say("")
table(["Góc nhìn", "TB g_cross (5 seed)", "TB g_same (20 cặp)", "Δ [KTC 95%]"],
      [[VNAME[v], fci(mc[v]), fci(ms[v]), fci(delta[v])] for v in VIEWS])
say(f"- Δ > 0 trên mọi góc nhìn: **{'có' if positive_all else 'không'}**; KTC 95% của Δ trên toàn bộ dữ liệu nằm trên "
    f"0: **{'có' if ci_above else 'không'}**.")
say(f"- **Kết luận theo quy tắc: \"{verdict}\".**")
say("")
say("### g_cross(s): ExHuBERT + wav2vec2-vi cùng seed")
say("")
table(["Seed"] + [VNAME[v] for v in VIEWS], [[str(s)] + [fci(gc[s][v]) for v in VIEWS] for s in SEEDS])
say("### Phân bố g_same (điểm ước lượng)")
say("")
body = []
for lab, keys in [("ExHuBERT (10 cặp)", [k for k in gs if k[0] == "ExH"]),
                  ("wav2vec2-vi (10 cặp)", [k for k in gs if k[0] == "vi"]), ("cả hai (20 cặp)", list(gs))]:
    r = [lab]
    for v in VIEWS:
        x = np.array([gs[k][v][0] for k in keys])
        r.append(f"{f(x.mean())} ({f(x.min())} / {f(np.median(x))} / {f(x.max())})")
    body.append(r)
table(["Encoder", *[f"{VNAME[v]}: TB (min / trung vị / max)" for v in VIEWS]], body)
say("Từng cặp seed (toàn bộ / bỏ speaker 0 / fold 0, 2, 3, 4):")
say("")
table(["Cặp seed", "ExHuBERT", "wav2vec2-vi"],
      [[f"{a} + {b}", " / ".join(f(gs[("ExH", a, b)][v][0]) for v in VIEWS),
        " / ".join(f(gs[("vi", a, b)][v][0]) for v in VIEWS)] for a, b in pairs_of(SEEDS)])
say("## 2. Phân tích phụ (hậu kiểm, không thuộc quy tắc chốt trước)")
say("")
say("Vì validation rút người nói theo seed, hai seed của cùng encoder train trên hai tập người nói khác nhau, còn "
    "ExHuBERT và wav2vec2-vi cùng seed train trên cùng một tập (`matched_control.md`). Ghép khác encoder **khác "
    "seed** (ExHuBERT seed s + wav2vec2-vi seed s', s ≠ s', 20 cặp) là phép so ngang hàng với g_same. "
    "Δ_matched = TB g_cross khác seed − TB g_same, cùng bootstrap. Phân tích này đặt ra sau khi thấy số 3 seed.")
say("")
table(["Góc nhìn", "TB g_cross khác seed (20 cặp)", "min / trung vị / max", "TB g_same (20 cặp)", "Δ_matched [KTC 95%]"],
      [[VNAME[v], fci(mm[v]), " / ".join(f(q) for q in np.percentile([g[v][0] for g in gm.values()], [0, 50, 100])),
        fci(ms[v]), fci(delta_m[v])] for v in VIEWS])
say("## 3. Đối chứng phụ với wav2vec2-en (3 seed: 42, 1, 2; chỉ ước lượng điểm)")
say("")
say("Theo PLAN_C (đối chứng phụ). File `w2v2_en_finetune_pool_masked_mean_last[_seed<s>]_preds.csv`.")
say("")
body = [[f"g_same(wav2vec2-en, {a}, {b})"] + [f(g[v][0]) for v in VIEWS] for (a, b), g in gs_en.items()]
body += [[f"g_cross(ExHuBERT + wav2vec2-en, seed {s})"] + [f(g[v][0]) for v in VIEWS] for s, g in gc_en.items()]
body += [["TB g_same(wav2vec2-en)"] + [f(np.mean([g[v][0] for g in gs_en.values()])) for v in VIEWS]]
body += [["TB g_cross(ExHuBERT + wav2vec2-en)"] + [f(np.mean([g[v][0] for g in gc_en.values()])) for v in VIEWS]]
body += [["Δ_en = TB g_cross(ExH + en) − TB g_same(ExH, en; 6 cặp)"] + [f(delta_en[v]) for v in VIEWS]]
table(["Đại lượng"] + [VNAME[v] for v in VIEWS], body)
say("## 4. Phép kiểm khớp (assert trong script)")
say("")
for c in checks:
    say(f"- {c}")
say("- Các file preds khớp `idx`, nhãn, fold, speaker; cột `pred` = argmax xác suất ở mọi file.")
say("")
say("CSV đủ số: `delta_5seeds.csv` (mọi mức tăng, mọi góc nhìn, điểm và KTC; đối chứng en không có KTC).")
with open(os.path.join(RES, "delta_5seeds.md"), "w") as fh:
    fh.write("\n".join(L) + "\n")
print("\n".join(L))
