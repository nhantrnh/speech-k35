#!/usr/bin/env python3
"""Recompute the numbers that the team's fix list (items A1-A9, B1, B2, B5) asks to fix in report/report.md,
plus a summary of the post-submission 3-seed results. CPU only, about a minute, no model is loaded.

Conventions (report 0.3, the same as diagnose_preds.py / diagnose_pairs.py / 20_compare_finetune.py):
  - 5 speaker folds of code/results/folds_visec.csv; UA = mean recall of the 4 classes;
  - "difference" = difference of pooled UA (all utterances of the 5 folds);
  - 95% CI = speaker bootstrap, 1,000 resamples, paired, np.random.default_rng(0), speakers in the
    order of pd.unique over idx-sorted rows (= make_boot_idx of diagnose_preds.py, so the CIs match
    diagnose_*.txt and finetune_comparison.csv);
  - folds won = folds with a positive per-fold UA difference.
  The 3-seed section follows 29_seeds_compare.py instead (speakers in np.unique order, one rng for
  the three views all / no speaker 0 / folds 0, 2, 3, 4), so its CIs match step5_*.csv.

Reads (code/results/ only, plus data/manifest.csv if present, for a consistency check):
  folds_visec.csv, exhubert_finetune_preds.csv, w2v2_vi_finetune_preds.csv, w2v2_en_finetune_preds.csv,
  ensemble_exhubert_w2v2vi_preds.csv, exhubert_finetune_pitch_{linear_utt,cnn_utt,cnn_spk}_preds.csv,
  exhubert_finetune_utt_preds.csv, cv_predictions.csv, exhubert_zeroshot.csv (also the source of
  utterance durations), exhubert_calibration.csv, exhubert_layer_probe.csv, layerwise_probe.csv,
  exhubert_neutral_reference.csv, finetune_comparison.csv,
  3 seeds: exhubert_finetune[_pool_masked_mean]_last[_seed1|2]_preds.csv,
  w2v2_vi_finetune[_pool_masked_mean]_last[_seed1|2]_preds.csv,
  w2v2_en_finetune_pool_masked_mean_last[_seed1|2]_preds.csv,
  fusion_train_B4[_seed1|2]_preds.csv, fusion_recomputed_B3r[_seed1|2]_preds.csv,
  step5_seed_pairs.csv, step5_fusion_seed_pairs.csv, pilot_ab_pairs.csv.
Writes code/results/report_recheck.md (decimal commas, as in the report).

Run from the repo root: .venv/bin/python code/scripts/34_report_recheck.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(CODE, "results")
MANIFEST = os.path.join(os.path.dirname(CODE), "data", "manifest.csv")
OUT = os.path.join(RES, "report_recheck.md")
CLASSES = ["angry", "happy", "neutral", "sad"]
K = 4
TO_INT = {c: i for i, c in enumerate(CLASSES)}
P = [f"p_{c}" for c in CLASSES]
HIGH = np.array([1, 1, 0, 0])  # arousal level of angry, happy, neutral, sad
N_BOOT, BOOT_SEED, VAL_SEED, SELECTION_FOLD = 1000, 0, 42, 1
DUR_BINS = [0, 1.5, 2, 3, 5, np.inf]
DUR_NAMES = ["≤ 1,5 s", "1,5–2 s", "2–3 s", "3–5 s", "> 5 s"]

L = []


# ------------------------------------------------------------------ formatting
def f(x, d=3, s=False):
    """Number with a decimal comma and a true minus sign; s=True forces the sign."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    t = f"{x:+.{d}f}" if s else f"{x:.{d}f}"
    return t.replace("-", "−").replace(".", ",")


def pc(x, d=1, s=False):
    return f(100 * x, d, s) + "%"


def n_(x):
    return f"{int(x):,}".replace(",", ".")


def ci(lo, hi, d=3):
    return f"[{f(lo, d, True)}; {f(hi, d, True)}]"


def say(s=""):
    L.append(s)


def h(s):
    say()
    say(s)
    say()


def table(head, rows):
    if L and L[-1] != "":
        say()
    say("| " + " | ".join(head) + " |")
    say("|" + "---|" * len(head))
    for r in rows:
        say("| " + " | ".join(str(c) for c in r) + " |")
    say()


# ------------------------------------------------------------------ data
def load(name):
    path = os.path.join(RES, name)
    d = pd.read_csv(path)
    if "idx" in d:
        d = d.set_index("idx").sort_index()
    return d


folds = load("folds_visec.csv")
A = load("exhubert_finetune_preds.csv")
for col in ("speaker_id", "emotion", "fold"):
    assert (A[col].to_numpy() == folds[col].to_numpy()).all(), col
y = A.emotion.map(TO_INT).to_numpy()
fold = A.fold.to_numpy()
spk = A.speaker_id.to_numpy()
FOLDS = np.unique(fold)
N = len(y)
zs = load("exhubert_zeroshot.csv")
assert (zs.speaker_id.to_numpy() == spk).all() and (zs.emotion.to_numpy() == A.emotion.to_numpy()).all()
dur = zs.duration.to_numpy(float)
gender = A.gender.to_numpy()
accent = A.accent.to_numpy()
manifest_note = "data/manifest.csv không có trên máy này; độ dài lấy từ exhubert_zeroshot.csv."
if os.path.exists(MANIFEST):
    man = pd.read_csv(MANIFEST).set_index("idx").sort_index()
    same = (man.index.equals(A.index) and np.allclose(man.duration.to_numpy(float), dur)
            and (man.gender.to_numpy() == gender).all() and (man.accent.to_numpy() == accent).all())
    manifest_note = ("data/manifest.csv khớp exhubert_zeroshot.csv (độ dài) và cột gender/accent của file preds: "
                     + ("có" if same else "KHÔNG"))


def system(name, d=None, cols=("speaker_id", "emotion", "fold")):
    """dict(P, p) of a preds file; checks it is aligned with A."""
    d = load(name) if d is None else d
    assert d.index.equals(A.index), name
    for col in cols:
        assert (d[col].to_numpy() == A[col].to_numpy()).all(), (name, col)
    Pm = d[P].to_numpy(float)
    return dict(name=name, P=Pm, p=d.pred.map(TO_INT).to_numpy(), df=d)


def avg(a, b, name):
    Pm = (a["P"] + b["P"]) / 2
    return dict(name=name, P=Pm, p=Pm.argmax(1))


def confusion(yy, pp):
    return np.bincount(yy * K + pp, minlength=K * K).reshape(K, K)


def ua(yy, pp):
    cm = confusion(yy, pp)
    n = cm.sum(1)
    return float(np.mean(np.diag(cm)[n > 0] / n[n > 0]))


def recall(yy, pp):
    return [float((pp[yy == c] == c).mean()) for c in range(K)]


def fold_ua(p, mask=None):
    m = np.ones(N, bool) if mask is None else mask
    return np.array([ua(y[m & (fold == k)], p[m & (fold == k)]) for k in FOLDS])


# speaker bootstrap, exactly make_boot_idx of diagnose_preds.py
_rng = np.random.default_rng(BOOT_SEED)
_speakers = pd.unique(spk)
_by = {s: np.where(spk == s)[0] for s in _speakers}
BOOT = [np.concatenate([_by[s] for s in _rng.choice(_speakers, len(_speakers))]) for _ in range(N_BOOT)]


def compare(a, b, rows=None):
    """a − b: pooled diff, its speaker-bootstrap CI, per-fold diffs, mean-fold diff, folds won."""
    pa, pb = a["p"], b["p"]
    fa, fb = fold_ua(pa), fold_ua(pb)
    boot = np.array([ua(y[i], pa[i]) - ua(y[i], pb[i]) for i in BOOT])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    keep = spk != 0
    return dict(pooled=ua(y, pa) - ua(y, pb), lo=lo, hi=hi, per_fold=fa - fb, mean_fold=float((fa - fb).mean()),
                won=int(((fa - fb) > 0).sum()), no0=ua(y[keep], pa[keep]) - ua(y[keep], pb[keep]))


def sign_p(won, n=5):
    """Two-sided exact sign test for `won` positive folds out of n."""
    return float(stats.binomtest(won, n, 0.5, alternative="two-sided").pvalue)


def ece(Pm, yy, bins=10):
    conf, hit = Pm.max(1), Pm.argmax(1) == yy
    b = np.clip(np.ceil(conf * bins).astype(int) - 1, 0, bins - 1)
    return float(sum((b == k).sum() * abs(hit[b == k].mean() - conf[b == k].mean())
                     for k in range(bins) if (b == k).any()) / len(yy))


S = {
    "ExH": system("exhubert_finetune_preds.csv", A),
    "vi": system("w2v2_vi_finetune_preds.csv"),
    "en": system("w2v2_en_finetune_preds.csv"),
    "pitch_lin_utt": system("exhubert_finetune_pitch_linear_utt_preds.csv"),
    "pitch_cnn_utt": system("exhubert_finetune_pitch_cnn_utt_preds.csv"),
    "pitch_cnn_spk": system("exhubert_finetune_pitch_cnn_spk_preds.csv"),
}
S["ENS_vi"] = avg(S["ExH"], S["vi"], "ENS_vi")
S["ENS_en"] = avg(S["ExH"], S["en"], "ENS_en")
ens_file = system("ensemble_exhubert_w2v2vi_preds.csv")
LABEL = {"ExH": "ExHuBERT", "vi": "wav2vec2-vi", "en": "wav2vec2-en", "ENS_vi": "bản ghép ExHuBERT + vi",
         "ENS_en": "bản ghép ExHuBERT + en", "pitch_lin_utt": "+ cao độ tuyến tính, theo câu",
         "pitch_cnn_utt": "+ cao độ CNN, theo câu", "pitch_cnn_spk": "+ cao độ CNN, theo người nói"}

# ================================================================== header
say("# Tính lại số liệu cho bản sửa báo cáo (danh sách sửa của nhóm, mục A, B)")
say()
say("Sinh bởi [34_report_recheck.py](../scripts/34_report_recheck.py) (CPU, không nạp model). Chạy lại: "
    "`.venv/bin/python code/scripts/34_report_recheck.py`. Mọi file nguồn nằm trong `code/results/`.")
say()
say("**Quy ước** (như báo cáo 0.3): 5 fold theo người nói ([folds_visec.csv](folds_visec.csv)); UA = trung bình "
    "recall 4 lớp; *chênh lệch* = chênh lệch UA gộp (mọi câu của 5 fold); KTC 95% = bootstrap theo người nói, "
    "1.000 lần, ghép cặp, `np.random.default_rng(0)`, cùng thứ tự người nói với `make_boot_idx` của "
    "`diagnose_preds.py` (nên trùng `diagnose_*.txt`, `finetune_comparison.csv`); *fold thắng* = số fold có "
    "chênh lệch UA dương; *TB fold* = trung bình các chênh lệch theo fold. Hệ thống 1 seed (seed 42, gộp frame "
    "cũ): ExHuBERT = `exhubert_finetune_preds.csv`, wav2vec2-vi = `w2v2_vi_finetune_preds.csv`, wav2vec2-en = "
    "`w2v2_en_finetune_preds.csv`, bản ghép = `ensemble_exhubert_w2v2vi_preds.csv` (trung bình xác suất). "
    "Bản ghép với en tự tính bằng trung bình xác suất của ExHuBERT và wav2vec2-en.")
say()

# ================================================================== 0. checks
h("## 0. Kiểm tra đầu vào và đối chiếu số cũ")
max_dp = float(np.abs(ens_file["P"] - S["ENS_vi"]["P"]).max())
same_pred = bool((ens_file["p"] == S["ENS_vi"]["p"]).all())
c_chk = compare(S["ENS_vi"], S["ExH"])
fc = load("finetune_comparison.csv").set_index("system")
rows = []
for key, fname in [("ExH", "exhubert_finetune"), ("vi", "w2v2_vi_finetune"), ("en", "w2v2_en_finetune"),
                   ("ENS_vi", "ensemble_exhubert_w2v2vi")]:
    fu = fold_ua(S[key]["p"])
    rows.append([LABEL[key], f(fu.mean()) + " ± " + f(fu.std(ddof=1)), f(ua(y, S[key]["p"])),
                 f(fc.loc[fname, "UA_mean"]) + " / " + f(fc.loc[fname, "UA_pooled"])])
say(f"- {n_(N)} câu, {len(_speakers)} người nói, {len(FOLDS)} fold; fold 0 chỉ có speaker 0 "
    f"({n_((spk == 0).sum())} câu). Mọi file preds cùng idx / speaker_id / emotion / fold (script dừng nếu lệch).")
say(f"- Bản ghép tự tính so với `ensemble_exhubert_w2v2vi_preds.csv`: dự đoán trùng hoàn toàn = {same_pred}, "
    f"xác suất lệch tối đa {max_dp:.1e}.")
say(f"- Đối chiếu bootstrap: bản ghép − ExHuBERT = {f(c_chk['pooled'], 4, True)} {ci(c_chk['lo'], c_chk['hi'], 4)} "
    "(diagnose_pairs_vi_en.txt: +0,0321 [+0,0115; +0,0425]).")
say(f"- {manifest_note}")
say()
table(["Hệ thống", "UA TB fold ± SD (tính lại)", "UA gộp (tính lại)", "finetune_comparison.csv (TB fold / gộp)"], rows)

# ================================================================== A1
h("## A1. Bản ghép so với cả hai model thành phần")
say("Nguồn: `ensemble_exhubert_w2v2vi_preds.csv`, `exhubert_finetune_preds.csv`, `w2v2_vi_finetune_preds.csv`. "
    "Cột *bỏ spk 0* là chênh lệch UA gộp trên 3.063 câu của 146 người nói còn lại (không có KTC).")
say()
rows = []
for a, b in [("ENS_vi", "ExH"), ("ENS_vi", "vi")]:
    c = compare(S[a], S[b])
    rows.append([f"{LABEL[a]} − {LABEL[b]}", f(c["pooled"], 3, True), ci(c["lo"], c["hi"]), f(c["mean_fold"], 3, True),
                 f"{c['won']}/5", " / ".join(f(x, 3, True) for x in c["per_fold"]), f(c["no0"], 3, True)])
table(["So sánh", "Chênh lệch UA gộp", "KTC 95%", "Chênh TB fold", "Fold thắng", "Theo fold (0 / 1 / 2 / 3 / 4)",
       "Bỏ spk 0"], rows)
rows = []
keep0 = spk != 0
for key in ("ExH", "vi", "ENS_vi"):
    r = recall(y, S[key]["p"])
    r0 = recall(y[keep0], S[key]["p"][keep0])
    rows.append([LABEL[key]] + [f(x) for x in r] + [" / ".join(f(x) for x in r0)])
rE, rX, rV = recall(y, S["ENS_vi"]["p"]), recall(y, S["ExH"]["p"]), recall(y, S["vi"]["p"])
rows.append(["bản ghép − ExHuBERT"] + [f(a - b, 3, True) for a, b in zip(rE, rX)] + [""])
rows.append(["bản ghép − wav2vec2-vi"] + [f(a - b, 3, True) for a, b in zip(rE, rV)] + [""])
table(["Recall (gộp 5 fold)", "angry", "happy", "neutral", "sad", "Bỏ spk 0 (a / h / n / s)"], rows)
up = [c for c, a, b in zip(CLASSES, rE, rV) if a - b > 0.005]
down = [c for c, a, b in zip(CLASSES, rE, rV) if a - b < -0.005]
flat = [c for c, a, b in zip(CLASSES, rE, rV) if abs(a - b) <= 0.005]
say(f"- So với wav2vec2-vi (model đơn mạnh hơn theo UA gộp), recall của bản ghép tăng ở {', '.join(up) or '—'}, "
    f"giảm ở {', '.join(down) or '—'}" + (f", gần như không đổi (|Δ| ≤ 0,005) ở {', '.join(flat)}" if flat else "")
    + f" (sad chỉ {f(rE[3] - rV[3], 3, True)}). Câu 4.4 "
    "\"bản ghép cải thiện đúng các lớp yếu: happy 41,9 → 45,4, neutral 49,2 → 53,4, sad 66,6 → 69,9\" chỉ là so với "
    "ExHuBERT; so với wav2vec2-vi thì neutral giảm.")

# ================================================================== A3
h("## A3. Chênh lệch theo từng fold của mọi so sánh ở 3a.5–3a.7")
say("Fold thắng có chênh lệch dương nhưng < 0,005 được đánh dấu `*`. p là kiểm định dấu hai phía (nhị thức, "
    "n = 5, p0 = 0,5) cho số fold thắng: 5/5 → 0,0625; 4/5 → 0,375; 3/5 hoặc 2/5 → 1,0. Với 5 fold, kiểm định "
    "dấu không bao giờ cho p < 0,05.")
say()
A3_PAIRS = [("pitch_lin_utt", "ExH", "3a.5"), ("pitch_cnn_utt", "ExH", "3a.5"), ("pitch_cnn_spk", "ExH", "3a.5"),
            ("en", "ExH", "3a.6"), ("vi", "ExH", "3a.6"), ("vi", "en", "3a.6"),
            ("ENS_vi", "ExH", "3a.7"), ("ENS_vi", "vi", "3a.7 (mới)"), ("ENS_en", "ExH", "3a.7"),
            ("ENS_en", "en", "3a.7 (mới)"), ("ENS_vi", "ENS_en", "3a.7 (mới)")]
rows = []
for a, b, sec in A3_PAIRS:
    c = compare(S[a], S[b])
    marks = [f(x, 3, True) + ("*" if 0 < x < 0.005 else "") for x in c["per_fold"]]
    small = int(((c["per_fold"] > 0) & (c["per_fold"] < 0.005)).sum())
    rows.append([sec, f"{LABEL[a]} − {LABEL[b]}", " / ".join(marks), f"{c['won']}/5", str(small),
                 f(sign_p(c["won"]), 4), f(c["pooled"], 3, True), ci(c["lo"], c["hi"]), f(c["mean_fold"], 3, True)])
table(["Mục", "So sánh", "Theo fold (0 / 1 / 2 / 3 / 4)", "Fold thắng", "Thắng < 0,005", "p dấu",
       "Chênh UA gộp", "KTC 95%", "Chênh TB fold"], rows)
say("- Fold 0 là riêng speaker 0. Mọi KTC ở đây chỉ đo biến thiên giữa người nói của **một** lần train (1 seed).")

# ================================================================== A4
h("## A4. wav2vec2-vi so với ExHuBERT và với wav2vec2-en")
rows = []
for a, b in [("vi", "ExH"), ("vi", "en"), ("en", "ExH")]:
    c = compare(S[a], S[b])
    rows.append([f"{LABEL[a]} − {LABEL[b]}", f(c["pooled"], 3, True), ci(c["lo"], c["hi"]), f"{c['won']}/5",
                 f(c["mean_fold"], 3, True), " / ".join(f(x, 3, True) for x in c["per_fold"]), f(c["no0"], 3, True)])
table(["So sánh", "Chênh UA gộp", "KTC 95%", "Fold thắng", "Chênh TB fold", "Theo fold (0 / 1 / 2 / 3 / 4)",
       "Bỏ spk 0"], rows)
say("- Nguồn: `w2v2_vi_finetune_preds.csv`, `w2v2_en_finetune_preds.csv`, `exhubert_finetune_preds.csv`. "
    "Hai checkpoint wav2vec2 khác nhau cả ngôn ngữ lẫn lượng dữ liệu pretrain (13.000 giờ so với 960 giờ "
    "LibriSpeech) và quy trình pretrain, nên vi − en không tách được tác dụng của riêng ngôn ngữ.")

# ================================================================== A5
h("## A5. Kích thước tập train theo fold, và phần chênh lệch theo câu/theo người nói do speaker 0")
say("Tái lập cách tách validation của `run_cv` (`finetune_common.py`, script 17/19): ở mỗi fold đặt lại "
    "`np.random.default_rng(42)`, lấy `int(0,15 × số người nói)` người nói của phần train (thứ tự xuất hiện trong "
    "manifest) làm validation. Chia theo câu (`SPLIT=utt`, cột `fold_utt`): validation = 10% số câu mỗi lớp "
    "(`groupby(label).sample(frac=0.1, random_state=42)`; chỉ cần số lượng). Số validation tái lập ra 191–473 câu, "
    "16–21 người nói, khớp EXHUBERT.md §5d.")
say()
rows = []
fv = folds.copy()
train_angry0 = None
for k in FOLDS:
    rng = np.random.default_rng(VAL_SEED)
    tr_all = fv[fv.fold != k]
    sp = tr_all.speaker_id.unique()
    val_spk = set(rng.choice(sp, size=max(1, int(0.15 * len(sp))), replace=False))
    is_val = tr_all.speaker_id.isin(val_spk)
    tr = tr_all[~is_val]
    if k == 0:
        train_angry0 = (int((tr_all.emotion == "angry").sum()), int((tr.emotion == "angry").sum()))
    rows.append([str(k), n_((fv.fold == k).sum()), n_(len(tr_all)), f"{n_(is_val.sum())} ({len(val_spk)})",
                 n_(len(tr)), str(0 in val_spk), n_((tr.emotion == "angry").sum())])
table(["Fold (theo người nói)", "Test", "Train trước khi tách val", "Val (người nói)", "Train sau khi tách val",
       "spk 0 rơi vào val?", "Angry trong train (sau khi tách val)"], rows)
rows = []
for k in FOLDS:
    tr_all = fv[fv.fold_utt != k]
    n_val = int(sum(round(0.1 * n) for n in tr_all.emotion.value_counts()))
    rows.append([str(k), n_((fv.fold_utt == k).sum()), n_(len(tr_all)), n_(n_val), n_(len(tr_all) - n_val),
                 n_((tr_all.emotion == "angry").sum())])
table(["Fold (theo câu)", "Test", "Train trước khi tách val", "Val (10%)", "Train sau khi tách val",
       "Angry trong train (trước khi tách val)"], rows)
n_ang = int((fv.emotion == "angry").sum())
say(f"- Fold 0 (test = speaker 0) train trên {n_(len(fv[fv.fold != 0]))} câu trước khi tách val, "
    f"có {n_(train_angry0[0])} câu angry trước và {n_(train_angry0[1])} câu angry sau khi tách val "
    f"(cả bộ có {n_(n_ang)} câu angry; speaker 0 giữ {pc(((fv.emotion == 'angry') & (fv.speaker_id == 0)).sum() / n_ang)}).")

U = system("exhubert_finetune_utt_preds.csv", cols=("speaker_id", "emotion"))
assert (U["df"].fold.to_numpy() == folds.fold_utt.to_numpy()).all()
fu_u, fu_s = np.array([ua(y[U["df"].fold.to_numpy() == k], U["p"][U["df"].fold.to_numpy() == k]) for k in FOLDS]), \
    fold_ua(S["ExH"]["p"])
pu, ps_ = ua(y, U["p"]), ua(y, S["ExH"]["p"])
pu0, ps0 = ua(y[keep0], U["p"][keep0]), ua(y[keep0], S["ExH"]["p"][keep0])
pus, pss = ua(y[~keep0], U["p"][~keep0]), ua(y[~keep0], S["ExH"]["p"][~keep0])
d_pool, d_mean, d_no0, d_s0 = pu - ps_, fu_u.mean() - fu_s.mean(), pu0 - ps0, pus - pss
table(["Cách chia", "UA TB fold", "UA gộp", "UA bỏ spk 0", "UA riêng spk 0"],
      [["Theo người nói", f(fu_s.mean()), f(ps_), f(ps0), f(pss)],
       ["Theo câu", f(fu_u.mean()), f(pu), f(pu0), f(pus)],
       ["Chênh lệch (câu − người nói)", f(d_mean, 3, True), f(d_pool, 3, True), f(d_no0, 3, True), f(d_s0, 3, True)]])
say(f"- Phần chênh lệch UA gộp do speaker 0, tính bằng (chênh gộp − chênh bỏ spk 0) / chênh gộp = "
    f"({f(d_pool)} − {f(d_no0)}) / {f(d_pool)} = **{pc((d_pool - d_no0) / d_pool, 0)}**. Đây là cận trên: "
    f"{pc(d_no0 / d_pool, 0)} chênh lệch vẫn còn khi bỏ hẳn speaker 0. Nếu lấy mốc là chênh TB fold "
    f"({f(d_mean)}, như câu \"khoảng 10 điểm\" ở 3a.3) thì tỉ lệ là {pc((d_mean - d_no0) / d_mean, 0)}, nhưng phép "
    "trừ này trộn hai cách tính khác nhau.")
say(f"- Chênh lệch theo câu − theo người nói tính theo UA gộp là **{f(d_pool, 3, True)}** (không phải khoảng 10 "
    f"điểm như TB fold {f(d_mean, 3, True)}). Báo cáo 0.3 quy ước dùng UA gộp.")
say("- Biến gây nhiễu khi so hai cách chia: fold 0 theo người nói train trên khoảng 60% số câu so với các fold "
    "khác (bảng trên), và mất gần như toàn bộ câu angry của speaker 0; chia theo câu thì mọi fold train trên "
    "khoảng 3.800 câu. Vì vậy chênh lệch không chỉ do \"đã nghe người nói\" mà còn do lượng và thành phần dữ liệu train.")
# speaker-majority baseline (report 3a.3)
mb = []
for col in ("fold_utt", "fold"):
    pred = np.empty(N, dtype=object)
    for k in FOLDS:
        tr, te = fv[fv[col] != k], (fv[col] == k).to_numpy()
        maj = tr.groupby("speaker_id").emotion.agg(lambda s: s.value_counts().index[0])
        glob = tr.emotion.value_counts().index[0]
        pred[te] = fv.speaker_id[te].map(maj).fillna(glob).to_numpy()
    pi = pd.Series(pred).map(TO_INT).to_numpy()
    mb.append((col, ua(y, pi), np.mean([ua(y[fv[col].to_numpy() == k], pi[fv[col].to_numpy() == k]) for k in FOLDS])))
say(f"- Kiểm lại baseline \"đoán cảm xúc phổ biến nhất của người nói trong train\" (3a.3): theo câu UA gộp "
    f"{f(mb[0][1])} (TB fold {f(mb[0][2])}); theo người nói {f(mb[1][1])} (TB fold {f(mb[1][2])}).")

# ================================================================== A7
h("## A7. Chênh lệch ở Phần 2 và 3a: chênh TB fold và chênh UA gộp")
say("\"Không tính lại được\" = file nguồn chỉ có UA theo fold (hoặc chỉ mean/std), không có dự đoán từng câu.")
say()
zs_p = zs.pred4.map(TO_INT).to_numpy()
zs_fold = fold_ua(zs_p)
cal = load("exhubert_calibration.csv")
cal4 = cal[cal.experiment == "exhubert_calib_4class"].pivot(index="fold", columns="config", values="UA")
lp = load("exhubert_layer_probe.csv")
lp4 = lp[(lp.experiment == "exhubert_probe_4class")].pivot(index="fold", columns="config", values="UA")
lw = load("layerwise_probe.csv").set_index("feature")
cvp = pd.read_csv(os.path.join(RES, "cv_predictions.csv"))
assert (cvp.fold.to_numpy() == folds.fold.to_numpy()).all()  # same row order as folds_visec / manifest
cv_y = cvp.emotion.map(TO_INT).to_numpy()
cv_p = cvp.pred4.map(TO_INT).to_numpy()
cv_fold = np.array([ua(cv_y[cvp.fold.to_numpy() == k], cv_p[cvp.fold.to_numpy() == k]) for k in FOLDS])
ft_fold = fold_ua(S["ExH"]["p"])
d_ft_lr = ft_fold - lp4["mean of layers"].to_numpy()
d_cal = cal4["center_global"].to_numpy() - cal4["raw"].to_numpy()
rows = [
    ["2.1 / 3a.1", "emotion2vec: trung bình 8 tầng − tầng cuối", "+2,8",
     f(lw.loc["mean of blocks 1-8", "UA"] - lw.loc["block 8", "UA"], 2, True) + " điểm",
     "không tính lại được (layerwise_probe.csv chỉ có mean/std)", "—"],
    ["2.1", "(UA, không phải chênh) emotion2vec baseline C = 1, cv_predictions.csv", "48,90 ± 4,99",
     f(100 * cv_fold.mean(), 2) + " ± " + f(100 * cv_fold.std(ddof=1), 2), f(100 * ua(cv_y, cv_p), 2) + " (gộp)", "—"],
    ["2.2", "(UA) ExHuBERT zero-shot", "0,387", f(zs_fold.mean()), f(ua(y, zs_p)) + " (gộp)", "—"],
    ["2.2", "(UA) ExHuBERT fine-tune", "0,595 ± 0,058", f(ft_fold.mean()) + " ± " + f(ft_fold.std(ddof=1)),
     f(ua(y, S["ExH"]["p"])) + " (gộp)", "—"],
    ["2.2", "fine-tune − emotion2vec trung bình 8 tầng", "+6,6, 5/5 fold",
     f(100 * ft_fold.mean() - lw.loc["mean of blocks 1-8", "UA"], 1, True) + " điểm",
     "không tính lại được (emotion2vec 8 tầng không có dự đoán từng câu)",
     "5/5 chỉ có trong EXHUBERT.md §5d, không có file nguồn theo fold"],
    ["EXHUBERT.md §5d", "fine-tune − ExHuBERT embedding + LR (trung bình 25 tầng)", "+4,9, 5/5",
     f(100 * d_ft_lr.mean(), 1, True) + " điểm", "không tính lại được (exhubert_layer_probe.csv chỉ có UA theo fold)",
     f"{int((d_ft_lr > 0).sum())}/5 ({' / '.join(f(100 * x, 1, True) for x in d_ft_lr)})"],
    ["3a.2", "hiệu chỉnh (trừ độ lệch toàn cục) − zero-shot", "0,387 → 0,424",
     f(d_cal.mean(), 3, True), "không tính lại được (exhubert_calibration.csv chỉ có UA theo fold)",
     f"{int((d_cal > 0).sum())}/5"],
    ["3a.3", "chia theo câu − theo người nói", "khoảng 10 điểm; 6,2 khi bỏ spk 0", f(d_mean, 3, True),
     f(d_pool, 3, True) + f" (bỏ spk 0: {f(d_no0, 3, True)})", "—"],
]
for a, b, sec in A3_PAIRS:
    c = compare(S[a], S[b])
    rows.append([sec, f"{LABEL[a]} − {LABEL[b]}", "xem A3", f(c["mean_fold"], 3, True), f(c["pooled"], 3, True),
                 f"{c['won']}/5"])
table(["Mục", "So sánh", "Báo cáo ghi", "Chênh TB fold", "Chênh UA gộp", "Fold thắng"], rows)
say(f"- Cả bốn số của cột \"UA 4 lớp\" ở bảng 2.2 đều là **TB fold**: zero-shot {f(zs_fold.mean())} (gộp "
    f"{f(ua(y, zs_p))}), hiệu chỉnh {f(cal4['center_global'].mean())} (chỉ có theo fold), probe ExHuBERT trung bình "
    f"25 tầng {f(lp4['mean of layers'].mean())} (chỉ có theo fold), fine-tune {f(ft_fold.mean())} (gộp "
    f"{f(ua(y, S['ExH']['p']))}). Zero-shot trong file hiệu chỉnh (cấu hình raw) {f(cal4['raw'].mean())} trùng "
    "exhubert_zeroshot.csv. Nên ghi rõ \"TB fold\" trong tiêu đề cột.")
say("- Bảng 3a.5–3a.7 ghi cột UA là TB fold ± SD nhưng cột chênh lệch là UA gộp; ví dụ cao độ CNN theo người nói "
    "TB fold +0,008 nhưng UA gộp +0,005. Ghi cả hai hoặc nói rõ cột nào là gì.")

# ================================================================== A8
h("## A8. E1: tỉ lệ bị đoán kích động theo ngôn ngữ, nguyên câu so với đoạn 3 giây")
HEADS = ["lowA_neg", "lowA_neu", "lowA_pos", "highA_neg", "highA_neu", "highA_pos"]
r = load("exhubert_neutral_reference.csv")
r["PH"] = r[HEADS[3:]].sum(axis=1)
r["hiA"] = (r.PH > 0.5).astype(float)
say("Nguồn: [exhubert_neutral_reference.csv](exhubert_neutral_reference.csv) (script 18; EXHUBERT.md §5e). "
    "*Bị đoán kích động* = P(arousal cao) = tổng 3 ô highA > 0,5. *P TB* = trung bình P(arousal cao). "
    "Cột \"nguyên câu\" là cả câu, đệm lên 3 giây nếu ngắn hơn; \"3 giây\" là đoạn 3 giây ở giữa.")
say()
rows = []
for st in ["fleurs_en", "fleurs_vi", "fleurs_cmn", "vivos"]:
    g = r[r.set == st]
    fu, cr = g[g.cond == "full"], g[g.cond == "crop3s"]
    rows.append([st, n_(len(fu)), f(fu.duration.median(), 1), pc(fu.hiA.mean()), pc(cr.hiA.mean()),
                 f(fu.PH.mean()), f(cr.PH.mean())])
table(["Tập", "Số clip", "Trung vị độ dài (s)", "Kích động, nguyên câu", "Kích động, 3 giây", "P TB, nguyên câu",
       "P TB, 3 giây"], rows)
fl = r[r.set.str.startswith("fleurs")].copy()
fl["sid"] = fl["clip"].str.split("/").str[0]
common = set.intersection(*[set(g.sid) for _, g in fl.groupby("set")])
say(f"So theo cặp trên **{len(common)} câu FLEURS có ở cả 3 ngôn ngữ** (mỗi câu lấy trung bình các bản đọc của "
    "ngôn ngữ đó; một câu có thể có nhiều người đọc). KTC 95%: bootstrap theo câu, 1.000 lần, "
    "`default_rng(0)`, cùng mẫu cho mọi dòng. EXHUBERT.md ghi +0,10 [+0,04; +0,15] cho vi − en ở đoạn 3 giây "
    "(P TB, bootstrap 2.000 lần nên KTC có thể lệch ở chữ số cuối).")
say()
rng = np.random.default_rng(BOOT_SEED)
cs = sorted(common)
bidx = [rng.integers(0, len(cs), len(cs)) for _ in range(N_BOOT)]
rows = []
for cond, cname in [("full", "nguyên câu"), ("crop3s", "3 giây")]:
    for m, mname in [("hiA", "tỉ lệ kích động"), ("PH", "P TB")]:
        t = fl[(fl.cond == cond) & fl.sid.isin(common)].groupby(["sid", "set"])[m].mean().unstack().loc[cs]
        for a, b in [("fleurs_vi", "fleurs_en"), ("fleurs_cmn", "fleurs_en"), ("fleurs_vi", "fleurs_cmn")]:
            d = (t[a] - t[b]).to_numpy()
            bs = np.array([d[i].mean() for i in bidx])
            lo, hi = np.percentile(bs, [2.5, 97.5])
            rows.append([cname, mname, f"{a[7:]} − {b[7:]}", f(d.mean(), 3, True), ci(lo, hi),
                         pc((d > 0).mean(), 0)])
table(["Điều kiện", "Đại lượng", "So sánh", "Chênh lệch TB", "KTC 95%", "Số câu chênh dương"], rows)
v = r[r.set == "vivos"].copy()
v["spk"] = v["clip"].str.split("_").str[0]
vt = v.pivot_table(index="clip", columns="cond", values="hiA").join(v.groupby("clip").spk.first()) \
    .join(v.groupby("clip").duration.first())
vs = vt.spk.to_numpy()
vspk = pd.unique(vs)
vby = {s: np.where(vs == s)[0] for s in vspk}
rng = np.random.default_rng(BOOT_SEED)
vb = [np.concatenate([vby[s] for s in rng.choice(vspk, len(vspk))]) for _ in range(N_BOOT)]
dv = (vt.crop3s - vt.full).to_numpy()
bs = np.array([dv[i].mean() for i in vb])
long3 = vt.duration.to_numpy() > 3
vf_boot = np.array([vt.full.to_numpy()[i].mean() for i in vb])
vc_boot = np.array([vt.crop3s.to_numpy()[i].mean() for i in vb])
table(["VIVOS (760 câu, 19 người đọc)", "Giá trị", "KTC 95% (bootstrap theo người đọc)"],
      [["Kích động, nguyên câu", pc(vt.full.mean()), f"[{pc(np.percentile(vf_boot, 2.5))}; "
                                                     f"{pc(np.percentile(vf_boot, 97.5))}]"],
       ["Kích động, 3 giây", pc(vt.crop3s.mean()), f"[{pc(np.percentile(vc_boot, 2.5))}; "
                                                   f"{pc(np.percentile(vc_boot, 97.5))}]"],
       ["3 giây − nguyên câu (điểm %)", f(100 * dv.mean(), 1, True), f"[{f(100 * np.percentile(bs, 2.5), 1, True)}; "
                                                       f"{f(100 * np.percentile(bs, 97.5), 1, True)}]"],
       [f"Số câu > 3 giây (chỉ những câu này bị cắt)", f"{n_(long3.sum())} / {n_(len(vt))}", ""],
       ["Kích động trên câu > 3 giây: nguyên câu / 3 giây",
        f"{pc(vt.full.to_numpy()[long3].mean())} / {pc(vt.crop3s.to_numpy()[long3].mean())}", ""]])
say("- Cột *Số câu chênh dương* của dòng \"tỉ lệ kích động\" thấp vì phần lớn câu có chênh lệch đúng bằng 0 "
    "(cả hai ngôn ngữ đều không bị đoán kích động). Chênh lệch dương khi nghe nguyên câu cũng chủ yếu là các "
    "câu bị đoán kích động ở một ngôn ngữ.")
say("- 3a.4 và 4.2 viết \"cùng câu, cùng độ dài, tiếng Việt cao hơn tiếng Anh +0,10\": số này chỉ có ở đoạn 3 giây. "
    "Khi nghe nguyên câu, vi − en gần bằng 0 và KTC chứa 0 ở cả hai đại lượng. VIVOS nguyên câu khác đoạn 3 giây; "
    "câu \"VIVOS 57% so với FLEURS-vi 24%\" là so ở đoạn 3 giây (nguyên câu: VIVOS 51,6%, FLEURS-vi 2,8%).")

# ================================================================== A9
h("## A9. Ma trận nhầm lẫn của `cv_predictions.csv`")
say("Cấu hình (script 04_cv_eval.py): embedding emotion2vec+base cấp câu (`granularity=\"utterance\"`, script 02; "
    "đây là embedding tầng cuối), `StandardScaler` + `LogisticRegression(C=1.0, max_iter=3000)`, **không** cân bằng "
    "lớp, `StratifiedGroupKFold(5, shuffle=True, random_state=42)` (trùng fold của folds_visec.csv: "
    f"{bool((cvp.fold.to_numpy() == folds.fold.to_numpy()).all())}). Đây là baseline ban đầu (UA "
    f"{f(100 * cv_fold.mean(), 2)} ± {f(100 * cv_fold.std(ddof=1), 2)} TB fold), không phải cấu hình C = 0,1 "
    "cân bằng lớp của bảng 2.1.")
say()
cm = confusion(cv_y, cv_p)
cmr = cm / cm.sum(1, keepdims=True)
table(["Thật \\ đoán (%)"] + CLASSES + ["n"],
      [[c] + [f(100 * x, 1) for x in cmr[i]] + [n_(cm[i].sum())] for i, c in enumerate(CLASSES)])
off = [(cm[i, j], CLASSES[i], CLASSES[j]) for i in range(K) for j in range(K) if i != j]
off.sort(reverse=True)
say("- Ba ô nhầm lẫn nhiều nhất (số câu): " + "; ".join(f"{a} → {b}: {n_(n)}" for n, a, b in off[:3]) + ".")
say(f"- happy → neutral: {n_(cm[1, 2])} câu ({pc(cmr[1, 2])} câu happy); neutral → happy: {n_(cm[2, 1])} câu "
    f"({pc(cmr[2, 1])} câu neutral).")

# ================================================================== B1
h("## B1. Phần 4.1: ma trận nhầm lẫn, lỗi nhầm mức kích động, giới tính và vùng miền")
for key in ("ExH", "ENS_vi"):
    cm = confusion(y, S[key]["p"])
    cmr = cm / cm.sum(1, keepdims=True)
    say(f"**{LABEL[key]}** (hàng = nhãn thật, %, gộp 5 fold):")
    say()
    table(["Thật \\ đoán"] + CLASSES, [[c] + [f(100 * x, 1) for x in cmr[i]] for i, c in enumerate(CLASSES)])
rows = []
for key in ("ExH", "vi", "ENS_vi"):
    p = S[key]["p"]
    for nm, m in [("mọi người nói", np.ones(N, bool)), ("bỏ spk 0", keep0)]:
        yy, pp = y[m], p[m]
        err = yy != pp
        share = float((HIGH[yy[err]] != HIGH[pp[err]]).mean())
        # null 2: wrong predictions follow the model's own predicted-class mix (true class excluded)
        cmm = confusion(yy, pp).astype(float)
        exp = 0.0
        for i in range(K):
            w = cmm[:, :].sum(0).copy()
            w[i] = 0
            w = w / w.sum()
            exp += err[yy == i].sum() * sum(w[j] for j in range(K) if HIGH[j] != HIGH[i])
        rows.append([LABEL[key], nm, n_(err.sum()), pc(share), "66,7%", pc(exp / err.sum())])
table(["Hệ thống", "Tập câu", "Số câu sai", "Lỗi nhầm mức kích động", "Kỳ vọng nếu sai đều 3 lớp",
       "Kỳ vọng nếu sai theo tỉ lệ dự đoán của model"], rows)
say("- Kích động cao = angry, happy; thấp = neutral, sad. Với mỗi nhãn thật, 2 trong 3 lớp sai khác mức kích "
    "động, nên sai ngẫu nhiên đều cho 2/3. Cột cuối là mức kỳ vọng khi lỗi phân bố theo tỉ lệ các lớp mà model đoán "
    "(bỏ lớp đúng). Tỉ lệ đo được (61–65%) **thấp hơn** cả hai mức kỳ vọng, nên câu \"khoảng 61–63% lỗi là nhầm "
    "mức kích động\" không cho thấy model yếu riêng ở trục kích động; lỗi hơi nghiêng về nhầm *cùng* mức kích động "
    "(happy ↔ angry, neutral ↔ sad).")
rows = []
for col, vals, arr in [("Giới tính", ["female", "male"], gender), ("Vùng miền", ["north", "mid", "south"], accent)]:
    for vv in vals:
        m = arr == vv
        m0 = m & keep0
        rows.append([col, vv, f"{n_(m.sum())} / {len(np.unique(spk[m]))}", f(ua(y[m], S['ExH']['p'][m])),
                     f(ua(y[m], S['ENS_vi']['p'][m])), f"{n_(m0.sum())} / {len(np.unique(spk[m0]))}",
                     f(ua(y[m0], S['ExH']['p'][m0])), f(ua(y[m0], S['ENS_vi']['p'][m0]))])
table(["Nhóm", "Giá trị", "Câu / người nói", "UA ExHuBERT", "UA bản ghép", "Bỏ spk 0: câu / người nói",
       "UA ExHuBERT bỏ spk 0", "UA bản ghép bỏ spk 0"], rows)
g_multi = sorted(int(s) for s, n in pd.Series(gender).groupby(spk).nunique().items() if n > 1)
a_multi = sorted(int(s) for s, n in pd.Series(accent).groupby(spk).nunique().items() if n > 1)
say(f"- Nhãn giới tính và vùng miền là nhãn theo câu (cột gender/accent của file preds = manifest). Người nói "
    f"mang cả hai giới tính: {g_multi}; mang nhiều vùng miền: {a_multi}; nên số người nói ở các nhóm cộng lại "
    "lớn hơn 147. Speaker 0 = nữ, miền Nam, nên số \"nữ\" và \"Nam\" khi còn speaker 0 chủ yếu là speaker 0.")
say("- Báo cáo 4.1 ghi \"theo vùng miền (bản ghép): Bắc 0,63, Trung 0,60, Nam 0,59\" và \"nữ 0,60, nam 0,62\" "
    "mà không ghi model; bảng trên cho cả hai model.")

# ================================================================== B2
h("## B2. Phần 4.2: kiểm từng nguyên nhân")
say("### (a) Speaker 0: recall từng lớp ở fold 0 (riêng speaker 0) và ở fold 1–4")
say()
rows = []
for key in ("ExH", "vi"):
    p = S[key]["p"]
    m0, m1 = fold == 0, fold != 0
    rows.append([LABEL[key], "fold 0 (spk 0)"] + [f(x) for x in recall(y[m0], p[m0])] + [f(ua(y[m0], p[m0]))])
    rows.append([LABEL[key], "fold 1–4 (gộp)"] + [f(x) for x in recall(y[m1], p[m1])] + [f(ua(y[m1], p[m1]))])
table(["Hệ thống", "Tập", "angry", "happy", "neutral", "sad", "UA"], rows)
cnt0 = [int(((fold == 0) & (y == c)).sum()) for c in range(K)]
say(f"- Fold 0 có {', '.join(f'{c} {n_(n)}' for c, n in zip(CLASSES, cnt0))} câu. Train của fold 0 chỉ có "
    f"{n_(train_angry0[1])} câu angry (sau khi tách val), so với khoảng 1.300 ở các fold khác.")
say()
say("### (b) ExHuBERT đã fine-tune có còn thiên về kích động cao không? (E1 là zero-shot)")
say()
rows = []
for nm, p in [("ExHuBERT fine-tune", S["ExH"]["p"]), ("wav2vec2-vi", S["vi"]["p"]),
              ("bản ghép", S["ENS_vi"]["p"]), ("ExHuBERT zero-shot (pred4)", zs_p)]:
    rows.append([nm, pc(HIGH[p].mean()), pc(HIGH[y].mean()), pc(HIGH[p[keep0]].mean()), pc(HIGH[y[keep0]].mean()),
                 pc(HIGH[p[y == 2]].mean()), pc(HIGH[p[y == 3]].mean())])
table(["Hệ thống", "Đoán kích động cao", "Thật", "Đoán, bỏ spk 0", "Thật, bỏ spk 0",
       "Câu neutral bị đoán kích động cao", "Câu sad bị đoán kích động cao"], rows)
say("- Nếu tỉ lệ đoán kích động cao của model đã fine-tune xấp xỉ tỉ lệ thật thì lệch kích động của E1 "
    "(zero-shot) không còn là nguyên nhân cho lỗi của model fine-tune.")
say()
say("### (c) UA theo độ dài câu")
say()
say("Độ dài: cột `duration` của `exhubert_zeroshot.csv` (= data/manifest.csv). Bin (lo, hi].")
say()
dbin = pd.cut(dur, DUR_BINS, labels=False, right=True)
rows = []
for key in ("ExH", "vi", "ENS_vi"):
    p = S[key]["p"]
    for b, nm in enumerate(DUR_NAMES):
        m = dbin == b
        m0 = m & keep0
        rows.append([LABEL[key], nm, n_(m.sum()), pc((spk[m] == 0).mean(), 0), f(ua(y[m], p[m])), n_(m0.sum()),
                     f(ua(y[m0], p[m0]))])
table(["Hệ thống", "Độ dài", "Số câu", "Tỉ lệ spk 0", "UA", "Số câu bỏ spk 0", "UA bỏ spk 0"], rows)
say("Chênh UA nhóm ≤ 1,5 s − nhóm (1,5; 3] s, KTC 95% bootstrap theo người nói (1.000 lần, `default_rng(0)`; "
    "mỗi tập câu một lần rút, cùng mẫu cho các hệ thống):")
say()
short, mid = dur <= 1.5, (dur > 1.5) & (dur <= 3)
rows = []
for nm, m in [("mọi người nói", np.ones(N, bool)), ("bỏ spk 0", keep0)]:
    sp_m = pd.unique(spk[m])
    byb = {s: np.where(m & (spk == s))[0] for s in sp_m}
    rng = np.random.default_rng(BOOT_SEED)
    bb = [np.concatenate([byb[s] for s in rng.choice(sp_m, len(sp_m))]) for _ in range(N_BOOT)]
    for key in ("ExH", "vi", "ENS_vi"):
        p = S[key]["p"]
        pt = ua(y[m & short], p[m & short]) - ua(y[m & mid], p[m & mid])
        bs = []
        for i in bb:
            i_s, i_m = i[short[i]], i[mid[i]]
            bs.append(ua(y[i_s], p[i_s]) - ua(y[i_m], p[i_m]))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        rows.append([nm, LABEL[key], f(pt, 3, True), ci(lo, hi)])
table(["Tập câu", "Hệ thống", "UA(≤ 1,5 s) − UA(1,5–3 s)", "KTC 95%"], rows)
cls_mix = pd.crosstab(dbin, A.emotion.to_numpy(), normalize="index")
say("Phân bố lớp theo bin độ dài (%, mọi người nói): " + "; ".join(
    f"{DUR_NAMES[b]}: " + ", ".join(f"{c} {f(100 * cls_mix.loc[b, c], 0)}" for c in CLASSES) for b in cls_mix.index) + ".")
say()
say("**Sửa phần đệm trên câu ngắn (3 seed, sau ngày nộp).** UA trên câu ≤ 1,5 s của B0/B1 (ExHuBERT đệm / "
    "`masked_mean`) và B0'/B2 (wav2vec2-vi đệm / không đệm), file `*_last[_seed<s>]_preds.csv`:")
say()


def tag(s):
    return "" if s == 42 else f"_seed{s}"


SEEDS = [42, 1, 2]
RUNS3 = {"B0": "exhubert_finetune_last", "B1": "exhubert_finetune_pool_masked_mean_last",
         "B0'": "w2v2_vi_finetune_last", "B2": "w2v2_vi_finetune_pool_masked_mean_last",
         "EN": "w2v2_en_finetune_pool_masked_mean_last"}
S3 = {s: {k: system(f"{v}{tag(s)}_preds.csv") for k, v in RUNS3.items()} for s in SEEDS}
rows = []
for s in SEEDS:
    u = {k: ua(y[short], S3[s][k]["p"][short]) for k in ("B0", "B1", "B0'", "B2")}
    u0 = {k: ua(y[short & keep0], S3[s][k]["p"][short & keep0]) for k in ("B0", "B1", "B0'", "B2")}
    rows.append([str(s)] + [f(u[k]) for k in ("B0", "B1", "B0'", "B2")] +
                [f(u["B1"] - u["B0"], 3, True), f(u["B2"] - u["B0'"], 3, True),
                 f(u0["B1"] - u0["B0"], 3, True), f(u0["B2"] - u0["B0'"], 3, True)])
table(["Seed", "B0", "B1", "B0'", "B2", "B1 − B0", "B2 − B0'", "B1 − B0 bỏ spk 0", "B2 − B0' bỏ spk 0"], rows)
say()
say("### (d) Chọn epoch: tương quan UA validation – UA test theo fold")
say()
rows = []
for key in ("ExH", "vi", "en", "pitch_lin_utt", "pitch_cnn_utt", "pitch_cnn_spk"):
    d = S[key]["df"]
    val = d.groupby("fold").best_val_UA.agg(["first", "nunique"])
    t = fold_ua(S[key]["p"])
    vv = val["first"].to_numpy()
    r_, p_ = stats.pearsonr(vv, t)
    r4, _ = stats.pearsonr(vv[1:], t[1:])
    rows.append([LABEL.get(key, key), " / ".join(f(x) for x in vv), " / ".join(f(x) for x in t), f(r_, 2, True),
                 f(p_, 2), f(stats.spearmanr(vv, t)[0], 2, True), f(r4, 2, True)])
table(["Hệ thống", "UA val (fold 0–4)", "UA test (fold 0–4)", "Pearson r", "p", "Spearman", "r bỏ fold 0 (n = 4)"],
      rows)
say("- Mỗi fold chỉ có **một** số `best_val_UA` (UA validation của epoch được giữ, hằng số trong fold). File "
    "preds không lưu UA validation và UA test của từng epoch, nên **không so được các epoch trong cùng một fold**; "
    "tương quan giữa 5 fold (5 điểm, fold 0 khác hẳn các fold kia) không trả lời câu \"chọn epoch theo validation "
    "có tác dụng không\". Muốn trả lời cần log từng epoch (Kaggle) hoặc chạy lại với dự đoán test mỗi epoch.")

# ================================================================== B5
h("## B5. Oracle và ECE")
say("Oracle = đúng nếu ít nhất một trong hai model đúng (dự đoán oracle: lấy đáp án của model đúng). "
    "Accuracy là tỉ lệ câu đúng, UA là trung bình recall 4 lớp.")
say()
rows = []
for a, b in [("ExH", "vi"), ("ExH", "en")]:
    ca, cb = S[a]["p"] == y, S[b]["p"] == y
    orc = np.where(ca, S[a]["p"], S[b]["p"])
    ens = avg(S[a], S[b], "")["p"]
    rows.append([f"{LABEL[a]} + {LABEL[b]}", pc((ca & ~cb).mean()), pc((~ca & cb).mean()), pc((~ca & ~cb).mean()),
                 pc((S[a]["p"] != S[b]["p"]).mean()), f((ca | cb).mean()), f(ua(y, orc)),
                 f(max(ca.mean(), cb.mean())), f((ens == y).mean()), f(ua(y, ens))])
table(["Cặp", "Chỉ A đúng", "Chỉ B đúng", "Cả hai sai", "Bất đồng", "Oracle accuracy", "Oracle UA",
       "Accuracy model đơn tốt hơn", "Accuracy bản ghép", "UA bản ghép"], rows)
say("- Cặp ExHuBERT + en có oracle gần bằng cặp + vi, dù ghép với en gần như không hơn ExHuBERT (A3). Oracle "
    "chỉ đo mức bất đồng, không phải bằng chứng hai model bổ sung cho nhau.")
say()
rows = []
for key in ("ExH", "vi", "en", "ENS_vi", "ENS_en"):
    Pm = S[key]["P"]
    rows.append([LABEL[key], f(ece(Pm, y)), f(Pm.max(1).mean()), f((Pm.argmax(1) == y).mean()),
                 pc(((Pm.argmax(1) != y) & (Pm.max(1) > 0.8)).mean())])
table(["Hệ thống", "ECE (10 bin)", "Độ tin cậy TB", "Accuracy", "Sai với độ tin cậy > 0,8 (% mọi câu)"], rows)
say("- Trung bình hai phân phối xác suất làm độ tin cậy giảm một cách cơ học, nên ECE giảm ở cả hai cặp. ECE giảm "
    "không phải bằng chứng về tính bổ sung.")

# ================================================================== post-submission
h("## Kết quả sau ngày nộp (3 seed: 42, 1, 2)")
say("Tóm tắt từ kế hoạch thí nghiệm của nhóm (PROPOSAL) §5.3–5.7, kế hoạch thử stacking/router (PILOT_AB), "
    "kế hoạch đối chứng (PLAN_C) và các bảng trong `code/results/`. Các số đánh dấu **(tính lại)** được "
    "script này tính lại từ file preds; số khác đọc thẳng từ CSV nguồn ghi bên cạnh. Bootstrap của mục này theo "
    "`29_seeds_compare.py` (người nói theo `np.unique`, một rng `default_rng(0)` lần lượt cho ba góc nhìn), nên KTC "
    "trùng `step5_*.csv`. Ký hiệu: B0 ExHuBERT đệm, B1 ExHuBERT `masked_mean`, B0' wav2vec2-vi đệm, B2 wav2vec2-vi "
    "không đệm, EN wav2vec2-en không đệm (`w2v2_en_finetune_pool_masked_mean_last`), B2' = B0 + B0', B3 = B1 + B2, "
    "B3-en = B1 + EN (trung bình xác suất).")
say()
VIEWS = {"all": np.unique(spk), "no_spk0": np.unique(spk[spk != 0]), "folds0234": np.unique(spk[fold != SELECTION_FOLD])}
by_sorted = {s: np.where(spk == s)[0] for s in np.unique(spk)}
rng = np.random.default_rng(BOOT_SEED)
BOOT3 = {n: [np.concatenate([by_sorted[s] for s in rng.choice(sp, len(sp))]) for _ in range(N_BOOT)]
         for n, sp in VIEWS.items()}
ROWS3 = {n: np.concatenate([by_sorted[s] for s in sp]) for n, sp in VIEWS.items()}
VNAME = {"all": "toàn bộ", "no_spk0": "bỏ spk 0", "folds0234": "fold 0, 2, 3, 4"}
for s in SEEDS:
    S3[s]["B2'"] = avg(S3[s]["B0"], S3[s]["B0'"], "B2'")
    S3[s]["B3"] = avg(S3[s]["B1"], S3[s]["B2"], "B3")
    S3[s]["B3-en"] = avg(S3[s]["B1"], S3[s]["EN"], "B3-en")
ssys = load("step5_seed_systems.csv").set_index("system")
rows = []
for k in ["B0", "B1", "B0'", "B2", "EN", "B2'", "B3", "B3-en"]:
    v = [ua(y, S3[s][k]["p"]) for s in SEEDS]
    v0 = [ua(y[keep0], S3[s][k]["p"][keep0]) for s in SEEDS]
    ref = (" / ".join(f(ssys.loc[k, f"UA_all_seed{s}"]) for s in SEEDS)) if k in ssys.index else "— (file mới)"
    rows.append([k, " / ".join(f(x) for x in v), f(np.mean(v)) + " ± " + f(np.std(v, ddof=1)), f(np.mean(v0)), ref])
table(["Hệ thống", "UA gộp seed 42 / 1 / 2 (tính lại)", "Mean ± SD", "Bỏ spk 0 (mean)", "step5_seed_systems.csv"], rows)
say("- `w2v2_en_finetune_pool_masked_mean_last_seed1/2_preds.csv` là file mới (chưa có trong PROPOSAL 5.5, nơi "
    "ghi \"B4-en chỉ có seed 42\"); HANDOFF.md §5 đã dùng chúng (0,551 / 0,543 / 0,537).")
say()


def gain_vs_better(Pa, Pb, rows_idx):
    """UA of the probability average minus the better member, on the given rows."""
    pe = ((Pa + Pb) / 2).argmax(1)
    ya = y[rows_idx]
    return ua(ya, pe[rows_idx]) - max(ua(ya, Pa.argmax(1)[rows_idx]), ua(ya, Pb.argmax(1)[rows_idx]))


def diff_ci(pa, pb, view):
    rws = ROWS3[view]
    pt = ua(y[rws], pa[rws]) - ua(y[rws], pb[rws])
    bs = np.array([ua(y[i], pa[i]) - ua(y[i], pb[i]) for i in BOOT3[view]])
    return pt, *np.percentile(bs, [2.5, 97.5])


say("**Ghép − model tốt hơn trong cặp** (tính lại; model tốt hơn chọn theo UA gộp trên đúng tập câu của góc nhìn; "
    "KTC cho seed đó, model tốt hơn cố định):")
say()
rows = []
for ens_k, (a_k, b_k), nm in [("B3", ("B1", "B2"), "ExHuBERT + vi (B3)"), ("B3-en", ("B1", "EN"), "ExHuBERT + en (B3-en)"),
                              ("B2'", ("B0", "B0'"), "ExHuBERT + vi, đệm (B2')")]:
    for view in VIEWS:
        cells, gs = [], []
        for s in SEEDS:
            rws = ROWS3[view]
            ua_a, ua_b = ua(y[rws], S3[s][a_k]["p"][rws]), ua(y[rws], S3[s][b_k]["p"][rws])
            better = a_k if ua_a >= ua_b else b_k
            pt, lo, hi = diff_ci(S3[s][ens_k]["p"], S3[s][better]["p"], view)
            gs.append(pt)
            cells.append(f"{f(pt, 3, True)} {ci(lo, hi)} ({better})")
        rows.append([nm, VNAME[view]] + cells + [f(np.mean(gs), 3, True) + " ± " + f(np.std(gs, ddof=1))])
table(["Cặp", "Góc nhìn", "Seed 42", "Seed 1", "Seed 2", "Mean ± SD"], rows)
say("- Nguồn đối chiếu: `step5_seed_pairs.csv` (B3 − B2, B2' − B0'); dòng B3-en là tính mới từ file preds.")
say()
say("**Ensemble hai seed của cùng encoder − model tốt hơn** (tính lại; đối chứng hậu kiểm của PILOT_AB.md):")
say()
pairs = [(a, b) for i, a in enumerate(SEEDS) for b in SEEDS[i + 1:]]
rows, same_all = [], {}
for enc, nm in [("B1", "ExHuBERT `masked_mean`"), ("B2", "wav2vec2-vi không đệm"), ("EN", "wav2vec2-en không đệm")]:
    for a, b in pairs:
        Pa, Pb = S3[a][enc]["P"], S3[b][enc]["P"]
        g = {v: gain_vs_better(Pa, Pb, ROWS3[v]) for v in VIEWS}
        same_all[(enc, a, b)] = g
        rows.append([nm, f"{a} + {b}", pc((Pa.argmax(1) != Pb.argmax(1)).mean()), f(g["all"], 3, True),
                     f(g["no_spk0"], 3, True), f(g["folds0234"], 3, True)])
cross = {}
for s in SEEDS:
    Pa, Pb = S3[s]["B1"]["P"], S3[s]["B2"]["P"]
    cross[s] = {v: gain_vs_better(Pa, Pb, ROWS3[v]) for v in VIEWS}
    rows.append(["khác encoder: ExHuBERT + vi", f"seed {s}", pc((Pa.argmax(1) != Pb.argmax(1)).mean()),
                 f(cross[s]["all"], 3, True), f(cross[s]["no_spk0"], 3, True), f(cross[s]["folds0234"], 3, True)])
table(["Encoder", "Cặp seed", "Bất đồng", "Toàn bộ", "Bỏ spk 0", "Fold 0, 2, 3, 4"], rows)
g6 = [same_all[(e, a, b)]["all"] for e in ("B1", "B2") for a, b in pairs]
say(f"- 6 cặp ExHuBERT + wav2vec2-vi (như PILOT_AB): mean {f(np.mean(g6), 3, True)}, min {f(min(g6), 3, True)}, "
    f"max {f(max(g6), 3, True)} (PILOT_AB/HANDOFF: +0,000, −0,013 … +0,008).")
# pre-registered Delta (check only: 3 seeds, retrospective)
dl = {}
for view in VIEWS:
    dl[view] = np.mean([cross[s][view] for s in SEEDS]) - np.mean(
        [same_all[(e, a, b)][view] for e in ("B1", "B2") for a, b in pairs])
# bootstrap Δ on the "all" view: every gain recomputed on the same resample (the better member re-picked on it)
bsd = []
for i in BOOT3["all"]:
    yy = y[i]

    def g(Pa, Pb):
        pe = ((Pa[i] + Pb[i]) / 2).argmax(1)
        return ua(yy, pe) - max(ua(yy, Pa[i].argmax(1)), ua(yy, Pb[i].argmax(1)))

    gc = np.mean([g(S3[s]["B1"]["P"], S3[s]["B2"]["P"]) for s in SEEDS])
    gsm = np.mean([g(S3[a][e]["P"], S3[b][e]["P"]) for e in ("B1", "B2") for a, b in pairs])
    bsd.append(gc - gsm)
lo, hi = np.percentile(bsd, [2.5, 97.5])
say(f"- Kiểm nhanh đại lượng Δ của PLAN_C.md (mức tăng khác encoder − mức tăng cùng encoder; chỉ 3 seed, hồi cứu, "
    f"chưa phải số chính thức): toàn bộ {f(dl['all'], 3, True)} {ci(lo, hi)}, bỏ spk 0 {f(dl['no_spk0'], 3, True)}, "
    f"fold 0, 2, 3, 4 {f(dl['folds0234'], 3, True)}. KTC: bootstrap theo người nói, mỗi lần tính lại mọi mức tăng "
    "(chọn lại model tốt hơn) trên cùng mẫu.")
say()
say("**Sửa phần đệm theo seed** (`step5_seed_pairs.csv`; tính lại điểm giữa):")
say()
sp5 = load("step5_seed_pairs.csv")
rows = []
for sysk, refk, nm in [("B1", "B0", "B1 − B0 (ExHuBERT, layer norm)"), ("B2", "B0'", "B2 − B0' (wav2vec2-vi, group norm)"),
                       ("B3", "B2'", "B3 − B2' (khi ghép)")]:
    rr = sp5[(sp5.system == sysk) & (sp5.reference == refk)].iloc[0]
    rec = [ua(y, S3[s][sysk]["p"]) - ua(y, S3[s][refk]["p"]) for s in SEEDS]
    rows.append([nm, " / ".join(f(rr[f"diff_all_seed{s}"], 3, True) for s in SEEDS),
                 " / ".join(f(x, 3, True) for x in rec),
                 f(rr.diff_all_mean, 3, True) + " ± " + f(rr.diff_all_sd), f"{int(rr.diff_all_positive_seeds)}/3",
                 f"{int(rr.diff_all_ci_above0_seeds)}/3", "hơn" if rr.beats else "không qua quy tắc"])
table(["So sánh", "Seed 42 / 1 / 2 (CSV)", "Tính lại", "Mean ± SD", "Dương ở", "KTC > 0 ở", "Theo quy tắc 3.6"],
      rows)
say("**Ghép đặc trưng (concat + MLP, B4) so với trung bình xác suất và model đơn** (`step5_fusion_seed_pairs.csv`; "
    "B4 − B3r tính lại từ `fusion_train_B4*_preds.csv`, `fusion_recomputed_B3r*_preds.csv`):")
say()
fsp = load("step5_fusion_seed_pairs.csv")
rows = []
for _, rr in fsp.iterrows():
    rows.append([rr.train_on, f"{rr.system} − {rr.reference}", " / ".join(f(rr[f"diff_all_seed{s}"], 3, True) for s in SEEDS),
                 f(rr.diff_all_mean, 3, True) + " ± " + f(rr.diff_all_sd), f"{int(rr.diff_all_positive_seeds)}/3",
                 f"{int(rr.diff_all_ci_above0_seeds)}/3", "hơn" if rr.beats else "không qua quy tắc"])
table(["Train đầu trên", "So sánh", "Seed 42 / 1 / 2", "Mean ± SD", "Dương ở", "KTC > 0 ở", "Kết luận"], rows)
rec = []
for s in SEEDS:
    b4 = system(f"fusion_train_B4{tag(s)}_preds.csv")
    b3r = system(f"fusion_recomputed_B3r{tag(s)}_preds.csv")
    rec.append(ua(y, b4["p"]) - ua(y, b3r["p"]))
say(f"- Tính lại B4 − B3r (train): {' / '.join(f(x, 3, True) for x in rec)}.")
say()
say("**Stacking, router, trung bình có trọng số, chuẩn hoá theo người nói** (`pilot_ab_pairs.csv`, PILOT_AB.md; "
    "dự đoán của các hệ thống này không được lưu nên không tính lại được):")
say()
pab = load("pilot_ab_pairs.csv")
NM = {"A1": "trung bình có trọng số (cross-fit)", "A2": "stacking (LogisticRegression)", "A3": "router",
      "B3-sn": "chuẩn hoá người nói, mức xác suất", "B4-sn": "chuẩn hoá người nói, mức embedding",
      "B4": "ghép đặc trưng (train lại trong script 33)"}
rows = []
for _, rr in pab[pab.reference == "B3"].drop_duplicates("system").iterrows():
    rows.append([f"{rr.system} − B3", NM.get(rr.system, ""), " / ".join(f(rr[f"diff_all_seed{s}"], 3, True) for s in SEEDS),
                 f(rr.diff_all_mean, 3, True), f(rr.diff_no_spk0_mean, 3, True), f(rr.diff_folds0234_mean, 3, True),
                 f"{int(rr.diff_all_ci_above0_seeds)}/3"])
table(["So sánh", "Hệ thống", "Seed 42 / 1 / 2", "Mean (toàn bộ)", "Mean bỏ spk 0", "Mean fold 0, 2, 3, 4", "KTC > 0 ở"],
      rows)
say("- Tiêu chí chốt trước (PILOT_AB.md): thành kết quả chính chỉ khi ≥ +0,03 so với B3, dương ở mọi seed trên cả "
    "3 góc nhìn. Không hệ thống nào đạt; chuẩn hoá theo người nói kém rõ (khoảng −0,07 ở mức xác suất).")

with open(OUT, "w", encoding="utf-8") as fh:
    fh.write("\n".join(L).rstrip() + "\n")
print(f"wrote {OUT} ({len(L)} lines)")
