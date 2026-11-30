"""Course report (Part 4 and 3b), two CPU checks on saved predictions; no model is run except the
app's v1 classifier on stored embeddings.

1. Temperature scaling of the 1-seed 5-fold systems (ExHuBERT, wav2vec2-vi, wav2vec2-en, ensemble):
   p_T = softmax(log p / T). Cross-fitted by fold: T for test fold k is fitted (minimum NLL) on the
   predictions of the other four folds, i.e. on other speakers, then applied to fold k. Argmax and
   so UA do not change; reports ECE (10 bins, as script 34), NLL and the share of utterances that
   are wrong with confidence > 0.8, before and after. The mean T of ExHuBERT is then applied, as a
   transfer check, to the app's v2 model on the 304 short utterances of speakers 2 and 15
   (short_ua_A_vs_B.csv, input A as in the app); that model differs from the 5-fold models
   (3 epochs, no validation), so this only shows whether one T carries over.
2. App v1 (code/models/four_class.joblib, emotion2vec+base last layer, trained without speakers 2
   and 15) on the same 304 utterances, from the whole-utterance embeddings in
   data/embeddings/emotion2vec_base.npz (script 02, same encoder as the app). v2 in
   short_ua_A_vs_B.csv also scores the whole utterance. Paired bootstrap by utterance (1,000, rng 0)
   for v2 - v1. Also v1 recall of angry for all utterances of speakers 2 and 15 (3b.5).
2b. App ensemble mode on the same 304 utterances: mean of v1 and v2 probabilities. The plan was to
   average v1 with the temperature-scaled v2 (so that an overconfident v2 would not dominate); on these
   304 utterances the plain mean was better in both UA and ECE (the scaled v2 is so flat that the mean
   becomes underconfident), so the app uses the plain mean. That choice was made after seeing these
   utterances. Paired bootstrap as in 2.
Run: python code/scripts/51_report_calibration_v1.py   (CPU, seconds)
Writes code/results/report_calibration_v1.md.
"""
import os

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(CODE, "results")
NPZ = os.path.join(os.path.dirname(CODE), "data", "embeddings", "emotion2vec_base.npz")
CLASSES = ["angry", "happy", "neutral", "sad"]
P_COLS = [f"p_{c}" for c in CLASSES]
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def ece(P, y, bins=10):  # same definition as script 34
    conf, hit = P.max(1), P.argmax(1) == y
    b = np.clip(np.ceil(conf * bins).astype(int) - 1, 0, bins - 1)
    return float(sum((b == k).sum() * abs(hit[b == k].mean() - conf[b == k].mean())
                     for k in range(bins) if (b == k).any()) / len(y))


def scale(P, T):
    z = np.log(np.clip(P, 1e-12, 1)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(P, y):
    return float(-np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1)).mean())


def fit_T(P, y):
    return minimize_scalar(lambda T: nll(scale(P, T), y), bounds=(0.05, 10), method="bounded").x


def ua(y, p):
    return float(np.mean([(p[y == c] == c).mean() for c in range(4)]))


def wrong_conf(P, y):
    return float(((P.argmax(1) != y) & (P.max(1) > 0.8)).mean())


# ---------------------------------------------------------------- 1. temperature scaling
SYSTEMS = [("ExHuBERT", "exhubert_finetune_preds.csv"), ("wav2vec2-vi", "w2v2_vi_finetune_preds.csv"),
           ("wav2vec2-en", "w2v2_en_finetune_preds.csv"), ("Bản ghép ExHuBERT + vi", "ensemble_exhubert_w2v2vi_preds.csv")]
say("# Hiệu chỉnh nhiệt độ và app v1 trên 304 câu (script 51)")
say()
say("## 1. Hiệu chỉnh nhiệt độ (temperature scaling), 1 seed, 5 fold theo người nói")
say("T của fold k được chọn (NLL nhỏ nhất) trên dự đoán của 4 fold còn lại, tức là trên người nói khác, rồi áp vào fold k. "
    "Argmax không đổi nên UA không đổi.")
say()
say("| Hệ thống | T (5 fold) | ECE trước → sau | NLL trước → sau | Độ tin cậy TB trước → sau | Accuracy | Sai với độ tin cậy > 0,8 (% mọi câu) trước → sau | UA gộp |")
say("|---|---|---|---|---|---|---|---|")
T_exh = None
for name, f in SYSTEMS:
    d = pd.read_csv(os.path.join(RESULTS, f)).sort_values("idx")
    y = d.emotion.map(CLASSES.index).values
    P = d[P_COLS].values
    P = P / P.sum(1, keepdims=True)
    PT, Ts = np.empty_like(P), []
    for k in sorted(d.fold.unique()):
        te = (d.fold == k).values
        T = fit_T(P[~te], y[~te])
        Ts.append(T)
        PT[te] = scale(P[te], T)
    assert (PT.argmax(1) == P.argmax(1)).all()
    if name == "ExHuBERT":
        T_exh = float(np.mean(Ts))
    say(f"| {name} | {min(Ts):.2f}–{max(Ts):.2f} | {ece(P, y):.3f} → **{ece(PT, y):.3f}** | {nll(P, y):.3f} → {nll(PT, y):.3f} | "
        f"{P.max(1).mean():.3f} → {PT.max(1).mean():.3f} | {(P.argmax(1) == y).mean():.3f} | "
        f"{100 * wrong_conf(P, y):.1f}% → {100 * wrong_conf(PT, y):.1f}% | {ua(y, P.argmax(1)):.3f} |")
say()
say("- T > 1 nghĩa là model tự tin quá mức; chia log-xác suất cho T làm phân phối phẳng hơn.")

# transfer to the app's v2 model on the 304 short utterances
s = pd.read_csv(os.path.join(RESULTS, "short_ua_A_vs_B.csv"))
ys = s.label.map(CLASSES.index).values
PA = s[[f"pA_{c}" for c in CLASSES]].values
PA = PA / PA.sum(1, keepdims=True)
PAT = scale(PA, T_exh)
say()
say(f"**Áp T = {T_exh:.2f} (trung bình 5 fold của ExHuBERT) cho model v2 của app**, 304 câu < 3 giây của speaker 2 và 15 "
    "(model app khác model 5 fold: 3 epoch, không validation):")
say()
say("| | ECE | NLL | Độ tin cậy TB | Sai với độ tin cậy > 0,8 |")
say("|---|---|---|---|---|")
say(f"| v2, chưa hiệu chỉnh | {ece(PA, ys):.3f} | {nll(PA, ys):.3f} | {PA.max(1).mean():.3f} | {100 * wrong_conf(PA, ys):.1f}% |")
say(f"| v2, T = {T_exh:.2f} | {ece(PAT, ys):.3f} | {nll(PAT, ys):.3f} | {PAT.max(1).mean():.3f} | {100 * wrong_conf(PAT, ys):.1f}% |")
say(f"- Accuracy của v2 trên 304 câu: {(PA.argmax(1) == ys).mean():.3f}. Chỉ 2 người nói, nên đây là kiểm tra sơ bộ.")

# ---------------------------------------------------------------- 2. app v1 on the same 304 utterances
z = np.load(NPZ, allow_pickle=True)
emb = pd.DataFrame(z["embeddings"], index=z["idx"])
clf = joblib.load(os.path.join(CODE, "models", "four_class.joblib"))
assert list(clf.classes_) == CLASSES, clf.classes_
s["idx"] = s.file.str.replace("\\", "/", regex=False).str.extract(r"(\d+)\.wav$")[0].astype(int)
man = pd.read_csv(os.path.join(os.path.dirname(CODE), "data", "manifest.csv")).set_index("idx")
assert (man.loc[s.idx, "emotion"].values == s.label.values).all()
P1 = clf.predict_proba(emb.loc[s.idx].values)
p1, p2 = P1.argmax(1), PA.argmax(1)
ua1, ua2 = ua(ys, p1), ua(ys, p2)
rng = np.random.default_rng(0)
boot = []
for _ in range(1000):
    i = rng.integers(0, len(ys), len(ys))
    if len(np.unique(ys[i])) == 4:
        boot.append(ua(ys[i], p2[i]) - ua(ys[i], p1[i]))
lo, hi = np.percentile(boot, [2.5, 97.5])
say()
say("## 2. App v1 trên cùng 304 câu (embedding nguyên câu, như cách đo v2)")
say()
say("| Chế độ | UA | Accuracy | ECE | Sai với độ tin cậy > 0,8 |")
say("|---|---|---|---|---|")
say(f"| v1 (emotion2vec + LogisticRegression) | {ua1:.3f} | {(p1 == ys).mean():.3f} | {ece(P1, ys):.3f} | {100 * wrong_conf(P1, ys):.1f}% |")
say(f"| v2 (ExHuBERT fine-tune, input A) | {ua2:.3f} | {(p2 == ys).mean():.3f} | {ece(PA, ys):.3f} | {100 * wrong_conf(PA, ys):.1f}% |")
say()
say(f"- v2 − v1 = {ua2 - ua1:+.3f} UA, KTC 95% [{lo:+.3f}; {hi:+.3f}] (bootstrap theo câu, ghép cặp; chỉ 2 người nói nên khoảng này lạc quan).")
n2 = int((s.dur > 2.0).sum())
say(f"- {n2}/{len(s)} câu dài hơn 2 giây; app v1 sẽ chấm các câu này bằng cửa sổ 2 giây rồi lấy trung bình embedding, "
    "ở đây chấm nguyên câu.")
say("- Recall theo lớp, v1 / v2: " + ", ".join(
    f"{c} {(p1[ys == k] == k).mean():.2f} / {(p2[ys == k] == k).mean():.2f} (n = {(ys == k).sum()})" for k, c in enumerate(CLASSES)))

say()
say("**Recall angry của app v1 trên mọi câu của hai người nói mẫu** (không giới hạn độ dài):")
for spk in (2, 15):
    m = man[man.speaker_id == spk]
    ya = m.emotion.values
    pa = np.array(clf.classes_)[clf.predict_proba(emb.loc[m.index].values).argmax(1)]
    na = int((ya == "angry").sum())
    say(f"- speaker {spk}: {int(((pa == 'angry') & (ya == 'angry')).sum())}/{na} câu angry; "
        f"UA trên {len(m)} câu của người này {np.mean([(pa[ya == c] == c).mean() for c in CLASSES if (ya == c).any()]):.3f} "
        f"(trung bình recall các lớp người này có: {', '.join(c for c in CLASSES if (ya == c).any())})")

# ---------------------------------------------------------------- 2b. app ensemble v1 + v2 on the same 304
def boot_diff(pa, pb):
    r = np.random.default_rng(0)
    d = []
    for _ in range(1000):
        i = r.integers(0, len(ys), len(ys))
        if len(np.unique(ys[i])) == 4:
            d.append(ua(ys[i], pa[i]) - ua(ys[i], pb[i]))
    return np.percentile(d, [2.5, 97.5])


say()
say("## 2b. Chế độ ghép của app: trung bình xác suất v1 và v2, cùng 304 câu")
say()
say("| Chế độ | UA | Accuracy | ECE | Sai với độ tin cậy > 0,8 |")
say("|---|---|---|---|---|")
systems = {"v1": P1, "v2": PA, f"v2, T = {T_exh:.2f}": PAT,
           "**ghép v1 + v2**, như app": (P1 + PA) / 2, f"ghép v1 + v2 (T = {T_exh:.2f}), dự định ban đầu": (P1 + PAT) / 2}
for name, P in systems.items():
    say(f"| {name} | {ua(ys, P.argmax(1)):.3f} | {(P.argmax(1) == ys).mean():.3f} | {ece(P, ys):.3f} | "
        f"{100 * wrong_conf(P, ys):.1f}% |")
pe = ((P1 + PA) / 2).argmax(1)
say()
say("- Dự định ban đầu là ghép v1 với v2 đã hiệu chỉnh. Trên 304 câu này, ghép với v2 chưa hiệu chỉnh tốt hơn cả UA lẫn ECE "
    "(v2 đã hiệu chỉnh quá phẳng nên trung bình thành thiếu tự tin), nên app dùng bản ghép thường. "
    "Lựa chọn này đưa ra sau khi thấy chính 304 câu này, nên số của bản ghép là lạc quan.")
for name, pb in (("v1", p1), ("v2", p2)):
    lo, hi = boot_diff(pe, pb)
    say(f"- Ghép (như app) − {name} = {ua(ys, pe) - ua(ys, pb):+.3f} UA, KTC 95% [{lo:+.3f}; {hi:+.3f}] "
        "(bootstrap theo câu, ghép cặp; 2 người nói nên lạc quan).")
say("- Recall theo lớp của bản ghép (như app): " + ", ".join(
    f"{c} {(pe[ys == k] == k).mean():.2f}" for k, c in enumerate(CLASSES)))
say("- Chưa đo trên ghi âm thật.")

# ---------------------------------------------------------------- 3. zero-shot arousal by length (3a.2)
zs = pd.read_csv(os.path.join(RESULTS, "exhubert_zeroshot.csv"))
zs["high"] = zs.pred4.isin(["angry", "happy"])  # same mapping as report_recheck.md (81.7%)
zs["len"] = pd.cut(zs.duration, [0, 1.5, 2, 3, 5, 99], labels=["≤ 1,5 s", "1,5–2 s", "2–3 s", "3–5 s", "> 5 s"])
say()
say("## 3. ExHuBERT zero-shot: tỉ lệ câu bị đoán kích động cao (angry hoặc happy) theo độ dài câu")
say()
say("| Độ dài | Mọi câu: n, % kích động cao | Câu neutral: n, % kích động cao |")
say("|---|---|---|")
for b, g in zs.groupby("len", observed=True):
    gn = g[g.emotion == "neutral"]
    say(f"| {b} | {len(g)}, {100 * g.high.mean():.1f}% | {len(gn)}, {100 * gn.high.mean():.1f}% |")
say(f"| Tất cả | {len(zs)}, {100 * zs.high.mean():.1f}% | {(zs.emotion == 'neutral').sum()}, "
    f"{100 * zs[zs.emotion == 'neutral'].high.mean():.1f}% |")

with open(os.path.join(RESULTS, "report_calibration_v1.md"), "w") as fh:
    fh.write("\n".join(lines) + "\n")
print("\nwrote code/results/report_calibration_v1.md")
