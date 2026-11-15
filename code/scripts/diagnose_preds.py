#!/usr/bin/env python3
"""H4 - gộp các số kiểm tra của hai file preds CV (5 fold theo người nói) và ensemble của chúng.

  A   = baseline (file thứ nhất)
  B   = model thứ hai (file thứ hai)
  ENS = trung bình xác suất (A + B) / 2: không trọng số, không train thêm, không validation riêng
        (cách tạo ensemble_exhubert_w2v2vi_preds.csv; --check-ens kiểm điều này)

Chạy từ thư mục gốc repo; tên file trần được tìm trong code/results:

  python code/scripts/diagnose_preds.py exhubert_finetune_preds.csv w2v2_vi_finetune_preds.csv --tag exhubert_w2v2vi --manifest data/manifest.csv --check-ens ensemble_exhubert_w2v2vi_preds.csv

Kết quả in ra màn hình và lưu vào code/results/diagnose_<tag>.txt.
Đối chứng H5: thay B bằng w2v2_en_finetune_preds.csv (bỏ --check-ens).

Mỗi file preds cần các cột: idx, speaker_id, emotion, fold, pred, p_angry, p_happy, p_neutral, p_sad
(best_val_UA có thì dùng cho mục 4). Nhãn là chữ (angry, happy, neutral, sad), không phải số:
cột emotion_id trong manifest KHÔNG theo thứ tự này.
"""
import argparse
import datetime
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score

CLASSES = ["angry", "happy", "neutral", "sad"]
K = len(CLASSES)
TO_INT = {c: i for i, c in enumerate(CLASSES)}
PROB_COLS = [f"p_{c}" for c in CLASSES]
N_BOOT, SEED = 1000, 0   # giống 20_compare_finetune.py
APP_HOLDOUT = (2, 15)    # APP_HOLDOUT trong finetune_common.py: người nói không có trong train của checkpoint app
APP_WIN_S = 3.0          # cửa sổ 3 s của app
DEFAULT_RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")

LINES = []


def say(s=""):
    print(s)
    LINES.append(s)


# ---------------------------------------------------------------- số đo cơ bản
def confusion(y, p):
    """Ma trận nhầm lẫn K x K: hàng = nhãn thật, cột = dự đoán. y, p là số nguyên 0..K-1."""
    return np.bincount(y * K + p, minlength=K * K).reshape(K, K)


def ua(y, p):
    """UA = recall trung bình theo lớp (chỉ tính lớp có mặt trong y).
    Trùng sklearn balanced_accuracy_score nhưng nhanh hơn nhiều khi bootstrap (main kiểm bằng assert)."""
    cm = confusion(y, p)
    n = cm.sum(axis=1)
    return float(np.mean(np.diag(cm)[n > 0] / n[n > 0]))


def make_boot_idx(speaker):
    """Chỉ số của N_BOOT mẫu bootstrap theo người nói: bốc có hoàn lại từng ấy người nói, lấy mọi câu của họ.
    Cùng thủ tục (seed 0, cùng thứ tự gọi rng) với 20_compare_finetune.py, nên KTC trùng finetune_comparison.csv."""
    rng = np.random.default_rng(SEED)
    speakers = pd.unique(speaker)
    by_spk = {s: np.where(speaker == s)[0] for s in speakers}
    return [np.concatenate([by_spk[s] for s in rng.choice(speakers, len(speakers))]) for _ in range(N_BOOT)]


def summarize(s, ref, y, fold, spk, boot_idx):
    """Các số của hệ thống s (dict có 'p' = dự đoán số nguyên), so với hệ ref."""
    p, pr = s["p"], ref["p"]
    folds = np.unique(fold)
    f = np.array([ua(y[fold == k], p[fold == k]) for k in folds])
    fr = np.array([ua(y[fold == k], pr[fold == k]) for k in folds])
    pooled_boot = [ua(y[i], p[i]) for i in boot_idx]
    diff_boot = [ua(y[i], p[i]) - ua(y[i], pr[i]) for i in boot_idx]
    keep = spk != 0
    return dict(
        fold_ua=f, ua_mean=f.mean(), ua_std=f.std(ddof=1),
        ua_pooled=ua(y, p), ua_pooled_ci=tuple(np.percentile(pooled_boot, [2.5, 97.5])),
        ua_no_spk0=ua(y[keep], p[keep]),
        diff_fold=f - fr, diff_mean_fold=float((f - fr).mean()), folds_won=int(((f - fr) > 0).sum()),
        diff_pooled=ua(y, p) - ua(y, pr), diff_ci=tuple(np.percentile(diff_boot, [2.5, 97.5])),
        recall=[float((p[y == c] == c).mean()) for c in range(K)],
        recall_no0=[float((p[keep & (y == c)] == c).mean()) for c in range(K)],
        cm=confusion(y, p),
    )


def reliability(P, y, bins=10):
    """Bảng độ tin cậy: mỗi bin (lo, hi] của độ tự tin top-1 -> (lo, hi, n, conf trung bình, độ đúng)."""
    conf, hit = P.max(axis=1), P.argmax(axis=1) == y
    b = np.clip(np.ceil(conf * bins).astype(int) - 1, 0, bins - 1)
    rows = []
    for k in range(bins):
        m = b == k
        if m.any():
            rows.append((k / bins, (k + 1) / bins, int(m.sum()), float(conf[m].mean()), float(hit[m].mean())))
    return rows


def ece(P, y, bins=10):
    """ECE = tổng theo bin của (n_bin / N) * |độ đúng - độ tự tin|."""
    return sum(n * abs(a - c) for _, _, n, c, a in reliability(P, y, bins)) / len(y)


# ---------------------------------------------------------------- đọc file
def resolve(name, results_dir):
    return name if os.path.exists(name) else os.path.join(results_dir, name)


def stem(path):
    return os.path.basename(path).replace("_preds.csv", "").replace(".csv", "")


def load(path):
    d = pd.read_csv(path)
    miss = {"idx", "speaker_id", "emotion", "fold", "pred", *PROB_COLS} - set(d.columns)
    if miss:
        sys.exit(f"{path}: thiếu cột {sorted(miss)}; cột hiện có: {list(d.columns)}")
    if not d.idx.is_unique:
        sys.exit(f"{path}: cột idx có giá trị trùng")
    d = d.set_index("idx").sort_index()   # các file preds không nhất thiết đã sắp theo idx
    for col in ("emotion", "pred"):
        if not d[col].isin(CLASSES).all():
            sys.exit(f"{path}: cột {col} có giá trị ngoài {CLASSES}: {sorted(set(d[col]) - set(CLASSES))}")
    return d


def make_system(name, d):
    bv = None
    if "best_val_UA" in d and d.best_val_UA.notna().any():
        g = d.groupby("fold").best_val_UA
        bv = dict(val=g.first().to_numpy(), const=bool((g.nunique() == 1).all()))
    return dict(name=name, P=d[PROB_COLS].to_numpy(float), p=d.pred.map(TO_INT).to_numpy(), best_val=bv)


# ---------------------------------------------------------------- các mục của báo cáo
def section_checks(A, B, sA, sB, y, fold, spk, folds, args, P_ens, sE):
    say("0. KIỂM TRA ĐẦU VÀO")
    say(f"  {len(y)} câu, {len(np.unique(spk))} người nói, {len(folds)} fold")
    say("  fold      n  người nói | " + "  ".join(f"{c:>7s}" for c in CLASSES))
    for k in folds:
        m = fold == k
        counts = [int((y[m] == c).sum()) for c in range(K)]
        note = ""
        if (spk[m] == 0).any():
            note = "   <- chỉ có speaker 0" if (spk[m] == 0).all() else "   <- có speaker 0"
        say(f"  {k:>4d} {m.sum():6d}  {len(np.unique(spk[m])):9d} | " + "  ".join(f"{n:7d}" for n in counts) + note)
    s0, ang = spk == 0, y == TO_INT["angry"]
    say(f"  speaker 0: {s0.sum()} câu = {s0.mean():.1%} dữ liệu; {ang[s0].mean():.1%} câu của speaker 0 là angry; "
        f"speaker 0 giữ {(ang & s0).sum() / ang.sum():.1%} tổng số câu angry của cả bộ")
    ok = lambda b: "OK" if b else "LỆCH"
    say("  A, B cùng idx / speaker_id / emotion / fold: OK (main đã kiểm, lệch là dừng)")
    for s in (sA, sB):
        dev = np.abs(s["P"].sum(axis=1) - 1).max()
        mism = int((s["P"].argmax(axis=1) != s["p"]).sum())
        bv = "không có" if s["best_val"] is None else ok(s["best_val"]["const"])
        say(f"  {s['name']}: tổng p mỗi hàng lệch tối đa {dev:.1e}; pred != argmax(p): {mism} câu; "
            f"best_val_UA hằng số trong mỗi fold: {bv}")
    if args.check_ens:
        E = load(resolve(args.check_ens, args.results_dir))
        same_idx = E.index.equals(A.index)
        same_pred = same_idx and bool((E.pred.map(TO_INT).to_numpy() == sE["p"]).all())
        dp = float(np.abs(E[PROB_COLS].to_numpy() - P_ens).max()) if same_idx else float("nan")
        say(f"  ENS tự tính so với {os.path.basename(args.check_ens)}: pred giống hệt = {same_pred}; max|Δp| = {dp:.1e}")
    say()


def section_folds(rows, y, fold, spk, folds):
    say("1. UA THEO FOLD (mỗi fold là tập người nói chưa thấy; UA = recall trung bình 4 lớp)")
    RA, RB, RE = (r for _, r in rows)
    say("  fold      n    UA_A    UA_B  UA_ENS |    B-A   ENS-A")
    for j, k in enumerate(folds):
        say(f"  {k:>4d} {(fold == k).sum():6d}  {RA['fold_ua'][j]:.4f}  {RB['fold_ua'][j]:.4f}  {RE['fold_ua'][j]:.4f} | "
            f"{RB['diff_fold'][j]:+.4f}  {RE['diff_fold'][j]:+.4f}")
    say()
    say(f"  {'':34s} {'UA TB fold ± std':>18s}   {'UA gộp [KTC95 theo người nói]':>31s}   {'UA gộp bỏ spk0':>14s}")
    for nm, R in rows:
        lo, hi = R["ua_pooled_ci"]
        say(f"  {nm:34s} {R['ua_mean']:.4f} ± {R['ua_std']:.4f}   {R['ua_pooled']:.4f} [{lo:.4f}; {hi:.4f}]   "
            f"{R['ua_no_spk0']:>14.4f}")
    say()


def section_vs_baseline(rows, nfold):
    say("2. SO VỚI BASELINE A")
    say("  Δ UA TB fold = trung bình các hiệu số UA theo fold. Δ UA gộp = hiệu UA gộp trên toàn bộ câu.")
    say(f"  KTC của Δ UA gộp: bootstrap {N_BOOT} lần theo người nói, ghép cặp (cùng mẫu cho A, B, ENS).")
    say(f"  {'':34s} {'Δ UA TB fold':>12s} {'fold thắng':>11s} {'Δ UA gộp':>10s}   KTC95 của Δ UA gộp")
    for nm, R in rows[1:]:
        lo, hi = R["diff_ci"]
        say(f"  {nm:34s} {R['diff_mean_fold']:>+12.4f} {R['folds_won']:>8d}/{nfold} {R['diff_pooled']:>+10.4f}   "
            f"[{lo:+.4f}; {hi:+.4f}]")
    say()


def section_recall(rows, spk):
    say("3. RECALL TỪNG LỚP VÀ MA TRẬN NHẦM LẪN (gộp mọi fold)")
    head = "  ".join(f"{c:>7s}" for c in CLASSES)
    say(f"  recall, mọi người nói            {head}")
    for nm, R in rows:
        say(f"    {nm:30s} " + "  ".join(f"{v:7.3f}" for v in R["recall"]))
    say(f"  recall, bỏ speaker 0 ({(spk != 0).sum()} câu)   {head}")
    for nm, R in rows:
        say(f"    {nm:30s} " + "  ".join(f"{v:7.3f}" for v in R["recall_no0"]))
    for nm, R in rows:
        say()
        say(f"  Ma trận nhầm lẫn {nm} (hàng = thật, cột = đoán, chuẩn hoá theo hàng)")
        cm = R["cm"] / R["cm"].sum(axis=1, keepdims=True)
        say("  " + " " * 10 + "  ".join(f"{c:>7s}" for c in CLASSES))
        for i, c in enumerate(CLASSES):
            say(f"  {c:>8s}  " + "  ".join(f"{v:7.3f}" for v in cm[i]) + f"   (n = {R['cm'][i].sum()})")
    say()


def section_valtest(rows, systems, fold, spk, folds):
    say("4. TƯƠNG QUAN best_val_UA (dùng để chọn epoch) VỚI UA TEST THEO FOLD: chỉ 5 điểm")
    k0 = np.unique(fold[spk == 0])
    keep = ~np.isin(folds, k0)
    for (nm, R), s in zip(rows[:2], systems[:2]):
        if s["best_val"] is None:
            say(f"  {nm}: không có best_val_UA")
            continue
        v, t = s["best_val"]["val"], R["fold_ua"]
        r, pv = stats.pearsonr(v, t)
        rho, _ = stats.spearmanr(v, t)
        r4, p4 = stats.pearsonr(v[keep], t[keep])
        say(f"  {nm}")
        say("    val : " + "  ".join(f"{x:.3f}" for x in v))
        say("    test: " + "  ".join(f"{x:.3f}" for x in t))
        say(f"    Pearson r = {r:+.3f} (p = {pv:.2f}) | Spearman = {rho:+.2f} | "
            f"bỏ fold chứa speaker 0 (n = {keep.sum()}): r = {r4:+.3f} (p = {p4:.2f})")
    say("  ENS: không có best_val_UA (không train riêng).")
    say()


def section_calibration(rows, systems, y, spk):
    say("5. ECE (độ tự tin top-1 so với độ đúng; 'acc' là accuracy thường, không phải UA)")
    say("  ECE = tổng theo bin của (n_bin / N) * |acc_bin - conf_bin|, bin (lo, hi] đều nhau.")
    say("  Nếu mọi bin đều quá tự tin thì ECE = conf TB - acc và không phụ thuộc số bin.")
    say(f"  {'':34s} {'ECE10':>7s} {'ECE15':>7s} {'conf TB':>8s} {'acc':>6s} {'conf-acc':>9s} {'ECE10 bỏ spk0':>14s}")
    keep = spk != 0
    for (nm, _), s in zip(rows, systems):
        P = s["P"]
        conf, acc = P.max(axis=1).mean(), (P.argmax(axis=1) == y).mean()
        say(f"  {nm:34s} {ece(P, y, 10):7.4f} {ece(P, y, 15):7.4f} {conf:8.3f} {acc:6.3f} {conf - acc:+9.3f} "
            f"{ece(P[keep], y[keep], 10):>14.4f}")
    for (nm, _), s in [(rows[0], systems[0]), (rows[2], systems[2])]:
        say()
        say(f"  Bảng độ tin cậy 10 bin, {nm}")
        say("    độ tự tin (lo, hi]       n   conf TB    acc    acc-conf")
        for lo, hi, n, c, a in reliability(s["P"], y, 10):
            say(f"    ({lo:.1f}, {hi:.1f}]  {n:10d}   {c:7.3f}  {a:6.3f}  {a - c:+9.3f}")
    say()


def section_checkpoint(args, A, y, spk, fold, rows, systems):
    say("6. ĐỐI CHIẾU VỚI CHECKPOINT APP (3a-checkpoint-app.md)")
    man = pd.read_csv(args.manifest).set_index("idx").sort_index()
    if not (man.index.equals(A.index) and (man.speaker_id.to_numpy() == spk).all()
            and (man.emotion.map(TO_INT).to_numpy() == y).all()):
        say("  (bỏ qua) manifest không khớp preds về idx / speaker_id / emotion")
        say()
        return
    dur = man.duration.to_numpy(float)
    hold = np.isin(spk, APP_HOLDOUT)
    short = hold & (dur < APP_WIN_S)
    say(f"  người nói {list(APP_HOLDOUT)}: {hold.sum()} câu, trong đó < {APP_WIN_S:g} s: {short.sum()}, "
        f">= {APP_WIN_S:g} s: {(hold & ~short).sum()}")
    say(f"  phần còn lại (train của checkpoint): {(~hold).sum()} câu, {len(np.unique(spk[~hold]))} người nói")
    cnt = {c: int((y[short] == i).sum()) for i, c in enumerate(CLASSES)}
    per_spk = {int(s): int((spk[short] == s).sum()) for s in APP_HOLDOUT}
    say(f"  nhãn trong nhóm < {APP_WIN_S:g} s: " + " · ".join(f"{c} {n}" for c, n in cnt.items())
        + f"   (theo người nói: {per_spk})")
    say(f"  tỉ lệ câu < {APP_WIN_S:g} s trong cả bộ dữ liệu: {(dur < APP_WIN_S).mean():.1%} (trung vị {np.median(dur):.2f} s)")
    say("  fold CV của họ (dự đoán out-of-fold): " + ", ".join(
        f"speaker {s} -> fold {int(np.unique(fold[spk == s])[0])}" for s in APP_HOLDOUT))
    if short.sum() == 0:
        say()
        return
    rng = np.random.default_rng(SEED)
    boot = [rng.integers(0, short.sum(), short.sum()) for _ in range(N_BOOT)]   # bootstrap theo câu (chỉ 2 người nói)
    yi = y[short]
    say(f"  UA out-of-fold của các model CV trên hai người này:")
    say(f"    {'':34s} {'< 3 s: UA [KTC95 theo câu]':>30s}   {'SD':>5s}   {'cả ' + str(hold.sum()) + ' câu':>10s}")
    for (nm, _), s in zip(rows, systems):
        pi = s["p"][short]
        vals = np.array([ua(yi[i], pi[i]) for i in boot])
        say(f"    {nm:34s} {ua(yi, pi):.3f} [{np.percentile(vals, 2.5):.3f}; {np.percentile(vals, 97.5):.3f}]"
            f"   {vals.std():.3f}   {ua(y[hold], s['p'][hold]):10.3f}")
    say("  Model CV khác checkpoint app (khác dữ liệu train, cách chọn epoch): đây là mốc bối cảnh,")
    say("  không phải phép đo của checkpoint. KTC theo câu chỉ có 2 người nói nên không đại diện cho người nói mới.")
    say()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="file preds baseline (A)")
    ap.add_argument("b", help="file preds model thứ hai (B)")
    ap.add_argument("--tag", default=None, help="đuôi tên file kết quả: diagnose_<tag>.txt")
    ap.add_argument("--results-dir", default=DEFAULT_RESULTS, help="nơi tìm file preds trần tên (mặc định code/results)")
    ap.add_argument("--out-dir", default=None, help="nơi lưu file kết quả (mặc định = --results-dir)")
    ap.add_argument("--manifest", default=None, help="data/manifest.csv: bật mục 6 (đối chiếu checkpoint app)")
    ap.add_argument("--check-ens", default=None, help="file ensemble của nhóm, để so với ENS tự tính")
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")   # Windows: tránh lỗi mã hoá khi chuyển hướng đầu ra
    except Exception:
        pass

    path_a, path_b = resolve(args.a, args.results_dir), resolve(args.b, args.results_dir)
    A, B = load(path_a), load(path_b)
    if not A.index.equals(B.index):
        sys.exit("A và B không cùng tập idx: không so sánh ghép cặp được.")
    for col in ("speaker_id", "emotion", "fold"):
        if not (A[col].to_numpy() == B[col].to_numpy()).all():
            sys.exit(f"A và B lệch nhau ở cột {col}: không so sánh ghép cặp được.")

    y, fold, spk = A.emotion.map(TO_INT).to_numpy(), A.fold.to_numpy(), A.speaker_id.to_numpy()
    folds = np.unique(fold)
    sA, sB = make_system("A", A), make_system("B", B)
    P_ens = (sA["P"] + sB["P"]) / 2
    sE = dict(name="ENS", P=P_ens, p=P_ens.argmax(axis=1), best_val=None)
    systems = [sA, sB, sE]
    assert abs(ua(y, sA["p"]) - balanced_accuracy_score(y, sA["p"])) < 1e-12, "ua() lệch sklearn"

    boot_idx = make_boot_idx(spk)
    nameA, nameB = f"A  {stem(path_a)}", f"B  {stem(path_b)}"
    nameE = "ENS (A+B)/2"
    rows = [(n, summarize(s, sA, y, fold, spk, boot_idx)) for n, s in zip((nameA, nameB, nameE), systems)]

    say(f"H4 diagnose, {datetime.date.today()}: A = {os.path.basename(path_a)} | B = {os.path.basename(path_b)} | "
        f"ENS = trung bình xác suất")
    say(f"Bootstrap: {N_BOOT} lần, lấy mẫu lại theo người nói, seed {SEED}, cùng thủ tục với 20_compare_finetune.py.")
    say("std = độ lệch chuẩn mẫu (n-1) của UA theo fold, như 20_compare_finetune.py (np.std mặc định chia n, nhỏ hơn ~11%).")
    say()
    section_checks(A, B, sA, sB, y, fold, spk, folds, args, P_ens, sE)
    section_folds(rows, y, fold, spk, folds)
    section_vs_baseline(rows, len(folds))
    section_recall(rows, spk)
    section_valtest(rows, systems, fold, spk, folds)
    section_calibration(rows, systems, y, spk)
    if args.manifest:
        section_checkpoint(args, A, y, spk, fold, rows, systems)
    say("GHI CHÚ ĐỌC SỐ")
    say("  - KTC chỉ phản ánh biến thiên giữa người nói. Mọi số là một seed. Nếu cặp (A, B) được chọn sau khi đã thấy")
    say("    kết quả thì KTC của ENS - A lạc quan.")
    say("  - Fold 0 chỉ có speaker 0 (42% số câu): UA fold 0 là UA của một người; 'UA TB fold' cho nó trọng số 1/5,")
    say("    còn 'UA gộp' cho nó trọng số 42% số câu.")

    out_dir = args.out_dir or args.results_dir
    os.makedirs(out_dir, exist_ok=True)
    tag = args.tag or f"{stem(path_a)}__{stem(path_b)}"
    out = os.path.join(out_dir, f"diagnose_{tag}.txt")
    with open(out, "w", encoding="utf-8-sig") as f:   # BOM để PowerShell 5.1 đọc đúng tiếng Việt
        f.write("\n".join(LINES) + "\n")
    print(f"\nĐã lưu: {out}")


if __name__ == "__main__":
    main()
