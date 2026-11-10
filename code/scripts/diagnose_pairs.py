#!/usr/bin/env python3
"""H4b - so cặp với bootstrap theo người nói, cho các cặp mà diagnose_preds.py chưa tính.

diagnose_preds.py chỉ so mọi hệ với A. Script này thêm:
  ENS_vi - B_vi     ensemble có hơn thành phần vi của nó không
  ENS_vi - ENS_en   H5: ghép với vi hay với en
  B_vi - B_en       hai model đơn
  ENS_en - B_en     ensemble có hơn thành phần en của nó không
và ba dòng đối chiếu (ENS_vi - A, ENS_en - A, B_en - A) để kiểm rằng bootstrap ghép cặp
giống diagnose_preds.py. Nếu ba dòng này không khớp số đã có, dừng và không dùng các dòng khác.
Cùng thủ tục: seed 0, 1000 lần, lấy mẫu theo người nói, ghép cặp.

Chạy từ gốc repo:
  python code\\scripts\\diagnose_pairs.py exhubert_finetune_preds.csv w2v2_vi_finetune_preds.csv w2v2_en_finetune_preds.csv --tag pairs_vi_en
Kết quả in ra màn hình và lưu vào code/results/diagnose_<tag>.txt.
"""
import argparse
import datetime
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from diagnose_preds import (  # noqa: E402  (cùng thư mục)
    DEFAULT_RESULTS, N_BOOT, SEED, TO_INT, load, make_boot_idx, make_system, resolve, ua,
)

LINES = []


def say(s=""):
    print(s)
    LINES.append(s)


def ens(a, b, name):
    """Trung bình xác suất không trọng số, cùng cách với ensemble của nhóm."""
    P = (a["P"] + b["P"]) / 2
    return dict(name=name, P=P, p=P.argmax(axis=1))


def compare(label, s, r, y, fold, folds, boot_idx):
    """Hiệu s − r: Δ UA gộp, Δ UA trung bình fold, số fold thắng, KTC bootstrap theo người nói."""
    p, pr = s["p"], r["p"]
    fa = np.array([ua(y[fold == k], p[fold == k]) for k in folds])
    fb = np.array([ua(y[fold == k], pr[fold == k]) for k in folds])
    point = ua(y, p) - ua(y, pr)
    boot = np.array([ua(y[i], p[i]) - ua(y[i], pr[i]) for i in boot_idx])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(label=label, point=point, mean_fold=float((fa - fb).mean()),
                won=int(((fa - fb) > 0).sum()), n=len(folds), lo=lo, hi=hi)


def complementarity(s, r, y):
    """Số câu: s đúng r sai, s sai r đúng, cả hai sai."""
    ok_s, ok_r = s["p"] == y, r["p"] == y
    return int((ok_s & ~ok_r).sum()), int((~ok_s & ok_r).sum()), int((~ok_s & ~ok_r).sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a", help="baseline: exhubert_finetune_preds.csv")
    ap.add_argument("vi", help="w2v2_vi_finetune_preds.csv")
    ap.add_argument("en", help="w2v2_en_finetune_preds.csv")
    ap.add_argument("--tag", default="pairs")
    ap.add_argument("--results-dir", default=DEFAULT_RESULTS)
    args = ap.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    A, V, E = (load(resolve(f, args.results_dir)) for f in (args.a, args.vi, args.en))
    for nm, d in (("vi", V), ("en", E)):
        same = (d.index.equals(A.index)
                and (d.speaker_id.to_numpy() == A.speaker_id.to_numpy()).all()
                and (d.emotion.to_numpy() == A.emotion.to_numpy()).all()
                and (d.fold.to_numpy() == A.fold.to_numpy()).all())
        if not same:
            sys.exit(f"file {nm} không cùng idx / speaker_id / emotion / fold với A")

    y = A.emotion.map(TO_INT).to_numpy()
    fold, spk = A.fold.to_numpy(), A.speaker_id.to_numpy()
    folds = np.unique(fold)
    boot = make_boot_idx(spk)
    sA, sV, sE = make_system("A", A), make_system("B_vi", V), make_system("B_en", E)
    EV, EE = ens(sA, sV, "ENS_vi"), ens(sA, sE, "ENS_en")

    def show(title, specs):
        say(title)
        say(f"  {'cặp':32s} {'Δ UA gộp':>9s} {'Δ TB fold':>10s} {'fold thắng':>11s}   KTC95 của Δ UA gộp")
        for label, s, r in specs:
            c = compare(label, s, r, y, fold, folds, boot)
            say(f"  {label:32s} {c['point']:>+9.4f} {c['mean_fold']:>+10.4f} "
                f"{c['won']:>8d}/{c['n']}   [{c['lo']:+.4f}; {c['hi']:+.4f}]")
        say()

    say(f"H4b diagnose pairs, {datetime.date.today()}: A={args.a} | B_vi={args.vi} | B_en={args.en}")
    say(f"Bootstrap {N_BOOT} lần theo người nói, seed {SEED}, ghép cặp; cùng thủ tục với diagnose_preds.py.")
    say()
    show("0. ĐỐI CHIẾU (phải khớp diagnose_exhubert_*.txt; nếu không khớp thì dừng)", [
        ("ENS_vi − A  [txt: +0,0321]", EV, sA),
        ("ENS_en − A  [txt: +0,0068]", EE, sA),
        ("B_en − A    [txt: −0,0260]", sE, sA),
    ])
    show("1. CÁC CẶP MỚI", [
        ("ENS_vi − B_vi  [ước: +0,014]", EV, sV),
        ("ENS_vi − ENS_en  [ước: +0,025]", EV, EE),
        ("B_vi − B_en  [ước: +0,044]", sV, sE),
        ("ENS_en − B_en  [ước: +0,033]", EE, sE),
    ])

    say("2. TỈ LỆ BẤT ĐỒNG DỰ ĐOÁN (tỉ lệ câu có nhãn dự đoán khác nhau)")
    for label, s, r in [("A vs B_vi", sA, sV), ("A vs B_en", sA, sE), ("ENS_vi vs ENS_en", EV, EE)]:
        say(f"  {label:20s} {np.mean(s['p'] != r['p']):.1%}")
    say()

    say("3. BỔ SUNG CHO H5: ĐÚNG/SAI ĐAN XEN (số câu)")
    say(f"  {'cặp':20s} {'s đúng r sai':>13s} {'s sai r đúng':>13s} {'cả hai sai':>11s}")
    for label, s, r in [("A vs B_vi", sA, sV), ("A vs B_en", sA, sE)]:
        a, b, c = complementarity(s, r, y)
        say(f"  {label:20s} {a:>13d} {b:>13d} {c:>11d}")
    say()

    out_dir = args.results_dir
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"diagnose_{args.tag}.txt")
    with open(out, "w", encoding="utf-8-sig") as f:
        f.write("\n".join(LINES) + "\n")
    print(f"Đã lưu: {out}")


if __name__ == "__main__":
    main()