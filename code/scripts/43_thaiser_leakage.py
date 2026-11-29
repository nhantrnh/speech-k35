"""THAI-SER: how much of the label is given away by *what* is said (content leakage). CPU, ~2 min.

Content, read from the dataset's own text metadata (airesearch/thai-ser at the revision of script
40; never from codes in the file name: in "scriptN_t_E..." the digit E is the assigned-emotion
slot, i.e. the label):
  scripted     script_sent (3 sentences, each read with every emotion)
  improvised   the situation (impro1..impro15 in audio_id; 15 situations, 2 roles each) and the
               role (situation_desc, 30 roles)
Checks, scored separately on scripted and improvised test utterances:
  1. no-audio baselines: predict the majority label, in the training folds, of the same sentence
     (scripted) / situation / role (improvised); the global training majority if unseen
  2. the frozen-embedding probe of script 42 (exhubert, w2v2_en); and the probe trained and tested
     on improvised utterances only
on two splits:
  paper  the paper's 8 folds (test = paper_role "test" studios of block k, train = every other block,
         as in 42_thaiser_probe.py)
  cross  the 5 folds of code/results/folds_thaiser_cross.csv (script 44, paper/PLAN_C.md "Cách chia,
         chốt 29/11 ... chỉ tách nội dung cho phần ứng tác"): test = sfold == k and (cpart == -1 or
         cpart == k), train = sfold != k and (cpart == -1 or cpart != k). Expected: the situation and
         role baselines fall to chance on improvised test utterances (none seen in train)
UA: pooled over the union of the test sets (PLAN_C's metric), and mean/SD over the folds that hold
that kind of utterance. Probe: StandardScaler + LogisticRegression(class_weight="balanced",
max_iter=2000), as before.
Reads   code/results/folds_thaiser.csv, folds_thaiser_cross.csv, the text columns of the parquet files
        (HTTP range reads, < 5 MB) and the embeddings written by 42 (THAISER_EMB_DIR, default
        code/results/)
Writes  code/results/thaiser_leakage.md
Run: THAISER_EMB_DIR=<dir with thaiser_emb_*.npz> python code/scripts/43_thaiser_leakage.py
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score as UA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO, REVISION = "airesearch/thai-ser", "382232b5d45cbca5da82efe841e66e2b213713ae"  # as script 40
TEXT = ["audio_id", "turn_type", "script_sent", "situation_desc"]
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
EMB = os.environ.get("THAISER_EMB_DIR", RES)


def read_text():
    fs = HfFileSystem(token=os.environ.get("HF_TOKEN") or None)
    files = sorted(fs.glob(f"datasets/{REPO}@{REVISION}/data/*.parquet"))
    assert len(files) == 29, files

    def one(path):  # cache_type="none": only the footer and these small columns are fetched
        with fs.open(path, "rb", cache_type="none") as fh:
            return pq.ParquetFile(fh, pre_buffer=True).read(columns=TEXT).to_pandas()

    with ThreadPoolExecutor(8) as ex:
        return pd.concat(list(ex.map(one, files)), ignore_index=True)


f = pd.read_csv(os.path.join(RES, "folds_thaiser.csv"))
meta = read_text().set_index("audio_id").loc[f.audio_id].reset_index()
assert (meta.turn_type.values == f.turn_type.values).all()
f["kind"] = f.turn_type
f["sentence"] = np.where(f.kind == "script", meta.script_sent, None)
f["situation"] = np.where(f.kind == "impro", f.audio_id.str.extract(r"_(impro\d+)_")[0], None)
f["role"] = np.where(f.kind == "impro", meta.situation_desc, None)
assert f[f.kind == "script"].sentence.notna().all() and f[f.kind == "impro"].role.notna().all()
assert f[f.kind == "impro"].groupby("role").situation.nunique().max() == 1, "a role in two situations"
y = f.emotion.to_numpy()
cross = pd.read_csv(os.path.join(RES, "folds_thaiser_cross.csv"))
for col in ("idx", "audio_id", "emotion"):
    assert (cross[col].values == f[col].values).all(), f"folds_thaiser_cross.csv differs on {col}"
emb = {}
for name in ("exhubert", "w2v2_en"):
    z = np.load(os.path.join(EMB, f"thaiser_emb_{name}.npz"))
    assert (z["idx"] == f.idx.to_numpy()).all()
    emb[name] = z["emb"]
BASELINES = [("sentence", "script", "câu thoại (script_sent)"), ("situation", "impro", "tình huống"),
             ("role", "impro", "vai (situation_desc)")]


def probe():
    return make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000))


def paper_folds():
    for k in range(8):
        yield k, (f.paper_fold != k).to_numpy(), ((f.paper_fold == k) & (f.paper_role == "test")).to_numpy()


def cross_folds():
    for k in range(5):
        free = cross.cpart == -1
        yield (k, ((cross.sfold != k) & (free | (cross.cpart != k))).to_numpy(),
               ((cross.sfold == k) & (free | (cross.cpart == k))).to_numpy())


def run(folds):
    rows, pooled = [], {}

    def add(system, kind, k, idx, pred, seen=np.nan):
        if not len(idx):
            return
        rows.append((system, kind, k, UA(y[idx], pred), seen))
        p = pooled.setdefault((system, kind), [[], []])
        p[0].extend(idx)
        p[1].extend(pred)

    for k, trm, tem in folds:
        tr = f[trm]
        default = tr.emotion.value_counts().index[0]
        for col, kind, label in BASELINES:
            te_k = tem & (f.kind == kind).to_numpy()
            maj = tr[tr.kind == kind].groupby(col).emotion.agg(lambda s: s.value_counts().index[0])
            keys = f[col][te_k]
            add(f"không nghe âm thanh: nhãn đa số theo {label}", kind, k, np.flatnonzero(te_k),
                keys.map(maj).fillna(default).to_numpy(), keys.isin(maj.index).mean())
        for name, E in emb.items():
            p = pd.Series(probe().fit(E[trm], y[trm]).predict(E[tem]), index=np.flatnonzero(tem))
            for kind in ("script", "impro"):
                idx = np.flatnonzero(tem & (f.kind == kind).to_numpy())
                add(f"probe {name}", kind, k, idx, p.loc[idx].to_numpy())
            tri, tei = trm & (f.kind == "impro").to_numpy(), tem & (f.kind == "impro").to_numpy()
            add(f"probe {name}, train và test chỉ ứng tác", "impro", k, np.flatnonzero(tei),
                probe().fit(E[tri], y[tri]).predict(E[tei]))
    r = pd.DataFrame(rows, columns=["system", "kind", "fold", "UA", "seen"])
    s = r.groupby(["system", "kind"], sort=False).agg(UA=("UA", "mean"), sd=("UA", "std"), seen=("seen", "mean"),
                                                         n_folds=("fold", "nunique"))
    s["pooled"] = [UA(y[np.array(pooled[key][0])], np.array(pooled[key][1])) for key in s.index]
    s["n"] = [len(pooled[key][0]) for key in s.index]
    return s


fmt = lambda v: "" if pd.isna(v) else f"{v:.3f}".replace(".", ",")  # noqa: E731
HEAD = ("| Hệ thống | Loại câu test | Số câu test | UA gộp | UA (TB các fold) | SD | Số fold | "
        "Tỉ lệ câu test có nội dung đã gặp trong train |")


def table(s):
    return [HEAD, "|---|---|---|---|---|---|---|---|"] + [
        f"| {a} | {b} | {int(v.n)} | {fmt(v.pooled)} | {fmt(v.UA)} | {fmt(v.sd)} | {int(v.n_folds)} | {fmt(v.seen)} |"
        for (a, b), v in s.iterrows()]


imp = f[f.kind == "impro"]
role_purity = imp.groupby("role").emotion.agg(lambda s: s.value_counts(normalize=True).iloc[0])
sent = f[f.kind == "script"].groupby("sentence").agg(n=("emotion", "size"), emotions=("emotion", "nunique"))
assert sent.emotions.min() == sent.emotions.max()
n_cross = int(sum(te.sum() for _, _, te in cross_folds()))
lines = [
    "# THAI-SER: lộ nội dung (câu kịch bản, tình huống ứng tác)", "",
    "**Đính chính (29/11):** bản trước của file này dùng mã trong tên file (`scriptN_t_E…`) làm \"câu kịch bản\"; "
    "chữ số `E` là ô cảm xúc được giao, nên baseline đã đọc nhãn từ tên file và kết luận sai rằng phần kịch bản lộ "
    "nội dung. Bản này thay hoàn toàn bảng cũ: nội dung lấy từ metadata chữ của dataset (`script_sent`, "
    "`situation_desc`), không dùng mã trong tên file.", "",
    f"Nguồn: [43_thaiser_leakage.py](../scripts/43_thaiser_leakage.py). Kịch bản: {int((f.kind == 'script').sum())} "
    f"câu, {len(sent)} câu thoại, câu thoại nào cũng được đọc với đủ {sent.emotions.min()} cảm xúc. "
    f"Ứng tác: {len(imp)} câu, {imp.situation.nunique()} tình huống, {imp.role.nunique()} vai; tỉ lệ câu của cảm xúc "
    f"phổ biến nhất trong một vai: trung vị {fmt(role_purity.median())}, nhỏ nhất {fmt(role_purity.min())}.",
    "", "## 8 fold của paper (chia theo session)", ""] + table(run(paper_folds())) + [
    "", "## Cách chia mới: session tách, tình huống ứng tác tách (5 fold, folds_thaiser_cross.csv)", "",
    f"Fold của [44_thaiser_cross_folds.py](../scripts/44_thaiser_cross_folds.py) (paper/PLAN_C.md, \"Cách chia, "
    f"chốt 29/11 … chỉ tách nội dung cho phần ứng tác\"). Test fold k: session thuộc nhóm k và (câu kịch bản hoặc "
    f"tình huống thuộc phần k); train: session khác nhóm k và (câu kịch bản hoặc tình huống khác phần k). Hợp 5 tập "
    f"test: {n_cross} câu.", ""] + table(run(cross_folds()))
with open(os.path.join(RES, "thaiser_leakage.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(lines) + "\n")
print("\n".join(lines))
