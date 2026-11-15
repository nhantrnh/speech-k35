"""Kiểm tra điều kiện đánh giá (Data.one) so với huấn luyện (script 17) và app.

Đặt tại code/scripts/test_pad.py. Chạy từ gốc repo:
    python code\\scripts\\test_pad.py
"""
import os
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
from transformers import Wav2Vec2FeatureExtractor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from exhubert_common import load_exhubert
from finetune_common import APP_HOLDOUT, CODE_DIR, CROP, DATA_DIR, SR, Data

ROOT = Path(CODE_DIR)
CLASSES = ["angry", "happy", "neutral", "sad"]
N_SHORT = 5
PASS, FAIL = [], []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


# ---------- model và hai feature extractor ----------
fe_app, base = load_exhubert("cpu")  # đúng như app
fe_train = Wav2Vec2FeatureExtractor.from_pretrained("facebook/hubert-base-ls960")  # đúng như script 17
base.classifier = torch.nn.Linear(base.config.classifier_proj_size, len(CLASSES))
state = {k: v.float() for k, v in
         torch.load(ROOT / "models" / "exhubert_finetuned.pt", map_location="cpu").items()}
res = base.load_state_dict(state, strict=False)
check("đầu phân loại được nạp", not [k for k in res.missing_keys if k.startswith("classifier")])
check("không có key lạ trong checkpoint", not res.unexpected_keys,
      f"{len(res.unexpected_keys)} key lạ, ví dụ {res.unexpected_keys[:2]}")
base.eval()

cfg_train, cfg_app = fe_train.to_dict(), fe_app.to_dict()
diff = sorted(k for k in set(cfg_train) | set(cfg_app) if cfg_train.get(k) != cfg_app.get(k))
check("fe huấn luyện trùng fe của app", not diff, f"khác ở: {diff}" if diff else "")
print("do_normalize: huấn luyện =", fe_train.do_normalize, "| app =", fe_app.do_normalize)


def forward(model, batch):
    """Khớp script 17 với POOL=mean, PITCH=none: model(x).logits, không attention_mask."""
    return model(batch["x"]).logits


def probs_of(x):
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(np.asarray(x, dtype=np.float32)).reshape(1, -1)
    with torch.no_grad():
        return F.softmax(forward(base, {"x": x}).float(), dim=1)[0].numpy()


def load_raw(path):
    w, _ = librosa.load(os.path.join(DATA_DIR, path), sr=SR, mono=True)
    return w


def unpadded(fe_obj, path):
    return np.asarray(fe_obj(load_raw(path), sampling_rate=SR)["input_values"][0], dtype=np.float32)


def app_input(path):
    """A: đầu vào của app, fe của app, không đệm."""
    return unpadded(fe_app, path)


def train_input(path):
    """B: đầu vào huấn luyện, fe của script 17, chuẩn hoá phần thật rồi đệm 0 đến 3 s."""
    x = unpadded(fe_train, path)
    return np.concatenate([x, np.zeros(CROP - len(x), np.float32)]) if len(x) < CROP else x


# ---------- dữ liệu: đúng lớp Data của huấn luyện ----------
data = Data(fe_train)
data.man["dur"] = [sf.info(os.path.join(DATA_DIR, p)).duration for p in data.man.wav_path]
short = data.man[data.man.dur < CROP / SR]
hold = short[short.speaker_id.isin(APP_HOLDOUT)].head(3)
rest = short[~short.index.isin(hold.index)].head(N_SHORT - len(hold))
picks = pd.concat([hold, rest])
check("có đủ câu ngắn", len(picks) >= 3, f"{len(picks)} câu")
print(f"câu được chọn: {len(picks)} (spk 2/15: {int(picks.speaker_id.isin(APP_HOLDOUT).sum())})")

# 1. Data.wav = fe huấn luyện(librosa.load)
d_wav = max(np.abs(data.wav(r.wav_path) - unpadded(fe_train, r.wav_path)).max()
            for r in picks.itertuples())
check("Data.wav khớp fe huấn luyện(librosa.load)", d_wav < 1e-6, f"max diff = {d_wav:.2e}")

# 2. Data.one = B
d_one, len_ok = 0.0, True
for r in picks.itertuples():
    out = data.one(r.wav_path, r.idx, "cpu")
    d_one = max(d_one, np.abs(out["x"][0].numpy() - train_input(r.wav_path)).max())
    len_ok &= int(out["len"].item()) == len(data.wav(r.wav_path))
check("Data.one khớp B", d_one < 1e-6, f"max diff = {d_one:.2e}")
check("Data.one trả về len = số mẫu thật", len_ok)

# 3. train_batch = one cho câu ngắn
rows = data.man.loc[picks.index]
tb = data.train_batch(rows, np.random.default_rng(0), "cpu")
d_tb, tb_len_ok = 0.0, True
for j, r in enumerate(rows.itertuples()):
    one = data.one(r.wav_path, r.idx, "cpu")
    d_tb = max(d_tb, np.abs(tb["x"][j].numpy() - one["x"][0].numpy()).max())
    tb_len_ok &= int(tb["len"][j].item()) == int(one["len"].item())
check("train_batch khớp one cho câu ngắn", d_tb < 1e-6 and tb_len_ok, f"max diff = {d_tb:.2e}")

# 4. Câu dài: one giữ nguyên
long_rows = data.man[data.man.dur > CROP / SR]
if len(long_rows):
    r = long_rows.iloc[0]
    out = data.one(r.wav_path, r.idx, "cpu")
    w = data.wav(r.wav_path)
    check("Data.one giữ nguyên câu dài", out["x"].shape[1] == len(w)
          and np.abs(out["x"][0].numpy() - w).max() == 0, f"n = {len(w)}")
else:
    print("[SKIP] không có câu dài")

# 5. Xác suất: one = B; A (app) khác B bao nhiêu
print(f"\n{'câu':16s}{'spk':>4s}{'nhãn':>9s}{'dur':>6s}   {'argmax A':>9s}{'argmax B':>9s}{'max|A-B|':>10s}")
d_prob = 0.0
for r in picks.itertuples():
    p_one = probs_of(data.one(r.wav_path, r.idx, "cpu")["x"])
    p_B = probs_of(train_input(r.wav_path))
    p_A = probs_of(app_input(r.wav_path))
    d_prob = max(d_prob, np.abs(p_one - p_B).max())
    print(f"{os.path.basename(r.wav_path):16s}{r.speaker_id:>4}{r.emotion:>9s}{r.dur:>6.2f}   "
          f"{CLASSES[p_A.argmax()]:>9s}{CLASSES[p_B.argmax()]:>9s}{np.abs(p_A - p_B).max():>10.3f}")
    print("   A:", " ".join(f"{c}={v:.3f}" for c, v in zip(CLASSES, p_A)))
    print("   B:", " ".join(f"{c}={v:.3f}" for c, v in zip(CLASSES, p_B)))
check("xác suất Data.one = B", d_prob < 1e-5, f"max diff = {d_prob:.2e}")

print(f"\nKẾT QUẢ: {len(PASS)} PASS, {len(FAIL)} FAIL")
if FAIL:
    print("Lỗi:", FAIL)
    sys.exit(1)