"""Bước 3: UA trên câu < 3 s của speaker 2 và 15: B (huấn luyện) so với A (app).

Đặt tại code/scripts/measure_short_ua.py. Chạy từ gốc repo:
    python code\\scripts\\measure_short_ua.py
Ghi CSV vào code/results/short_ua_A_vs_B.csv.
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
from sklearn.metrics import balanced_accuracy_score
from transformers import Wav2Vec2FeatureExtractor

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from exhubert_common import load_exhubert
from finetune_common import APP_HOLDOUT, CODE_DIR, CROP, DATA_DIR, RESULTS, SR, Data

ROOT = Path(CODE_DIR)
CLASSES = ["angry", "happy", "neutral", "sad"]
N_BOOT = 1000
rng = np.random.default_rng(0)

fe_app, base = load_exhubert("cpu")
fe_train = Wav2Vec2FeatureExtractor.from_pretrained("facebook/hubert-base-ls960")
base.classifier = torch.nn.Linear(base.config.classifier_proj_size, len(CLASSES))
state = {k: v.float() for k, v in
         torch.load(ROOT / "models" / "exhubert_finetuned.pt", map_location="cpu").items()}
base.load_state_dict(state, strict=False)
base.eval()


def probs_of(x):
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(np.asarray(x, dtype=np.float32)).reshape(1, -1)
    with torch.no_grad():
        return F.softmax(base(x).logits.float(), dim=1)[0].numpy()


data = Data(fe_train)
data.man["dur"] = [sf.info(os.path.join(DATA_DIR, p)).duration for p in data.man.wav_path]
hold = data.man[data.man.speaker_id.isin(APP_HOLDOUT)]
short = hold[hold.dur < CROP / SR].reset_index(drop=True)
print(f"câu < 3 s của spk 2/15: {len(short)}  (3a ghi 304)")

y = short.label.values
pB, pA = [], []
for r in short.itertuples():
    pB.append(probs_of(data.one(r.wav_path, r.idx, "cpu")["x"]))
    w, _ = librosa.load(os.path.join(DATA_DIR, r.wav_path), sr=SR, mono=True)
    pA.append(probs_of(np.asarray(fe_app(w, sampling_rate=SR)["input_values"][0], dtype=np.float32)))
pB, pA = np.stack(pB), np.stack(pA)
predB, predA = pB.argmax(1), pA.argmax(1)

uaB, uaA = balanced_accuracy_score(y, predB), balanced_accuracy_score(y, predA)
print(f"\nUA  B (huấn luyện) = {uaB:.3f}   A (app) = {uaA:.3f}   B−A = {uaB - uaA:+.3f}")
print(f"Đối chiếu với comment app: A {uaA:.3f} vs 0.616 (không đệm). "
      "0.602 trong comment app = điều kiện C (23_app_padding.py)")
flips = int((predA != predB).sum())
dtrue = np.abs(pA - pB)[np.arange(len(y)), y].mean()
print(f"câu đổi argmax: {flips}/{len(y)}   trung bình |ΔP| của lớp đúng: {dtrue:.3f}")
print("số câu mỗi lớp:", dict(zip(CLASSES, np.bincount(y, minlength=4).tolist())))

boot = []
for _ in range(N_BOOT):
    i = rng.integers(0, len(y), len(y))
    boot.append(balanced_accuracy_score(y[i], predB[i]) - balanced_accuracy_score(y[i], predA[i]))
lo, hi = np.percentile(boot, [2.5, 97.5])
print(f"KTC 95% bootstrap theo câu của B−A: [{lo:+.3f}; {hi:+.3f}]")

print("\nKẾT LUẬN:")
if hi < 0:
    print("  B tệ hơn A rõ ràng (KTC nằm dưới 0)")
elif lo > 0:
    print("  B tốt hơn A rõ ràng (KTC nằm trên 0)")
else:
    print(f"  Chưa đủ bằng chứng; điểm ước lượng nghiêng về {'A (app)' if uaB - uaA < 0 else 'B'}")

pd.DataFrame({
    "file": short.wav_path, "speaker": short.speaker_id, "label": short.emotion, "dur": short.dur,
    "pred_A": [CLASSES[k] for k in predA], "pred_B": [CLASSES[k] for k in predB],
    **{f"pA_{c}": pA[:, k] for k, c in enumerate(CLASSES)},
    **{f"pB_{c}": pB[:, k] for k, c in enumerate(CLASSES)},
}).to_csv(os.path.join(RESULTS, "short_ua_A_vs_B.csv"), index=False)
print("đã ghi code/results/short_ua_A_vs_B.csv")