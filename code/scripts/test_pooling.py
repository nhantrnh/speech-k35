"""CPU checks for pooled_models.py and the batch lengths in finetune_common.py (no GPU, seconds).

Tiny random-weight copies of both encoders keep the real conv front-end and norm type
(ExHuBERT: layer norm; wav2vec2-base-vi: group norm). Checks:
  1. masked_mean / attn: a clip gives the same logits unpadded, padded to 3 s or to 5 s,
     and alone or inside a batch of clips with other lengths; mean does not (legacy).
  2. frame counts from _get_feat_extract_output_lengths match the encoder output.
  3. gradients reach the attention scorer.
  4. Data.train_batch / Data.one report the real lengths and zero the padding.
Run: python code/scripts/test_pooling.py   (exits non-zero on failure)
"""
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exhubert_common  # noqa: E402  (transformers.deepspeed shim for the remote code)
from pooled_models import ExHuBERTPooled, W2V2Pooled  # noqa: E402
from transformers import AutoConfig, HubertConfig, Wav2Vec2Model  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402

SR = 16000
TINY = dict(hidden_size=64, num_attention_heads=4, intermediate_size=128, num_conv_pos_embeddings=16,
            num_conv_pos_embedding_groups=4, classifier_proj_size=16, num_hidden_layers=2,
            hidden_dropout=0.0, attention_dropout=0.0, activation_dropout=0.0, feat_proj_dropout=0.0,
            layerdrop=0.0, final_dropout=0.0, mask_time_prob=0.0)
failures = []


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    if not ok:
        failures.append(msg)


def tiny_exhubert():
    snap = snapshot_download(exhubert_common.MODEL, revision=exhubert_common.REVISION,
                             allow_patterns=["*.py", "config.json"])
    sys.path.insert(0, snap)
    import ExHuBERT_model as exm
    cfg = HubertConfig(**{**json.load(open(os.path.join(snap, "config.json"))), **TINY})
    return exhubert_common.patch_attention(exm.ExHuBERT(cfg))


def tiny_w2v2():
    cfg = AutoConfig.from_pretrained("nguyenvulebinh/wav2vec2-base-vi")
    for k, v in TINY.items():
        setattr(cfg, k, v)
    return Wav2Vec2Model(cfg)


def pad(w, n):
    x = torch.zeros(1, n)
    x[0, :w.shape[0]] = w
    return x


torch.manual_seed(0)
clips = [torch.randn(int(s * SR)) for s in (1.0, 1.43, 2.71)]  # lengths not a multiple of 320
for name, make, wrap, enc_of in [
        ("ExHuBERT", tiny_exhubert, ExHuBERTPooled, lambda m: m.base.hubert),
        ("w2v2-vi", tiny_w2v2, W2V2Pooled, lambda m: m.encoder)]:
    base = make()
    for kind in ("mean", "masked_mean", "attn"):
        torch.manual_seed(1)
        model = wrap(base, kind, 4).eval()
        with torch.no_grad():
            w = clips[1]
            n = torch.tensor([w.shape[0]])
            alone = model(w[None], n)
            p3, p5 = model(pad(w, 3 * SR), n), model(pad(w, 5 * SR), n)
            batch = torch.zeros(3, 3 * SR)
            for i, c in enumerate(clips):
                batch[i, :c.shape[0]] = c
            lens = torch.tensor([c.shape[0] for c in clips])
            together = model(batch, lens)
            each = torch.cat([model(c[None], torch.tensor([c.shape[0]])) for c in clips])
        same = torch.allclose(alone, p3, atol=1e-5) and torch.allclose(p3, p5, atol=1e-5)
        in_batch = torch.allclose(together, each, atol=1e-5)
        if kind == "mean":
            check(not same, f"{name} mean: padding changes the logits (legacy behaviour)")
        else:
            check(same, f"{name} {kind}: same logits unpadded / padded to 3 s / padded to 5 s")
            check(in_batch, f"{name} {kind}: same logits alone and inside a mixed-length batch")
    enc = enc_of(model)
    ok = True
    for s in (16000, 22880, 22881, 47999, 48000):
        T = enc(torch.randn(1, s)).last_hidden_state.shape[1]
        ok &= T == int(enc._get_feat_extract_output_lengths(torch.tensor(s)))
    check(ok, f"{name}: frame-count formula matches the encoder output")
    model = wrap(base, "attn", 4).train()
    loss = model(batch, lens).logsumexp(1).sum()
    loss.backward()
    check(model.pool.score.weight.grad is not None and model.pool.score.weight.grad.abs().sum() > 0,
          f"{name} attn: gradient reaches the attention scorer")

# 4. real lengths from the data loader (first 16 utterances; needs data/manifest.csv)
try:
    import numpy as np
    from finetune_common import CROP, Data
    from transformers import Wav2Vec2FeatureExtractor
    data = Data(Wav2Vec2FeatureExtractor.from_pretrained("facebook/hubert-base-ls960"), limit=16)
    rows = data.man.head(8)
    b = data.train_batch(rows, np.random.default_rng(0), torch.device("cpu"))
    want = [min(len(data.wav(p)), CROP) for p in rows.wav_path]
    check(b["len"].tolist() == want, "train_batch: len = min(clip, 3 s)")
    check(all(b["x"][i, n:].abs().sum() == 0 for i, n in enumerate(want)), "train_batch: zero after len")
    r = rows.iloc[0]
    o = data.one(r.wav_path, r.idx, torch.device("cpu"))
    check(int(o["len"]) == len(data.wav(r.wav_path)) and o["x"].shape[1] >= CROP, "one: real len, padded to >= 3 s")
except FileNotFoundError as e:
    print(f"SKIP data checks ({e})")

print(f"\n{len(failures)} failure(s)")
sys.exit(1 if failures else 0)
