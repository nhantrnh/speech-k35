"""Utterance pooling that ignores zero-padding (paper proposal, B1/B2).

The legacy recipe zero-pads clips to 3 s and averages every frame, padding included.
Checked on CPU (paper/PROPOSAL.md §5.1): this changes a 1.4 s clip's pooled vector a lot,
and for wav2vec2-base-vi a mask is not enough, because its group-norm feature encoder
normalises over the padded samples too. So:
  ExHuBERT (layer norm)     pass attention_mask, pool only the real frames;
  wav2vec2 (group norm)     never pad: run each clip on its own, unpadded.

POOL:
  mean         legacy: average all frames, padding included (B0, B0')
  masked_mean  average the real frames only (isolates the padding fix)
  attn         learned attention weights over the real frames (B1, B2)

A batch carries "x" (B, samples, zero-padded) and "len" (B,) real sample counts.
"""
import torch
import torch.nn as nn

POOLS = ("mean", "masked_mean", "attn")


class Pool(nn.Module):
    """(B, T, d) frames + (B, T) bool mask of real frames -> (B, d)."""

    def __init__(self, kind, dim):
        super().__init__()
        assert kind in POOLS
        self.kind = kind
        self.score = nn.Linear(dim, 1) if kind == "attn" else None

    def forward(self, h, mask):
        if self.kind == "mean":
            return h.mean(dim=1)
        if self.kind == "masked_mean":
            m = mask.unsqueeze(-1).to(h.dtype)
            return (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)
        w = self.score(h).squeeze(-1).masked_fill(~mask, float("-inf")).softmax(dim=1)
        return (w.unsqueeze(-1) * h).sum(dim=1)


def sample_mask(x, lens):
    return torch.arange(x.shape[1], device=x.device)[None, :] < lens[:, None]


class ExHuBERTPooled(nn.Module):
    """ExHuBERT body + projector + Pool + 4-class head.

    mean: same computation as the legacy model(x).logits (no mask).
    masked_mean / attn: attention_mask passed to the encoder, pooling over real frames."""

    def __init__(self, base, kind, n_classes):
        super().__init__()
        self.base, self.kind = base, kind
        self.pool = Pool(kind, base.config.classifier_proj_size)
        self.head = nn.Linear(base.config.classifier_proj_size, n_classes)

    def forward(self, x, lens):
        enc = self.base.hubert
        if self.kind == "mean":
            h = enc(x, return_dict=True).last_hidden_state
            mask = torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
        else:
            am = sample_mask(x, lens).long()
            h = enc(x, attention_mask=am, return_dict=True).last_hidden_state
            mask = enc._get_feature_vector_attention_mask(h.shape[1], am).bool()
        return self.head(self.pool(self.base.projector(h), mask))


class W2V2Pooled(nn.Module):
    """wav2vec2 encoder + Pool + linear head.

    mean: legacy padded batch, average of all frames.
    masked_mean / attn: every clip runs alone at its real length (no padding at all),
    so the group-norm statistics only see real samples."""

    def __init__(self, encoder, kind, n_classes):
        super().__init__()
        self.encoder, self.kind = encoder, kind
        self.pool = Pool(kind, encoder.config.hidden_size)
        self.head = nn.Linear(encoder.config.hidden_size, n_classes)

    def forward(self, x, lens):
        if self.kind == "mean":
            h = self.encoder(x).last_hidden_state
            mask = torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)
            return self.head(self.pool(h, mask))
        out = []
        for i in range(x.shape[0]):
            h = self.encoder(x[i:i + 1, :int(lens[i])]).last_hidden_state
            out.append(self.pool(h, torch.ones(h.shape[:2], dtype=torch.bool, device=h.device)))
        return self.head(torch.cat(out))
