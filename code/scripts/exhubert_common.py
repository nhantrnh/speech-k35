"""Load ExHuBERT (amiriparian/ExHuBERT) with fixes for newer transformers.

Shared by scripts 12 and 14.
"""
import sys

from transformers import AutoModelForAudioClassification, Wav2Vec2FeatureExtractor

# ExHuBERT's remote code imports transformers.deepspeed, removed in transformers 5
try:
    import transformers.deepspeed  # noqa: F401
except ImportError:
    import transformers.integrations.deepspeed as _ds
    sys.modules["transformers.deepspeed"] = _ds

MODEL = "amiriparian/ExHuBERT"
REVISION = "b158d45ed8578432468f3ab8d46cbe5974380812"  # pinned in the model card
SR = 16000
HEADS = ["lowA_neg", "lowA_neu", "lowA_pos", "highA_neg", "highA_neu", "highA_pos"]


def patch_attention(model):
    """Make ExHuBERT's remote code work with the refactored HubertAttention.

    Newer transformers read self.config._attn_implementation inside attention
    and return (out, weights); ExHuBERT builds attention without a config and
    unpacks three values. Older transformers return three values already.
    """
    from transformers.models.hubert.modeling_hubert import HubertAttention

    model.config._attn_implementation = "eager"  # same math as the original
    for m in model.modules():
        if isinstance(m, HubertAttention) and getattr(m, "config", 1) is None:
            m.config = model.config
            orig = m.forward

            def forward(*args, _orig=orig, **kwargs):
                out = _orig(*args, **kwargs)
                return (*out, None) if len(out) == 2 else out

            m.forward = forward
    return model


def load_exhubert(device):
    fe = Wav2Vec2FeatureExtractor.from_pretrained("facebook/hubert-base-ls960")
    model = AutoModelForAudioClassification.from_pretrained(
        MODEL, trust_remote_code=True, revision=REVISION)
    return fe, patch_attention(model).to(device).eval()
