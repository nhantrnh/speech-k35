"""Vietnamese speech emotion timeline demo.

Record or upload speech -> two time-aligned panels:
  1. the real pitch (F0) contour, coloured by the emotion predicted at each moment
  2. one probability line per emotion (multi-select)

Emotion over time: a window slides over the audio and each window is scored on
its own, exactly like a training clip. Five modes:
  - 4 classes, emotion2vec+base + linear classifier (v1, the default): 2 s window, step 0.25 s.
  - angry vs not angry, same encoder and window (v1, binary).
  - 4 classes, ExHuBERT fine-tuned on ViSEC (v2, UA 0.595 speaker-independent vs 0.502 for
    the last-layer emotion2vec probe of v1; optional): 3 s window, step 1 s. The 3 s window
    matches the random 3 s crops script 17 trains on. Not enforced everywhere: a file
    shorter than the window is scored whole (no padding), and the live tab scores what it
    has heard so far (1 s, then 2 s) before the window is full. Needs
    models/exhubert_finetuned.pt (Kaggle run of script 17 with FINAL=1 EPOCHS=3, 674 MB):
    downloaded on first run from the team's Google Drive when EXHUBERT_DRIVE_ID
    holds the file id from the link shared in the team chat (MD5-checked; the
    link is not kept in git); the mode is hidden when the file is still missing.
    Slower on CPU (roughly 1 s per window, not measured).
  - the same v2 model with temperature scaling (T = 2.23, report 4.6): probabilities are
    softmax(logits / T). Same predicted emotion as v2, less overconfident: on the 304 held-out
    clips of speakers 2/15, ECE 0.122 -> 0.085 and wrong answers with confidence > 0.8 9.5% -> 0%.
  - v1 + v2 ensemble: v2's 3 s windows, each scored by both the v1 4-class classifier and v2, and
    the two probability vectors averaged (plain v2, not temperature-scaled: on the 304 clips the
    plain mean was better, UA 0.660 vs 0.628, ECE 0.083 vs 0.144; chosen after seeing those clips,
    script 51 section 2b). UA 0.660 vs 0.540 (v1) and 0.616 (v2) there; not yet measured on real
    recordings. Loads both models.
Windows with no speech (too quiet in absolute terms, or mostly below this recording's
speech level) are not scored. If no window is mostly speech, the loud enough ones are
scored (a short clip with pauses); if none is loud enough, nothing is predicted.
"Overall" emotion: v1 classifies the mean embedding of the scored windows, v2 averages
their probabilities. The plotted curves are smoothed over 3 neighbouring windows.
Encoding the whole file once is faster but gives each frame long-range context
and file-level normalisation the classifier never saw; a one-off check on a stitched
neutral/angry/neutral clip gave a much lower P(angry) in the angry part (noted in
the team's plan notes; no script or result file was kept).

Run:  python app.py   (then open http://127.0.0.1:7860)
"""
import os
import sys

import gradio as gr
import joblib
import librosa
import numpy as np
import plotly.graph_objects as go
import torch
import torch.nn.functional as F
from funasr import AutoModel
from plotly.subplots import make_subplots

ROOT = os.path.dirname(os.path.abspath(__file__))
SR = 16000
EXHUBERT_PT = os.path.join(ROOT, "models", "exhubert_finetuned.pt")
EXHUBERT_DRIVE_ID = os.environ.get("EXHUBERT_DRIVE_ID", "")  # from the Drive link shared in the team chat
EXHUBERT_MD5 = "2f32b4730e2dd2c40ead88dabffda5d7"


def fetch_exhubert():
    """Download the fine-tuned ExHuBERT weights from Drive if they are not here yet.

    Written to a .part file and renamed only when the MD5 matches, so an interrupted
    or wrong download never leaves a broken model behind."""
    if os.path.exists(EXHUBERT_PT) or os.environ.get("EXHUBERT_DOWNLOAD") == "0":
        return
    if not EXHUBERT_DRIVE_ID:
        print(f"{EXHUBERT_PT} not found and EXHUBERT_DRIVE_ID not set; the v2 mode is hidden. "
              "Set it to the file id from the team's Drive link, or put the file there by hand.")
        return
    import hashlib

    import gdown

    tmp = EXHUBERT_PT + ".part"
    os.makedirs(os.path.dirname(EXHUBERT_PT), exist_ok=True)
    print(f"Downloading {os.path.basename(EXHUBERT_PT)} from Google Drive (674 MB, first run only)...")
    try:
        gdown.download(id=EXHUBERT_DRIVE_ID, output=tmp, quiet=False)
        md5 = hashlib.md5()
        with open(tmp, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                md5.update(chunk)
        if md5.hexdigest() != EXHUBERT_MD5:
            raise ValueError(f"MD5 {md5.hexdigest()} != {EXHUBERT_MD5}")
        os.replace(tmp, EXHUBERT_PT)
    except Exception as e:  # app still runs with the v1 modes
        print(f"ExHuBERT download failed ({e}); the v2 mode is hidden.")
        if os.path.exists(tmp):
            os.remove(tmp)


fetch_exhubert()
# Temperature scaling for v2 (report 4.6, script 51): mean of the 5 cross-fitted fold temperatures of
# the 5-fold ExHuBERT runs. The app model differs (3 epochs, no validation), so this T is borrowed, not refit.
V2_T = 2.23
V2_CALIBRATED = "4 cảm xúc (v2, ExHuBERT, hiệu chỉnh độ tin cậy)"
V1_MODE = "4 cảm xúc (v1, emotion2vec)"
ENSEMBLE = "4 cảm xúc (ghép v1 + v2)"
TEMPERATURE = {V2_CALIBRATED: V2_T}  # other modes: T = 1
MODES = {  # mode -> (kind, model file, window s, step s)
    "Angry / không angry (v1, emotion2vec)": ("e2v", "angry_vs_other.joblib", 2.0, 0.25),
    V1_MODE: ("e2v", "four_class.joblib", 2.0, 0.25),
}
if os.path.exists(EXHUBERT_PT):
    MODES = {"4 cảm xúc (v2, ExHuBERT fine-tune)": ("exhubert", EXHUBERT_PT, 3.0, 1.0),
             V2_CALIBRATED: ("exhubert", EXHUBERT_PT, 3.0, 1.0),
             ENSEMBLE: ("ensemble", EXHUBERT_PT, 3.0, 1.0), **MODES}
# Default: emotion2vec. ExHuBERT scores higher on ViSEC but, fine-tuned on film clips, was confidently
# wrong on the team's own microphone recordings (report 3b.6); the frozen emotion2vec held up better.
DEFAULT_MODE = V1_MODE
EXHUBERT_CLASSES = ["angry", "happy", "neutral", "sad"]  # order used by scripts 17 / finetune_common
COLORS = {
    "angry": "#d62728",
    "happy": "#e6a100",
    "neutral": "#8c8c8c",
    "sad": "#1f77b4",
    "other": "#8c8c8c",
}
DISPLAY = {"angry": "angry", "happy": "happy", "neutral": "neutral", "sad": "sad", "other": "không angry"}

_encoder = AutoModel(model="iic/emotion2vec_plus_base", disable_update=True).model.eval()
_classifiers = {mode: joblib.load(os.path.join(ROOT, "models", f))
                for mode, (kind, f, _, _) in MODES.items() if kind == "e2v"}
_exhubert = {}  # loaded on first use: the base checkpoint is ~2.7 GB


def exhubert():
    """ExHuBERT with the fine-tuned extension layers and 4-class head (lazy)."""
    if not _exhubert:
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        from exhubert_common import load_exhubert

        fe, model = load_exhubert("cpu")
        model.classifier = torch.nn.Linear(model.config.classifier_proj_size, len(EXHUBERT_CLASSES))
        # Same freezing as script 17: save_trainable stored exactly the tensors left trainable here
        # (extension layers, projector, head); the frozen ones keep the pretrained values.
        model.freeze_og_encoder()
        model.freeze_feature_encoder()
        trained = {n for n, p in model.named_parameters() if p.requires_grad}
        state = {k: v.float() for k, v in torch.load(EXHUBERT_PT, map_location="cpu").items()}
        unexpected = sorted(set(state) - set(model.state_dict()))
        missing = sorted(trained - set(state))
        if unexpected or missing:
            raise RuntimeError(
                f"{EXHUBERT_PT} does not match the model of script 17 (FINAL=1): "
                f"{len(missing)} trained tensors missing (e.g. {missing[:3]}), "
                f"{len(unexpected)} unexpected (e.g. {unexpected[:3]})")
        model.load_state_dict(state, strict=False)  # only frozen tensors are absent from the file
        _exhubert.update(fe=fe, model=model.requires_grad_(False).eval())
    return _exhubert["fe"], _exhubert["model"]


def exhubert_probs(windows, T=1.0):
    """Class probabilities of the fine-tuned ExHuBERT, one window at a time: (n, 4).
    T > 1 flattens them (temperature scaling); the argmax does not change."""
    fe, model = exhubert()
    out = []
    with torch.no_grad():
        for w in windows:
            x = fe(w, sampling_rate=SR)["input_values"][0]
            x = torch.from_numpy(np.asarray(x, dtype=np.float32)).reshape(1, -1)
            out.append(F.softmax(model(x).logits / T, dim=1)[0].numpy())
    return np.stack(out)


def v1_probs_aligned(embs):
    """v1 4-class probabilities in EXHUBERT_CLASSES order (for averaging with v2): (n, 4)."""
    clf = _classifiers[V1_MODE]
    order = [list(clf.classes_).index(c) for c in EXHUBERT_CLASSES]
    return clf.predict_proba(embs)[:, order]


def encode_windows(windows, batch_size=16):
    """Utterance-level emotion2vec embeddings, one per equal-length window: (n, 768).

    Each window is layer-normalised and encoded on its own, like a training clip.
    """
    out = []
    with torch.no_grad():
        for i in range(0, len(windows), batch_size):
            src = torch.from_numpy(np.stack(windows[i : i + batch_size]).astype(np.float32))
            if _encoder.cfg.normalize:
                src = F.layer_norm(src, src.shape[1:])
            x = _encoder.extract_features(src, padding_mask=None)["x"]
            out.append(x.mean(dim=1).cpu().numpy())
    return np.concatenate(out)


SPEECH_FLOOR_DB = -50.0  # a frame quieter than this is never speech
SPEECH_REL = 0.1  # a speech frame is at least 10% of the loud (95th percentile) frames' RMS
MIN_SPEECH = 0.4  # windows with less speech than this are not scored
# Absolute gate: a window whose loud frames (95th percentile RMS) stay below this has no
# speech, whatever the rest of the recording. Below every ViSEC clip (the quietest is about
# -41 dBFS on this measure), above typical room noise; louder noise still passes (energy only).
SPEECH_MIN_DB = -42.0


class NoSpeech(ValueError):
    """No window of the recording holds speech: nothing is predicted."""


def frame_rms(w):
    """RMS of 25 ms frames every 10 ms."""
    return librosa.feature.rms(y=w, frame_length=400, hop_length=160)[0]


def speech_threshold(wav):
    """RMS level separating speech from silence / room noise in this recording."""
    return max(SPEECH_REL * np.percentile(frame_rms(wav), 95), 10 ** (SPEECH_FLOOR_DB / 20))


def speech_ratio(w, thr):
    """Share of 10 ms frames in w that are louder than thr."""
    return float(np.mean(frame_rms(w) > thr))


def loud_enough(w):
    """Absolute gate: the loud frames of w reach SPEECH_MIN_DB."""
    return 20 * np.log10(np.percentile(frame_rms(w), 95) + 1e-12) >= SPEECH_MIN_DB


def has_speech(w, thr):
    """Whether window w is scored: at least MIN_SPEECH of its frames above the recording's
    threshold thr, and loud enough in absolute terms (so silence or quiet noise alone is
    never scored, even when the threshold comes from that noise)."""
    return speech_ratio(w, thr) >= MIN_SPEECH and loud_enough(w)


def smooth3(probs):
    """Mean over 3 neighbouring windows, ignoring unscored (NaN) ones."""
    ok = ~np.isnan(probs[:, 0])
    vals, cnt = np.nan_to_num(probs), ok.astype(float)
    k = np.ones(3)
    # "full" then trimmed, not "same": with fewer than 3 windows "same" returns 3 values
    num = np.stack([np.convolve(vals[:, c], k)[1:-1] for c in range(probs.shape[1])], axis=1)
    den = np.convolve(cnt, k)[1:-1, None]
    return np.where(ok[:, None], num / np.maximum(den, 1), np.nan)


def emotion_timeline(wav, mode):
    """Sliding-window class probabilities.

    Windows that are mostly silence or room noise are not scored (NaN, a gap in the
    plot) and do not count in the overall emotion: each window is normalised on its
    own, so a near-silent one would otherwise be amplified and classified like speech.
    If no window passes (e.g. one short clip with pauses), the windows that are loud
    enough in absolute terms are scored instead (relaxed=True); if none is, NoSpeech is
    raised and nothing is predicted. Probabilities are smoothed over 3 windows.
    Returns (centre times, probs[n_windows, n_classes], overall probs, classes, step, scored,
    total, relaxed).
    """
    kind, _, win_s, hop_s = MODES[mode]
    # short clips: smaller step so the timeline still has ~8 points (cheap: few windows anyway)
    hop_s = min(hop_s, max(0.25, (len(wav) / SR - win_s) / 8))
    win, hop = int(win_s * SR), int(hop_s * SR)
    if len(wav) <= win:
        # no zero-padding up to the window: it shifts ExHuBERT's pooled features (report 4.3). On
        # held-out speakers 2/15, clips < 3 s: UA 0.616 unpadded, 0.585 normalised then padded as in
        # training, 0.602 padded then normalised (the old app); no condition is clearly better (3b.6)
        starts, windows = [0], [wav]
    else:
        starts = list(range(0, len(wav) - win + 1, hop))
        if starts[-1] + win < len(wav):  # one more window flush with the end, so the tail is scored
            starts.append(len(wav) - win)
        windows = [wav[s : s + win] for s in starts]
    thr = speech_threshold(wav)
    keep = np.array([has_speech(w, thr) for w in windows])
    relaxed = not keep.any()
    if relaxed:  # no window is mostly speech: keep those loud enough, as a short clip with pauses
        keep = np.array([loud_enough(w) for w in windows])
    if not keep.any():  # silence or quiet noise only: predict nothing rather than an emotion
        raise NoSpeech(f"no window has speech ({len(keep)} checked)")
    kept = [w for w, k in zip(windows, keep) if k]
    if kind == "e2v":
        clf = _classifiers[mode]
        classes = list(clf.classes_)
        embs = encode_windows(kept)
        scored = clf.predict_proba(embs)
        overall = clf.predict_proba(embs.mean(axis=0, keepdims=True))[0]
    elif kind == "ensemble":
        classes = EXHUBERT_CLASSES
        embs = encode_windows(kept)
        p2 = exhubert_probs(kept)
        scored = (v1_probs_aligned(embs) + p2) / 2
        # overall: each model's own overall rule (v1 on the mean embedding, v2 mean of windows), averaged
        overall = (v1_probs_aligned(embs.mean(axis=0, keepdims=True))[0] + p2.mean(axis=0)) / 2
    else:
        classes = EXHUBERT_CLASSES
        scored = exhubert_probs(kept, TEMPERATURE.get(mode, 1.0))
        overall = scored.mean(axis=0)
    probs = np.full((len(windows), len(classes)), np.nan)
    probs[keep] = scored
    probs = smooth3(probs)
    centres = np.array([(s + min(len(windows[0]), len(wav)) / 2) / SR for s in starts])
    # hold the first / last scored window's value out to the clip edges
    first, last = np.flatnonzero(keep)[[0, -1]]
    centres = np.concatenate([[0.0], centres, [len(wav) / SR]])
    probs = np.concatenate([probs[first:first + 1], probs, probs[last:last + 1]])
    return centres, probs, overall, classes, hop_s, int(keep.sum()), len(keep), relaxed


def clean_f0(wav, thr=None):
    """pYIN contour without the usual microphone artefacts: frames quieter than the speech
    threshold, octave jumps (more than ~5 semitones from the local median in log-F0) and
    voiced runs shorter than 50 ms are dropped."""
    f0, voiced, _ = librosa.pyin(wav, fmin=65, fmax=600, sr=SR, frame_length=1024, hop_length=160)
    rms = librosa.feature.rms(y=wav, frame_length=1024, hop_length=160)[0][:len(f0)]
    loud = rms > (speech_threshold(wav) if thr is None else thr)
    f0 = np.where(voiced & loud, f0, np.nan)
    logf = np.log2(f0)
    med = np.array([np.nanmedian(logf[max(0, i - 10):i + 11]) if not np.isnan(logf[i]) else np.nan
                    for i in range(len(logf))])
    f0 = np.where(np.abs(logf - med) < 0.4, f0, np.nan)  # ~5 semitones off the local median -> octave error
    runs = np.diff(np.concatenate([[0], (~np.isnan(f0)).astype(int), [0]]))
    for a, b in zip(np.where(runs == 1)[0], np.where(runs == -1)[0]):
        if b - a < 5:
            f0[a:b] = np.nan
    return f0, librosa.times_like(f0, sr=SR, hop_length=160)


def build_figure(f0_times, f0, centres, probs, classes, selected):
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.55, 0.45],
        vertical_spacing=0.12,
        subplot_titles=("Cao độ giọng (F0), tô màu theo cảm xúc", "Xác suất từng cảm xúc"),
    )

    # Panel 1: dominant emotion at each pitch frame (probabilities interpolated in time)
    ok = ~np.isnan(probs[:, 0])  # unscored (silent) windows are skipped
    interp = np.stack([np.interp(f0_times, centres[ok], probs[ok, c]) for c in range(len(classes))], axis=1)
    dominant = np.array(classes)[interp.argmax(axis=1)]
    for cls in classes:
        mask = dominant == cls
        mask[1:] |= mask[:-1]  # repeat boundary point so coloured segments touch
        y = np.where(mask, f0, np.nan)
        if np.all(np.isnan(y)):
            continue
        fig.add_trace(
            go.Scatter(
                x=f0_times, y=y, mode="lines", name=f"F0 · {DISPLAY[cls]}",
                line=dict(color=COLORS[cls], width=3), connectgaps=False, legendgroup="f0",
                hovertemplate="%{x:.2f}s · %{y:.0f} Hz<extra>" + DISPLAY[cls] + "</extra>",
            ),
            row=1, col=1,
        )

    # Panel 2: one probability line per selected emotion
    for c, cls in enumerate(classes):
        if cls not in selected:
            continue
        fig.add_trace(
            go.Scatter(
                x=centres, y=probs[:, c], mode="lines", name=f"P({DISPLAY[cls]})",
                line=dict(color=COLORS[cls], width=2.5, dash="solid" if cls != "other" else "dot"),
                legendgroup="prob",
                hovertemplate="%{x:.2f}s · %{y:.2f}<extra>" + DISPLAY[cls] + "</extra>",
            ),
            row=2, col=1,
        )

    fig.update_yaxes(title_text="Hz", row=1, col=1)
    fig.update_yaxes(title_text="xác suất", range=[0, 1], row=2, col=1)
    fig.update_xaxes(title_text="thời gian (s)", row=2, col=1)
    fig.update_layout(height=620, hovermode="x unified", margin=dict(l=60, r=20, t=60, b=50),
                      legend=dict(orientation="h", y=-0.15))
    return fig


MAX_ANALYZE_S = 120.0  # longer uploads are cut to their first 2 minutes


def analyze(audio_path, mode, selected):
    if not audio_path:
        raise gr.Error("Hãy ghi âm hoặc upload một file audio.")
    wav, _ = librosa.load(audio_path, sr=SR, mono=True)
    duration = len(wav) / SR
    if duration < 0.5:
        raise gr.Error("Audio quá ngắn (cần ít nhất 0,5 giây).")
    cut = ""
    if duration > MAX_ANALYZE_S:  # v2 scores ~1 s per window on CPU: a 10 min file would block the UI
        wav, cut = wav[: int(MAX_ANALYZE_S * SR)], f" · chỉ phân tích {MAX_ANALYZE_S:g} s đầu (file dài {duration:.0f} s)"
        duration = MAX_ANALYZE_S

    try:
        centres, probs, overall, classes, hop_s, n_scored, n_win, relaxed = emotion_timeline(wav, mode)
    except NoSpeech:
        raise gr.Error(f"Không phát hiện tiếng nói: không cửa sổ nào đủ to (từ {SPEECH_MIN_DB:g} dBFS). "
                       "Hãy nói to hơn hoặc gần micro hơn.")
    win_s = MODES[mode][2]

    f0, f0_times = clean_f0(wav)

    result = dict(f0_times=f0_times, f0=f0, centres=centres, probs=probs, classes=classes)
    summary = {DISPLAY[c]: float(p) for c, p in zip(classes, overall)}
    how = {"e2v": "phân loại embedding trung bình",
           "ensemble": "trung bình của v1 (embedding trung bình) và v2 (trung bình xác suất)"}.get(
        MODES[mode][0], "trung bình xác suất")
    rule = (f"không cửa sổ nào có đủ {MIN_SPEECH:.0%} khung có tiếng nên chấm mọi cửa sổ to từ {SPEECH_MIN_DB:g} dBFS"
            if relaxed else f"bỏ cửa sổ có dưới {MIN_SPEECH:.0%} khung có tiếng hoặc nhỏ hơn {SPEECH_MIN_DB:g} dBFS")
    info = (f"Độ dài {duration:.1f} s · chấm {n_scored}/{n_win} cửa sổ {win_s:g} s (bước {hop_s:g} s; {rule}) · "
            f"cảm xúc tổng: {how} của các cửa sổ được chấm · đường xác suất làm mượt 3 cửa sổ · "
            f"{int(np.sum(~np.isnan(f0)))} khung có cao độ{cut}")
    return summary, redraw(result, selected), info, result


def redraw(result, selected):
    """Rebuild the figure from cached results (no model call) when the selection changes."""
    if not result:
        return gr.skip()
    classes = result["classes"]
    chosen = [c for c in classes if DISPLAY[c] in (selected or [])] or classes
    return build_figure(result["f0_times"], result["f0"], result["centres"], result["probs"], classes, chosen)


def mode_classes(mode):
    return list(_classifiers[mode].classes_) if MODES[mode][0] == "e2v" else EXHUBERT_CLASSES


def class_choices(mode):
    names = [DISPLAY[c] for c in mode_classes(mode)]
    return gr.CheckboxGroup(choices=names, value=names)


def window_probs(w, mode):
    """Class probabilities for one window: (probs[n_classes], classes)."""
    if MODES[mode][0] == "exhubert":
        return exhubert_probs([w], TEMPERATURE.get(mode, 1.0))[0], EXHUBERT_CLASSES
    if MODES[mode][0] == "ensemble":
        return (v1_probs_aligned(encode_windows([w]))[0] + exhubert_probs([w])[0]) / 2, EXHUBERT_CLASSES
    clf = _classifiers[mode]
    return clf.predict_proba(encode_windows([w]))[0], list(clf.classes_)


LIVE_STEP_S = 1.0  # one prediction per second of new audio
LIVE_MAX_S = 120.0


def live_reset():
    return None, None, "Bấm ghi âm và bắt đầu nói."


def live_update(chunk, state, mode):
    """Streaming microphone: append the new chunk, score the latest window once per second."""
    if chunk is None:
        return gr.skip(), gr.skip(), gr.skip(), state
    sr, x = chunk
    x = np.asarray(x)
    if x.size == 0:  # the browser can send an empty chunk
        return gr.skip(), gr.skip(), gr.skip(), state
    if np.issubdtype(x.dtype, np.integer):  # PCM (Gradio sends int16): scale by the type, not the amplitude
        x = x.astype(np.float32) / float(np.iinfo(x.dtype).max + 1)
    else:
        x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != SR:
        x = librosa.resample(x, orig_sr=sr, target_sr=SR)
    if state is None or state["mode"] != mode:
        state = dict(mode=mode, buf=np.zeros(0, np.float32), scored=0, centres=[], probs=[],
                     f0=np.zeros(0), f0_t=np.zeros(0), classes=None)
    state["buf"] = np.concatenate([state["buf"], x])[-int(LIVE_MAX_S * SR):]
    buf, win = state["buf"], int(MODES[mode][2] * SR)
    thr = speech_threshold(buf)  # from everything heard so far; has_speech also needs SPEECH_MIN_DB
    while len(buf) - state["scored"] >= int(LIVE_STEP_S * SR):
        state["scored"] += int(LIVE_STEP_S * SR)
        end = state["scored"]
        w = buf[max(0, end - win):end]
        state["classes"] = state["classes"] or mode_classes(mode)
        if not has_speech(w, thr):  # silence / room noise: leave a gap, predict nothing
            p = np.full(len(state["classes"]), np.nan)
        else:  # the first 1-2 s are scored as they are (shorter than the window), not padded
            p, state["classes"] = window_probs(w, mode)
        state["centres"].append(max(0.0, end - win / 2) / SR if end >= win else end / (2 * SR))
        state["probs"].append(p)
        seg = buf[max(0, end - int(LIVE_STEP_S * SR)):end]
        f0, t = clean_f0(seg, thr)
        state["f0"] = np.concatenate([state["f0"], f0])
        state["f0_t"] = np.concatenate([state["f0_t"], t + (end - len(seg)) / SR])
    if not state["probs"]:
        return gr.skip(), gr.skip(), f"Đang nghe… {len(buf) / SR:.1f} s", state
    classes, probs = state["classes"], np.array(state["probs"])
    scored = ~np.isnan(probs[:, 0])
    if not scored.any():
        return gr.skip(), gr.skip(), f"Chưa nghe thấy tiếng nói… {len(buf) / SR:.1f} s", state
    fig = build_figure(state["f0_t"], state["f0"], np.array(state["centres"]), probs, classes, classes)
    last = {DISPLAY[c]: float(v) for c, v in zip(classes, probs[scored][-1])}
    info = f"{len(buf) / SR:.1f} s · {len(probs)} lần dự đoán · cửa sổ {MODES[mode][2]:g} s gần nhất, mỗi {LIVE_STEP_S:g} s"
    return fig, last, info, state


with gr.Blocks(title="Cảm xúc giọng nói tiếng Việt") as demo:
    gr.Markdown(
        "## Cảm xúc giọng nói tiếng Việt theo thời gian\n"
        "Ghi âm hoặc upload một đoạn giọng nói. Đường trên là **cao độ giọng thật**, tô màu theo cảm xúc model dự đoán; "
        "đường dưới là xác suất từng cảm xúc. Model: ExHuBERT fine-tune trên ViSEC (v2, nếu có file model) "
        "hoặc emotion2vec+base + classifier train trên ViSEC (v1). "
        "Chế độ v2 **hiệu chỉnh độ tin cậy** cho cùng cảm xúc như v2 nhưng xác suất bớt tự tin "
        f"(chia logit cho T = {V2_T:g}, báo cáo mục 4.6). Chế độ **ghép v1 + v2** lấy trung bình xác suất của hai model "
        "(chậm như v2)."
    )
    gr.Markdown(
        "**Ví dụ** (ghép từ các câu ViSEC: neutral → angry → neutral; hai người nói này **không** có trong dữ liệu train): "
        "`spk2`: cả v1 và v2 đều nhận ra đoạn giận. `spk15_that_bai`: v1 (emotion2vec) gần như không nhận ra "
        "(probe emotion2vec của đánh giá 5 fold chỉ nhận đúng 3/18 câu angry của người nói này), "
        "v2 (ExHuBERT) nhận ra đoạn giận ở giữa file."
    )
    with gr.Tab("Phân tích file / ghi âm"):
        with gr.Row():
            with gr.Column(scale=1):
                audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Giọng nói")
                mode = gr.Radio(list(MODES), value=DEFAULT_MODE, label="Chế độ")
                default_names = [DISPLAY[c] for c in mode_classes(DEFAULT_MODE)]
                # Start with every possible name as a valid choice so requests that arrive before
                # (or without) the page-load update still validate; mode changes narrow the list.
                selected = gr.CheckboxGroup(choices=list(dict.fromkeys(DISPLAY.values())), value=default_names,
                                            label="Hiện đường xác suất cho")
                run = gr.Button("Phân tích", variant="primary")
                overall = gr.Label(label="Cảm xúc tổng của cả đoạn")
                info = gr.Markdown()
            with gr.Column(scale=2):
                plot = gr.Plot(label="Dòng thời gian cảm xúc")

        examples_dir = os.path.join(ROOT, "examples")
        if os.path.isdir(examples_dir):
            gr.Examples(
                examples=[[os.path.join(examples_dir, f)] for f in sorted(os.listdir(examples_dir)) if f.endswith(".wav")],
                inputs=[audio],
            )

    with gr.Tab("Thời gian thực"):
        gr.Markdown(
            "Nói vào micro: cứ mỗi giây model dự đoán trên **cửa sổ gần nhất** (2 s với v1, 3 s với v2; "
            "1–2 giây đầu dùng phần đã nghe, ngắn hơn cửa sổ) và vẽ nối vào đồ thị, không làm mượt. "
            "Giây nào không có tiếng nói thì không dự đoán. v2 (ExHuBERT) chậm hơn v1 trên CPU nên có thể trễ. "
            "Phần cuối chưa đủ 1 giây khi dừng ghi thì không được chấm. "
            "Micro chỉ dùng được khi mở app qua `localhost` hoặc HTTPS."
        )
        with gr.Row():
            with gr.Column(scale=1):
                live_mode = gr.Radio(list(MODES), value=DEFAULT_MODE, label="Chế độ")
                live_audio = gr.Audio(sources=["microphone"], streaming=True, type="numpy", label="Micro")
                live_label = gr.Label(label="Cảm xúc ở cửa sổ gần nhất")
                live_info = gr.Markdown("Bấm ghi âm và bắt đầu nói.")
            with gr.Column(scale=2):
                live_plot = gr.Plot(label="Dòng thời gian cảm xúc (trực tiếp)")
        live_state = gr.State(None)
        live_audio.stream(live_update, inputs=[live_audio, live_state, live_mode],
                          outputs=[live_plot, live_label, live_info, live_state],
                          stream_every=0.5, time_limit=LIVE_MAX_S)
        live_audio.start_recording(live_reset, outputs=[live_state, live_label, live_info])
        live_mode.change(live_reset, outputs=[live_state, live_label, live_info])

    result = gr.State(None)
    demo.load(class_choices, inputs=mode, outputs=selected)
    mode.change(class_choices, inputs=mode, outputs=selected)
    mode.change(lambda: None, outputs=result)  # stale results belong to the other classifier
    run.click(analyze, inputs=[audio, mode, selected], outputs=[overall, plot, info, result])
    selected.change(redraw, inputs=[result, selected], outputs=plot)

if __name__ == "__main__":
    demo.launch()
