"""Vietnamese speech emotion timeline demo (app v2).

Record or upload speech -> two time-aligned panels:
  1. the real pitch (F0) contour, coloured by the emotion predicted at each moment
  2. one probability line per emotion (multi-select)

Emotion over time: a window slides over the audio and each window is scored on
its own, exactly like a training clip.
  - emotion2vec+base + linear classifier (v1): 2 s window, step 0.25 s.
  - ExHuBERT fine-tuned on ViSEC (v2, UA 0.595 speaker-independent vs 0.529 for
    emotion2vec): 3 s window, step 1 s. Zero-shot ExHuBERT calls short clips
    aroused far more often than long ones (code/EXHUBERT.md 5e), so windows
    shorter than the 3 s training crops are avoided. Needs
    models/exhubert_finetuned.pt (Kaggle run of script 17 with FINAL=1);
    the mode is hidden when the file is missing. Slower on CPU (~1 s per window).
Encoding the whole file once is faster but gives each frame long-range context
and file-level normalisation the classifier never saw; on a stitched
neutral/angry/neutral clip it cut mean P(angry) in the angry part from 0.57 to 0.21.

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
MODES = {  # mode -> (kind, model file, window s, step s)
    "Angry / không angry (v1, emotion2vec)": ("e2v", "angry_vs_other.joblib", 2.0, 0.25),
    "4 cảm xúc (v1, emotion2vec)": ("e2v", "four_class.joblib", 2.0, 0.25),
}
if os.path.exists(EXHUBERT_PT):
    MODES = {"4 cảm xúc (v2, ExHuBERT fine-tune)": ("exhubert", EXHUBERT_PT, 3.0, 1.0), **MODES}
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
_exhubert = {}  # loaded on first use: the base model is ~1.3 GB


def exhubert():
    """ExHuBERT with the fine-tuned extension layers and 4-class head (lazy)."""
    if not _exhubert:
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        from exhubert_common import load_exhubert

        fe, model = load_exhubert("cpu")
        model.classifier = torch.nn.Linear(model.config.classifier_proj_size, len(EXHUBERT_CLASSES))
        state = {k: v.float() for k, v in torch.load(EXHUBERT_PT, map_location="cpu").items()}
        missing = set(state) - set(model.state_dict())
        assert not missing, f"unexpected keys in {EXHUBERT_PT}: {sorted(missing)[:3]}"
        model.load_state_dict(state, strict=False)
        _exhubert.update(fe=fe, model=model.eval())
    return _exhubert["fe"], _exhubert["model"]


def exhubert_probs(windows):
    """Class probabilities of the fine-tuned ExHuBERT, one window at a time: (n, 4)."""
    fe, model = exhubert()
    out = []
    with torch.no_grad():
        for w in windows:
            x = fe(w, sampling_rate=SR)["input_values"][0]
            x = torch.from_numpy(np.asarray(x, dtype=np.float32)).reshape(1, -1)
            out.append(F.softmax(model(x).logits, dim=1)[0].numpy())
    return np.stack(out)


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


def emotion_timeline(wav, mode):
    """Sliding-window class probabilities.

    Returns (centre times, probs[n_windows, n_classes], overall probs, classes).
    """
    kind, _, win_s, hop_s = MODES[mode]
    win, hop = int(win_s * SR), int(hop_s * SR)
    if len(wav) <= win:
        starts, windows = [0], [np.pad(wav, (0, win - len(wav))) if kind == "exhubert" else wav]
    else:
        starts = list(range(0, len(wav) - win + 1, hop))
        windows = [wav[s : s + win] for s in starts]
    if kind == "e2v":
        clf = _classifiers[mode]
        classes = list(clf.classes_)
        embs = encode_windows(windows)
        probs = clf.predict_proba(embs)
        overall = clf.predict_proba(embs.mean(axis=0, keepdims=True))[0]
    else:
        classes = EXHUBERT_CLASSES
        probs = exhubert_probs(windows)
        overall = probs.mean(axis=0)
    if len(probs) >= 3:  # light smoothing over 3 neighbouring windows
        kernel = np.ones(3) / 3
        padded = np.pad(probs, ((1, 1), (0, 0)), mode="edge")
        probs = np.stack([np.convolve(padded[:, c], kernel, mode="valid") for c in range(probs.shape[1])], axis=1)
    centres = np.array([(s + min(len(windows[0]), len(wav)) / 2) / SR for s in starts])
    return centres, probs, overall, classes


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
    interp = np.stack([np.interp(f0_times, centres, probs[:, c]) for c in range(len(classes))], axis=1)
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


def analyze(audio_path, mode, selected):
    if not audio_path:
        raise gr.Error("Hãy ghi âm hoặc upload một file audio.")
    wav, _ = librosa.load(audio_path, sr=SR, mono=True)
    duration = len(wav) / SR
    if duration < 0.5:
        raise gr.Error("Audio quá ngắn (cần ít nhất 0,5 giây).")

    centres, probs, overall, classes = emotion_timeline(wav, mode)
    _, _, win_s, hop_s = MODES[mode]

    f0, _, _ = librosa.pyin(wav, fmin=65, fmax=700, sr=SR, frame_length=1024, hop_length=160)
    f0_times = librosa.times_like(f0, sr=SR, hop_length=160)

    result = dict(f0_times=f0_times, f0=f0, centres=centres, probs=probs, classes=classes)
    summary = {DISPLAY[c]: float(p) for c, p in zip(classes, overall)}
    info = (f"Độ dài {duration:.1f} s · {len(centres)} cửa sổ {win_s:g} s (bước {hop_s:g} s) · "
            f"{int(np.sum(~np.isnan(f0)))} khung có cao độ")
    return summary, redraw(result, selected), info, result


def redraw(result, selected):
    """Rebuild the figure from cached results (no model call) when the selection changes."""
    if not result:
        return gr.skip()
    classes = result["classes"]
    chosen = [c for c in classes if DISPLAY[c] in (selected or [])] or classes
    return build_figure(result["f0_times"], result["f0"], result["centres"], result["probs"], classes, chosen)


def mode_classes(mode):
    return EXHUBERT_CLASSES if MODES[mode][0] == "exhubert" else list(_classifiers[mode].classes_)


def class_choices(mode):
    names = [DISPLAY[c] for c in mode_classes(mode)]
    return gr.CheckboxGroup(choices=names, value=names)


with gr.Blocks(title="Cảm xúc giọng nói tiếng Việt") as demo:
    gr.Markdown(
        "## Cảm xúc giọng nói tiếng Việt theo thời gian\n"
        "Ghi âm hoặc upload một đoạn giọng nói. Đường trên là **cao độ giọng thật**, tô màu theo cảm xúc model dự đoán; "
        "đường dưới là xác suất từng cảm xúc. Model: ExHuBERT fine-tune trên ViSEC (v2, nếu có file model) "
        "hoặc emotion2vec+base + classifier train trên ViSEC (v1)."
    )
    gr.Markdown(
        "**Ví dụ** (ghép từ các câu ViSEC: neutral → angry → neutral; hai người nói này **không** có trong dữ liệu train): "
        "`spk2` là ca model nhận đúng; `spk15_that_bai` là ca thất bại, model gần như không nhận ra đoạn giận "
        "(recall angry của người nói này chỉ 17%)."
    )
    with gr.Row():
        with gr.Column(scale=1):
            audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Giọng nói")
            mode = gr.Radio(list(MODES), value=list(MODES)[0], label="Chế độ")
            default_names = [DISPLAY[c] for c in mode_classes(list(MODES)[0])]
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

    result = gr.State(None)
    demo.load(class_choices, inputs=mode, outputs=selected)
    mode.change(class_choices, inputs=mode, outputs=selected)
    mode.change(lambda: None, outputs=result)  # stale results belong to the other classifier
    run.click(analyze, inputs=[audio, mode, selected], outputs=[overall, plot, info, result])
    selected.change(redraw, inputs=[result, selected], outputs=plot)

if __name__ == "__main__":
    demo.launch()
