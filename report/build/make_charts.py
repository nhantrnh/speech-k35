"""Render the four slide charts as PNG (report/build/charts/), placed by build_slides.js.

Images instead of native PowerPoint charts: Keynote, and so the PDF export, drops the
pptxgenjs charts. Numbers are the ones in report/report.md. Sizes match the slide boxes.
Run: python report/build/make_charts.py   (needs matplotlib)
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "charts")
INK, MUTED, GRID = "#1B2333", "#3B4A63", "#DDE2EA"
EMO = {"angry": "#D1495B", "happy": "#E39B1B", "neutral": "#8D99AE", "sad": "#1D7A8C"}
BLUE, GREY = "#2E4A7D", "#8D99AE"
plt.rcParams.update({"font.family": "Arial", "font.size": 13, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 14, "axes.titlecolor": INK,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})


def fmt(v, dec):
    return f"{v:.{dec}f}".replace(".", ",")


def frame(ax, ymax=None, grid=True):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
    ax.tick_params(length=0)
    if ymax is not None:
        ax.set_ylim(0, ymax)


def label(ax, bars, dec):
    for b in bars:
        ax.annotate(fmt(b.get_height(), dec), (b.get_x() + b.get_width() / 2, b.get_height()), ha="center",
                    va="bottom", xytext=(0, 3), textcoords="offset points", fontsize=12, color=INK)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, facecolor="white")
    plt.close(fig)


os.makedirs(OUT, exist_ok=True)

# slide 2: utterances per emotion
fig, ax = plt.subplots(figsize=(5.7, 2.9), layout="constrained")
names, vals = ["neutral", "angry", "happy", "sad"], [1507, 1466, 1228, 1079]
bars = ax.barh(names[::-1], vals[::-1], color=[EMO[n] for n in names[::-1]], height=0.65)
for b in bars:
    ax.annotate(f"{int(b.get_width()):,}".replace(",", "."), (b.get_width(), b.get_y() + b.get_height() / 2),
                va="center", xytext=(4, 0), textcoords="offset points", fontsize=12, color=INK)
frame(ax, grid=False)
ax.spines["bottom"].set_visible(False)
ax.set_xticks([])
ax.set_xlim(0, 1800)
ax.set_title("Số câu theo cảm xúc")
save(fig, "classes.png")

# slide 5: UA of the demo systems
fig, ax = plt.subplots(figsize=(8.3, 5.2), layout="constrained")
labels = ["emotion2vec\ntầng cuối", "emotion2vec\nTB 8 tầng", "ExHuBERT\nzero-shot", "ExHuBERT\nhiệu chỉnh",
          "ExHuBERT\nprobe", "ExHuBERT\nfine-tune"]
vals = [0.489, 0.529, 0.387, 0.424, 0.545, 0.595]
bars = ax.bar(labels, vals, color=[GREY, GREY, BLUE, BLUE, BLUE, EMO["angry"]], width=0.62)
label(ax, bars, 3)
ax.axhline(0.25, color=MUTED, linestyle="--", linewidth=1)
ax.text(-0.42, 0.258, "đoán bừa 0,25", ha="left", va="bottom", fontsize=11, color=MUTED)
frame(ax, 0.7)
ax.yaxis.set_major_formatter(lambda v, _: fmt(v, 1))
ax.set_title("UA 4 lớp, 5 fold chia theo người nói")
save(fig, "demo.png")


def grouped(fname, cats, series, colors, ymax, dec, title, yfmt):
    fig, ax = plt.subplots(figsize=(7.5, 5.2), layout="constrained")
    w = 0.36
    for i, (name, vals) in enumerate(series):
        xs = [k + (i - 0.5) * w for k in range(len(cats))]
        label(ax, ax.bar(xs, vals, w * 0.95, color=colors[i], label=name), dec)
    ax.set_xticks(range(len(cats)), cats)
    frame(ax, ymax)
    ax.yaxis.set_major_formatter(yfmt)
    ax.set_title(title)
    ax.legend(frameon=False, loc="upper left", ncols=2, fontsize=12)
    save(fig, fname)


# slide 6: split by speaker vs by utterance
grouped("split.png", ["ExHuBERT fine-tune", "Chỉ biết người nói\n(không nghe âm thanh)"],
        [("Chia theo người nói", [0.595, 0.25]), ("Chia theo câu", [0.694, 0.453])],
        ["#1D7A8C", "#D1495B"], 0.85, 3, "UA trung bình 5 fold", lambda v, _: fmt(v, 1))

# slide 7: E1, share of neutral read speech heard as high arousal
grouped("e1.png", ["FLEURS\ntiếng Anh", "FLEURS\ntiếng Việt", "FLEURS\nQuan Thoại", "VIVOS\ntiếng Việt"],
        [("Nguyên câu", [1.8, 2.8, 4.0, 51.6]), ("Đoạn 3 giây", [13.5, 24.1, 27.2, 57.0])],
        [GREY, "#D1495B"], 72, 1, "% câu bị ExHuBERT zero-shot xem là kích động cao", lambda v, _: f"{v:.0f}")
print("charts in", OUT)
