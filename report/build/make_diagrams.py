"""Method diagrams for the report and slides: FigureSpec JSON (report/build/diagrams/*.json) -> SVG -> PDF + PNG.

The JSON -> SVG step uses figure_renderer.py from the figure-spec skill of github.com/iam-Dylan/research-skills
(not copied here: that repo has no licence file). Point FIGURE_RENDERER at it. SVG -> PDF goes through
headless Chrome (an HTML page sized to the SVG), PDF -> PNG through pdftoppm (poppler).
Run: FIGURE_RENDERER=/path/to/figure_renderer.py python report/build/make_diagrams.py
Writes report/build/figures/<name>.{svg,pdf,png}.
"""
import glob
import json
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SPECS = os.path.join(HERE, "diagrams")
OUT = os.path.join(HERE, "figures")
RENDERER = os.environ.get("FIGURE_RENDERER")
CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")
if not RENDERER or not os.path.exists(RENDERER):
    sys.exit("set FIGURE_RENDERER to figure-spec's scripts/figure_renderer.py")

names = sys.argv[1:] or [os.path.splitext(os.path.basename(p))[0] for p in sorted(glob.glob(os.path.join(SPECS, "*.json")))]
for name in names:
    spec = os.path.join(SPECS, f"{name}.json")
    svg, pdf = os.path.join(OUT, f"{name}.svg"), os.path.join(OUT, f"{name}.pdf")
    subprocess.run([sys.executable, RENDERER, "render", spec, "--output", svg], check=True, capture_output=True)
    w, h = (json.load(open(spec, encoding="utf-8"))["canvas"][k] for k in ("width", "height"))
    with tempfile.TemporaryDirectory() as tmp:
        page = os.path.join(tmp, "page.html")
        with open(page, "w", encoding="utf-8") as fh:
            fh.write(f"<!doctype html><meta charset='utf-8'><style>@page{{size:{w}px {h}px;margin:0}}"
                     f"html,body{{margin:0;padding:0}}svg{{display:block}}</style>{open(svg, encoding='utf-8').read()}")
        if os.path.exists(pdf):
            os.remove(pdf)
        # Chrome writes the PDF, then often exits non-zero on teardown: check the file, not the exit code
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={tmp}/u",
                        f"--print-to-pdf={pdf}", f"file://{page}"], capture_output=True)
        if not os.path.exists(pdf):
            sys.exit(f"Chrome did not write {pdf}")
    subprocess.run(["pdftoppm", "-r", "200", "-png", "-singlefile", pdf, os.path.join(OUT, name)], check=True)
    print("wrote", name)
