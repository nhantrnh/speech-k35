"""Merge the report into one document and export it.

report/report.md holds Parts 0, 2, 3, 4, 5; Part 1 lives in literature/report_part1_papers.md.
This script puts Part 1 between Part 0 and Part 2, lifts every heading one level so each
Part is a top-level heading, turns repo-relative links into GitHub links (they would break
in Word/PDF), and writes:
  report/report_full.md     the merged Markdown
  report/report_full.docx   via pandoc
  report/report_full.pdf    via pandoc -> LaTeX (report/build/latex/report_template.tex) -> xelatex
Needs: pip install pypandoc_binary; xelatex (MacTeX or TeX Live) for the PDF.
Run: python report/build/build_report.py
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

import pypandoc

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORT = os.path.join(ROOT, "report")
GITHUB = "https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/"  # tag of the revised report, so links do not drift with main
MD = "markdown+lists_without_preceding_blankline"  # report lists follow their lead-in line directly
XELATEX = "xelatex"  # TeX Live / MacTeX
TITLE = "Nhận dạng cảm xúc tiếng nói tiếng Việt trên ViSEC"
SUBTITLE = ("Đồ án cuối kỳ môn Xử lý tiếng nói, MS HCMUS · Nhóm: Trương Thành Nhân (MSHV 25C15053, trưởng nhóm), "
            "Trần Ngọc Vỹ (MSHV 25C15069), Trần Đình Quang (MSHV 25C11060)")


def absolute_links(text, base_dir):
    """Rewrite relative Markdown links as GitHub links, resolved from base_dir (repo-relative)."""
    def fix(m):
        label, target = m.group(1), m.group(2)
        if re.match(r"^(https?:|mailto:|#)", target):
            return m.group(0)
        path = os.path.normpath(os.path.join(base_dir, target))
        return f"[{label}]({GITHUB}{path})"
    return re.sub(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)\)", fix, text)  # images (![..](..)) stay local, embedded by pandoc


def read(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


main = read(os.path.join(REPORT, "report.md"))
part1 = read(os.path.join(ROOT, "literature", "report_part1_papers.md"))

# report.md: drop its title block (title, byline, layout note) and lift ## -> #, ### -> ##
body = main[main.index("## Phần 0"):]
body = re.sub(r"^(#{2,6}) ", lambda m: m.group(1)[1:] + " ", body, flags=re.M)
body = absolute_links(body, "report")
part1 = absolute_links(part1, "literature")
# one bibliography for the whole report: move Part 1's reference list to the end, one entry per paragraph
refs_at = part1.index("## Tài liệu tham khảo")
refs = part1[refs_at:].replace("## Tài liệu tham khảo", "# Tài liệu tham khảo", 1)
refs = re.sub(r"\n(\[\d+\] )", r"\n\n\1", refs)
part1 = part1[:refs_at]

split = body.index("# Phần 2")
merged = (f"---\ntitle: \"{TITLE}\"\nsubtitle: \"{SUBTITLE}\"\nlang: vi\n---\n\n"
          + body[:split].rstrip().rstrip("-").rstrip() + "\n\n" + part1.strip() + "\n\n" + body[split:].rstrip() + "\n\n" + refs.strip() + "\n")
out_md = os.path.join(REPORT, "report_full.md")
with open(out_md, "w", encoding="utf-8") as f:
    f.write(merged)
print("wrote", out_md)

out_docx = os.path.join(REPORT, "report_full.docx")
pypandoc.convert_file(out_md, "docx", format=MD, outputfile=out_docx, extra_args=["--toc", "--toc-depth=2", "--resource-path", REPORT])
print("wrote", out_docx)

# PDF: pandoc -> LaTeX with the team's report template (report/build/latex/report_template.tex, same layout as the
# LLM course report), then xelatex twice for the table of contents.
LATEX = os.path.join(REPORT, "build", "latex")
with tempfile.TemporaryDirectory() as tmp:
    tex = os.path.join(tmp, "report_full.tex")
    pypandoc.convert_file(out_md, "latex", format=MD, outputfile=tex,
                          extra_args=["--standalone", "--template", os.path.join(LATEX, "report_template.tex"),
                                      "--resource-path", REPORT, "-V", f"graphicspath={REPORT}/",
                                      "-V", f"logo={os.path.join(LATEX, 'hcmus-logo.png')}", "-V", "date=Tháng 11 năm 2026"])
    # vector figures: report.md shows the PNGs (GitHub, .docx); LaTeX uses the PDFs written next to them by make_figures.py
    src0 = read(tex)
    with open(tex, "w", encoding="utf-8") as f:
        # 1.2x so the 9 pt figure text reads close to the 12 pt body; \pandocbounded still caps the width at the line
        f.write(re.sub(r"\\includegraphics(\[[^\]]*\])?\{(build/figures/[a-z0-9_]+)\.png\}", r"\\includegraphics[scale=1.2]{\2.pdf}", src0))
    # characters Latin Modern lacks
    glyphs = {"≤": r"\ensuremath{\leq}", "≈": r"\ensuremath{\approx}", "≥": r"\ensuremath{\geq}", "α": r"\ensuremath{\alpha}", "β": r"\ensuremath{\beta}", "λ": r"\ensuremath{\lambda}", "τ": r"\ensuremath{\tau}", "ℓ": r"\ensuremath{\ell}", "′": r"\ensuremath{^{\prime}}", "ᵀ": r"\textsuperscript{T}", "✅": r"\textcolor{green!50!black}{\ding{51}}", "❌": r"\textcolor{red!70!black}{\ding{55}}",
              "🟡": r"\textcolor{orange}{\ding{108}}", "ᵇ": r"\textsuperscript{b}"}
    src = read(tex)
    for ch, cmd in glyphs.items():
        src = src.replace(ch, cmd)
    with open(tex, "w", encoding="utf-8") as f:
        f.write(src)
    if not shutil.which(XELATEX):
        sys.exit("xelatex not found; the .md and .docx are written, the PDF is skipped")
    for _ in range(2):
        r = subprocess.run([XELATEX, "-interaction=nonstopmode", "-halt-on-error", "report_full.tex"], cwd=tmp,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode:
            sys.exit(r.stdout[-3000:])
    missing = sorted(set(re.findall(r"Missing character: There is no (\S+)", read(os.path.join(tmp, "report_full.log")))))
    if missing:
        print("WARNING, glyphs missing from the font:", " ".join(missing))
    out_pdf = os.path.join(REPORT, "report_full.pdf")
    shutil.copy(os.path.join(tmp, "report_full.pdf"), out_pdf)
    print("wrote", out_pdf)
