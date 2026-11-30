"""Merge the report into one document and export it.

report/report.md holds Parts 0, 2, 3, 4, 5; Part 1 lives in literature/report_part1_papers.md.
This script puts Part 1 between Part 0 and Part 2, lifts every heading one level so each
Part is a top-level heading, turns repo-relative links into GitHub links (they would break
in Word/PDF), and writes:
  report/report_full.md     the merged Markdown
  report/report_full.docx   via pandoc
  report/report_full.pdf    via pandoc -> HTML -> headless Chrome (renders Vietnamese reliably)
Needs: pip install pypandoc_binary; Google Chrome for the PDF.
Run: python report/build/build_report.py
"""
import os
import re
import subprocess
import sys
import tempfile

import pypandoc

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REPORT = os.path.join(ROOT, "report")
GITHUB = "https://github.com/nhantrnh/speech-k35/blob/report-2026-11-30/"  # tag of the revised report, so links do not drift with main
MD = "markdown+lists_without_preceding_blankline"  # report lists follow their lead-in line directly
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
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

css = """body{font-family:"Times New Roman",serif;font-size:12pt;line-height:1.45;max-width:none;margin:0}
h1{font-size:18pt;margin-top:1.4em;page-break-before:always}h1.title{page-break-before:avoid;font-size:22pt}
h2{font-size:14pt;margin-top:1.1em}h3{font-size:12.5pt}
img{width:70%;display:block;margin:.5em auto}table{border-collapse:collapse;margin:.6em 0;font-size:10.5pt}th,td{border:1px solid #999;padding:3px 6px}
th{background:#eef1f6}code{font-size:10pt}blockquote{color:#444;border-left:3px solid #ccc;margin-left:0;padding-left:.8em}
a{color:#1d5f8c;text-decoration:none}#TOC{page-break-after:always}
@page{size:A4;margin:2cm 2cm 2cm 2.5cm}"""
with tempfile.TemporaryDirectory() as tmp:
    css_path = os.path.join(tmp, "style.css")
    with open(css_path, "w", encoding="utf-8") as f:
        f.write(css)
    html = os.path.join(tmp, "report.html")
    pypandoc.convert_file(out_md, "html5", format=MD, outputfile=html,
                          extra_args=["--standalone", "--toc", "--toc-depth=2", "--embed-resources", "--resource-path", REPORT, "--css", css_path,
                                      "--metadata", "toc-title=Mục lục"])
    out_pdf = os.path.join(REPORT, "report_full.pdf")
    if not os.path.exists(CHROME):
        sys.exit("Chrome not found; the .md and .docx are written, the PDF is skipped")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out_pdf}", f"file://{html}"], check=True,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("wrote", out_pdf)
