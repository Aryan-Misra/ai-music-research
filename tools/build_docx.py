"""
build_docx.py -- rebuild FINAL_REPORT.docx from FINAL_REPORT.md.

Handles headings, paragraphs, bold/italic/code inline, markdown tables, bullet/numbered
lists, horizontal rules, and embeds each fig_*.png at the point its "(Figure: ...)" line
appears. Run: py build_docx.py
"""
import os, re, sys
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

SRC = sys.argv[1] if len(sys.argv) > 1 else "FINAL_REPORT.md"
OUT = os.path.splitext(SRC)[0] + ".docx"
NAVY = RGBColor(0x1E, 0x27, 0x61)

doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(10.5)
doc.styles["Normal"].paragraph_format.space_after = Pt(6)


def inline(par, text):
    """Render **bold**, *italic*, `code` into a paragraph."""
    for tok in re.split(r"(\*\*.+?\*\*|(?<!\*)\*[^*]+\*(?!\*)|`[^`]+`)", text, flags=re.S):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = par.add_run(re.sub(r"\*([^*]+)\*", r"\1", tok[2:-2])); r.bold = True
        elif tok.startswith("*") and tok.endswith("*"):
            par.add_run(tok[1:-1]).italic = True
        elif tok.startswith("`") and tok.endswith("`"):
            r = par.add_run(tok[1:-1]); r.font.name = "Consolas"; r.font.size = Pt(9.5)
        else:
            par.add_run(tok)


def add_table(rows):
    hdr = [c.strip() for c in rows[0].strip().strip("|").split("|")]
    body = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows[2:]]
    t = doc.add_table(rows=1, cols=len(hdr))
    t.style = "Light Grid Accent 1"
    for i, h in enumerate(hdr):
        cell = t.rows[0].cells[i]
        cell.text = ""
        inline(cell.paragraphs[0], h)
        for r in cell.paragraphs[0].runs:
            r.bold = True
    for row in body:
        cells = t.add_row().cells
        for i, c in enumerate(row[:len(hdr)]):
            cells[i].text = ""
            inline(cells[i].paragraphs[0], c)
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(2)
                for r in p.runs:
                    r.font.size = Pt(9)
    doc.add_paragraph()


raw = open(SRC, encoding="utf-8").read()

# ---- static table of contents, built from the "## " headings -------------------
toc_entries = [(len(h) - 1, t) for h, t in re.findall(r"^(#{2,3}) (.+)$", raw, re.M)]


def emit_toc():
    h = doc.add_heading(level=1)
    h.add_run("Contents")
    for r in h.runs:
        r.font.color.rgb = NAVY
    for lvl, e in toc_entries:
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.left_indent = Inches(0.2 if lvl == 1 else 0.5)
        if lvl == 1:
            p.paragraph_format.space_before = Pt(8)
        clean = re.sub(r"[*`]", "", e)
        r = p.add_run(clean)
        r.font.size = Pt(11 if lvl == 1 else 9.5)
        if lvl == 1:
            r.bold = True
            r.font.color.rgb = NAVY
        elif clean.startswith("Appendix"):
            r.italic = True
    doc.add_page_break()


lines = raw.split("\n")
i, n_fig, n_tab, toc_done = 0, 0, 0, False
while i < len(lines):
    ln = lines[i]

    # --- markdown table ---------------------------------------------------
    if ln.startswith("|") and i + 1 < len(lines) and set(lines[i+1].replace("|", "").strip()) <= set("-: "):
        rows = []
        while i < len(lines) and lines[i].startswith("|"):
            rows.append(lines[i]); i += 1
        add_table(rows); n_tab += 1
        continue

    stripped = ln.strip()

    # --- headings ---------------------------------------------------------
    if stripped.startswith("#"):
        lvl = len(stripped) - len(stripped.lstrip("#"))
        txt = stripped.lstrip("# ").strip()
        if lvl == 1:
            p = doc.add_heading(level=0)
        else:
            if lvl == 2 and not toc_done:      # first "## " heading -> TOC goes before it
                emit_toc()
                toc_done = True
            p = doc.add_heading(level=min(lvl - 1, 4))
        inline(p, txt)
        for r in p.runs:
            r.font.color.rgb = NAVY
        i += 1
        continue

    if stripped in ("---", "***", "___"):
        i += 1
        continue

    # --- figure placeholder -> embed the png ------------------------------
    m = re.search(r"`(fig_[\w]+\.png)`", stripped)
    if m and os.path.exists(m.group(1)):
        # a caption may wrap onto following lines; pull them in before rendering
        while i + 1 < len(lines) and lines[i+1].strip() and not lines[i+1].startswith(("#", "|")):
            i += 1
            stripped += " " + lines[i].strip()
        doc.add_picture(m.group(1), width=Inches(6.2))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        n_fig += 1
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        capt = re.sub(r"^\*\(|\)\*$", "", stripped)
        inline(cap, f"*Figure {n_fig}. {capt}*")
        for r in cap.runs:
            r.font.size = Pt(9)
        i += 1
        continue

    if not stripped:
        i += 1
        continue

    # --- lists ------------------------------------------------------------
    lm = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", ln)
    if lm:
        indent = len(lm.group(1))
        style = "List Number" if lm.group(2)[0].isdigit() else "List Bullet"
        if indent >= 2:
            style += " 2"
        body = lm.group(3)
        # pull in wrapped continuation lines
        while i + 1 < len(lines) and lines[i+1].startswith(" ") and lines[i+1].strip() \
                and not re.match(r"^\s*([-*]|\d+\.)\s", lines[i+1]):
            i += 1
            body += " " + lines[i].strip()
        p = doc.add_paragraph(style=style)
        inline(p, body)
        i += 1
        continue

    # --- paragraph (join wrapped lines) -----------------------------------
    buf = [stripped]
    while i + 1 < len(lines) and lines[i+1].strip() and not lines[i+1].startswith(("#", "|", "-", "*", "1.")) \
            and not lines[i+1].strip().startswith("#"):
        i += 1
        buf.append(lines[i].strip())
    p = doc.add_paragraph()
    inline(p, " ".join(buf))
    i += 1

doc.save(OUT)
print(f"{OUT}: {n_tab} tables, {n_fig} figures embedded")
