"""
build_2page.py -- render CHEATSHEET_2PAGE.md as an HTML page that actually prints to two pages.

The normal builder targets on-screen reading. This one uses tight print CSS: 9pt body, narrow
margins, compressed tables, and page-break control so the split lands between the number tables
and the fast answers.

Run: py build_2page.py   ->  CHEATSHEET_2PAGE.html
"""
import io, re, html, os

SRC, OUT = "CHEATSHEET_2PAGE.md", "CHEATSHEET_2PAGE.html"


def inline(t):
    t = html.escape(t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t, flags=re.S)
    t = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", t)
    return t


lines = io.open(SRC, encoding="utf-8").read().split("\n")
body, i = [], 0
while i < len(lines):
    ln = lines[i]
    if ln.startswith("|") and i + 1 < len(lines) and set(lines[i+1].replace("|", "").strip()) <= set("-: "):
        rows = []
        while i < len(lines) and lines[i].startswith("|"):
            rows.append(lines[i]); i += 1
        hdr = [c.strip() for c in rows[0].strip().strip("|").split("|")]
        out = ["<table><thead><tr>"] + [f"<th>{inline(h)}</th>" for h in hdr] + ["</tr></thead><tbody>"]
        for r in rows[2:]:
            cells = [c.strip() for c in r.strip().strip("|").split("|")]
            out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells[:len(hdr)]) + "</tr>")
        out.append("</tbody></table>")
        body.append("".join(out))
        continue

    s = ln.strip()
    if s.startswith("#"):
        lvl = len(s) - len(s.lstrip("#"))
        body.append(f"<h{min(lvl,3)}>{inline(s.lstrip('# ').strip())}</h{min(lvl,3)}>")
        i += 1; continue
    if s in ("---",):
        body.append('<div class="brk"></div>'); i += 1; continue
    if not s:
        i += 1; continue
    if s.startswith("- ") or re.match(r"^\d+\.\s", s):
        items = []
        while i < len(lines) and (lines[i].strip().startswith("- ") or re.match(r"^\d+\.\s", lines[i].strip())):
            items.append(re.sub(r"^(-|\d+\.)\s+", "", lines[i].strip())); i += 1
        tag = "ol" if re.match(r"^\d", s) else "ul"
        body.append(f"<{tag}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tag}>")
        continue
    if s.startswith(">"):
        body.append(f"<blockquote>{inline(s.lstrip('> '))}</blockquote>"); i += 1; continue
    buf = [s]
    while i + 1 < len(lines) and lines[i+1].strip() and not lines[i+1].lstrip().startswith(("#", "|", "-", ">")) \
            and not re.match(r"^\d+\.\s", lines[i+1].strip()):
        i += 1; buf.append(lines[i].strip())
    body.append(f"<p>{inline(' '.join(buf))}</p>")
    i += 1

CSS = """
:root{--fg:#111;--navy:#1E2761;--teal:#026b78;--line:#c9c9d2;--soft:#f2f2f6}
@media(prefers-color-scheme:dark){:root{--fg:#e8e8ee;--navy:#9db0ff;--teal:#5fd0dc;--line:#3a3a46;--soft:#1c1c24}
 body{background:#14141a}}
*{box-sizing:border-box}
body{margin:0;color:var(--fg);font:13px/1.34 -apple-system,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:820px;margin:0 auto;padding:18px 16px 40px}
h1{font-size:1.25rem;color:var(--navy);margin:0 0 .15em}
h2{font-size:.95rem;color:var(--navy);margin:1.15em 0 .3em;padding-bottom:.15em;
   border-bottom:1.5px solid var(--navy);letter-spacing:.02em}
h3{font-size:.86rem;color:var(--teal);margin:.8em 0 .2em}
p{margin:.32em 0}
strong{font-weight:700}
code{background:var(--soft);padding:0 .2em;border-radius:3px;font-size:.9em}
table{border-collapse:collapse;width:100%;margin:.4em 0;font-size:.79rem}
th,td{border:1px solid var(--line);padding:3px 5px;text-align:left;vertical-align:top;line-height:1.25}
th{background:var(--soft);font-weight:700}
ul,ol{margin:.3em 0;padding-left:1.15em}
li{margin:.16em 0}
blockquote{margin:.4em 0;padding:.35em .7em;border-left:3px solid var(--teal);background:var(--soft);
   font-style:italic}
.brk{height:0}
@media print{
  @page{size:letter;margin:11mm 10mm}
  body{font-size:9.2pt;line-height:1.26}
  .wrap{max-width:none;padding:0}
  h1{font-size:14pt}h2{font-size:10.6pt;margin:.7em 0 .2em}h3{font-size:9.8pt}
  table{font-size:7.9pt}th,td{padding:1.8px 4px}
  .brk{break-before:page}
  h2,h3{break-after:avoid}table,blockquote,ul,ol{break-inside:avoid}
  p{orphans:3;widows:3}
}
"""

io.open(OUT, "w", encoding="utf-8").write(
    '<!doctype html><html lang="en"><head><meta charset="utf-8">'
    '<meta name="viewport" content="width=device-width,initial-scale=1">'
    '<title>2-Page Cheat Sheet</title>'
    f"<style>{CSS}</style></head><body><div class=\"wrap\">"
    + "".join(body) + "</div></body></html>")

words = len(io.open(SRC, encoding="utf-8").read().split())
print(f"{OUT}: {os.path.getsize(OUT):,} bytes, {words:,} words "
      f"({len([b for b in body if b.startswith('<table')])} tables)")
