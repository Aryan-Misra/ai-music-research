"""
build_html.py -- render FINAL_REPORT.md to a single self-contained HTML file.

Images are embedded as base64 data URIs, so the output is ONE file that opens in any browser on any
device with no Word, no dependencies, and nothing to go missing.
"""
import base64, os, re, html, sys

SRC = sys.argv[1] if len(sys.argv) > 1 else "FINAL_REPORT.md"
OUT = os.path.splitext(SRC)[0] + ".html"


def img_data_uri(path):
    with open(path, "rb") as f:
        return "data:image/png;base64," + base64.b64encode(f.read()).decode("ascii")


def inline(t):
    t = html.escape(t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t, flags=re.S)
    t = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", t)
    return t


lines = open(SRC, encoding="utf-8").read().split("\n")
body, i, n_fig = [], 0, 0
toc = []

while i < len(lines):
    ln = lines[i]

    # table
    if ln.startswith("|") and i + 1 < len(lines) and set(lines[i+1].replace("|", "").strip()) <= set("-: "):
        rows = []
        while i < len(lines) and lines[i].startswith("|"):
            rows.append(lines[i]); i += 1
        hdr = [c.strip() for c in rows[0].strip().strip("|").split("|")]
        out = ['<div class="tw"><table><thead><tr>']
        out += [f"<th>{inline(h)}</th>" for h in hdr]
        out.append("</tr></thead><tbody>")
        for r in rows[2:]:
            cells = [c.strip() for c in r.strip().strip("|").split("|")]
            out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in cells[:len(hdr)]) + "</tr>")
        out.append("</tbody></table></div>")
        body.append("".join(out))
        continue

    s = ln.strip()

    if s.startswith("#"):
        lvl = len(s) - len(s.lstrip("#"))
        txt = s.lstrip("# ").strip()
        if lvl in (2, 3):
            anchor = "s" + str(len(toc))
            toc.append((anchor, re.sub(r"[*`]", "", txt), lvl))
            body.append(f'<h{lvl} id="{anchor}">{inline(txt)}</h{lvl}>')
        else:
            body.append(f"<h{min(lvl,4)}>{inline(txt)}</h{min(lvl,4)}>")
        i += 1
        continue

    if s in ("---", "***", "___"):
        body.append("<hr>"); i += 1; continue

    m = re.search(r"`(fig_\w+\.png)`", s)
    if m and os.path.exists(m.group(1)):
        n_fig += 1
        # a caption may wrap onto following lines; pull them in first
        while i + 1 < len(lines) and lines[i+1].strip() and not lines[i+1].startswith(("#", "|")):
            i += 1
            s += " " + lines[i].strip()
        cap = inline(re.sub(r"^\*\(|\)\*$", "", s))
        body.append(f'<figure><img src="{img_data_uri(m.group(1))}" alt="figure {n_fig}">'
                    f'<figcaption>Figure {n_fig}. {cap}</figcaption></figure>')
        i += 1
        continue

    if not s:
        i += 1; continue

    lm = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", ln)
    if lm:
        tag = "ol" if lm.group(2)[0].isdigit() else "ul"
        items = []
        while i < len(lines):
            m2 = re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", lines[i])
            if not m2:
                if lines[i].startswith(" ") and lines[i].strip() and items \
                        and not re.match(r"^\s*([-*]|\d+\.)\s", lines[i]):
                    items[-1] += " " + lines[i].strip(); i += 1; continue
                break
            items.append(m2.group(3)); i += 1
        body.append(f"<{tag}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tag}>")
        continue

    buf = [s]
    while i + 1 < len(lines) and lines[i+1].strip() and not lines[i+1].lstrip().startswith(("#", "|", "-", "*", ">")) \
            and not re.match(r"^\s*\d+\.\s", lines[i+1]):
        i += 1; buf.append(lines[i].strip())
    para = " ".join(buf)
    if para.startswith(">"):
        body.append(f"<blockquote>{inline(para.lstrip('> '))}</blockquote>")
    else:
        body.append(f"<p>{inline(para)}</p>")
    i += 1

toc_html = "".join(
    f'<li class="{"l2" if lv == 2 else "l3"}"><a href="#{a}">{html.escape(t)}</a></li>'
    for a, t, lv in toc)

CSS = """
:root{--bg:#fff;--fg:#1a1a1a;--muted:#5a5a63;--navy:#1E2761;--teal:#028090;--line:#e2e2e8;--code:#f5f5f8}
@media(prefers-color-scheme:dark){:root{--bg:#14141a;--fg:#e8e8ee;--muted:#a0a0ad;--navy:#8fa0e8;--teal:#4fc3cf;--line:#2c2c36;--code:#1e1e26}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
.wrap{max-width:900px;margin:0 auto;padding:32px 20px 80px}
h1{font-size:1.9rem;color:var(--navy);line-height:1.25;margin:0 0 .3em}
h2{font-size:1.35rem;color:var(--navy);margin:2.2em 0 .5em;padding-top:.5em;border-top:2px solid var(--line)}
h3{font-size:1.1rem;color:var(--teal);margin:1.6em 0 .4em}
h4{font-size:1rem;margin:1.3em 0 .3em}
p{margin:.75em 0}
code{background:var(--code);padding:.12em .35em;border-radius:4px;font:.88em ui-monospace,Consolas,monospace}
blockquote{margin:1em 0;padding:.7em 1.1em;border-left:4px solid var(--teal);background:var(--code);border-radius:0 6px 6px 0}
.tw{overflow-x:auto;margin:1.1em 0;-webkit-overflow-scrolling:touch}
table{border-collapse:collapse;width:100%;font-size:.9rem;min-width:min-content}
th,td{border:1px solid var(--line);padding:7px 10px;text-align:left;vertical-align:top}
th{background:var(--code);font-weight:650}
tr:nth-child(even) td{background:color-mix(in srgb,var(--code) 45%,transparent)}
figure{margin:1.6em 0;text-align:center}
figure img{max-width:100%;height:auto;border:1px solid var(--line);border-radius:8px;background:#fff}
figcaption{font-size:.85rem;color:var(--muted);margin-top:.5em;font-style:italic}
hr{border:0;border-top:1px solid var(--line);margin:2em 0}
ul,ol{padding-left:1.4em}li{margin:.3em 0}
nav{background:var(--code);border:1px solid var(--line);border-radius:8px;padding:14px 18px;margin:1.5em 0}
nav h2{border:0;margin:0 0 .5em;padding:0;font-size:1.05rem}
nav ol{margin:0;padding:0;list-style:none;columns:2;column-gap:28px}
nav li{margin:.18em 0;font-size:.86rem;break-inside:avoid}
nav li.l2{font-weight:700;color:var(--navy);margin-top:.7em;font-size:.92rem}
nav li.l2 a{color:var(--navy)}
nav li.l3{padding-left:.9em}
nav a{color:var(--fg);text-decoration:none}nav a:hover{color:var(--teal);text-decoration:underline}
@media(max-width:640px){nav ol{columns:1}.wrap{padding:20px 14px 60px}h1{font-size:1.5rem}}
@media print{nav{display:none}h2{page-break-after:avoid}figure,table{page-break-inside:avoid}}
"""

open(OUT, "w", encoding="utf-8").write(
    "<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
    "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
    f"<title>{os.path.splitext(os.path.basename(SRC))[0].replace(chr(95),chr(32)).title()}</title>"
    f"<style>{CSS}</style></head><body><div class=\"wrap\">"
    + f'<nav><h2>Contents</h2><ol>{toc_html}</ol></nav>'
    + "".join(body)
    + "</div></body></html>")

print(f"{OUT}: {os.path.getsize(OUT):,} bytes, {n_fig} figures embedded, {len(toc)} sections")
