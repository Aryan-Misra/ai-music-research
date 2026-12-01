"""
embed_figures.py -- turn the report's text figure references into real markdown images.

The report was written for .docx/.html output, where the build scripts replace a
"*(Figure: `fig_x.png`, caption)*" line with the actual image. Read as markdown on GitHub that
line is just text, so the eight figures never appear. This rewrites each reference as a proper
markdown image plus an italic caption, which renders everywhere including GitHub.

Idempotent: a line already converted is skipped.

Run from the repo root:  python tools/embed_figures.py docs/FINAL_REPORT.md
"""
import io, os, re, sys

path = sys.argv[1] if len(sys.argv) > 1 else "docs/FINAL_REPORT.md"
rel = sys.argv[2] if len(sys.argv) > 2 else "figures"

s = io.open(path, encoding="utf-8").read()

# "*(Figure: `fig_x.png`, caption spanning maybe two lines.)*"  (caption optional)
PAT = re.compile(r"\*\(Figure:\s*`(fig_\w+\.png)`\s*(?:[,.]\s*)?(.*?)\)\*", re.S)

n = 0


def repl(m):
    global n
    fname, caption = m.group(1), " ".join(m.group(2).split()).rstrip(".")
    n += 1
    alt = f"Figure {n}"
    img = f"![{alt}]({rel}/{fname})"
    if caption:
        return f"{img}\n\n*Figure {n}. {caption[0].upper() + caption[1:]}.*"
    return f"{img}\n\n*Figure {n}.*"


s = PAT.sub(repl, s)
io.open(path, "w", encoding="utf-8").write(s)

missing = [f for f in re.findall(r"!\[[^\]]*\]\(" + rel + r"/(fig_\w+\.png)\)", s)
           if not os.path.exists(os.path.join(os.path.dirname(path), rel, f))]

print(f"{path}: {n} figures embedded")
print(f"  text references left : {len(re.findall(r'[(]Figure: `fig_', s))}")
print(f"  missing image files  : {missing if missing else 'none'}")
