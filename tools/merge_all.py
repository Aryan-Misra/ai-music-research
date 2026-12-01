"""
merge_all.py -- combine the three deliverables into one master document.

  SECTION 1  Meeting cheat sheet  (what you actually hold in the meeting)
  SECTION 2  Final report          (the 39 pages of evidence)
  SECTION 3  Lab notebook entry    (to paste into the shared Doc)

Heading levels are remapped so the master has a single clean hierarchy:
  ##   the three SECTION dividers
  ###  each part/section inside a source
  #### and below, subheadings
The builders put both ## and ### in the table of contents, so the whole thing stays navigable.

Run: py merge_all.py
"""
import io, re

OUT = "AI_MUSIC_PROJECT_COMPLETE.md"


def demote(text, drop_title=True):
    """Push every heading down so it nests under a SECTION divider."""
    lines = text.split("\n")
    out = []
    for ln in lines:
        m = re.match(r"^(#{1,6})\s+(.*)$", ln)
        if not m:
            out.append(ln)
            continue
        lvl, txt = len(m.group(1)), m.group(2)
        if lvl == 1 and drop_title and not out:
            continue                      # source's own title line, the master has one already
        new = 3 if lvl <= 2 else min(lvl + 2, 6)
        out.append("#" * new + " " + txt)
    return "\n".join(out)


cheat = io.open("MEETING_CHEATSHEET.md", encoding="utf-8").read()
report = io.open("FINAL_REPORT.md", encoding="utf-8").read()
notes = io.open("WEEK7_LABNOTEBOOK_ENTRY.txt", encoding="utf-8").read()

# the cheat sheet's first three lines are its own title block
cheat = re.sub(r"\A# MEETING CHEAT SHEET\n(### .*\n)+", "", cheat)
# the report's title block likewise
report = re.sub(r"\A# Final Report[^\n]*\n", "", report)

parts = []

parts.append("""# AI + MUSIC RESEARCH PROJECT: COMPLETE DOCUMENT
**Aryan Misra | Course wrap-up | Meeting Wednesday 4:30**

This single document contains everything. Three sections:

| Section | What it is | Use it for |
|---|---|---|
| **SECTION 1** | Meeting cheat sheet | What you say out loud. Model lookup, three scripts, 52 questions with Ctrl+F tags. |
| **SECTION 2** | Final report | The evidence. 24 sections, 36 tables, 8 figures, 18 experiments. |
| **SECTION 3** | Lab notebook entry | Paste this into the shared Google Doc. |

**During the meeting, live in Section 1.** Section 2 is what you point at when he asks
"how do you know that?"

---
""")

parts.append("## SECTION 1: MEETING CHEAT SHEET\n")
parts.append("*What to say, what every model was, and every question he might ask.*\n")
parts.append(demote(cheat))
parts.append("\n\n---\n")

parts.append("## SECTION 2: FINAL REPORT\n")
parts.append("*The full write-up. 18 experiments (A to R), all evaluated by metrics, no manual "
             "listening anywhere.*\n")
parts.append(demote(report))
parts.append("\n\n---\n")

parts.append("## SECTION 3: LAB NOTEBOOK ENTRY\n")
parts.append("*Paste the text below into the shared lab notebook Doc.*\n")
parts.append("### Week 7 lab notebook entry\n")
parts.append(notes)

s = "\n".join(parts)
s = re.sub(r"\n{4,}", "\n\n\n", s)
io.open(OUT, "w", encoding="utf-8").write(s)

n_tab = sum(1 for i, l in enumerate(s.split("\n")[:-1])
            if l.lstrip().startswith("|")
            and set(s.split("\n")[i+1].replace("|", "").strip()) <= set("-: ")
            and s.split("\n")[i+1].lstrip().startswith("|"))
print(f"{OUT}: {len(s.split()):,} words")
print(f"  sections (##)   : {len(re.findall(r'^## ', s, re.M))}")
print(f"  subsections (###): {len(re.findall(r'^### ', s, re.M))}")
print(f"  tables          : {n_tab}")
print(f"  figures ref'd   : {len(set(re.findall(r'fig_\\w+\\.png', s)))}")
