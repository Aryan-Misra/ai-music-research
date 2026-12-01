# Report tooling

Scripts that build the written deliverables from markdown. Not research code; kept because the
report is reproducible from source.

| Script | Output |
|---|---|
| `build_docx.py` | `FINAL_REPORT.docx` with tables and embedded figures. Takes a filename argument |
| `build_html.py` | Self-contained HTML, figures embedded as base64, two-level contents |
| `build_2page.py` | The two-page meeting cheat sheet, with print CSS tuned to land on exactly 2 pages |
| `merge_all.py` | Combines report + cheat sheet + lab notebook into one document |

```bash
python tools/build_docx.py docs/FINAL_REPORT.md
python tools/build_html.py docs/FINAL_REPORT.md
```

Both expect `fig_*.png` alongside the markdown; see `docs/figures/`.
