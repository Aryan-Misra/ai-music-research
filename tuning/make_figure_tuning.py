"""
make_figure_tuning.py -- Fig 8: the tuning arc (Experiments O -> P -> Q -> R).

Two panels, one story: the tuner was delivering almost none of its own correction and damaging the
voice; replacing the resynthesis fixed both, and the two knobs then compose.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 140})
NAVY, TEAL, CORAL, GRAY = "#1E2761", "#028090", "#F96167", "#7a7a7a"

LBL = ["original\n(untuned)", "old tuner\n(overlap-add)", "f0-injection\n(RVC workaround)",
       "FIXED tuner\n(WORLD)", "Knob 2 -> Knob 1\n(best)"]
CENTS = [33.6, 31.7, 27.8, 11.9, 10.5]
INTUNE = [33.6, 36.3, 47.0, 65.8, 67.9]
HNR = [32.7, 25.9, 36.3, 39.1, 41.7]
COLS = [NAVY, CORAL, GRAY, TEAL, "#01656e"]
TARGET = 8.0

fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.2, 5.0))

# ---- panel 1: pitch accuracy -------------------------------------------------
a1.bar(range(5), CENTS, color=COLS, width=0.62, zorder=3)
a1.axhline(TARGET, color="#444", ls="--", lw=1.4, zorder=4,
           label=f"target the snapper computes ({TARGET}¢)")
a1.axhline(CENTS[0], color=NAVY, ls=":", lw=1.4, zorder=4, label="untuned baseline")
for i, (c, it) in enumerate(zip(CENTS, INTUNE)):
    a1.text(i, c + 1.0, f"{c:.1f}¢", ha="center", fontweight="bold", fontsize=9.5)
    a1.text(i, 1.3, f"{it:.0f}%", ha="center", fontsize=8.5, color="white",
            fontweight="bold")
a1.annotate("", xy=(3, CENTS[3]), xytext=(1, CENTS[1]),
            arrowprops=dict(arrowstyle="->", color=TEAL, lw=2.2,
                            connectionstyle="arc3,rad=-0.25"))
a1.text(2.0, 24.5, "replace the\nresynthesis", ha="center", fontsize=9,
        color=TEAL, fontweight="bold")
a1.set_xticks(range(5)); a1.set_xticklabels(LBL, fontsize=8.2)
a1.set_ylabel("median pitch error (cents) — lower is better\n(white number = % of frames in tune)")
a1.set_title("Pitch: 7.5% of the correction delivered → 84.6%",
             fontweight="bold", fontsize=10.5, pad=10)
a1.set_ylim(0, 40); a1.legend(fontsize=8, loc="upper right")
a1.grid(axis="y", alpha=0.25, zorder=0)

# ---- panel 2: harmonic cleanliness ------------------------------------------
a2.bar(range(5), HNR, color=COLS, width=0.62, zorder=3)
a2.axhline(HNR[0], color=NAVY, ls=":", lw=1.5, zorder=4,
           label=f"untuned raw take ({HNR[0]} dB)")
for i, h in enumerate(HNR):
    a2.text(i, h + 0.5, f"{h:.1f}", ha="center", fontweight="bold", fontsize=9.5)
# brackets drawn in the gutters so they never sit on a bar or its label
a2.annotate("", xy=(1.42, HNR[1]), xytext=(1.42, HNR[0]),
            arrowprops=dict(arrowstyle="<->", color=CORAL, lw=1.8))
a2.text(1.52, (HNR[0] + HNR[1]) / 2, "−6.8 dB\ntuning DAMAGED\nthe voice",
        fontsize=8.0, color=CORAL, fontweight="bold", va="center")
a2.annotate("", xy=(4.48, HNR[4]), xytext=(4.48, HNR[0]),
            arrowprops=dict(arrowstyle="<->", color=TEAL, lw=1.8))
a2.text(4.58, (HNR[0] + HNR[4]) / 2, "+9.0 dB\nCLEANER than\nthe original",
        fontsize=8.0, color=TEAL, fontweight="bold", va="center")
a2.set_xticks(range(5)); a2.set_xticklabels(LBL, fontsize=8.2)
a2.set_ylabel("Harmonic-to-Noise Ratio (dB) — higher is cleaner")
a2.set_title("Quality: from damaging the voice to improving it",
             fontweight="bold", fontsize=10.5, pad=10)
a2.set_ylim(0, 50); a2.set_xlim(-0.6, 6.3)
a2.legend(fontsize=8, loc="lower right"); a2.grid(axis="y", alpha=0.25, zorder=0)

fig.text(0.5, -0.035,
         "One defect caused both failures. Replacing the resynthesis (Experiment Q) fixed pitch and "
         "quality together, and the two knobs then compose (Experiment R).",
         ha="center", fontsize=8.6, style="italic")
plt.tight_layout()
plt.savefig("fig_tuning_arc.png", bbox_inches="tight")
plt.close()
print("fig_tuning_arc.png")
