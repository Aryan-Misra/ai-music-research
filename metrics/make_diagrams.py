"""
make_diagrams.py -- architecture / flowchart diagrams the professor asked for:
  1) HarmonyDagger: how an audio file is parsed, the data format, how SNR is computed, the threshold.
  2) Beat alignment: the LSTM approach (trained on hand-labeled "perfect timing").
Saves harmonydagger_flowchart.png and beat_lstm_architecture.png.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def flowchart(boxes, title, outfile):
    n = len(boxes)
    fig, ax = plt.subplots(figsize=(9, 1.25 * n + 1.0))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 1.25 * n + 0.6)
    ax.axis("off")
    ax.set_title(title, fontsize=14, weight="bold", pad=12)
    top = 1.25 * n
    centers = []
    for i, (txt, color) in enumerate(boxes):
        cy = top - i * 1.25
        ax.add_patch(FancyBboxPatch((0.6, cy - 0.45), 8.8, 0.9,
                                    boxstyle="round,pad=0.08", fc=color, ec="#222", lw=1.3))
        ax.text(5, cy, txt, ha="center", va="center", fontsize=9.5)
        centers.append(cy)
    for i in range(n - 1):
        ax.add_patch(FancyArrowPatch((5, centers[i] - 0.46), (5, centers[i + 1] + 0.46),
                                     arrowstyle="-|>", mutation_scale=18, lw=1.6, color="#444"))
    plt.tight_layout()
    plt.savefig(outfile, dpi=130, bbox_inches="tight")
    plt.close()


# ---- 1) HarmonyDagger ----
B, G, Y, O, P = "#dbeafe", "#dcfce7", "#fef9c3", "#ffedd5", "#ede9fe"
flowchart([
    ("AUDIO FILE  (.wav / .mp3 / .flac)", B),
    ("LOAD → samples = floating-point array, values in [-1.0, 1.0]\n"
     "shape (N,) mono or (N, 2) stereo;  sample rate 44.1 or 48 kHz", B),
    ("STFT → time–frequency MATRIX (complex numbers)\n"
     "|STFT| = magnitude spectrogram  (rows = frequency, cols = time)", B),
    ("PSYCHOACOUSTIC MASKING → shape the noise to hide under the loud\n"
     "parts of that matrix;  overall level set by the noise-scale knob (0–1)", P),
    ("ADD noise back → PROTECTED audio  (same shape & length as input)", G),
    ("METRIC:  noise = protected − original\n"
     "SNR(dB) = 20 · log10( RMS(original) / RMS(noise) )", Y),
    ("THRESHOLD:  choose the noise-scale whose SNR ≥ 20 dB\n"
     "(IFPI standard for 'imperceptible')", O),
], "HarmonyDagger — data flow, format, and SNR formula", "harmonydagger_flowchart.png")

# ---- 2) Beat alignment LSTM ----
flowchart([
    ("VOCAL audio  +  INSTRUMENTAL audio", B),
    ("ONSET DETECTION → vocal onset times (seconds)\n"
     "BEAT TRACKING on the instrumental → target grid", B),
    ("PER-ONSET FEATURES (a sequence):\n"
     "offset-to-grid, local note spacing, onset strength", B),
    ("LSTM  (reads the whole onset sequence in order)\n"
     "TRAINED on hand-labeled 'perfect timing' = gold standard", P),
    ("OUTPUT per onset: correction amount  +  mistake-vs-feel", G),
    ("APPLY time-warp → ALIGNED vocal", G),
    ("TRAINING LOSS = RMSE( model timing , gold-standard timing )", Y),
], "Beat alignment — LSTM approach (trained on hand-labeled timing)", "beat_lstm_architecture.png")

print("Saved: harmonydagger_flowchart.png, beat_lstm_architecture.png")
