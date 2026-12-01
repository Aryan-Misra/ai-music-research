"""
metrics_report.py -- quantify each project with a standard, named metric, log a data table, and
save a plot. Directly addresses the meeting ask: everything must be shown through KNOWN metrics +
plots/tables (so someone who doesn't trust my ears can still see it), not judged by ear.

Metrics chosen (and why):
  BEAT ALIGNMENT -> RMSE (Root-Mean-Square Error, in milliseconds) between the tool's output timing
                    and the ground-truth ("gold standard") timing. Standard alignment-error metric;
                    matches the professor's "get closest to the gold standard, that's the RMSE" idea.
  HARMONYDAGGER  -> SNR (Signal-to-Noise Ratio, in dB): how loud the hidden protection noise is vs the
                    music. Higher = noise more hidden. Standard way to quantify added noise.
Outputs: prints the data tables; saves beat_alignment_rmse.png and harmonydagger_snr.png.
"""
import numpy as np
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sr = 44100

# ----------------- BEAT ALIGNMENT: RMSE vs strength (gold-standard recovery) -----------------
v, _ = librosa.load("tuning test.wav", sr=sr, mono=True)
b, _ = librosa.load("Starlight-Lover--Michael-Jackson-type-beat.mp3", sr=sr, mono=True)
_, beats = librosa.beat.beat_track(y=b, sr=sr)
bt = librosa.frames_to_time(beats, sr=sr)
sub = 4
grid = np.array([bt[i] + (bt[i + 1] - bt[i]) * k / sub
                 for i in range(len(bt) - 1) for k in range(sub)])
onf = librosa.onset.onset_detect(y=v, sr=sr, backtrack=True)
onsets = librosa.frames_to_time(onf, sr=sr)

def nearest(times):
    return grid[np.abs(grid[None, :] - times[:, None]).argmin(1)]

# Gold standard = onsets perfectly on the grid. Then knock them off by known random amounts (+/-50 ms),
# run the tool at each strength, and measure RMSE back to the gold standard.
gold = nearest(onsets)
rng = np.random.default_rng(0)
messed = gold + rng.uniform(-0.05, 0.05, len(gold))
strengths = [0.0, 0.25, 0.5, 0.75, 1.0]
rmse_ms = []
for s in strengths:
    aligned = messed - s * (messed - nearest(messed))
    rmse_ms.append(float(np.sqrt(np.mean(((aligned - gold) * 1000) ** 2))))

print("BEAT ALIGNMENT  —  RMSE to gold-standard timing (ms), lower = tighter:")
print("  strength | RMSE (ms)")
for s, r in zip(strengths, rmse_ms):
    print(f"    {s:.2f}   |  {r:6.1f}")

plt.figure(figsize=(6, 4))
plt.plot(strengths, rmse_ms, "o-", color="#2b6cb0")
plt.xlabel("alignment strength (the knob, 0–1)")
plt.ylabel("RMSE to gold-standard timing (ms)")
plt.title("Beat alignment: timing error drops as strength rises")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("beat_alignment_rmse.png", dpi=120)
plt.close()

# ----------------- HARMONYDAGGER: SNR vs noise-scale, by material (measured) -----------------
# Values measured with protect_and_analyze.py (SNR = signal-to-noise ratio in dB).
scales = [0.01, 0.03, 0.10]
snr_vocal = [37.6, 29.9, 19.7]   # solo vocal
snr_song = [19.8, 19.2, 16.2]    # full mastered song

print("\nHARMONYDAGGER  —  SNR (dB), higher = protection noise more hidden:")
print("  noise-scale | solo vocal | full song")
for sc, a, c in zip(scales, snr_vocal, snr_song):
    print(f"     {sc:.2f}     |   {a:4.1f}    |  {c:4.1f}")

plt.figure(figsize=(6, 4))
plt.plot(scales, snr_vocal, "o-", color="#2f855a", label="solo vocal")
plt.plot(scales, snr_song, "s-", color="#c05621", label="full mastered song")
plt.xlabel("noise-scale (protection strength)")
plt.ylabel("SNR (dB) — higher = noise more hidden")
plt.title("HarmonyDagger: how audible the noise is, by material")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("harmonydagger_snr.png", dpi=120)
plt.close()

print("\nSaved plots: beat_alignment_rmse.png  and  harmonydagger_snr.png")
