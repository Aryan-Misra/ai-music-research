"""
diagnose_glitch.py -- hunt for TRANSIENT defects in ai_vocal_FINAL.wav.

Averaged spectral measures (flatness, band energy) already came back clean, which rules out hiss
and clipping. But those measures average over the whole file, so they are blind to defects that
are brief and repeated: chunk-boundary clicks, sample discontinuities, dropouts, and buzz. RVC
synthesizes in windows and stitches them, so boundary discontinuities are a standard failure mode
and they sound exactly like static/crackle.

Measures:
  sample discontinuities  |x[n]-x[n-1]| far above the local norm = clicks
  dropouts                runs of near-silence inside voiced regions
  short-time energy spikes
and writes a spectrogram PNG so the defect can be seen rather than inferred.

Run: py -3.12 diagnose_glitch.py
"""
import numpy as np
import soundfile as sf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import librosa
import warnings
warnings.filterwarnings("ignore")

FILES = ["tuning test.wav", "ai_vocal_FINAL.wav"]


def glitches(path):
    y, sr = sf.read(path, always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype(np.float64)

    d = np.abs(np.diff(y))
    med = np.median(d) + 1e-12
    # a click is a single-sample jump enormously larger than the typical slew rate
    for k in (50, 100, 200):
        pass
    n_click = {k: int(np.sum(d > k * med)) for k in (50, 100, 200)}
    worst = float(d.max() / med)

    # dropouts: frames that are essentially silent
    fl, hop = 1024, 256
    frames = librosa.util.frame(y, frame_length=fl, hop_length=hop)
    fe = np.sqrt((frames ** 2).mean(axis=0))
    thr = 0.01 * np.sqrt((y ** 2).mean())
    n_drop = int(np.sum(fe < thr))

    # frame-to-frame energy jumps (dB) -- stitching artifacts show up here
    edb = 20 * np.log10(fe + 1e-12)
    jumps = np.abs(np.diff(edb))
    big = int(np.sum(jumps > 24))

    return dict(path=path, sr=sr, y=y, n_click=n_click, worst=worst,
                n_drop=n_drop, n_frames=len(fe), big_jumps=big,
                max_jump=float(jumps.max()))


rows = [glitches(f) for f in FILES]

print(f"{'file':26s} {'>50x':>7s} {'>100x':>7s} {'>200x':>7s} {'worst':>9s} "
      f"{'dropout':>9s} {'jumps>24dB':>11s} {'maxjump':>9s}")
print("-" * 92)
for r in rows:
    print(f"{r['path']:26s} {r['n_click'][50]:7d} {r['n_click'][100]:7d} {r['n_click'][200]:7d} "
          f"{r['worst']:8.0f}x {r['n_drop']:4d}/{r['n_frames']:<4d} {r['big_jumps']:11d} "
          f"{r['max_jump']:8.1f}dB")

ref, ai = rows[0], rows[-1]
print("\nVERDICT")
print("-" * 92)
flags = []
if ai["n_click"][100] > max(20, 5 * ref["n_click"][100]):
    flags.append(f"{ai['n_click'][100]} sample discontinuities >100x the median slew "
                 f"(human take: {ref['n_click'][100]}) -> audible clicks/crackle")
if ai["n_drop"] > max(5, 3 * ref["n_drop"]):
    flags.append(f"{ai['n_drop']} near-silent frames (human take: {ref['n_drop']}) -> dropouts")
if ai["big_jumps"] > max(5, 3 * ref["big_jumps"]):
    flags.append(f"{ai['big_jumps']} abrupt >24 dB energy jumps -> chunk-stitching artifacts")
if flags:
    for f in flags:
        print(f"  - {f}")
else:
    print("  No transient defect either. The signal is clean by every objective measure applied.")

# ---- draw it so the defect can be SEEN --------------------------------------
fig, axes = plt.subplots(len(rows), 2, figsize=(13, 3.1 * len(rows)))
if len(rows) == 1:
    axes = np.array([axes])
for i, r in enumerate(rows):
    y, sr = r["y"], r["sr"]
    t = np.arange(len(y)) / sr
    axes[i, 0].plot(t, y, lw=0.3, color="#1E2761")
    axes[i, 0].set_title(f"{r['path']} — waveform", fontsize=9, fontweight="bold")
    axes[i, 0].set_xlabel("s", fontsize=8); axes[i, 0].set_ylim(-0.4, 0.4)
    D = librosa.amplitude_to_db(np.abs(librosa.stft(y, n_fft=2048)), ref=np.max)
    img = axes[i, 1].imshow(D, origin="lower", aspect="auto", cmap="magma",
                            extent=[0, len(y)/sr, 0, sr/2], vmin=-80, vmax=0)
    axes[i, 1].set_title(f"{r['path']} — spectrogram", fontsize=9, fontweight="bold")
    axes[i, 1].set_ylabel("Hz", fontsize=8); axes[i, 1].set_xlabel("s", fontsize=8)
    fig.colorbar(img, ax=axes[i, 1], format="%+2.0f dB")
plt.tight_layout()
plt.savefig("diag_vocal.png", dpi=110, bbox_inches="tight")
print("\nwrote diag_vocal.png")
