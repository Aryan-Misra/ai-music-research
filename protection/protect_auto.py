"""
protect_auto.py -- AI model (v1) for the HARMONYDAGGER project.

The professor framed it as: once the noise is a quantified metric, use a model to optimize it. Here the
model uses the SNR metric to AUTO-SET the protection strength per song: as strong as possible while
staying imperceptible (SNR >= 20 dB, the IFPI threshold). For each song it measures SNR at a few
settings, fits a small regression (scikit-learn) of SNR vs setting, and predicts the setting that lands
right at the imperceptibility line = maximum protection that's still inaudible.

v1 uses a per-song fitted model (no GPU, seconds). The deep version (a learned perturbation generator
that maximizes protection per dB of noise) is the future upgrade.
"""
import os, sys, subprocess
import numpy as np
import librosa
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings("ignore")

sr = 44100
TARGET = 20.0  # IFPI "imperceptible" threshold in dB SNR

def snr_at(path, scale):
    out = "__t_protect.wav"
    subprocess.run([sys.executable, "-m", "harmonydagger", path, out,
                    "--noise-scale", str(scale), "--adaptive-scaling"], capture_output=True, text=True)
    if not os.path.exists(out):
        return None
    o, _ = librosa.load(path, sr=sr, mono=True)
    p, _ = librosa.load(out, sr=sr, mono=True)
    n = min(len(o), len(p))
    sig = np.sqrt(np.mean(o[:n] ** 2)) + 1e-12
    noi = np.sqrt(np.mean((p[:n] - o[:n]) ** 2)) + 1e-12
    os.remove(out)
    return float(20 * np.log10(sig / noi))

files = [("my solo vocal", "tuning test.wav"),
         ("my full song", "girl i official song mastered.wav")]
scales = [0.02, 0.05, 0.10]

print(f"AI MODEL #2 (HarmonyDagger) — auto-set protection: as strong as possible while SNR >= {TARGET:g} dB\n")
for name, f in files:
    ys = []
    for s in scales:
        v = snr_at(f, s)
        ys.append(v)
    ys = np.array(ys)
    xs = np.log10(scales)
    model = LinearRegression().fit(xs.reshape(-1, 1), ys)        # SNR = a + b*log10(scale)
    a, b = float(model.intercept_), float(model.coef_[0])
    print(f"  {name}: measured SNR " + ", ".join(f"{s}->{y:.1f}dB" for s, y in zip(scales, ys)))
    if ys.max() < TARGET:
        print(f"     -> even the gentlest protection is below {TARGET:g} dB on this material — it can't be")
        print(f"        hidden invisibly here (use the minimum, or a different protection for dense mixes).")
    else:
        opt = 10 ** ((TARGET - a) / b)
        opt = min(max(opt, 0.005), 0.20)
        print(f"     -> recommended noise-scale ~ {opt:.3f}  (model predicts SNR ~{TARGET:g} dB = max")
        print(f"        protection that's still imperceptible).")
    print()
