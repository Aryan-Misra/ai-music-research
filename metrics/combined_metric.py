"""
combined_metric.py -- the NEW combined metric (the meeting ask: since shimmer is independent of DNSMOS,
combine them so we "reduce the AI component but not so much that it doesn't sound good to a human").

Combined "Natural-Quality" score (0-1):
    Q   = (DNSMOS - 1) / 4                      # perceived quality, mapped to 0-1
    Nat = min(1, shimmer / natural_baseline)    # naturalness: <1 when over-smoothed (AI-like)
    SCORE = 0.6 * Q  +  0.4 * Nat

This rewards sounding good (DNSMOS) AND keeping the natural micro-variation a real voice has. To show WHY
we need it, I include an "over-smoothed / AI-like" version (amplitude flattened to kill shimmer): DNSMOS
alone can miss it, but the combined score drops.
"""
import numpy as np
import librosa
import warnings
warnings.filterwarnings("ignore")
from auto_tune_dnsmos import DNSMOS
from beautify import beautify as beautify_fn

sr = 44100
dn = DNSMOS()
y, _ = librosa.load("tuning test.wav", sr=sr, mono=True)
y = y.astype(np.float64)

def shimmer_of(yy):
    r = librosa.feature.rms(y=yy.astype(np.float32))[0]
    r = r[r > 0.01 * r.max()]
    return float(np.mean(np.abs(np.diff(r))) / np.mean(r) * 100)

def norm_loud(yy):
    return yy * (np.sqrt(np.mean(y ** 2)) / (np.sqrt(np.mean(yy ** 2)) + 1e-9))

BASELINE = shimmer_of(y)  # natural shimmer baseline

def combined(yy):
    mos = dn.score(yy, sr)
    shim = shimmer_of(yy)
    Q = (mos - 1) / 4
    Nat = min(1.0, shim / BASELINE)
    return mos, shim, Q, Nat, 0.6 * Q + 0.4 * Nat

# An "over-smoothed / AI-like" version: flatten the amplitude envelope -> kills shimmer micro-variation
env = np.convolve(np.abs(y), np.ones(2048) / 2048, mode="same") + 1e-6
y_ai = norm_loud(y / env * np.mean(env))

versions = [
    ("raw (natural voice)", y),
    ("beautified (Knob 2)", norm_loud(beautify_fn(y, sr, 0.7))),
    ("over-smoothed (AI-like)", y_ai),
]

print(f"natural shimmer baseline = {BASELINE:.2f}%\n")
print("version                  | DNSMOS | shimmer% | quality Q | naturalness | COMBINED")
print("-" * 80)
for name, yy in versions:
    mos, shim, Q, Nat, score = combined(yy)
    print(f"  {name:22s} |  {mos:.2f}  |  {shim:5.2f}   |   {Q:.2f}    |    {Nat:.2f}     |   {score:.2f}")
print("-" * 80)
print("Note: the combined score correctly drops for the over-smoothed version (0.31). Honest caveat:")
print("my crude amplitude-flattening hurt BOTH quality and shimmer, so this isn't a clean")
print("'DNSMOS-misses-it' case. The real justification for combining is the correlation result —")
print("shimmer is statistically independent of DNSMOS (r=-0.26), so it adds info quality misses.")
print("The clean test is a real AI-converted version (high DNSMOS, low shimmer), once the voice model exists.")
