"""
correlation_analysis.py -- does "AI-ness" (jitter & shimmer) correlate with perceived quality (DNSMOS)?

The meeting question: maybe something can sound "more AI" yet still sound good to a human. So we need to
know if the jitter/shimmer metric and the DNSMOS quality metric move together or are independent. If they
track each other, one summarizes both; if not, we combine them into a new metric.

Method: make a spread of processed versions of my vocal (different tuning + beautify settings), measure
BOTH metrics on each (matched loudness), and compute the Pearson correlation + a scatter plot.
"""
import numpy as np
import librosa
import warnings
warnings.filterwarnings("ignore")
import vocal_tuner as vt
from beautify import beautify as beautify_fn
from auto_tune_dnsmos import DNSMOS
from scipy.stats import pearsonr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

y, sr = librosa.load("tuning test.wav", sr=None, mono=True)
y = y.astype(np.float64)
tgt_rms = np.sqrt(np.mean(y ** 2)) + 1e-9
tonic = vt.estimate_key(y, sr)
f0, _, _, hop = vt.track_pitch(y, sr)
dn = DNSMOS()

def jitter_shimmer(yy):
    f0c, _, _ = librosa.pyin(yy, fmin=80, fmax=1000, sr=sr)
    fv = f0c[~np.isnan(f0c)]
    jit = float(np.mean(np.abs(np.diff(fv))) / np.mean(fv) * 100)
    r = librosa.feature.rms(y=yy.astype(np.float32))[0]
    r = r[r > 0.01 * r.max()]
    shim = float(np.mean(np.abs(np.diff(r))) / np.mean(r) * 100)
    return jit, shim

def norm(yy):
    return (yy * (tgt_rms / (np.sqrt(np.mean(yy ** 2)) + 1e-9)))

# Build a spread of versions
versions = []
tuned = {}
for s in [0.0, 0.5, 1.0]:
    ft = vt.tune_pitch_track(f0, tonic, s)
    tuned[s] = vt.apply_correction(y, sr, f0, ft, hop).astype(np.float64)
    versions.append((f"tuned {s}", tuned[s]))
for s in [0.25, 0.5, 0.75, 1.0]:
    versions.append((f"beautify {s}", beautify_fn(y, sr, s)))
for s in [0.5, 1.0]:
    versions.append((f"tuned1.0+beautify {s}", beautify_fn(tuned[1.0], sr, s)))

print("version                  | DNSMOS | jitter% | shimmer%")
print("-" * 56)
mos_l, jit_l, shim_l = [], [], []
for name, yy in versions:
    yy = norm(yy)
    mos = dn.score(yy, sr)
    jit, shim = jitter_shimmer(yy)
    mos_l.append(mos); jit_l.append(jit); shim_l.append(shim)
    print(f"  {name:22s} | {mos:.3f}  |  {jit:.3f}  |  {shim:.3f}")

mos = np.array(mos_l); jit = np.array(jit_l); shim = np.array(shim_l)
rj, pj = pearsonr(jit, mos)
rs, ps = pearsonr(shim, mos)
print("-" * 56)
print(f"Pearson r  —  jitter vs DNSMOS:  {rj:+.2f}  (p={pj:.2f})")
print(f"Pearson r  —  shimmer vs DNSMOS: {rs:+.2f}  (p={ps:.2f})")
def verdict(r):
    a = abs(r)
    return ("strongly correlated" if a > 0.7 else
            "moderately correlated" if a > 0.4 else
            "weakly/uncorrelated -> they measure DIFFERENT things -> COMBINE them into a new metric")
print(f"  jitter:  {verdict(rj)}")
print(f"  shimmer: {verdict(rs)}")

plt.figure(figsize=(6, 4))
plt.scatter(jit, mos, label=f"jitter (r={rj:+.2f})")
plt.scatter(shim, mos, marker="s", label=f"shimmer (r={rs:+.2f})")
plt.xlabel("AI-ness proxy: jitter / shimmer (%)  — lower = more AI-smoothed")
plt.ylabel("DNSMOS (perceived quality, ~1-5)")
plt.title("Do AI-ness (jitter/shimmer) and quality (DNSMOS) correlate?")
plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig("correlation_jitter_dnsmos.png", dpi=120)
print("\nSaved scatter plot: correlation_jitter_dnsmos.png")
