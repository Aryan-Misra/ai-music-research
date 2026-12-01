"""
exp_tuning.py -- FINAL REPORT Experiment C: tuning strength sweep evaluated by METRICS ONLY across
real vocals (mine + MIR-1K separated vocals). Metrics per strength: cents-off (pitch accuracy),
DNSMOS (quality), jitter, shimmer, combined Natural-Quality score. Also reports the metric-chosen
optimal strength per vocal.
"""
import glob, random, csv
import numpy as np
import librosa, soundfile as sf
import warnings
warnings.filterwarnings("ignore")
import vocal_tuner as vt
from auto_tune_dnsmos import DNSMOS

sr_native = None
dn = DNSMOS()
random.seed(7)

def jitter_shimmer(y, sr):
    f0, _, _ = librosa.pyin(y, fmin=80, fmax=1000, sr=sr)
    fv = f0[~np.isnan(f0)]
    jit = float(np.mean(np.abs(np.diff(fv)))/np.mean(fv)*100) if len(fv) > 3 else float("nan")
    r = librosa.feature.rms(y=y.astype(np.float32))[0]; r = r[r > 0.01*r.max()]
    shim = float(np.mean(np.abs(np.diff(r)))/np.mean(r)*100) if len(r) > 3 else float("nan")
    return jit, shim

def eval_vocal(name, y, sr):
    tonic = vt.estimate_key(y, sr)
    f0, _, _, hop = vt.track_pitch(y, sr)
    base_shim = jitter_shimmer(y, sr)[1]
    out = []
    for s in [0.0, 0.4, 0.8, 1.0]:
        ft = vt.tune_pitch_track(f0, tonic, s)
        yt = vt.apply_correction(y, sr, f0, ft, hop)
        f0a, _, _, _ = vt.track_pitch(yt, sr)
        cents = vt.cents_off(f0a, tonic)
        mos = dn.score(yt, sr)
        jit, shim = jitter_shimmer(yt, sr)
        Q = (mos-1)/4; Nat = min(1.0, shim/base_shim) if base_shim == base_shim else 1.0
        combined = 0.6*Q + 0.4*Nat
        out.append(dict(vocal=name, strength=s, cents_off=round(cents,1), dnsmos=round(mos,2),
                        jitter=round(jit,2), shimmer=round(shim,2), combined=round(combined,3)))
        print(out[-1])
    best = max(out, key=lambda r: r["combined"])
    print(f"  -> optimal strength for {name} by combined metric: {best['strength']}")
    return out

rows = []
y, sr = librosa.load("tuning test.wav", sr=None, mono=True)
rows += eval_vocal("MY vocal", y.astype(np.float64), sr)

for f in random.sample(sorted(glob.glob("datasets/MIR-1K/**/*.wav", recursive=True)), 2):
    d, s2 = librosa.load(f, sr=None, mono=False)
    if d.ndim == 2 and d.shape[1] > s2*4:
        rows += eval_vocal(f"MIR-1K {f.split(chr(92))[-1].split('/')[-1]}", d[1].astype(np.float64), s2)

with open("results_tuning.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print("Saved results_tuning.csv")
