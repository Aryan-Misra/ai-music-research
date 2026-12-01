"""
exp_protection.py -- FINAL REPORT Experiment B: HarmonyDagger protection evaluated ACROSS REAL DATA
with metrics only (no manual listening): SNR (noise hiddenness) + DNSMOS (perceived quality cost).

Materials: random FMA tracks, real separated vocals (MIR-1K right channel), my vocal, my mastered song.
Output: results CSV + a markdown table for the report.
"""
import os, sys, glob, random, subprocess, csv
import numpy as np
import librosa
import warnings
warnings.filterwarnings("ignore")
from auto_tune_dnsmos import DNSMOS

sr = 44100
SCALE = "0.03"
dn = DNSMOS()
random.seed(7)

def load_mono(path):
    y, _ = librosa.load(path, sr=sr, mono=True)
    return y

def load_mir1k_vocal(path):
    y, _ = librosa.load(path, sr=sr, mono=False)
    return y[1] if y.ndim == 2 else y   # right channel = vocal

def protect(path_in, tmp="__exp_prot.wav"):
    subprocess.run([sys.executable, "-m", "harmonydagger", path_in, tmp,
                    "--noise-scale", SCALE, "--adaptive-scaling"], capture_output=True)
    return tmp if os.path.exists(tmp) else None

import soundfile as sf
def eval_one(name, y):
    tmp_in = "__exp_in.wav"
    sf.write(tmp_in, y, sr)
    out = protect(tmp_in)
    if out is None:
        return None
    p = load_mono(out)
    n = min(len(y), len(p))
    d = p[:n] - y[:n]
    snr = 20*np.log10((np.sqrt(np.mean(y[:n]**2))+1e-12)/(np.sqrt(np.mean(d**2))+1e-12))
    mos_before = dn.score(y, sr)
    mos_after = dn.score(p, sr)
    os.remove(out); os.remove(tmp_in)
    return dict(material=name, snr_db=round(float(snr),1),
                dnsmos_before=round(mos_before,2), dnsmos_after=round(mos_after,2),
                dnsmos_cost=round(mos_before-mos_after,2),
                imperceptible=("YES" if snr >= 20 else "NO"))

rows = []
# 12 random FMA full tracks
fma = sorted(glob.glob("datasets/fma_medium/*/*.mp3"))
for f in random.sample(fma, 12):
    try:
        y = load_mono(f)
        if len(y) < sr*5: continue
        r = eval_one(f"FMA track {os.path.basename(f)}", y[:sr*30])
        if r: rows.append(r); print(r)
    except Exception as e:
        print("skip", f, e)

# 6 real separated vocals from MIR-1K
mir = sorted(glob.glob("datasets/MIR-1K/**/*.wav", recursive=True))
for f in random.sample(mir, 6):
    try:
        v = load_mir1k_vocal(f)
        r = eval_one(f"MIR-1K vocal {os.path.basename(f)}", v)
        if r: rows.append(r); print(r)
    except Exception as e:
        print("skip", f, e)

# my materials
for name, f in [("MY solo vocal", "tuning test.wav"), ("MY mastered song", "girl i official song mastered.wav")]:
    r = eval_one(name, load_mono(f)[:sr*60])
    if r: rows.append(r); print(r)

with open("results_protection.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# summary stats
snrs = [r["snr_db"] for r in rows]
costs = [r["dnsmos_cost"] for r in rows]
n_imp = sum(1 for r in rows if r["imperceptible"]=="YES")
print(f"\nSUMMARY: n={len(rows)}  mean SNR {np.mean(snrs):.1f} dB (min {min(snrs):.1f}, max {max(snrs):.1f})  "
      f"imperceptible(>=20dB): {n_imp}/{len(rows)}  mean DNSMOS cost {np.mean(costs):.2f}")
print("Saved results_protection.csv")
