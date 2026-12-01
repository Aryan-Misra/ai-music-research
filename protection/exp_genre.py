"""
exp_genre.py -- FINAL REPORT Experiment D: protection quality cost BY NAMED GENRE.
Uses FMA metadata (tracks.csv) to pick tracks from each top-level genre, then measures SNR + DNSMOS
change. Answers "does it generalize across genres?" with a proper table.
"""
import os, sys, csv, glob, random, subprocess
import numpy as np
import librosa, soundfile as sf
import warnings
warnings.filterwarnings("ignore")
from auto_tune_dnsmos import DNSMOS

sr = 44100
SCALE = "0.03"
dn = DNSMOS()
random.seed(11)

# --- read FMA metadata: track_id -> genre_top
meta = {}
path = "datasets/fma_metadata/tracks.csv"
with open(path, encoding="utf-8") as fh:
    rows = list(csv.reader(fh))
# row 0: top-level headers, row 1: sub headers, row 2: units, row 3+: data
hdr0, hdr1 = rows[0], rows[1]
gi = None
for i, (a, b) in enumerate(zip(hdr0, hdr1)):
    if b.strip() == "genre_top":
        gi = i; break
for r in rows[3:]:
    if len(r) > gi and r[gi].strip():
        try: meta[int(r[0])] = r[gi].strip()
        except ValueError: pass
print("metadata genres loaded for", len(meta), "tracks")

# --- map available mp3s to genres
files = sorted(glob.glob("datasets/fma_medium/*/*.mp3"))
by_genre = {}
for f in files:
    try: tid = int(os.path.splitext(os.path.basename(f))[0])
    except ValueError: continue
    g = meta.get(tid)
    if g:
        by_genre.setdefault(g, []).append(f)
print("genres present:", {k: len(v) for k, v in sorted(by_genre.items(), key=lambda x: -len(x[1]))})

def measure(y):
    tmp_in, tmp_out = "__g_in.wav", "__g_out.wav"
    sf.write(tmp_in, y, sr)
    subprocess.run([sys.executable, "-m", "harmonydagger", tmp_in, tmp_out,
                    "--noise-scale", SCALE, "--adaptive-scaling"], capture_output=True)
    if not os.path.exists(tmp_out):
        os.remove(tmp_in); return None
    p, _ = librosa.load(tmp_out, sr=sr, mono=True)
    n = min(len(y), len(p)); d = p[:n] - y[:n]
    snr = 20*np.log10((np.sqrt(np.mean(y[:n]**2))+1e-12)/(np.sqrt(np.mean(d**2))+1e-12))
    mb, ma = dn.score(y, sr), dn.score(p, sr)
    os.remove(tmp_in); os.remove(tmp_out)
    return float(snr), float(mb), float(ma)

rows_out = []
PER_GENRE = 4
for genre in sorted(by_genre, key=lambda g: -len(by_genre[g])):
    picks = random.sample(by_genre[genre], min(PER_GENRE, len(by_genre[genre])))
    snrs, costs = [], []
    for f in picks:
        try:
            y, _ = librosa.load(f, sr=sr, mono=True, duration=30)
            if len(y) < sr*5: continue
            r = measure(y)
            if r: snrs.append(r[0]); costs.append(r[1]-r[2])
        except Exception as e:
            print("skip", f, e)
    if snrs:
        rows_out.append(dict(genre=genre, n=len(snrs),
                             mean_snr=round(float(np.mean(snrs)),1),
                             min_snr=round(float(min(snrs)),1),
                             mean_dnsmos_cost=round(float(np.mean(costs)),3),
                             all_imperceptible=("YES" if min(snrs) >= 20 else "NO")))
        print(rows_out[-1])

with open("results_genre.csv","w",newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys())); w.writeheader(); w.writerows(rows_out)
allsnr = [r["mean_snr"] for r in rows_out]
print(f"\nGENRES TESTED: {len(rows_out)} | overall mean SNR {np.mean(allsnr):.1f} dB | "
      f"genres fully imperceptible: {sum(1 for r in rows_out if r['all_imperceptible']=='YES')}/{len(rows_out)}")
print("Saved results_genre.csv")
