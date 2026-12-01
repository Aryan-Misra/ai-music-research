"""
exp_tuning_multi.py -- Experiment O: does the Experiment M result generalize beyond one performance?

WHY: Experiments G, L and M were all measured on a single vocal ("tuning test.wav"). The f0-injection
finding -- that correcting pitch BEFORE synthesis beats every serial ordering on both accuracy and
cleanliness -- is mechanistically motivated, but n = 1 is not a general claim.

This repeats the key comparison on 6 real solo vocals from 6 DIFFERENT singers (MIR-1K, right channel
= isolated vocal), and tests the differences with paired t-tests across clips.

Conditions per clip:
  1. original                      the raw sung take
  2. Knob 1 only                   audio-domain pitch correction (vocal_tuner.py, strength 0.8)
  3. Knob 1 -> Knob 2 (serial)     the intended pipeline
  4. f0-injection (strength 0.8)   pitch corrected in the f0 domain, inside the vocoder

Metrics: median cents-off from the nearest in-key note (key fixed per clip from the ORIGINAL, so all
four conditions of a clip are scored against the same scale), and HNR.

Run: py -3.12 exp_tuning_multi.py
"""
import os, sys, glob, json, subprocess
import numpy as np
import soundfile as sf
import librosa
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

SR = 22050
WORK = "multi_tune"
APPLIO = os.environ.get("APPLIO_PATH", "../Applio")   # set APPLIO_PATH to your Applio install
PTH = f"{APPLIO}/logs/myvoice/myvoice_120e_13920s.pth"
IDX = f"{APPLIO}/logs/myvoice/myvoice.index"
MIR = "datasets/MIR-1K/MIR-1K/Wavfile"
N_CLIPS = 6
os.makedirs(WORK, exist_ok=True)

MAJOR = np.array([6.35,2.23,3.48,2.33,4.38,4.09,2.52,5.19,2.39,3.66,2.29,2.88])
MINOR = np.array([6.33,2.68,3.52,5.38,2.60,3.53,2.54,4.75,3.98,2.69,3.17,3.17])
MAJ, MIN = [0,2,4,5,7,9,11], [0,2,3,5,7,8,10]


def load(p, sr=SR):
    y, s = sf.read(p, always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype(np.float64)
    return librosa.resample(y, orig_sr=s, target_sr=sr) if s != sr else y


def key_of(y):
    ch = librosa.feature.chroma_cqt(y=y, sr=SR).mean(axis=1)
    best = (-9e9, None)
    for r in range(12):
        for prof, sc in ((MAJOR, MAJ), (MINOR, MIN)):
            c = np.corrcoef(np.roll(ch, -r), prof)[0, 1]
            if c > best[0]:
                best = (c, sorted(((r + s) % 12) for s in sc))
    return best[1]


def measure(y, allowed):
    f0, v, _ = librosa.pyin(y, fmin=65, fmax=1000, sr=SR, frame_length=2048, hop_length=256)
    m = np.isfinite(f0) & v
    if m.sum() < 20:
        return None
    midi = librosa.hz_to_midi(f0[m])
    devs = []
    for x in midi:
        n = int(round(x))
        c = [n + d for d in range(-2, 3) if (int(round(n + d)) % 12) in allowed]
        if c:
            devs.append(min(abs(x - q) for q in c) * 100)
    devs = np.array(devs)

    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    fr = librosa.fft_frequencies(sr=SR, n_fft=2048)
    f0b, vb, _ = librosa.pyin(y, fmin=65, fmax=1000, sr=SR, frame_length=2048, hop_length=512)
    hn = []
    for i, (f, vv) in enumerate(zip(f0b, vb)):
        if not vv or not np.isfinite(f) or i >= S.shape[1]:
            continue
        sp = S[:, i]; P = []; N = []
        for k in range(1, 21):
            fh = k * f
            if fh > SR/2 - 200: break
            pk = np.argmin(np.abs(fr - fh)); P.append(sp[max(0, pk-2):pk+3].max() ** 2)
            fv = fh + f/2
            if fv > SR/2 - 200: break
            vi = np.argmin(np.abs(fr - fv)); N.append(np.median(sp[max(0, vi-2):vi+3] ** 2))
        if len(P) >= 5:
            hn.append(10 * np.log10(sum(P) / (sum(N) + 1e-20)))
    return dict(median_cents=float(np.median(devs)),
                in_tune=float(np.mean(devs <= 20) * 100),
                hnr=float(np.mean(hn)) if hn else float("nan"))


def rvc(inp, outp, autotune=None):
    cmd = [f"{APPLIO}/env/python.exe", f"{APPLIO}/core.py", "infer",
           "--input-path", os.path.abspath(inp), "--output-path", os.path.abspath(outp),
           "--pth-path", PTH, "--index-path", IDX, "--f0-method", "rmvpe",
           "--index-rate", "0.75", "--protect", "0.33",
           "--embedder-model", "contentvec", "--export-format", "WAV"]
    if autotune is not None:
        cmd += ["--f0-autotune", "--f0-autotune-strength", str(autotune)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=APPLIO)
    return os.path.exists(outp)


# ---- pick 6 clips from 6 different singers, longest available per singer ----
by_singer = {}
for f in sorted(glob.glob(os.path.join(MIR, "*.wav"))):
    singer = os.path.basename(f).split("_")[0]
    d = sf.info(f).duration
    if singer not in by_singer or d > by_singer[singer][1]:
        by_singer[singer] = (f, d)
picks = [v[0] for v in sorted(by_singer.values(), key=lambda x: -x[1])[:N_CLIPS]]
print(f"selected {len(picks)} clips from {len(picks)} distinct singers:")
for p in picks:
    print(f"   {os.path.basename(p)}  ({sf.info(p).duration:.1f}s)")

sys.argv = ["x"]
exec(open("vocal_tuner.py", encoding="utf-8").read().split("if __name__")[0])

rows = []
for i, src in enumerate(picks):
    name = os.path.splitext(os.path.basename(src))[0]
    print(f"\n--- [{i+1}/{len(picks)}] {name} ---")
    # right channel = isolated vocal; write at 48 kHz for the vocoder
    y, sr = sf.read(src, always_2d=True)
    voc = y[:, 1] if y.shape[1] > 1 else y[:, 0]
    voc = librosa.resample(voc.astype(np.float64), orig_sr=sr, target_sr=48000)
    voc = voc / (np.max(np.abs(voc)) + 1e-9) * 0.5
    orig = f"{WORK}/{name}_orig.wav"
    sf.write(orig, voc, 48000)

    k1 = f"{WORK}/{name}_knob1.wav"
    try:
        run(orig, k1, strength=0.8, preset="natural")
    except Exception as e:
        print(f"   tuner failed: {e}"); continue

    serial = f"{WORK}/{name}_serial.wav"
    f0inj = f"{WORK}/{name}_f0inj.wav"
    if not rvc(k1, serial):
        print("   RVC(serial) failed"); continue
    if not rvc(orig, f0inj, autotune=0.8):
        print("   RVC(f0-inject) failed"); continue

    allowed = key_of(load(orig))
    r = {"clip": name}
    ok = True
    for label, path in [("original", orig), ("knob1", k1), ("serial", serial), ("f0inj", f0inj)]:
        m = measure(load(path), allowed)
        if m is None:
            ok = False; break
        r[label] = m
    if not ok:
        print("   measurement failed"); continue
    rows.append(r)
    print(f"   cents  orig {r['original']['median_cents']:5.1f} | knob1 {r['knob1']['median_cents']:5.1f} "
          f"| serial {r['serial']['median_cents']:5.1f} | f0inj {r['f0inj']['median_cents']:5.1f}")
    print(f"   HNR    orig {r['original']['hnr']:5.1f} | knob1 {r['knob1']['hnr']:5.1f} "
          f"| serial {r['serial']['hnr']:5.1f} | f0inj {r['f0inj']['hnr']:5.1f}")

if len(rows) < 3:
    print("\nToo few clips completed for statistics."); sys.exit(1)

print(f"\n================ EXPERIMENT O: {len(rows)} REAL VOCALS, {len(rows)} SINGERS ================")
conds = ["original", "knob1", "serial", "f0inj"]
names = {"original": "original raw take", "knob1": "Knob 1 only (audio-domain)",
         "serial": "Knob 1 -> Knob 2 (serial)", "f0inj": "f0-INJECTION (strength 0.8)"}
print(f"{'condition':30s} {'cents (mean±sd)':>20s} {'in tune':>10s} {'HNR (mean±sd)':>18s}")
print("-" * 82)
agg = {}
for c in conds:
    ce = np.array([r[c]["median_cents"] for r in rows])
    it = np.array([r[c]["in_tune"] for r in rows])
    hr = np.array([r[c]["hnr"] for r in rows])
    agg[c] = dict(cents=ce, hnr=hr, in_tune=it)
    print(f"{names[c]:30s} {ce.mean():8.1f} ± {ce.std(ddof=1):4.1f}¢ {it.mean():9.1f}% "
          f"{hr.mean():11.1f} ± {hr.std(ddof=1):4.1f} dB")

print("\nPaired t-tests across clips:")
def paired(a, b, la, lb, unit, lower_better=True):
    t, p = stats.ttest_rel(agg[a][unit], agg[b][unit])
    d = agg[a][unit].mean() - agg[b][unit].mean()
    better = (d < 0) == lower_better
    print(f"  {la:28s} vs {lb:28s} diff {d:+7.1f}  p = {p:.5f}  "
          f"{'SIGNIFICANT' if p < 0.05 else 'ns':11s} {'(' + la.split()[0] + ' better)' if better and p<0.05 else ''}")
    return float(p), float(d)

res = {}
res["k1_vs_orig_cents"] = paired("knob1", "original", "Knob 1", "original", "cents")
res["serial_vs_k1_cents"] = paired("serial", "knob1", "serial", "Knob 1", "cents")
res["f0inj_vs_orig_cents"] = paired("f0inj", "original", "f0-injection", "original", "cents")
res["f0inj_vs_k1_cents"] = paired("f0inj", "knob1", "f0-injection", "Knob 1", "cents")
res["f0inj_vs_serial_cents"] = paired("f0inj", "serial", "f0-injection", "serial", "cents")
print()
res["k1_vs_orig_hnr"] = paired("knob1", "original", "Knob 1", "original", "hnr", lower_better=False)
res["f0inj_vs_k1_hnr"] = paired("f0inj", "knob1", "f0-injection", "Knob 1", "hnr", lower_better=False)

json.dump(dict(n_clips=len(rows), clips=rows,
               summary={c: dict(cents_mean=round(float(agg[c]["cents"].mean()), 1),
                                cents_sd=round(float(agg[c]["cents"].std(ddof=1)), 1),
                                in_tune=round(float(agg[c]["in_tune"].mean()), 1),
                                hnr_mean=round(float(agg[c]["hnr"].mean()), 1),
                                hnr_sd=round(float(agg[c]["hnr"].std(ddof=1)), 1)) for c in conds},
               tests={k: dict(p=round(v[0], 5), diff=round(v[1], 1)) for k, v in res.items()}),
          open("results_tuning_multi.json", "w"), indent=2)
print("\nsaved results_tuning_multi.json")
