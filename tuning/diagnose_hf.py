"""
diagnose_hf.py -- full-bandwidth check of ai_vocal_FINAL.wav.

WHY THIS EXISTS: diagnose_vocal.py loaded every file at 22050 Hz, which discards everything above
11 kHz. It declared the AI vocal clean. But the file is 48 kHz, so that verdict was reached without
ever looking at half the spectrum. DNSMOS has the same blind spot for a worse reason: it resamples
its input to 16 kHz, so it cannot see anything above 8 kHz AT ALL.

If audible static lives in the top octaves, both the earlier diagnosis and the DNSMOS score in
Experiment G are measuring a band the problem is not in.

This script loads at NATIVE rate and reports energy per octave band up to Nyquist.

Run: py -3.12 diagnose_hf.py
"""
import numpy as np
import soundfile as sf
import librosa
import warnings
warnings.filterwarnings("ignore")

FILES = ["tuning test.wav", "tuned_natural.wav", "ai_vocal_FINAL.wav"]
BANDS = [(0, 1000), (1000, 4000), (4000, 8000), (8000, 12000), (12000, 16000), (16000, 24000)]


def analyze(path):
    y, sr = sf.read(path, always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype(np.float64)
    S = np.abs(librosa.stft(y, n_fft=4096)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=4096)
    tot = S.sum() + 1e-20

    band_pct, band_db = [], []
    for lo, hi in BANDS:
        m = (freqs >= lo) & (freqs < hi)
        if not m.any() or hi > sr / 2:
            band_pct.append(None); band_db.append(None); continue
        e = S[m].sum()
        band_pct.append(100 * e / tot)
        band_db.append(10 * np.log10(e / tot + 1e-20))

    # flatness computed ONLY on the top half of the spectrum, where hiss would live
    hi_mask = freqs > sr / 4
    Shi = S[hi_mask] + 1e-20
    hf_flat = float(np.exp(np.mean(np.log(Shi))) / np.mean(Shi))

    return dict(path=path, sr=sr, n=len(y), dur=len(y) / sr,
                rms=float(np.sqrt(np.mean(y ** 2))), peak=float(np.max(np.abs(y))),
                clip=float(np.mean(np.abs(y) > 0.99) * 100),
                band_pct=band_pct, band_db=band_db, hf_flat=hf_flat)


rows = [analyze(f) for f in FILES]

print("BASICS")
print(f"{'file':26s} {'rate':>7s} {'dur':>6s} {'RMS':>8s} {'peak':>7s} {'clipped':>8s}")
print("-" * 70)
for r in rows:
    print(f"{r['path']:26s} {r['sr']:6d}Hz {r['dur']:5.1f}s {r['rms']:8.4f} "
          f"{r['peak']:7.3f} {r['clip']:7.2f}%")

print("\nENERGY BY BAND (% of total)")
hdr = "".join(f"{lo//1000}-{hi//1000}k".rjust(10) for lo, hi in BANDS)
print(f"{'file':26s}{hdr}")
print("-" * (26 + 10 * len(BANDS)))
for r in rows:
    cells = "".join(("      n/a" if p is None else f"{p:9.3f}%") for p in r["band_pct"])
    print(f"{r['path']:26s}{cells}")

print("\nHIGH-FREQUENCY CHARACTER")
print(f"{'file':26s} {'HF flatness (top half of spectrum)':>36s}")
print("-" * 66)
for r in rows:
    print(f"{r['path']:26s} {r['hf_flat']:35.4f}")
print("  (near 1.0 = flat/noise-like hiss;  << 0.1 = structured/tonal)")

ref, ai = rows[0], rows[-1]
print("\nVERDICT")
print("-" * 70)

# compare AI vs human take on every band the human take actually has
issues = []
for (lo, hi), pa, pr in zip(BANDS, ai["band_pct"], ref["band_pct"]):
    if pa is None or pr is None:
        continue
    if pr < 0.05 and pa > 0.5:
        issues.append(f"{lo//1000}-{hi//1000} kHz: AI has {pa:.2f}% of its energy here, "
                      f"human take has {pr:.3f}% -> {pa/max(pr,1e-3):.0f}x more. "
                      f"Energy invented in a band the source does not use.")
    elif pr > 0 and pa > 4 * pr and pa > 1.0:
        issues.append(f"{lo//1000}-{hi//1000} kHz: AI {pa:.2f}% vs human {pr:.2f}% "
                      f"({pa/pr:.1f}x) -> excess high-band energy.")

if ai["hf_flat"] > 0.30:
    issues.append(f"HF flatness {ai['hf_flat']:.3f} -> the top half of the spectrum is "
                  f"noise-like, i.e. hiss rather than harmonics.")
if ai["clip"] > 0.1:
    issues.append(f"{ai['clip']:.2f}% of samples are clipped -> audible crackle.")
if ai["peak"] >= 1.0:
    issues.append(f"peak = {ai['peak']:.3f} -> full-scale, likely clipping on playback.")

if issues:
    print("  PROBLEM FOUND in ai_vocal_FINAL.wav:")
    for it in issues:
        print(f"    - {it}")
    print("\n  DNSMOS resamples to 16 kHz, so it cannot see anything above 8 kHz.")
    print("  If the defect is above 8 kHz, the Experiment G DNSMOS score is measuring")
    print("  a band the problem is not in, and that conclusion must be withdrawn.")
else:
    print("  No high-frequency defect found. The staticky perception is NOT explained by")
    print("  hiss, clipping, or invented HF energy -- check playback rate / DAW routing.")
