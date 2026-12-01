"""
diagnose_vocal.py -- is ai_vocal_FINAL.wav actually a voice, or is it noise?

The whole Experiment G claim (DNSMOS 3.11 -> 3.06 -> 3.13) rests on this file being a usable
vocal. Metric-only evaluation cannot tell "good singing" from "loud static" if the metric was
never validated for that failure mode -- so this script measures the properties that DO separate
them, and compares against the human take as a reference for what "real voice" looks like here.

Diagnostics:
  spectral flatness  ~1.0 = white noise, <0.1 = tonal/voiced      <-- the decisive one
  voiced fraction    fraction of frames where pYIN finds a pitch   <-- static has no pitch
  harmonic ratio     HPSS harmonic energy / total
  crest factor       peak/RMS; static is low-crest and uniform
  band energy        static is flat across bands; voice is low-band dominant

Run: py -3.12 diagnose_vocal.py [file ...]
"""
import sys
import numpy as np
import librosa
import warnings
warnings.filterwarnings("ignore")

SR = 22050
FILES = sys.argv[1:] or ["tuning test.wav", "tuned_natural.wav", "ai_vocal_FINAL.wav"]


def diagnose(path):
    try:
        y, _ = librosa.load(path, sr=SR, mono=True)
    except Exception as e:
        return {"file": path, "error": str(e)}
    if len(y) == 0:
        return {"file": path, "error": "empty"}

    flat = float(np.mean(librosa.feature.spectral_flatness(y=y)))
    f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=1000, sr=SR,
                                 frame_length=2048, hop_length=512)
    vf = float(np.mean(voiced)) if voiced is not None else 0.0
    h, p = librosa.effects.hpss(y)
    hr = float(np.sum(h ** 2) / (np.sum(y ** 2) + 1e-12))
    rms = float(np.sqrt(np.mean(y ** 2)))
    crest = float(np.max(np.abs(y)) / (rms + 1e-12))
    cent = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=SR)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))

    # energy split: voice is bottom-heavy, white noise is flat
    S = np.abs(librosa.stft(y, n_fft=2048)) ** 2
    freqs = librosa.fft_frequencies(sr=SR, n_fft=2048)
    tot = S.sum() + 1e-12
    lo = float(S[freqs < 1000].sum() / tot)
    hi = float(S[freqs > 4000].sum() / tot)

    return dict(file=path, dur=len(y) / SR, rms=rms, flatness=flat, voiced_frac=vf,
                harmonic_ratio=hr, crest=crest, centroid=cent, zcr=zcr,
                lowband=lo, highband=hi)


rows = [diagnose(f) for f in FILES]

print(f"{'file':26s} {'dur':>6s} {'RMS':>7s} {'FLATNESS':>9s} {'voiced':>7s} {'harm':>6s} "
      f"{'crest':>6s} {'cent':>7s} {'<1k':>6s} {'>4k':>6s}")
print("-" * 96)
for r in rows:
    if "error" in r:
        print(f"{r['file']:26s}  ERROR: {r['error']}")
        continue
    print(f"{r['file']:26s} {r['dur']:5.1f}s {r['rms']:7.4f} {r['flatness']:9.4f} "
          f"{r['voiced_frac']*100:6.1f}% {r['harmonic_ratio']:6.2f} {r['crest']:6.2f} "
          f"{r['centroid']:6.0f}Hz {r['lowband']*100:5.1f}% {r['highband']*100:5.1f}%")

print("\nVERDICT")
print("-" * 96)
ok = [r for r in rows if "error" not in r]
ref = ok[0] if ok else None
for r in ok:
    flags = []
    if r["flatness"] > 0.20:
        flags.append(f"spectral flatness {r['flatness']:.3f} -> NOISE-LIKE (voice is < 0.10)")
    if r["voiced_frac"] < 0.25:
        flags.append(f"only {r['voiced_frac']*100:.0f}% of frames have detectable pitch -> not singing")
    if r["harmonic_ratio"] < 0.35:
        flags.append(f"harmonic energy {r['harmonic_ratio']:.2f} -> mostly non-tonal")
    if r["highband"] > 0.35:
        flags.append(f"{r['highband']*100:.0f}% of energy above 4 kHz -> hiss-dominated")
    if ref and r is not ref and r["flatness"] > ref["flatness"] * 4:
        flags.append(f"flatness is {r['flatness']/ref['flatness']:.1f}x the human take")
    if flags:
        print(f"  [BAD]  {r['file']}")
        for f in flags:
            print(f"           - {f}")
    else:
        print(f"  [OK]   {r['file']}  (voice-like: flatness {r['flatness']:.3f}, "
              f"{r['voiced_frac']*100:.0f}% voiced)")

print("\nNOTE: if a file is flagged BAD but DNSMOS scored it well, DNSMOS did not detect this")
print("failure mode, and every conclusion drawn from that DNSMOS number must be withdrawn.")
