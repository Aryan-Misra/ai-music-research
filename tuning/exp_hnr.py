"""
exp_hnr.py -- Experiment L: measuring the defect DNSMOS missed.

BACKGROUND
Experiment G reported DNSMOS 3.11 (raw) -> 3.06 (Knob 1) -> 3.13 (Knob 2, my RVC model) and
concluded the two-knob thesis was confirmed: the voice model recovers the quality that pitch
correction costs. On listening, the Knob 2 output is audibly noisy -- broadband fuzz riding on
the voice. Spectrogram inspection confirms it: the space BETWEEN harmonics, which is dark in the
human take, is filled with a continuous noise wash in the AI output.

DNSMOS scored that output HIGHER than the clean human take.

WHY DNSMOS MISSED IT
DNSMOS is a no-reference speech-quality predictor trained largely on transmission/background-noise
degradations. Inter-harmonic vocoder noise is not in its training distribution, and it resamples
input to 16 kHz. It has no term that penalizes a filled-in harmonic floor.

WHAT ACTUALLY MEASURES THIS
  HNR  Harmonic-to-Noise Ratio (dB) -- energy at harmonic peaks vs. energy in the valleys
       between them. This is THE standard measure of a breathy/noisy voice.
  CPP  Cepstral Peak Prominence (dB) -- how sharply the cepstrum peaks at the period. The
       standard clinical correlate of voice quality; drops when periodicity is polluted by noise.
  IHNF Inter-harmonic noise floor -- median valley energy relative to harmonic peak energy.

Run: py -3.12 exp_hnr.py
"""
import json
import numpy as np
import soundfile as sf
import librosa
import warnings
warnings.filterwarnings("ignore")

FILES = [("raw human take", "tuning test.wav"),
         ("Knob 1 (pitch-corrected)", "tuned_natural.wav"),
         ("Knob 2 (my RVC voice model)", "ai_vocal_FINAL.wav")]
SR = 22050


def load(p):
    y, sr = sf.read(p, always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype(np.float64)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y


def cpp(y, sr=SR, fl=1024, hop=256):
    """Cepstral Peak Prominence: peak height above the cepstral regression baseline, in dB."""
    frames = librosa.util.frame(y, frame_length=fl, hop_length=hop)
    win = np.hanning(fl)[:, None]
    S = np.fft.rfft(frames * win, axis=0)
    logmag = np.log(np.abs(S) + 1e-12)
    ceps = np.abs(np.fft.irfft(logmag, axis=0))
    qmin, qmax = int(sr / 400), int(sr / 60)      # 60-400 Hz plausible f0 range
    out = []
    q = np.arange(qmin, qmax)
    for i in range(ceps.shape[1]):
        seg = ceps[qmin:qmax, i]
        if seg.size < 8 or not np.isfinite(seg).all():
            continue
        # linear baseline through the quefrency region, peak measured against it
        b = np.polyfit(q, seg, 1)
        base = np.polyval(b, q)
        out.append(20 * np.log10((seg.max() + 1e-12) / (base[np.argmax(seg)] + 1e-12)))
    return float(np.mean(out)) if out else float("nan")


def hnr_and_floor(y, sr=SR):
    """Harmonic peaks vs inter-harmonic valleys, averaged over voiced frames."""
    f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=1000, sr=sr,
                                 frame_length=2048, hop_length=512)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    hnrs, floors = [], []
    for i, (f, v) in enumerate(zip(f0, voiced)):
        if not v or not np.isfinite(f) or i >= S.shape[1]:
            continue
        spec = S[:, i]
        peak_e, valley_e = [], []
        # examine harmonics 1..20 within the band where voice energy lives
        for k in range(1, 21):
            fh = k * f
            if fh > sr / 2 - 200:
                break
            pk = np.argmin(np.abs(freqs - fh))
            w = 2
            peak_e.append(spec[max(0, pk - w):pk + w + 1].max() ** 2)
            # midpoint between this harmonic and the next
            fv = fh + f / 2
            if fv > sr / 2 - 200:
                break
            vi = np.argmin(np.abs(freqs - fv))
            valley_e.append(np.median(spec[max(0, vi - w):vi + w + 1] ** 2))
        if len(peak_e) < 5 or len(valley_e) < 5:
            continue
        P, N = float(np.sum(peak_e)), float(np.sum(valley_e))
        hnrs.append(10 * np.log10(P / (N + 1e-20)))
        floors.append(10 * np.log10((np.median(valley_e) + 1e-20) / (np.median(peak_e) + 1e-20)))
    return (float(np.mean(hnrs)) if hnrs else float("nan"),
            float(np.mean(floors)) if floors else float("nan"))


rows = []
for label, path in FILES:
    y = load(path)
    h, fl = hnr_and_floor(y)
    c = cpp(y)
    hp, pp = librosa.effects.hpss(y)
    nonharm = float(np.sum(pp ** 2) / (np.sum(y ** 2) + 1e-20)) * 100
    rows.append(dict(label=label, file=path, hnr_db=round(h, 2), cpp_db=round(c, 2),
                     interharmonic_floor_db=round(fl, 2), nonharmonic_pct=round(nonharm, 1)))

print(f"{'stage':30s} {'HNR (dB)':>10s} {'CPP (dB)':>10s} {'IH floor (dB)':>14s} {'non-harm %':>11s}")
print("-" * 80)
for r in rows:
    print(f"{r['label']:30s} {r['hnr_db']:10.2f} {r['cpp_db']:10.2f} "
          f"{r['interharmonic_floor_db']:14.2f} {r['nonharmonic_pct']:10.1f}%")

raw, knob2 = rows[0], rows[-1]
d_hnr = knob2["hnr_db"] - raw["hnr_db"]
d_cpp = knob2["cpp_db"] - raw["cpp_db"]
d_floor = knob2["interharmonic_floor_db"] - raw["interharmonic_floor_db"]

print("\nKnob 2 vs the raw human take")
print("-" * 80)
print(f"  HNR                     {d_hnr:+6.2f} dB   "
      f"({'WORSE - more noise between harmonics' if d_hnr < -1 else 'comparable'})")
print(f"  CPP                     {d_cpp:+6.2f} dB   "
      f"({'WORSE - less periodic, breathier' if d_cpp < -0.5 else 'comparable'})")
print(f"  inter-harmonic floor    {d_floor:+6.2f} dB   "
      f"({'RAISED - the gaps are filled with noise' if d_floor > 1 else 'comparable'})")
print(f"  non-harmonic energy     {raw['nonharmonic_pct']:.1f}% -> {knob2['nonharmonic_pct']:.1f}%")

verdict = ("CONFIRMED: the RVC output carries substantially more inter-harmonic noise than the "
           "human take. DNSMOS rated it HIGHER (3.13 vs 3.11) and therefore failed to detect a "
           "clearly audible degradation. The Experiment G conclusion must be withdrawn."
           if (d_hnr < -1 or d_floor > 1 or d_cpp < -0.5) else
           "NOT CONFIRMED by these measures - the audible problem lies elsewhere.")
print(f"\nVERDICT: {verdict}")

json.dump(dict(rows=rows, delta_hnr_db=round(d_hnr, 2), delta_cpp_db=round(d_cpp, 2),
               delta_floor_db=round(d_floor, 2), verdict=verdict),
          open("results_hnr.json", "w"), indent=2)
print("saved results_hnr.json")
