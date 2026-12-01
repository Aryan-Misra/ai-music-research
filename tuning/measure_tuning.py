"""
measure_tuning.py -- did the tuning actually work? Answer in cents, not by eye.

For each file: track pitch (pYIN), estimate the key from the chroma profile, then measure how far
each voiced frame sits from the nearest IN-KEY note, in cents (100 cents = one semitone).

Reported:
  mean / median |cents off|   lower = more in tune
  % frames within 20 cents    ~the threshold where a listener stops hearing it as "out"
  % frames within 50 cents    within half a semitone of the right note at all
  vibrato retained            std-dev of pitch WITHIN each note; if tuning flattens this to zero
                              the vocal has been over-corrected and sounds robotic

That last column matters: a tuner can score perfectly on cents by destroying all expression.
Both numbers have to be read together.

Run: py -3.12 measure_tuning.py
"""
import numpy as np
import soundfile as sf
import librosa
import warnings
warnings.filterwarnings("ignore")

SR = 22050
FILES = [("ORIGINAL (raw take)", "tuning test.wav"),
         ("Knob 1 (pitch-corrected)", "tuned_natural.wav"),
         ("FINAL (Knob 1 + my voice model)", "ai_vocal_FINAL.wav")]

MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.17, 3.17])
NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJ_SET = [0, 2, 4, 5, 7, 9, 11]
MIN_SET = [0, 2, 3, 5, 7, 8, 10]


def load(p):
    y, sr = sf.read(p, always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype(np.float64)
    return librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y


def estimate_key(y):
    ch = librosa.feature.chroma_cqt(y=y, sr=SR).mean(axis=1)
    best, score = None, -1e9
    for r in range(12):
        for prof, name, scale in ((MAJOR, "major", MAJ_SET), (MINOR, "minor", MIN_SET)):
            c = np.corrcoef(np.roll(ch, -r), prof)[0, 1]
            if c > score:
                score, best = c, (r, name, scale)
    return best


def analyze(y):
    root, mode, scale = estimate_key(y)
    allowed = sorted(((root + s) % 12) for s in scale)

    f0, voiced, _ = librosa.pyin(y, fmin=65, fmax=1000, sr=SR,
                                 frame_length=2048, hop_length=256)
    m = np.isfinite(f0) & voiced
    if m.sum() < 10:
        return None
    midi = librosa.hz_to_midi(f0[m])

    # distance in cents to the nearest allowed pitch class (any octave)
    devs = []
    for v in midi:
        n = int(round(v))
        best = min((abs(v - cand) for cand in
                    [n + d for d in range(-2, 3) if (int(round(n + d)) % 12) in allowed]),
                   default=None)
        if best is not None:
            devs.append(best * 100)
    devs = np.array(devs)

    # vibrato: pitch spread WITHIN notes (segment on rounded-semitone changes)
    seg = np.round(midi).astype(int)
    bounds = np.flatnonzero(np.diff(seg)) + 1
    vib = [np.std(g) * 100 for g in np.split(midi, bounds) if len(g) >= 12]

    return dict(key=f"{NAMES[root]} {mode}", n=len(devs),
                mean=float(np.mean(devs)), median=float(np.median(devs)),
                w20=float(np.mean(devs <= 20) * 100), w50=float(np.mean(devs <= 50) * 100),
                vibrato=float(np.median(vib)) if vib else float("nan"))


rows = []
for label, path in FILES:
    r = analyze(load(path))
    if r:
        r["label"] = label
        rows.append(r)

print(f"{'file':34s} {'key':10s} {'mean':>8s} {'median':>8s} {'<20c':>7s} {'<50c':>7s} {'vibrato':>8s}")
print("-" * 90)
for r in rows:
    print(f"{r['label']:34s} {r['key']:10s} {r['mean']:7.1f}c {r['median']:7.1f}c "
          f"{r['w20']:6.1f}% {r['w50']:6.1f}% {r['vibrato']:7.1f}c")

o, k1 = rows[0], rows[1]
fin = rows[-1]
print("\nDID IT WORK?")
print("-" * 90)
print(f"  median error   {o['median']:.1f}c -> {k1['median']:.1f}c   "
      f"({'IMPROVED' if k1['median'] < o['median'] else 'WORSE'}, "
      f"{o['median']-k1['median']:+.1f} cents)")
print(f"  frames in tune {o['w20']:.1f}% -> {k1['w20']:.1f}%   (within 20 cents)")
print(f"  vibrato kept   {o['vibrato']:.1f}c -> {k1['vibrato']:.1f}c   "
      f"({'PRESERVED - still expressive' if k1['vibrato'] > 0.4*o['vibrato'] else 'FLATTENED - over-corrected'})")
print(f"\n  final output   median {fin['median']:.1f}c, {fin['w20']:.1f}% within 20 cents, "
      f"vibrato {fin['vibrato']:.1f}c")
