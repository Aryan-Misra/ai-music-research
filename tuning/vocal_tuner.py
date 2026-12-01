"""
vocal_tuner.py
A minimal, working prototype for AI-assisted vocal tuning with a
USER-CUSTOMIZABLE, music-inspired quality/degradation metric.

This is a Week-1 research prototype, NOT a production tuner. It exists to:
  1. Show the full pipeline end-to-end on a real audio file.
  2. Make the "tuning strength" a single user-controlled knob (0 = off, 1 = hard snap).
  3. Compute a weighted "Vocal Performance Score" whose weights the user sets,
     so "more natural" vs "more polished" vs "heavy autotune" are just weight presets.

Pipeline:
  load -> track pitch (f0) -> estimate key/scale -> snap f0 to nearest scale note
  (scaled by `strength`) -> pitch-shift the audio frame-by-frame -> measure metrics.

Dependencies: librosa, numpy, scipy, soundfile
"""

import numpy as np
import librosa
import soundfile as sf

# ----------------------------------------------------------------------
# 1. PITCH TRACKING
# ----------------------------------------------------------------------
def track_pitch(y, sr, fmin=80.0, fmax=1000.0):
    """Return per-frame f0 (Hz, NaN where unvoiced), voiced flag, times, hop."""
    hop = 512
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y, fmin=fmin, fmax=fmax, sr=sr, hop_length=hop
    )
    times = librosa.times_like(f0, sr=sr, hop_length=hop)
    return f0, voiced_flag, times, hop


# ----------------------------------------------------------------------
# 2. KEY / SCALE ESTIMATION  (very simple chroma-based key guess)
# ----------------------------------------------------------------------
NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
MAJOR_SCALE_STEPS = [0, 2, 4, 5, 7, 9, 11]   # semitone offsets from tonic
MINOR_SCALE_STEPS = [0, 2, 3, 5, 7, 8, 10]   # natural minor

# Krumhansl-Kessler key profiles. Correlating against these finds the TONIC, whereas the
# original argmax-of-chroma found the loudest pitch class - usually the 5th or 3rd, not the
# tonic. Experiment O measured the old method at 2/6 correct on unfamiliar singers, and it
# had no minor-scale support at all, so minor-key material was mis-snapped by construction.
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.17, 3.17])


def parse_key(key):
    """Accept 'A# minor', 'F', ('F','minor') or (5,'minor') -> (tonic:int, mode:str)."""
    if key is None:
        return None
    if isinstance(key, (tuple, list)):
        tonic, mode = key[0], (key[1] if len(key) > 1 else "major")
    else:
        parts = str(key).strip().split()
        tonic, mode = parts[0], (parts[1] if len(parts) > 1 else "major")
    if isinstance(tonic, str):
        t = tonic.strip().upper()
        t = {"DB": "C#", "EB": "D#", "GB": "F#", "AB": "G#", "BB": "A#", "B#": "C"}.get(t, t)
        if t not in NOTE_NAMES:
            raise ValueError(f"unknown key {key!r} - use e.g. 'A# minor' or 'F major'")
        tonic = NOTE_NAMES.index(t)
    mode = "minor" if str(mode).lower().startswith("min") else "major"
    return int(tonic) % 12, mode


def estimate_key(y, sr):
    """Estimate (tonic, mode) by correlating the chroma profile against KK templates."""
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
    best, out = -np.inf, (0, "major")
    for r in range(12):
        rolled = np.roll(chroma, -r)
        for prof, mode in ((KK_MAJOR, "major"), (KK_MINOR, "minor")):
            c = np.corrcoef(rolled, prof)[0, 1]
            if np.isfinite(c) and c > best:
                best, out = c, (r, mode)
    return out


def scale_midi_set(tonic, mode="major"):
    """All MIDI note numbers belonging to the given key."""
    steps = MINOR_SCALE_STEPS if str(mode).lower().startswith("min") else MAJOR_SCALE_STEPS
    pcs = {(tonic + s) % 12 for s in steps}
    return sorted(m for m in range(128) if (m % 12) in pcs)


# ----------------------------------------------------------------------
# 3. TUNING  (snap each f0 toward the nearest in-scale note, scaled by strength)
# ----------------------------------------------------------------------
def hz_to_midi(f):
    return 69 + 12 * np.log2(f / 440.0)

def midi_to_hz(m):
    return 440.0 * (2.0 ** ((m - 69) / 12.0))

def tune_pitch_track(f0, tonic, strength, mode="major"):
    """
    Return target f0 track. `strength` in [0,1]:
      0   -> unchanged (target == original)
      1   -> full snap to nearest in-scale semitone
      0.5 -> move halfway toward the nearest in-scale note
    """
    allowed = np.array(scale_midi_set(tonic, mode))
    target = np.copy(f0)
    for i, f in enumerate(f0):
        if np.isnan(f) or f <= 0:
            continue
        midi = hz_to_midi(f)
        nearest = allowed[np.argmin(np.abs(allowed - midi))]
        corrected = midi + strength * (nearest - midi)
        target[i] = midi_to_hz(corrected)
    return target


# ----------------------------------------------------------------------
# 4. APPLY CORRECTION TO AUDIO  (frame-wise pitch shift by the f0 ratio)
# ----------------------------------------------------------------------
def apply_correction_world(y, sr, f0_orig, f0_target, hop):
    """
    WORLD-vocoder resynthesis (the fix identified by Experiment P).

    The overlap-add method below pitch-shifts windows independently and sums them without
    phase alignment, so the output is a smear of differently-shifted copies: it realized only
    14% of the requested correction (target 8.0 cents -> output 35.4 cents) and the phase
    incoherence was itself the 9.4 dB HNR loss measured in Experiment L.

    WORLD instead decomposes the signal into f0 + spectral envelope + aperiodicity, lets us
    replace the f0 contour outright, and Resynthesizes. The envelope (timbre) is preserved
    while the pitch is exactly what we ask for, so there is no realization gap.
    """
    import pyworld

    yd = np.ascontiguousarray(y, dtype=np.float64)
    frame_ms = 1000.0 * hop / sr                      # match the analysis hop we already used
    _f0, t = pyworld.dio(yd, sr, frame_period=frame_ms)
    f0w = pyworld.stonemask(yd, _f0, t, sr)
    sp = pyworld.cheaptrick(yd, f0w, t, sr)
    ap = pyworld.d4c(yd, f0w, t, sr)

    # map our (possibly different-length) correction onto WORLD's frame grid by ratio,
    # so the correction is applied even if the two analyzes disagree on frame count
    ratio = np.ones(len(f0w))
    n = min(len(f0_orig), len(f0_target))
    src_idx = np.clip((np.arange(len(f0w)) * n / max(len(f0w), 1)).astype(int), 0, max(n - 1, 0))
    for i, j in enumerate(src_idx):
        o, tg = f0_orig[j], f0_target[j]
        if np.isfinite(o) and np.isfinite(tg) and o > 0 and tg > 0:
            ratio[i] = tg / o
    f0_new = f0w * ratio
    f0_new[f0w <= 0] = 0.0                            # keep unvoiced frames unvoiced

    out = pyworld.synthesize(np.ascontiguousarray(f0_new), sp, ap, sr, frame_period=frame_ms)
    if len(out) < len(y):
        out = np.pad(out, (0, len(y) - len(out)))
    out = out[:len(y)]
    peak = np.max(np.abs(out)) + 1e-9
    return out / peak * (np.max(np.abs(y)) + 1e-12)


def apply_correction(y, sr, f0_orig, f0_target, hop):
    """
    ORIGINAL overlap-add resynthesis. Retained so Experiment P remains reproducible.
    Measured to discard 86% of the requested correction - use apply_correction_world().
    """
    out = np.zeros_like(y)
    win = hop * 2
    for i in range(len(f0_orig)):
        if np.isnan(f0_orig[i]) or np.isnan(f0_target[i]) or f0_orig[i] <= 0:
            start = i * hop
            end = min(start + hop, len(y))
            out[start:end] += y[start:end]
            continue
        n_steps = 12 * np.log2(f0_target[i] / f0_orig[i])
        start = i * hop
        end = min(start + win, len(y))
        block = y[start:end]
        if len(block) < 64:
            out[start:min(start + hop, len(y))] += y[start:min(start + hop, len(y))]
            continue
        shifted = librosa.effects.pitch_shift(y=block, sr=sr, n_steps=n_steps)
        seg = min(hop, len(shifted), len(out) - start)
        out[start:start + seg] += shifted[:seg]
    # normalize to avoid clipping
    peak = np.max(np.abs(out)) + 1e-9
    return out / peak * np.max(np.abs(y))


# ----------------------------------------------------------------------
# 5. METRICS  (each normalized to 0..1, higher = better)
# ----------------------------------------------------------------------
def cents_off(f0, tonic, mode="major"):
    """Mean absolute deviation (in cents) from nearest in-scale note."""
    allowed = np.array(scale_midi_set(tonic, mode))
    devs = []
    for f in f0:
        if np.isnan(f) or f <= 0:
            continue
        midi = hz_to_midi(f)
        nearest = allowed[np.argmin(np.abs(allowed - midi))]
        devs.append(abs((midi - nearest) * 100.0))
    return float(np.mean(devs)) if devs else 0.0

def metric_pitch_accuracy(f0_after, tonic, mode="major"):
    """1.0 = perfectly on a scale note; decays with cents error."""
    c = cents_off(f0_after, tonic, mode)
    return float(np.exp(-c / 50.0))   # 50 cents error -> ~0.37

def metric_naturalness(f0_before, f0_after):
    """
    Penalize how violently pitch was moved. Big shifts = less natural.
    1.0 = untouched; lower = more aggressive correction.
    """
    diffs = []
    for a, b in zip(f0_before, f0_after):
        if np.isnan(a) or np.isnan(b) or a <= 0 or b <= 0:
            continue
        diffs.append(abs(12 * np.log2(b / a)))   # semitone movement
    if not diffs:
        return 1.0
    mean_shift = np.mean(diffs)
    return float(np.exp(-mean_shift / 0.5))      # 0.5 semitone avg -> ~0.37

def metric_smoothness(f0_after):
    """
    Penalize frame-to-frame jitter in the corrected pitch (warble/artifacts).
    1.0 = smooth contour.
    """
    vals = f0_after[~np.isnan(f0_after)]
    if len(vals) < 3:
        return 1.0
    midi = hz_to_midi(vals)
    jitter = np.mean(np.abs(np.diff(midi)))
    return float(np.exp(-jitter / 0.5))

def metric_tone_preservation(y_before, y_after, sr):
    """
    Spectral-centroid similarity as a cheap timbre/identity proxy.
    1.0 = same brightness/timbre as original.
    """
    cb = librosa.feature.spectral_centroid(y=y_before, sr=sr).mean()
    ca = librosa.feature.spectral_centroid(y=y_after, sr=sr).mean()
    return float(np.exp(-abs(cb - ca) / (cb + 1e-9)))


# ----------------------------------------------------------------------
# 6. WEIGHTED, USER-CUSTOMIZABLE SCORE
# ----------------------------------------------------------------------
# These presets are the "more/less tuning" knob the professor asked for.
PRESETS = {
    "natural":      {"pitch": 0.25, "naturalness": 0.35, "smoothness": 0.15, "tone": 0.25},
    "polished_pop": {"pitch": 0.40, "naturalness": 0.20, "smoothness": 0.25, "tone": 0.15},
    "heavy_auto":   {"pitch": 0.55, "naturalness": 0.05, "smoothness": 0.30, "tone": 0.10},
}

def performance_score(metrics, weights):
    """metrics and weights are dicts with keys pitch/naturalness/smoothness/tone."""
    total_w = sum(weights.values())
    return sum(metrics[k] * weights[k] for k in weights) / total_w


# ----------------------------------------------------------------------
# 7. DRIVER
# ----------------------------------------------------------------------
def run(infile, outfile, strength=0.8, preset="natural", key=None, resynth="world"):
    y, sr = librosa.load(infile, sr=None, mono=True)
    # key=None -> auto-detect (unreliable: 2/6 on unfamiliar singers, Experiment O).
    # Pass key="A# minor" to specify it manually, as Melodyne/Auto-Tune do.
    parsed = parse_key(key)
    tonic, mode = parsed if parsed else estimate_key(y, sr)
    key_source = "user-specified" if parsed else "auto-detected"
    f0, voiced, times, hop = track_pitch(y, sr)

    f0_target = tune_pitch_track(f0, tonic, strength, mode)
    # resynth="world" (default) actually realizes the target pitch; "overlap" is the
    # original method retained for reproducing Experiment P.
    if resynth == "world":
        y_tuned = apply_correction_world(y, sr, f0, f0_target, hop)
    else:
        y_tuned = apply_correction(y, sr, f0, f0_target, hop)
    sf.write(outfile, y_tuned, sr)

    f0_after, _, _, _ = track_pitch(y_tuned, sr)

    metrics = {
        "pitch":       metric_pitch_accuracy(f0_after, tonic, mode),
        "naturalness": metric_naturalness(f0, f0_after),
        "smoothness":  metric_smoothness(f0_after),
        "tone":        metric_tone_preservation(y, y_tuned, sr),
    }
    weights = PRESETS[preset]
    score = performance_score(metrics, weights)

    print(f"  key                    : {NOTE_NAMES[tonic]} {mode}  ({key_source})")
    print(f"  tuning strength        : {strength}")
    print(f"  preset                 : {preset}  weights={weights}")
    print(f"  cents-off BEFORE       : {cents_off(f0, tonic, mode):6.1f} cents")
    print(f"  cents-off AFTER        : {cents_off(f0_after, tonic, mode):6.1f} cents")
    print(f"  metric pitch_accuracy  : {metrics['pitch']:.3f}")
    print(f"  metric naturalness     : {metrics['naturalness']:.3f}")
    print(f"  metric smoothness      : {metrics['smoothness']:.3f}")
    print(f"  metric tone_preserve   : {metrics['tone']:.3f}")
    print(f"  >> WEIGHTED SCORE      : {score:.3f}")
    return metrics, score


if __name__ == "__main__":
    import sys
    infile = sys.argv[1] if len(sys.argv) > 1 else "test_vocal.wav"
    run(infile, "tuned_natural.wav", strength=0.8, preset="natural")
    print()
    run(infile, "tuned_heavy.wav", strength=1.0, preset="heavy_auto")
