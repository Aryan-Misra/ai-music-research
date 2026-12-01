"""
mix_preview.py -- overlay a vocal on an instrumental so you can hear alignment in context.

    py mix_preview.py "Starlight-Lover--Michael-Jackson-type-beat.mp3" "tuning test.wav" -o mix_original.wav
    py mix_preview.py "Starlight-Lover--Michael-Jackson-type-beat.mp3" "tuning test_aligned_a0.8.wav" -o mix_aligned_a0.8.wav

Places the vocal at the start of the instrumental, sums them with simple gains, and
normalizes so it doesn't clip. Output length = the instrumental's length.
"""
import sys
import argparse
from pathlib import Path

import numpy as np
import librosa
import soundfile as sf


def to_stereo(x):
    if x.ndim == 1:
        return np.stack([x, x], axis=1)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("instrumental")
    ap.add_argument("vocal")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--vocal-start", type=float, default=0.0,
                    help="seconds into the instrumental where the vocal should come in (e.g. the drop)")
    ap.add_argument("--instr-gain", type=float, default=0.70)
    ap.add_argument("--vocal-gain", type=float, default=1.0)
    args = ap.parse_args()

    # Load instrumental at its native sample rate, keep stereo.
    instr, sr = librosa.load(args.instrumental, sr=None, mono=False)
    instr = to_stereo(instr.T if instr.ndim == 2 else instr)  # librosa returns (ch, n); make (n, ch)

    # Load vocal at the SAME sample rate.
    vocal, _ = librosa.load(args.vocal, sr=sr, mono=True)
    vocal = to_stereo(vocal)

    n = instr.shape[0]
    bed = instr * args.instr_gain
    # Add the vocal starting at --vocal-start seconds; pad/trim to the instrumental length.
    v = np.zeros((n, 2), dtype=np.float32)
    start = int(round(args.vocal_start * sr))
    m = min(n - start, vocal.shape[0])
    if m > 0:
        v[start:start + m] = vocal[:m] * args.vocal_gain
    mix = bed + v

    # Normalize peak to avoid clipping.
    peak = float(np.max(np.abs(mix))) or 1.0
    mix = mix / peak * 0.97

    sf.write(args.out, mix, sr)
    print(f"Wrote {args.out}  ({sr} Hz, {n/sr:.1f}s)")


if __name__ == "__main__":
    main()
