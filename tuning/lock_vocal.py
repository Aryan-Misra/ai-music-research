"""
lock_vocal.py -- pin two words to two known beat times and stretch the gap to match.

You give the song times for the first word ("girl") and the second word ("I").
The script finds those two words in the take by energy (girl = first sound;
I = first sound after the silence gap), maps them onto your two timestamps,
time-stretches the girl->I span to fit, plays the rest at natural speed, and
mixes the result over the beat.

    py lock_vocal.py "tuning test.wav" "Starlight-Lover--Michael-Jackson-type-beat.mp3" --girl 17.1 --i 17.9

Output: <name>_LOCKED.wav  (vocal placed + stretched, mixed on the beat)
"""
import sys, argparse
from pathlib import Path
import numpy as np
import librosa, soundfile as sf
import warnings
warnings.filterwarnings("ignore", message=r"n_fft=.* is too large")


def energy(y, sr, win=0.02):
    hop = int(win * sr)
    e = np.array([np.sqrt(np.mean(y[i:i + hop] ** 2)) for i in range(0, len(y) - hop, hop)])
    return e, hop


def find_girl_and_i(vocal, sr):
    """girl = first sound; I = first sound after the first real silence gap."""
    e, hop = energy(vocal, sr)
    t = np.arange(len(e)) * hop / sr
    mx = e.max()
    on = e > 0.15 * mx
    girl = t[np.argmax(on)]                      # first frame above threshold
    # find first silence gap (>=0.15s quiet) after girl, then the next sound = I
    quiet = e < 0.08 * mx
    i_word = None
    g_idx = np.argmax(on)
    run = 0
    for k in range(g_idx + 3, len(e)):
        if quiet[k]:
            run += 1
        else:
            if run >= int(0.15 / (hop / sr)):    # gap long enough -> next sound is "I"
                i_word = t[k]
                break
            run = 0
    if i_word is None:
        i_word = girl + 2.0
    return float(girl), float(i_word)


def stretch(seg, new_len):
    if len(seg) < 2:
        return np.zeros(new_len, dtype=np.float32)
    try:
        w = librosa.effects.time_stretch(seg, rate=len(seg) / max(1, new_len))
    except Exception:
        w = seg
    return np.pad(w, (0, new_len - len(w))) if len(w) < new_len else w[:new_len]


def to_stereo(x):
    return np.stack([x, x], axis=1) if x.ndim == 1 else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vocal"); ap.add_argument("instrumental")
    ap.add_argument("--girl", type=float, required=True, help="song time (s) where 'girl' starts")
    ap.add_argument("--i", type=float, required=True, help="song time (s) where 'I' hits")
    ap.add_argument("--girl-take", type=float, default=None, help="time (s) of 'girl' inside the take (override)")
    ap.add_argument("--i-take", type=float, default=None, help="time (s) of 'I' inside the take (override)")
    args = ap.parse_args()

    vpath = Path(args.vocal); sr = 44100
    vocal, _ = librosa.load(str(vpath), sr=sr, mono=True)
    instr, _ = librosa.load(args.instrumental, sr=sr, mono=False)
    instr = to_stereo(instr.T if instr.ndim == 2 else instr)

    girl_v, i_v = find_girl_and_i(vocal, sr)
    if args.girl_take is not None: girl_v = args.girl_take
    if args.i_take is not None: i_v = args.i_take
    print(f"In the take: 'girl' at {girl_v:.2f}s, 'I' at {i_v:.2f}s (gap {i_v-girl_v:.2f}s)")
    print(f"Target on beat: 'girl' {args.girl:.2f}s, 'I' {args.i:.2f}s (gap {args.i-args.girl:.2f}s)")

    s = (args.i - args.girl) / (i_v - girl_v)     # compression for the girl->I span
    print(f"Stretching girl->I span by {s:.2f}x ({'compress' if s<1 else 'expand'})")

    # Part A = take[0 : i_v]  mapped so girl_v->args.girl and i_v->args.i  (linear, rate s)
    # Part B = take[i_v : end] at natural speed, starting at args.i
    A = vocal[:int(i_v * sr)]
    B = vocal[int(i_v * sr):]
    A_start = args.girl - girl_v * s              # where the take's t=0 lands
    A_newlen = int(i_v * s * sr)
    A_w = stretch(A, A_newlen)

    n = instr.shape[0]
    stem = np.zeros((n, 2), dtype=np.float32)
    def place(mono, start_s):
        st = int(round(start_s * sr)); m = min(n - st, len(mono))
        if m > 0: stem[st:st + m] += to_stereo(mono[:m])
    place(A_w, A_start)
    place(B, args.i)

    mix = instr * 0.70 + stem
    mix = mix / (float(np.max(np.abs(mix))) or 1.0) * 0.97
    out = vpath.with_name(f"{vpath.stem}_LOCKED.wav")
    sf.write(out, mix, sr)
    print(f"'girl' lands at {args.girl:.2f}s, 'I' lands at {args.i:.2f}s")
    print(f"Wrote: {out.name}")


if __name__ == "__main__":
    main()
