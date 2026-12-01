"""
beautify.py  --  Knob 2 "sound nicer" stage.

HONEST NOTE ON WHAT THIS IS:
The project's *target* Knob 2 is an AI model of the singer's OWN voice (RVC/Applio) that
beautifies a take without roboticness. Training that model needs a GPU -> Google Colab; it
can't run on this machine. THIS FILE is the runnable BASELINE that occupies the same Knob-2
slot: a tasteful DSP "sweetening" chain with one intensity knob (0..1). It makes a raw vocal
sound more polished/natural today, and the AI voice model drops into the same place once trained.

    py beautify.py "tuning test.wav" --strength 0.6

Chain (every amount scaled by --strength, so 0 = untouched, 1 = full polish):
  de-ess (tame harsh sibilance) -> EQ (cut low-mid mud, lift presence + air)
  -> gentle compression (even out level) -> subtle harmonic warmth.
Conservative on purpose: it should sound nicer and still natural, no robotic artifacts.

Requires: librosa, numpy, scipy, soundfile.
"""
import sys, argparse
from pathlib import Path
import numpy as np
import librosa, soundfile as sf
from scipy.signal import lfilter, butter, sosfilt


# ---- RBJ biquads -------------------------------------------------------------
def _biquad(x, b, a):
    return lfilter(b, a, x)

def peaking(x, sr, f0, gain_db, Q=1.0):
    A = 10 ** (gain_db / 40); w0 = 2*np.pi*f0/sr; al = np.sin(w0)/(2*Q); cw = np.cos(w0)
    b = [1+al*A, -2*cw, 1-al*A]; a = [1+al/A, -2*cw, 1-al/A]
    return _biquad(x, np.array(b)/a[0], np.array(a)/a[0])

def shelf(x, sr, f0, gain_db, high=True):
    A = 10 ** (gain_db / 40); w0 = 2*np.pi*f0/sr; cw = np.cos(w0); sw = np.sin(w0)
    al = sw/2*np.sqrt((A+1/A)*(1/1-1)+2)
    sq = 2*np.sqrt(A)*al
    if high:
        b = [A*((A+1)+(A-1)*cw+sq), -2*A*((A-1)+(A+1)*cw), A*((A+1)+(A-1)*cw-sq)]
        a = [(A+1)-(A-1)*cw+sq, 2*((A-1)-(A+1)*cw), (A+1)-(A-1)*cw-sq]
    else:
        b = [A*((A+1)-(A-1)*cw+sq), 2*A*((A-1)-(A+1)*cw), A*((A+1)-(A-1)*cw-sq)]
        a = [(A+1)+(A-1)*cw+sq, -2*((A-1)+(A+1)*cw), (A+1)+(A-1)*cw-sq]
    return _biquad(x, np.array(b)/a[0], np.array(a)/a[0])


# ---- processing blocks -------------------------------------------------------
def deess(x, sr, amount):
    """Reduce harsh sibilance: pull down the 5-9 kHz band when it gets loud."""
    sos = butter(2, [5000, 9000], btype='bandpass', fs=sr, output='sos')
    sib = sosfilt(sos, x)
    env = np.abs(sib)
    # smooth envelope
    k = int(0.005 * sr)
    env = np.convolve(env, np.ones(k)/k, mode='same')
    thr = np.percentile(env, 90) + 1e-6
    red = np.clip(1 - amount * np.maximum(0, env - thr) / thr, 1 - amount, 1.0)
    return x - sib + sib * red

def compress(x, sr, ratio, thresh_db=-22, smooth=0.03):
    # Vectorized one-pole envelope follower (scipy lfilter, C-speed) so it scales to long audio.
    # (Previous version used a per-sample Python loop that choked on multi-minute files.)
    env = np.abs(x).astype(np.float64)
    a = np.exp(-1.0 / (sr * smooth))
    es = lfilter([1 - a], [1, -a], env)
    edb = 20 * np.log10(es + 1e-9)
    over = np.maximum(0.0, edb - thresh_db)
    gain = 10 ** (-(over * (1 - 1/ratio)) / 20)
    return x * gain

def warmth(x, mix):
    """Subtle harmonic saturation, blended in (parallel)."""
    drive = 2.0
    sat = np.tanh(x * drive) / np.tanh(drive)
    return (1 - mix) * x + mix * sat


def beautify(x, sr, s):
    """s = strength 0..1."""
    y = deess(x, sr, amount=0.6 * s)
    y = peaking(y, sr, 300,  -2.5 * s, Q=1.0)   # cut low-mid mud
    y = peaking(y, sr, 4000,  2.5 * s, Q=0.8)   # lift presence/clarity
    y = shelf(y,  sr, 10000,  2.0 * s, high=True)  # add air/sheen
    y = compress(y, sr, ratio=1 + 1.5 * s)      # gentle leveling
    y = warmth(y, mix=0.18 * s)                 # subtle richness
    return y


def main():
    ap = argparse.ArgumentParser(description="Knob 2 vocal beautifier (DSP baseline).")
    ap.add_argument("vocal")
    ap.add_argument("--strength", type=float, default=0.6, help="0..1 (0 = untouched, 1 = full polish)")
    args = ap.parse_args()

    vp = Path(args.vocal)
    x, sr = librosa.load(str(vp), sr=None, mono=True)
    print(f"\nInput: {vp.name} ({len(x)/sr:.1f}s, {sr} Hz)   strength={args.strength}")

    y = beautify(x.astype(np.float64), sr, np.clip(args.strength, 0, 1))

    # match loudness to the input so it's a fair A/B, then guard against clipping
    rms_in = np.sqrt(np.mean(x**2)) + 1e-9
    rms_out = np.sqrt(np.mean(y**2)) + 1e-9
    y = y * (rms_in / rms_out)
    peak = np.max(np.abs(y)) + 1e-9
    if peak > 0.99:
        y = y / peak * 0.99

    out = vp.with_name(f"{vp.stem}_beautified_s{args.strength}.wav")
    sf.write(out, y.astype(np.float32), sr)
    print(f"Wrote: {out.name}\n")


if __name__ == "__main__":
    main()
