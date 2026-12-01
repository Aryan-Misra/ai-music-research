"""
protect_and_analyze.py
----------------------
Run HarmonyDagger on an audio file at several noise levels, then measure how
much noise it added (overall + per frequency band), and export a "noise-only"
file so you can hear just the injected noise.

HOW TO RUN (Windows):
    py protect_and_analyze.py "your song.wav"

If you don't pass a file, it defaults to "tuning test.wav".

What you get, next to your input file:
    <name>_n001.wav   protected, noise-scale 0.01 (quietest)
    <name>_n003.wav   protected, noise-scale 0.03
    <name>_n010.wav   protected, noise-scale 0.10 (most noise)
    <name>_noiseonly_n001.wav   just the added noise at 0.01 (listen to this)

Requires: harmonydagger, soundfile, numpy  (you already have these).
"""

import sys
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf

# The noise levels we sweep. (label, value) -- add/remove freely.
SCALES = [("0.01", 0.01), ("0.03", 0.03), ("0.10", 0.10)]

# Frequency bands for the per-band analysis (low, high, friendly name).
BANDS = [
    (20, 250, "low (body/rumble)"),
    (250, 2000, "mids (vowels/core)"),
    (2000, 6000, "presence (clarity)"),
    (6000, 20000, "air (hiss zone)"),
]


def to_mono(x):
    """Average stereo down to one channel so we can compare sample-for-sample."""
    return x.mean(axis=1) if x.ndim == 2 else x


def band_rms(x, sr, lo, hi):
    """RMS energy of signal x within the frequency band [lo, hi) Hz."""
    spectrum = np.fft.rfft(x)
    freqs = np.fft.rfftfreq(len(x), 1 / sr)
    mask = (freqs >= lo) & (freqs < hi)
    # Parseval: energy in the band, normalized back to a per-sample RMS.
    return np.sqrt(np.sum(np.abs(spectrum[mask]) ** 2)) / len(x)


def run_harmonydagger(in_path, out_path, scale):
    """
    Call HarmonyDagger as a subprocess. NOTE: harmonydagger 0.4.0 prints a bogus
    'Processing failed: <number>' (it mistakes the processing time for an error),
    so we IGNORE the exit code and just check the output file actually appeared.
    """
    subprocess.run(
        [sys.executable, "-m", "harmonydagger", str(in_path), str(out_path),
         "--noise-scale", str(scale), "--adaptive-scaling"],
        capture_output=True, text=True,
    )
    return Path(out_path).exists()


def main():
    in_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("tuning test.wav")
    if not in_path.exists():
        print(f"ERROR: can't find '{in_path}'. Put the file next to this script "
              f"or pass its full path.")
        sys.exit(1)

    stem = in_path.stem  # filename without extension

    # Load the original once.
    original, sr = sf.read(in_path)
    om = to_mono(original)
    sig_rms = np.sqrt(np.mean(om ** 2))

    print(f"\nInput: {in_path.name}  ({sr} Hz, "
          f"{'stereo' if original.ndim == 2 else 'mono'}, "
          f"{len(om)/sr:.1f}s)\n")

    # 1) Generate a protected file at each noise scale.
    results = []  # (label, scale, protected_mono)
    for label, scale in SCALES:
        out = in_path.with_name(f"{stem}_n{label.replace('.', '').ljust(3,'0')}.wav")
        ok = run_harmonydagger(in_path, out, scale)
        if not ok:
            print(f"  [skip] scale {label}: HarmonyDagger did not produce {out.name}")
            continue
        p, _ = sf.read(out)
        results.append((label, scale, to_mono(p), out))
        print(f"  [ok]  scale {label}  ->  {out.name}")

    if not results:
        print("\nNothing was produced. Is harmonydagger installed? "
              "(py -m pip install harmonydagger)")
        sys.exit(1)

    # 2) Overall SNR per scale.
    print("\n=== Overall SNR (higher = quieter / more buried) ===")
    print(f"signal RMS: {sig_rms:.5f}")
    for label, scale, pm, _ in results:
        n = min(len(om), len(pm))
        noise = pm[:n] - om[:n]
        noise_rms = np.sqrt(np.mean(noise ** 2))
        snr = 20 * np.log10(sig_rms / (noise_rms + 1e-12))
        print(f"  scale {label}:  noise RMS {noise_rms:.5f}   SNR {snr:6.2f} dB")

    # 3) Per-band SNR per scale.
    print("\n=== Per-band SNR (dB) - where the noise sits vs your voice ===")
    header = "band".ljust(22) + "  " + "  ".join(lbl.rjust(7) for lbl, _, _, _ in results)
    print(header)
    print("-" * len(header))
    for lo, hi, name in BANDS:
        sigb = band_rms(om, sr, lo, hi)
        row = name.ljust(22)
        for label, scale, pm, _ in results:
            n = min(len(om), len(pm))
            nb = band_rms(pm[:n] - om[:n], sr, lo, hi)
            snr = 20 * np.log10((sigb + 1e-12) / (nb + 1e-12))
            row += "  " + f"{snr:7.1f}"
        print(row)

    # 4) Export the "noise-only" file at the quietest scale, so you can hear it.
    label, scale, pm, _ = results[0]
    n = min(len(om), len(pm))
    noise_only = pm[:n] - om[:n]
    noise_path = in_path.with_name(f"{stem}_noiseonly_n{label.replace('.', '').ljust(3,'0')}.wav")
    sf.write(noise_path, noise_only, sr)
    print(f"\nWrote noise-only file (scale {label}): {noise_path.name}")
    print("Listen to it - it's JUST the injected noise. Quiet rumble is the thing to check.\n")


if __name__ == "__main__":
    main()
