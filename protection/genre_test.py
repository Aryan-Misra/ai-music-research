"""
genre_test.py -- run the HarmonyDagger noise metric (SNR in dB) across DIFFERENT genres/material,
to check the protection's quality cost generalizes (the meeting ask). Uses librosa's small built-in
example clips (classical, jazz, speech) plus my own files — no big dataset download needed.
"""
import os, sys, subprocess
import numpy as np
import librosa

sr = 44100
SCALE = "0.03"

# librosa example clips that span different material, + my own files
items = []
for label, key in [("Classical (Brahms, orchestral)", "brahms"),
                   ("Jazz (solo trumpet)", "trumpet"),
                   ("Speech (LibriVox)", "libri1")]:
    try:
        items.append((label, librosa.example(key)))
    except Exception as e:
        print(f"(couldn't fetch {key}: {e})")
items.append(("My solo vocal", "tuning test.wav"))
items.append(("My full song (mastered)", "girl i official song mastered.wav"))

print(f"HarmonyDagger noise metric (SNR, dB) across material  —  noise-scale {SCALE}")
print("higher SNR = protection noise more hidden\n")
print("  material                          | SNR (dB)")
print("  " + "-" * 44)
for label, path in items:
    out = "__tmp_protected.wav"
    subprocess.run([sys.executable, "-m", "harmonydagger", path, out,
                    "--noise-scale", SCALE, "--adaptive-scaling"],
                   capture_output=True, text=True)
    if not os.path.exists(out):
        print(f"  {label:32s} | (failed)")
        continue
    o, _ = librosa.load(path, sr=sr, mono=True)
    p, _ = librosa.load(out, sr=sr, mono=True)
    n = min(len(o), len(p))
    d = p[:n] - o[:n]
    sig = np.sqrt(np.mean(o[:n] ** 2)) + 1e-12
    noi = np.sqrt(np.mean(d ** 2)) + 1e-12
    print(f"  {label:32s} |  {20*np.log10(sig/noi):5.1f}")
    os.remove(out)
