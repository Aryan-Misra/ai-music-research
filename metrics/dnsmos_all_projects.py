"""
dnsmos_all_projects.py -- use the DNSMOS quality metric across ALL three projects (the meeting ask:
"we can use this metric across all the projects ... use it as an additional feature").

DNSMOS answers one question for any audio: "how good does this sound to a human?" (MOS ~1-5). So it works
as a shared quality feature for tuning, beat alignment, AND protection. This runs it on a representative
output from each project and tabulates the score.
"""
import os
import numpy as np
import librosa
import warnings
warnings.filterwarnings("ignore")
from auto_tune_dnsmos import DNSMOS

dn = DNSMOS()
sr = 44100

# (label, file) — robust to missing files
candidates = [
    ("TUNING — raw vocal (reference)",        "tuning test.wav"),
    ("TUNING — pitch-corrected (Knob 1)",     "tuned_natural.wav"),
    ("TUNING — beautified (Knob 2)",          "tuning test_beautified_s0.7.wav"),
    ("BEAT ALIGN — aligned vocal",            "tuning test_aligned_a1.0.wav"),
    ("PROTECTION — protected, scale 0.01",    "tuning test_n001.wav"),
    ("PROTECTION — protected, scale 0.10",    "tuning test_n010.wav"),
]

print("DNSMOS (perceived quality, ~1-5; higher = sounds better) across all three projects\n")
print("  output                                   | DNSMOS")
print("  " + "-" * 52)
for label, f in candidates:
    if not os.path.exists(f):
        print(f"  {label:40s} | (file not found, skipped)")
        continue
    y, _ = librosa.load(f, sr=sr, mono=True)
    print(f"  {label:40s} |  {dn.score(y, sr):.3f}")

print("\nTakeaway: one metric (DNSMOS) gives a human-quality score for every project's output, so it can")
print("be a shared 'sounds-good-to-a-human' feature for tuning, alignment, and protection alike.")
