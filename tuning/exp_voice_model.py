"""
exp_voice_model.py -- FINAL REPORT Experiment G: validate the combined Natural-Quality metric on a
REAL AI-converted vocal (the test the report has been promising).

The open question: our combined metric (0.6*quality + 0.4*naturalness) was justified by the finding that
shimmer is statistically independent of DNSMOS (r = -0.26). But the CLEAN demonstration -- an audio file
with HIGH perceived quality yet LOW shimmer (i.e. "sounds good but sounds AI") -- required a genuine
AI-generated vocal, which did not exist until the personal voice model was trained.

This script compares, on matched loudness:
    1. the raw human take
    2. the pitch-corrected take (Knob 1)
    3. the AI voice-model output (Knob 2)   <-- the new one
across DNSMOS (quality), jitter/shimmer (naturalness), and the combined score.

Usage:
    py -3.12 exp_voice_model.py "path/to/ai_converted.wav"
"""
import sys, json
import numpy as np
import librosa
import warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, ".")
from auto_tune_dnsmos import DNSMOS

SR = 44100
dn = DNSMOS()

def jitter_shimmer(y, sr):
    f0, _, _ = librosa.pyin(y, fmin=80, fmax=1000, sr=sr)
    fv = f0[~np.isnan(f0)]
    jit = float(np.mean(np.abs(np.diff(fv))) / np.mean(fv) * 100) if len(fv) > 3 else float("nan")
    r = librosa.feature.rms(y=y.astype(np.float32))[0]
    r = r[r > 0.01 * r.max()]
    shim = float(np.mean(np.abs(np.diff(r))) / np.mean(r) * 100) if len(r) > 3 else float("nan")
    return jit, shim

def load(p):
    y, _ = librosa.load(p, sr=SR, mono=True)
    return y.astype(np.float64)

def norm_to(y, ref_rms):
    return y * (ref_rms / (np.sqrt(np.mean(y ** 2)) + 1e-9))

ai_path = sys.argv[1] if len(sys.argv) > 1 else None
if not ai_path:
    print("usage: py -3.12 exp_voice_model.py <ai_converted.wav>"); sys.exit(1)

raw = load("tuning test.wav")
ref_rms = np.sqrt(np.mean(raw ** 2))
items = [("1. raw human take", raw),
         ("2. pitch-corrected (Knob 1)", norm_to(load("tuned_natural.wav"), ref_rms)),
         ("3. AI voice model (Knob 2)", norm_to(load(ai_path), ref_rms))]

base_shim = jitter_shimmer(raw, SR)[1]
rows = []
print(f"\nnatural shimmer baseline (raw human take): {base_shim:.2f}%\n")
print(f"{'version':32s} | DNSMOS | jitter% | shimmer% | quality Q | naturalness | COMBINED")
print("-" * 104)
for name, y in items:
    mos = dn.score(y, SR)
    jit, shim = jitter_shimmer(y, SR)
    Q = (mos - 1) / 4
    Nat = min(1.0, shim / base_shim)
    comb = 0.6 * Q + 0.4 * Nat
    rows.append(dict(version=name, dnsmos=round(mos, 2), jitter=round(jit, 2),
                     shimmer=round(shim, 2), Q=round(Q, 3), naturalness=round(Nat, 3),
                     combined=round(comb, 3)))
    print(f"{name:32s} |  {mos:.2f}  |  {jit:5.2f}  |  {shim:6.2f}  |   {Q:.3f}   |    {Nat:.3f}    |  {comb:.3f}")

json.dump(rows, open("results_voice_model.json", "w"), indent=2)

ai, human = rows[2], rows[0]
print("\n--- INTERPRETATION ---")
if ai["dnsmos"] >= human["dnsmos"] and ai["shimmer"] < human["shimmer"] * 0.85:
    print("CLEAN CASE CONFIRMED: the AI vocal scores as good or better on perceived quality (DNSMOS)")
    print("while its shimmer collapses -> quality metrics alone would MISS the AI-ness, and the")
    print("combined metric catches it. This is the validation the combined metric needed.")
elif ai["shimmer"] < human["shimmer"] * 0.85:
    print("PARTIAL: shimmer dropped (AI over-smoothing detected) but DNSMOS also changed, so this is")
    print("not the textbook 'high quality + low shimmer' case. Shimmer still adds information.")
else:
    print("NOT CONFIRMED: the AI vocal retained its micro-variation (shimmer did not collapse).")
    print("Honest reading: for THIS model/output, shimmer alone does not flag AI-ness -- which is")
    print("evidence that a richer AI-ness metric (phase regularity, detector score) is needed.")
print("\nsaved results_voice_model.json")
