"""
exp_recompose.py -- Experiment R: re-testing Experiment M now that the resynthesis is fixed.

WHY THIS IS NECESSARY, NOT OPTIONAL.
Experiment M concluded "the two knobs cannot be composed as independent serial stages - in-tune or
clean, never both". That conclusion was measured with the OLD overlap-add resynthesis, which
Experiment P showed discards 86% of the pitch correction and Experiment Q showed was the sole cause
of both the pitch failure and the HNR damage.

So M's premise is now known to be broken. Its conclusion must be re-tested rather than left standing:
if Knob 1 now actually delivers its correction, the voice model may well preserve it.

Conditions (6 vocals, ground-truth keys, strength 0.8):
  1. original
  2. Knob 1 (WORLD) only
  3. Knob 1 (WORLD) -> Knob 2      <- the re-test of M
  4. Knob 2 -> Knob 1 (WORLD)      <- reversed order, also re-tested

Run: py -3.12 exp_recompose.py
"""
import os, sys, json, io, contextlib, subprocess
import numpy as np
import soundfile as sf
import librosa
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

SR = 22050
WORK = "recompose"
PV = "datasets/MIR-1K/MIR-1K/PitchLabel"
APPLIO = os.environ.get("APPLIO_PATH", "../Applio")   # set APPLIO_PATH to your Applio install
PTH = f"{APPLIO}/logs/myvoice/myvoice_120e_13920s.pth"
IDX = f"{APPLIO}/logs/myvoice/myvoice.index"
os.makedirs(WORK, exist_ok=True)

sys.argv = ["x"]
import vocal_tuner as VT
NAMES = VT.NOTE_NAMES
CLIPS = ["heycat_2_01", "jmzen_2_04", "Ani_3_03", "amy_15_02", "bobon_3_03", "bug_5_02"]


def load(p, sr=SR):
    y, s = sf.read(p, always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    return librosa.resample(y.astype(np.float64), orig_sr=s, target_sr=sr) if s != sr else y.astype(np.float64)


def true_key(pv):
    v = np.loadtxt(pv); h = np.zeros(12)
    for st in v[v > 0]:
        h[int(round(st)) % 12] += 1
    h /= h.sum(); best, out = -np.inf, None
    for r in range(12):
        for prof, m in ((VT.KK_MAJOR, "major"), (VT.KK_MINOR, "minor")):
            c = np.corrcoef(np.roll(h, -r), prof)[0, 1]
            if np.isfinite(c) and c > best:
                best, out = c, (r, m)
    return out


def rvc(inp, outp):
    cmd = [f"{APPLIO}/env/python.exe", f"{APPLIO}/core.py", "infer",
           "--input-path", os.path.abspath(inp), "--output-path", os.path.abspath(outp),
           "--pth-path", PTH, "--index-path", IDX, "--f0-method", "rmvpe",
           "--index-rate", "0.75", "--protect", "0.33",
           "--embedder-model", "contentvec", "--export-format", "WAV"]
    subprocess.run(cmd, capture_output=True, text=True, cwd=APPLIO)
    return os.path.exists(outp)


def measure(y, tonic, mode):
    allowed = np.array(VT.scale_midi_set(tonic, mode))
    f0, v, _ = librosa.pyin(y, fmin=65, fmax=1000, sr=SR, frame_length=2048, hop_length=256)
    m = np.isfinite(f0) & v
    if m.sum() < 20:
        return None
    midi = librosa.hz_to_midi(f0[m])
    devs = np.abs(midi[:, None] - allowed[None, :]).min(axis=1) * 100
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    fr = librosa.fft_frequencies(sr=SR, n_fft=2048)
    f0b, vb, _ = librosa.pyin(y, fmin=65, fmax=1000, sr=SR, frame_length=2048, hop_length=512)
    hn = []
    for i, (f, vv) in enumerate(zip(f0b, vb)):
        if not vv or not np.isfinite(f) or i >= S.shape[1]:
            continue
        sp = S[:, i]; P = []; N = []
        for k in range(1, 21):
            fh = k * f
            if fh > SR / 2 - 200: break
            pk = np.argmin(np.abs(fr - fh)); P.append(sp[max(0, pk - 2):pk + 3].max() ** 2)
            fv = fh + f / 2
            if fv > SR / 2 - 200: break
            vi = np.argmin(np.abs(fr - fv)); N.append(np.median(sp[max(0, vi - 2):vi + 3] ** 2))
        if len(P) >= 5:
            hn.append(10 * np.log10(sum(P) / (sum(N) + 1e-20)))
    return dict(cents=float(np.median(devs)), in_tune=float(np.mean(devs <= 20) * 100),
                hnr=float(np.mean(hn)) if hn else float("nan"))


CONDS = ["original", "knob1_world", "k1_then_k2", "k2_then_k1"]
res = {c: [] for c in CONDS}

print(f"{'clip':14s} | {'orig':>7s} {'K1(W)':>7s} {'K1->K2':>8s} {'K2->K1':>8s}  (cents)")
print("-" * 60)
for clip in CLIPS:
    src = f"multi_tune/{clip}_orig.wav"
    pv = os.path.join(PV, clip + ".pv")
    if not (os.path.exists(src) and os.path.exists(pv)):
        continue
    t, mode = true_key(pv)
    key = (NAMES[t], mode)

    k1 = f"{WORK}/{clip}_k1world.wav"
    with contextlib.redirect_stdout(io.StringIO()):
        VT.run(src, k1, strength=0.8, preset="natural", key=key, resynth="world")

    k1k2 = f"{WORK}/{clip}_k1_then_k2.wav"
    if not rvc(k1, k1k2):
        print(f"  {clip}: RVC failed"); continue

    k2 = f"{WORK}/{clip}_k2only.wav"
    if not rvc(src, k2):
        print(f"  {clip}: RVC failed"); continue
    k2k1 = f"{WORK}/{clip}_k2_then_k1.wav"
    with contextlib.redirect_stdout(io.StringIO()):
        VT.run(k2, k2k1, strength=0.8, preset="natural", key=key, resynth="world")

    vals = {}
    for c, path in [("original", src), ("knob1_world", k1),
                    ("k1_then_k2", k1k2), ("k2_then_k1", k2k1)]:
        m = measure(load(path), t, mode)
        if m is None:
            vals = None; break
        vals[c] = m
    if not vals:
        continue
    for c in CONDS:
        res[c].append(vals[c])
    print(f"{clip:14s} | {vals['original']['cents']:6.1f}c {vals['knob1_world']['cents']:6.1f}c "
          f"{vals['k1_then_k2']['cents']:7.1f}c {vals['k2_then_k1']['cents']:7.1f}c")

n = len(res["original"])
if n < 3:
    sys.exit("too few clips")

lbl = {"original": "original (untuned)", "knob1_world": "Knob 1 (WORLD) only",
       "k1_then_k2": "Knob 1 -> Knob 2  (M's failing case)", "k2_then_k1": "Knob 2 -> Knob 1  (reversed)"}
print(f"\n================ EXPERIMENT R: RE-TESTING COMPOSITION ({n} vocals) ================")
print(f"{'pipeline':40s} {'cents':>14s} {'in tune':>10s} {'HNR':>12s}")
print("-" * 80)
agg = {}
for c in CONDS:
    ce = np.array([r["cents"] for r in res[c]]); it = np.array([r["in_tune"] for r in res[c]])
    hr = np.array([r["hnr"] for r in res[c]])
    agg[c] = dict(cents=ce, hnr=hr, in_tune=it)
    print(f"{lbl[c]:40s} {ce.mean():7.1f} ± {ce.std(ddof=1):4.1f}c {it.mean():9.1f}% {hr.mean():8.1f} dB")

print("\nPaired t-tests:")
tests = {}
def pt(a, b, la, lb, field):
    t_, p = stats.ttest_rel(agg[a][field], agg[b][field])
    d = agg[a][field].mean() - agg[b][field].mean()
    print(f"  {la:34s} vs {lb:22s} {d:+7.1f}  p = {p:.5f}  {'SIGNIFICANT' if p < 0.05 else 'ns'}")
    tests[f"{a}_vs_{b}_{field}"] = dict(diff=round(float(d), 1), p=round(float(p), 5))
    return p, d

p_chain, d_chain = pt("k1_then_k2", "original", "Knob1->Knob2", "untuned", "cents")
pt("k1_then_k2", "knob1_world", "Knob1->Knob2", "Knob 1 alone", "cents")
pt("k2_then_k1", "original", "Knob2->Knob1", "untuned", "cents")
print()
pt("k1_then_k2", "original", "Knob1->Knob2", "untuned", "hnr")

lost = agg["k1_then_k2"]["cents"].mean() - agg["knob1_world"]["cents"].mean()
print(f"\nTuning retained through Knob 2: Knob 1 alone {agg['knob1_world']['cents'].mean():.1f}c "
      f"-> after Knob 2 {agg['k1_then_k2']['cents'].mean():.1f}c  (drift {lost:+.1f}c)")

if p_chain < 0.05 and d_chain < 0:
    verdict = (f"OVERTURNED. With the resynthesis fixed, the chain Knob1->Knob2 DOES preserve tuning "
               f"({agg['k1_then_k2']['cents'].mean():.1f}c vs {agg['original']['cents'].mean():.1f}c untuned, "
               f"p = {p_chain:.5f}) while holding HNR at {agg['k1_then_k2']['hnr'].mean():.1f} dB. "
               f"Experiment M's conclusion was an artifact of the broken resynthesis.")
else:
    verdict = (f"UPHELD. Even with the resynthesis fixed, Knob 2 still erases the correction "
               f"({agg['knob1_world']['cents'].mean():.1f}c -> {agg['k1_then_k2']['cents'].mean():.1f}c, "
               f"p = {p_chain:.5f} vs untuned). M's conclusion stands on its own merits.")
print(f"\nVERDICT: {verdict}")

json.dump(dict(n=n, summary={c: dict(cents=round(float(agg[c]['cents'].mean()), 1),
                                     cents_sd=round(float(agg[c]['cents'].std(ddof=1)), 1),
                                     in_tune=round(float(agg[c]['in_tune'].mean()), 1),
                                     hnr=round(float(agg[c]['hnr'].mean()), 1)) for c in CONDS},
               tests=tests, verdict=verdict), open("results_recompose.json", "w"), indent=2)
print("saved results_recompose.json")
