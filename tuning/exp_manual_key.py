"""
exp_manual_key.py -- Experiment P: does letting the user specify the key fix the tuner?

Experiment O showed the audio-domain tuner fails on unfamiliar singers, and traced the cause to key
detection (correct on 2/6 clips). Melodyne and Auto-Tune both let the user type the key in rather than
relying on detection. This tests whether that option rescues the tool.

Two defects were found and both are addressed here:
  1. estimate_key() returned argmax of summed chroma -- the LOUDEST pitch class, typically the 5th or
     3rd, not the tonic. Replaced with Krumhansl-Kessler profile correlation.
  2. Only MAJOR scales existed, so every minor-key song was mis-snapped by construction.
     Natural minor added, and mode is now part of the key.

GROUND TRUTH: MIR-1K ships frame-level pitch labels (.pv, MIDI semitones, 0 = unvoiced). The true key
is derived from the DURATION-WEIGHTED pitch-class histogram of those labels, not from audio -- so the
reference is independent of every estimator being tested.

Conditions:
  A. auto key, OLD estimator (argmax chroma, major-only)   <- what Experiment O measured
  B. auto key, NEW estimator (KK correlation + minor)
  C. MANUAL key = ground truth                             <- the user-specified option

Run: py -3.12 exp_manual_key.py
"""
import os, sys, json, glob
import numpy as np
import soundfile as sf
import librosa
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

SR = 22050
WORK = "manual_key"
PV = "datasets/MIR-1K/MIR-1K/PitchLabel"
os.makedirs(WORK, exist_ok=True)

sys.argv = ["x"]
import vocal_tuner as VT

NAMES = VT.NOTE_NAMES
KK_MAJOR, KK_MINOR = VT.KK_MAJOR, VT.KK_MINOR


def load(p, sr=SR):
    y, s = sf.read(p, always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype(np.float64)
    return librosa.resample(y, orig_sr=s, target_sr=sr) if s != sr else y


def true_key_from_labels(pv_path):
    """Duration-weighted pitch-class histogram of GROUND-TRUTH pitch -> (tonic, mode)."""
    v = np.loadtxt(pv_path)
    voiced = v[v > 0]
    if len(voiced) < 30:
        return None
    hist = np.zeros(12)
    for semitone in voiced:
        hist[int(round(semitone)) % 12] += 1.0
    hist = hist / hist.sum()
    best, out = -np.inf, None
    for r in range(12):
        rolled = np.roll(hist, -r)
        for prof, mode in ((KK_MAJOR, "major"), (KK_MINOR, "minor")):
            c = np.corrcoef(rolled, prof)[0, 1]
            if np.isfinite(c) and c > best:
                best, out = c, (r, mode)
    return out


def old_estimate_key(y, sr):
    """The ORIGINAL estimator, reproduced so condition A is measured, not assumed."""
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    return int(np.argmax(chroma.sum(axis=1))), "major"


def cents_vs(y, tonic, mode):
    allowed = np.array(VT.scale_midi_set(tonic, mode))
    f0, v, _ = librosa.pyin(y, fmin=65, fmax=1000, sr=SR, frame_length=2048, hop_length=256)
    m = np.isfinite(f0) & v
    if m.sum() < 20:
        return None
    midi = librosa.hz_to_midi(f0[m])
    devs = np.abs(midi[:, None] - allowed[None, :]).min(axis=1) * 100
    return float(np.median(devs)), float(np.mean(devs <= 20) * 100)


CLIPS = ["heycat_2_01", "jmzen_2_04", "Ani_3_03", "amy_15_02", "bobon_3_03", "bug_5_02"]

rows = []
print(f"{'clip':14s} {'TRUE key':>12s} {'old auto':>12s} {'new auto':>12s}  {'old ok':>6s} {'new ok':>6s}")
print("-" * 74)
for clip in CLIPS:
    src = f"multi_tune/{clip}_orig.wav"
    pv = os.path.join(PV, clip + ".pv")
    if not (os.path.exists(src) and os.path.exists(pv)):
        print(f"{clip}: missing input"); continue
    tk = true_key_from_labels(pv)
    if tk is None:
        print(f"{clip}: too few voiced GT frames"); continue
    y = load(src)
    old_t, old_m = old_estimate_key(y, SR)
    new_t, new_m = VT.estimate_key(y, SR)
    ok_old = (old_t, old_m) == tk
    ok_new = (new_t, new_m) == tk
    print(f"{clip:14s} {NAMES[tk[0]]+' '+tk[1]:>12s} {NAMES[old_t]+' '+old_m:>12s} "
          f"{NAMES[new_t]+' '+new_m:>12s}  {'YES' if ok_old else 'no':>6s} {'YES' if ok_new else 'no':>6s}")
    rows.append(dict(clip=clip, true=tk, old=(old_t, old_m), new=(new_t, new_m),
                     ok_old=ok_old, ok_new=ok_new, src=src))

if not rows:
    sys.exit("no clips processed")

print(f"\nkey accuracy: OLD {sum(r['ok_old'] for r in rows)}/{len(rows)}   "
      f"NEW {sum(r['ok_new'] for r in rows)}/{len(rows)}")

# ---- run the tuner under each condition, score everything against the TRUE key ----
print("\nrunning tuner under three conditions (scored against ground-truth key)...")
res = {"original": [], "A_old_auto": [], "B_new_auto": [], "C_manual_true": []}
it = {"original": [], "A_old_auto": [], "B_new_auto": [], "C_manual_true": []}

for r in rows:
    clip, tk = r["clip"], r["true"]
    base = cents_vs(load(r["src"]), *tk)
    res["original"].append(base[0]); it["original"].append(base[1])

    for cond, key in (("A_old_auto", r["old"]), ("B_new_auto", r["new"]), ("C_manual_true", tk)):
        out = f"{WORK}/{clip}_{cond}.wav"
        try:
            import io as _io, contextlib
            with contextlib.redirect_stdout(_io.StringIO()):
                VT.run(r["src"], out, strength=0.8, preset="natural",
                       key=(NAMES[key[0]], key[1]))
            m = cents_vs(load(out), *tk)
        except Exception as e:
            print(f"  {clip} {cond} failed: {e}"); m = None
        res[cond].append(m[0] if m else np.nan)
        it[cond].append(m[1] if m else np.nan)
    print(f"  {clip:14s} orig {res['original'][-1]:5.1f} | old {res['A_old_auto'][-1]:5.1f} "
          f"| new {res['B_new_auto'][-1]:5.1f} | MANUAL {res['C_manual_true'][-1]:5.1f}")

print(f"\n================ EXPERIMENT P: MANUAL KEY ENTRY ({len(rows)} vocals) ================")
label = {"original": "original (untuned)", "A_old_auto": "tuner, OLD auto key",
         "B_new_auto": "tuner, NEW auto key", "C_manual_true": "tuner, MANUAL key (user types it)"}
print(f"{'condition':38s} {'median cents':>16s} {'in tune':>10s}")
print("-" * 68)
for k in ["original", "A_old_auto", "B_new_auto", "C_manual_true"]:
    a = np.array(res[k], dtype=float); b = np.array(it[k], dtype=float)
    print(f"{label[k]:38s} {np.nanmean(a):8.1f} ± {np.nanstd(a, ddof=1):4.1f}¢ {np.nanmean(b):9.1f}%")

print("\nPaired t-tests vs the untuned original (lower cents = better):")
base = np.array(res["original"], dtype=float)
out = {}
for k in ["A_old_auto", "B_new_auto", "C_manual_true"]:
    a = np.array(res[k], dtype=float)
    msk = np.isfinite(a) & np.isfinite(base)
    t, p = stats.ttest_rel(a[msk], base[msk])
    d = a[msk].mean() - base[msk].mean()
    out[k] = dict(diff=round(float(d), 1), p=round(float(p), 5))
    print(f"  {label[k]:38s} {d:+7.1f}¢  p = {p:.5f}  "
          f"{'SIGNIFICANT IMPROVEMENT' if (p < 0.05 and d < 0) else ('significantly WORSE' if (p < 0.05 and d > 0) else 'not significant')}")

json.dump(dict(n=len(rows),
               key_accuracy=dict(old=sum(r["ok_old"] for r in rows),
                                 new=sum(r["ok_new"] for r in rows), total=len(rows)),
               cents={k: [round(x, 1) for x in res[k]] for k in res},
               in_tune={k: [round(x, 1) for x in it[k]] for k in it},
               tests=out), open("results_manual_key.json", "w"), indent=2)
print("\nsaved results_manual_key.json")
