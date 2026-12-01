"""
exp_world_fix.py -- Experiment Q: does replacing the resynthesis actually fix the tuner?

Experiment P measured the root cause: the overlap-add resynthesis realizes only 14% of the pitch
correction it is asked for (target 8.0 cents -> output 35.4 cents), and its phase incoherence is the
same defect that costs 9.4 dB of HNR (Experiment L). The predicted fix is to resynthesize with a
vocoder that can actually deliver a requested f0.

This tests that prediction on the same 6 vocals, with the same ground-truth keys, changing ONLY the
resynthesis stage:

  A. overlap-add   (original)  -- librosa.effects.pitch_shift on summed overlapping windows
  B. WORLD         (new)       -- f0 / spectral-envelope / aperiodicity decomposition, f0 replaced,
                                  then resynthesized

Everything else - pitch tracking, key, snapping, strength - is identical between conditions, so any
difference is attributable to the resynthesis alone.

Run: py -3.12 exp_world_fix.py
"""
import os, sys, json, io, contextlib
import numpy as np
import soundfile as sf
import librosa
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

SR = 22050
WORK = "world_fix"
PV = "datasets/MIR-1K/MIR-1K/PitchLabel"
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


def true_key(pv_path):
    v = np.loadtxt(pv_path)
    voiced = v[v > 0]
    hist = np.zeros(12)
    for st in voiced:
        hist[int(round(st)) % 12] += 1.0
    hist /= hist.sum()
    best, out = -np.inf, None
    for r in range(12):
        rolled = np.roll(hist, -r)
        for prof, mode in ((VT.KK_MAJOR, "major"), (VT.KK_MINOR, "minor")):
            c = np.corrcoef(rolled, prof)[0, 1]
            if np.isfinite(c) and c > best:
                best, out = c, (r, mode)
    return out


def cents_and_hnr(y, tonic, mode):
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
    return dict(median=float(np.median(devs)), in_tune=float(np.mean(devs <= 20) * 100),
                hnr=float(np.mean(hn)) if hn else float("nan"))


res = {k: [] for k in ["original", "overlap", "world", "target"]}
print(f"{'clip':14s} {'key':>10s} | {'orig':>7s} {'TARGET':>8s} {'overlap':>8s} {'WORLD':>8s} | {'gap OA':>7s} {'gap W':>7s}")
print("-" * 92)

for clip in CLIPS:
    src = f"multi_tune/{clip}_orig.wav"
    pv = os.path.join(PV, clip + ".pv")
    if not (os.path.exists(src) and os.path.exists(pv)):
        continue
    t, mode = true_key(pv)
    y = load(src)

    # the target the snapper computes (identical for both conditions)
    f0, vf, _, hop = VT.track_pitch(y, SR)
    tgt = VT.tune_pitch_track(f0, t, 0.8, mode)
    allowed = np.array(VT.scale_midi_set(t, mode))
    tv = tgt[np.isfinite(tgt) & (tgt > 0)]
    tgt_cents = float(np.median(np.abs(librosa.hz_to_midi(tv)[:, None] - allowed[None, :]).min(axis=1) * 100))

    out = {}
    for cond in ("overlap", "world"):
        p = f"{WORK}/{clip}_{cond}.wav"
        with contextlib.redirect_stdout(io.StringIO()):
            VT.run(src, p, strength=0.8, preset="natural",
                   key=(NAMES[t], mode), resynth=cond)
        out[cond] = cents_and_hnr(load(p), t, mode)

    base = cents_and_hnr(y, t, mode)
    res["original"].append(base)
    res["target"].append(dict(median=tgt_cents, in_tune=np.nan, hnr=np.nan))
    res["overlap"].append(out["overlap"])
    res["world"].append(out["world"])

    print(f"{clip:14s} {NAMES[t]+' '+mode[:3]:>10s} | {base['median']:6.1f}c {tgt_cents:7.1f}c "
          f"{out['overlap']['median']:7.1f}c {out['world']['median']:7.1f}c | "
          f"{out['overlap']['median']-tgt_cents:+6.1f}c {out['world']['median']-tgt_cents:+6.1f}c")

n = len(res["original"])
print(f"\n================ EXPERIMENT Q: Resynthesis REPLACED ({n} vocals) ================")
lbl = {"original": "original (untuned)", "target": "TARGET the snapper computes",
       "overlap": "tuned, overlap-add (old)", "world": "tuned, WORLD vocoder (new)"}
print(f"{'condition':32s} {'median cents':>15s} {'in tune':>10s} {'HNR':>12s}")
print("-" * 74)
for k in ["original", "target", "overlap", "world"]:
    med = np.array([r["median"] for r in res[k]], dtype=float)
    it = np.array([r["in_tune"] for r in res[k]], dtype=float)
    hr = np.array([r["hnr"] for r in res[k]], dtype=float)
    itxt = "     -   " if np.all(np.isnan(it)) else f"{np.nanmean(it):8.1f}%"
    htxt = "      -    " if np.all(np.isnan(hr)) else f"{np.nanmean(hr):8.1f} dB"
    print(f"{lbl[k]:32s} {np.nanmean(med):8.1f} ± {np.nanstd(med, ddof=1):4.1f}c {itxt} {htxt}")

base = np.array([r["median"] for r in res["original"]], dtype=float)
tg = np.array([r["median"] for r in res["target"]], dtype=float)
tests = {}
print("\nPaired t-tests:")
for k in ["overlap", "world"]:
    a = np.array([r["median"] for r in res[k]], dtype=float)
    t_, p = stats.ttest_rel(a, base)
    d = a.mean() - base.mean()
    realized = 100 * (base.mean() - a.mean()) / max(base.mean() - tg.mean(), 1e-9)
    tests[k] = dict(diff=round(float(d), 1), p=round(float(p), 5), realised_pct=round(float(realized)))
    print(f"  {lbl[k]:32s} vs untuned  {d:+6.1f}c  p = {p:.5f}  "
          f"{'SIGNIFICANT' if p < 0.05 else 'ns':11s}  realizes {realized:5.1f}% of the correction")

hw = np.array([r["hnr"] for r in res["world"]], dtype=float)
ho = np.array([r["hnr"] for r in res["overlap"]], dtype=float)
hb = np.array([r["hnr"] for r in res["original"]], dtype=float)
t1, p_h = stats.ttest_rel(hw, ho)
t2, p_hb = stats.ttest_rel(hw, hb)
print(f"\n  HNR: WORLD vs overlap-add  {hw.mean()-ho.mean():+6.1f} dB  p = {p_h:.5f}")
print(f"  HNR: WORLD vs untuned      {hw.mean()-hb.mean():+6.1f} dB  p = {p_hb:.5f}")

json.dump(dict(n=n, summary={k: dict(
                   median=round(float(np.nanmean([r['median'] for r in res[k]])), 1),
                   sd=round(float(np.nanstd([r['median'] for r in res[k]], ddof=1)), 1),
                   in_tune=round(float(np.nanmean([r['in_tune'] for r in res[k]])), 1),
                   hnr=round(float(np.nanmean([r['hnr'] for r in res[k]])), 1)) for k in res},
               tests=tests,
               hnr_world_vs_overlap=dict(diff=round(float(hw.mean()-ho.mean()), 1), p=round(float(p_h), 5)),
               hnr_world_vs_untuned=dict(diff=round(float(hw.mean()-hb.mean()), 1), p=round(float(p_hb), 5))),
          open("results_world_fix.json", "w"), indent=2)
print("\nsaved results_world_fix.json")
