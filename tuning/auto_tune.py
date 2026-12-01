"""
auto_tune.py  --  automatically find the OPTIMAL tuning strength.

Instead of guessing the tuning amount by ear, this sweeps the strength from 0 to 1, scores each
result with the custom Vocal Performance metric (from vocal_tuner.py), and picks the strength that
maximizes the score. That turns "judge by ear" into "the tool computes the best setting itself."

This is the seed of the professor's idea: a quantitative fitness score -> the optimal tuning amount,
and later a "learn" tool / AI model that predicts it from a short listen.

    py auto_tune.py "tuning test.wav" --preset natural --steps 6

It reuses vocal_tuner's pitch tracking, correction, and 4-sub-metric weighted score. The original
pitch is tracked once (not per step) for speed, then each strength is rendered and scored honestly.
"""
import sys, argparse
import numpy as np
import librosa, soundfile as sf
import vocal_tuner as vt


def score_strength(y, sr, f0, tonic, hop, strength, weights):
    f0_target = vt.tune_pitch_track(f0, tonic, strength)
    y_tuned = vt.apply_correction(y, sr, f0, f0_target, hop)
    f0_after, _, _, _ = vt.track_pitch(y_tuned, sr)
    metrics = {
        "pitch":       vt.metric_pitch_accuracy(f0_after, tonic),
        "naturalness": vt.metric_naturalness(f0, f0_after),
        "smoothness":  vt.metric_smoothness(f0_after),
        "tone":        vt.metric_tone_preservation(y, y_tuned, sr),
    }
    return vt.performance_score(metrics, weights), metrics, y_tuned


def main():
    ap = argparse.ArgumentParser(description="Auto-find the optimal tuning strength.")
    ap.add_argument("vocal")
    ap.add_argument("--preset", default="natural", choices=list(vt.PRESETS))
    ap.add_argument("--steps", type=int, default=6, help="how many strengths to try across 0..1")
    args = ap.parse_args()

    y, sr = librosa.load(args.vocal, sr=None, mono=True)
    tonic = vt.estimate_key(y, sr)
    f0, _, _, hop = vt.track_pitch(y, sr)          # track original pitch ONCE
    weights = vt.PRESETS[args.preset]

    print(f"\nAuto-tuning: {args.vocal}")
    print(f"key = {vt.NOTE_NAMES[tonic]} | preset = {args.preset} | weights = {weights}\n")
    print("strength |  SCORE | pitch  nat  smooth  tone")
    print("-" * 46)

    best = None
    for s in np.linspace(0, 1, args.steps):
        score, m, y_tuned = score_strength(y, sr, f0, tonic, hop, float(s), weights)
        star = ""
        print(f"   {s:.2f}   | {score:.3f} | {m['pitch']:.2f}  {m['naturalness']:.2f}  "
              f"{m['smoothness']:.2f}   {m['tone']:.2f}{star}")
        if best is None or score > best[0]:
            best = (score, float(s), y_tuned)

    print("-" * 46)
    print(f">> OPTIMAL tuning strength = {best[1]:.2f}   (highest score: {best[0]:.3f})")
    out = args.vocal.rsplit(".", 1)[0] + "_AUTOTUNED.wav"
    sf.write(out, best[2], sr)
    print(f"Wrote the auto-tuned result: {out}\n")


if __name__ == "__main__":
    main()
