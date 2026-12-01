"""
auto_tune_dnsmos.py -- the auto-tuner, now scored by a REAL perceptual quality metric (DNSMOS),
instead of my homemade metric.

DNSMOS (Deep Noise Suppression Mean Opinion Score) is a no-reference model that predicts the MOS a
human would give — it needs no clean original. Runs via ONNX (no PyTorch). This is the fix for the
"my homemade metric just picks zero tuning" problem: a real quality score should reward genuinely
better-sounding tuning.

    py auto_tune_dnsmos.py "tuning test.wav"
"""
import sys
import numpy as np
import librosa
import onnxruntime as ort
import vocal_tuner as vt
import warnings
warnings.filterwarnings("ignore")


class DNSMOS:
    """Microsoft DNSMOS P.835 overall-MOS predictor (ONNX)."""
    def __init__(self, path="sig_bak_ovr.onnx"):
        self.sess = ort.InferenceSession(path)
        self.p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])  # raw -> calibrated OVRL
        self.fs = 16000
        self.L = 144160  # 9.01 s * 16 kHz

    def score(self, y, sr):
        if sr != self.fs:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.fs)
        y = y.astype(np.float32)
        while len(y) < self.L:
            y = np.concatenate([y, y])
        hop = self.fs
        n = int(np.floor(len(y) / self.fs) - 9.01) + 1
        ovrs = []
        for i in range(max(1, n)):
            seg = y[i * hop: i * hop + self.L]
            if len(seg) < self.L:
                continue
            raw = self.sess.run(None, {"input_1": seg[np.newaxis, :]})[0][0]  # [sig, bak, ovr]
            ovrs.append(float(self.p_ovr(raw[2])))
        return float(np.mean(ovrs)) if ovrs else float("nan")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "tuning test.wav"
    y, sr = librosa.load(path, sr=None, mono=True)
    tonic = vt.estimate_key(y, sr)
    f0, _, _, hop = vt.track_pitch(y, sr)
    dn = DNSMOS()

    print(f"\nAuto-tuning {path} scored by DNSMOS (real perceptual MOS, higher = better):\n")
    print("strength | DNSMOS MOS")
    print("-" * 24)
    best = None
    for s in np.linspace(0, 1, 6):
        ft = vt.tune_pitch_track(f0, tonic, float(s))
        yt = vt.apply_correction(y, sr, f0, ft, hop)
        mos = dn.score(yt, sr)
        print(f"  {s:.2f}   |  {mos:.3f}")
        if best is None or mos > best[1]:
            best = (float(s), mos)
    print("-" * 24)
    print(f">> OPTIMAL strength by DNSMOS = {best[0]:.2f}  (MOS {best[1]:.3f})")
    # also score the untouched original for reference
    print(f"   (original, untouched, MOS = {dn.score(y, sr):.3f})")


if __name__ == "__main__":
    main()
