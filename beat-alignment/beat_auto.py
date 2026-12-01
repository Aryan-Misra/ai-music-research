"""
beat_auto.py -- AI model (v1) for BEAT ALIGNMENT.

The professor framed it as: a model that "automatically gets closest to the gold standard (RMSE) and
labels the data." The genuinely novel decision in the tool is, per onset: is a timing offset a real
MISTAKE (correct it) or intentional FEEL (leave it)? That's a classification problem. Here I train a
real (lightweight, scikit-learn) classifier to make that call automatically, apply it to a vocal, and
report the RMSE-to-grid as the auto-label/quality score.

This is a v1 learned model (no GPU, trains in <1s). The deep-learning version (an LSTM over the onset
sequence) is the future upgrade; this proves the ML framing works end to end.
"""
import numpy as np
import librosa
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings("ignore")

# 1) Train the mistake-vs-feel classifier on synthetic labeled data.
#    Ground-truth rule it must learn: an offset is a "mistake" if it's bigger than ~50 ms, else "feel".
rng = np.random.default_rng(0)
N = 5000
offsets = rng.uniform(-0.15, 0.15, N)          # timing offsets, +/-150 ms
context = rng.uniform(0.2, 0.6, N)             # local note spacing (s) -- extra context feature
true_thresh = 0.05                             # 50 ms boundary (the rule, hidden from the model)
labels = (np.abs(offsets) > true_thresh).astype(int)
X = np.column_stack([np.abs(offsets), offsets, context])
Xtr, Xte, ytr, yte = train_test_split(X, labels, test_size=0.3, random_state=0)
clf = RandomForestClassifier(n_estimators=60, random_state=0).fit(Xtr, ytr)
acc = accuracy_score(yte, clf.predict(Xte))
print(f"AI MODEL #1 (beat alignment) — mistake-vs-feel classifier")
print(f"  trained on {len(Xtr)} synthetic onsets; held-out accuracy: {acc*100:.1f}%")

# 2) Apply it to a real vocal: classify each onset, correct only the mistakes, report RMSE.
sr = 44100
v, _ = librosa.load("tuning test.wav", sr=sr, mono=True)
b, _ = librosa.load("Starlight-Lover--Michael-Jackson-type-beat.mp3", sr=sr, mono=True)
_, beats = librosa.beat.beat_track(y=b, sr=sr)
bt = librosa.frames_to_time(beats, sr=sr); sub = 4
grid = np.array([bt[i] + (bt[i+1]-bt[i])*k/sub for i in range(len(bt)-1) for k in range(sub)])
onf = librosa.onset.onset_detect(y=v, sr=sr, backtrack=True)
onsets = librosa.frames_to_time(onf, sr=sr)

def nearest(t):
    return grid[np.abs(grid[None, :] - t[:, None]).argmin(1)]

offs = onsets - nearest(onsets)
spacing = np.gradient(onsets) if len(onsets) > 1 else np.full(len(onsets), 0.4)
feats = np.column_stack([np.abs(offs), offs, np.clip(spacing, 0.2, 0.6)])
pred = clf.predict(feats)

corrected = onsets.copy()
mistakes = pred == 1
corrected[mistakes] = nearest(onsets)[mistakes]      # fully fix mistakes, keep the rest (feel)
rmse_before = float(np.sqrt(np.mean((offs * 1000) ** 2)))
rmse_after = float(np.sqrt(np.mean(((corrected - nearest(corrected)) * 1000) ** 2)))

print(f"  applied to my vocal: {int(mistakes.sum())} of {len(pred)} onsets auto-labeled as MISTAKES "
      f"(corrected); the rest kept as feel")
print(f"  RMSE to grid:  before {rmse_before:5.1f} ms  ->  after {rmse_after:5.1f} ms   "
      f"(auto-label / quality score = {rmse_after:.1f} ms)")
