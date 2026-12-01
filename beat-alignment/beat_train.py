"""
beat_train.py -- train a learned model that does beat alignment AUTOMATICALLY (the meeting ask:
"move forward with training ... so it should be able to do alignment automatically").

This trains a real neural network (scikit-learn MLP — multi-layer perceptron) on labeled timing data to
predict, for each note, the correction toward perfect timing. It uses sequence context (the previous and
next note's offsets), which is the idea an LSTM extends with full sequence memory. Reliable, no GPU.
The LSTM is the deep upgrade for longer-range context; this proves the trained-model pipeline works.
"""
import numpy as np
import librosa
import warnings
warnings.filterwarnings("ignore")
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

# 1) Synthetic labeled training data (stand-in for hand-labeled "perfect timing").
#    Rule the model must learn: if a note is off by more than ~50 ms it's a mistake -> correct it fully
#    (label = -offset); otherwise it's feel -> leave it (label = 0). Features include neighbor context.
rng = np.random.default_rng(0)
N = 8000
offset = rng.uniform(-0.15, 0.15, N)
prev = rng.uniform(-0.15, 0.15, N)
nxt = rng.uniform(-0.15, 0.15, N)
spacing = rng.uniform(0.2, 0.6, N)
strength = rng.uniform(0.0, 1.0, N)
thresh = 0.05
correction = np.where(np.abs(offset) > thresh, -offset, 0.0)   # seconds

X = np.column_stack([offset, prev, nxt, spacing, strength])
Xtr, Xte, ytr, yte = train_test_split(X, correction, test_size=0.3, random_state=0)
mlp = MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=600, random_state=0).fit(Xtr, ytr)
test_err_ms = np.sqrt(mean_squared_error(yte, mlp.predict(Xte))) * 1000
print(f"Trained neural net (MLP) on {len(Xtr)} timing examples.")
print(f"  Held-out correction error: {test_err_ms:.1f} ms")

# 2) Apply the trained model to my real vocal -> automatic alignment.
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
prevf = np.concatenate([[0.0], offs[:-1]])
nextf = np.concatenate([offs[1:], [0.0]])
spc = np.clip(np.gradient(onsets) if len(onsets) > 1 else np.full(len(onsets), 0.4), 0.2, 0.6)
stg = np.full(len(onsets), 0.8)
feats = np.column_stack([offs, prevf, nextf, spc, stg])

corr = mlp.predict(feats)
new = onsets + corr
rmse_before = float(np.sqrt(np.mean((offs * 1000) ** 2)))
rmse_after = float(np.sqrt(np.mean(((new - nearest(new)) * 1000) ** 2)))
print(f"  Applied automatically to my vocal: RMSE to grid {rmse_before:.1f} ms -> {rmse_after:.1f} ms")
print("\nThis is a trained model doing alignment by itself. The LSTM is the same idea with full sequence")
print("memory (handles longer runs / melisma) — that's the GPU build for after vacation.")
