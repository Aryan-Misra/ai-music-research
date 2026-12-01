"""
build_ai_dataset.py -- build the dataset for the "does protection stop an AI from learning?" experiment.

Loads FMA clips with their genre labels, takes a fixed-length excerpt from each, and caches waveforms
+ labels to a .npz so the training/attack experiment can run fast.

Run: py -3.12 build_ai_dataset.py
"""
import os, csv, glob, random
import numpy as np
import librosa
import warnings
warnings.filterwarnings("ignore")

SR = 22050
DUR = 5.0                      # seconds per clip
N_PER_GENRE = 200
GENRES = ["Rock", "Electronic", "Folk", "Hip-Hop", "Jazz", "Classical", "Pop", "International"]

# --- genre labels from FMA metadata
meta = {}
with open("datasets/fma_metadata/tracks.csv", encoding="utf-8") as fh:
    rows = list(csv.reader(fh))
gi = next(i for i, (a, b) in enumerate(zip(rows[0], rows[1])) if b.strip() == "genre_top")
for r in rows[3:]:
    if len(r) > gi and r[gi].strip():
        try: meta[int(r[0])] = r[gi].strip()
        except ValueError: pass

by_genre = {g: [] for g in GENRES}
for f in sorted(glob.glob("datasets/fma_medium/*/*.mp3")):
    try: tid = int(os.path.splitext(os.path.basename(f))[0])
    except ValueError: continue
    g = meta.get(tid)
    if g in by_genre:
        by_genre[g].append(f)
print({g: len(v) for g, v in by_genre.items()})

random.seed(0)
X, Y, paths = [], [], []
need = int(SR * DUR)
for gi_, g in enumerate(GENRES):
    picks = random.sample(by_genre[g], min(N_PER_GENRE, len(by_genre[g])))
    got = 0
    for f in picks:
        try:
            y, _ = librosa.load(f, sr=SR, mono=True, offset=20.0, duration=DUR)
            if len(y) < need: continue
            y = y[:need]
            m = np.max(np.abs(y))
            if m < 1e-4: continue
            X.append((y / m * 0.8).astype(np.float32)); Y.append(gi_); paths.append(f)
            got += 1
        except Exception:
            continue
    print(f"{g}: {got} clips")

X = np.array(X, dtype=np.float32); Y = np.array(Y, dtype=np.int64)
np.savez_compressed("ai_dataset.npz", X=X, Y=Y, genres=np.array(GENRES), paths=np.array(paths))
print("saved ai_dataset.npz:", X.shape, "labels:", np.bincount(Y))
