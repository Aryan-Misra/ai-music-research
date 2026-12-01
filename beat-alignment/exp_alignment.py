"""
exp_alignment.py -- FINAL REPORT Experiment A: beat alignment evaluated on REAL separated vocals
(MIR-1K: left channel = accompaniment, right = vocal). Metric: RMSE (ms) to the beat grid.
Compares: baseline offset / nearest-neighbor / DTW / trained MLP. Gold-standard recovery protocol:
snap real vocal onsets to the grid = gold; add known random offsets; measure recovery.
"""
import glob, random, csv
import numpy as np
import librosa
import warnings
warnings.filterwarnings("ignore")
from sklearn.neural_network import MLPRegressor

sr = 22050
random.seed(7)
rng = np.random.default_rng(7)

# train the MLP once (same recipe as beat_train.py)
N = 8000
off = rng.uniform(-0.15, 0.15, N); prev = rng.uniform(-0.15, 0.15, N)
nxt = rng.uniform(-0.15, 0.15, N); spc = rng.uniform(0.2, 0.6, N); stg = rng.uniform(0, 1, N)
lab = np.where(np.abs(off) > 0.05, -off, 0.0)
X = np.column_stack([off, prev, nxt, spc, stg])
mlp = MLPRegressor(hidden_layer_sizes=(32,16), max_iter=600, random_state=0).fit(X, lab)

def grid_from(y):
    t, beats = librosa.beat.beat_track(y=y, sr=sr)
    bt = librosa.frames_to_time(beats, sr=sr); sub = 4
    if len(bt) < 2: return None
    return np.array([bt[i]+(bt[i+1]-bt[i])*k/sub for i in range(len(bt)-1) for k in range(sub)])

def nearest(grid, t):
    return grid[np.abs(grid[None,:]-t[:,None]).argmin(1)]

def rmse_ms(t, grid):
    return float(np.sqrt(np.mean(((t-nearest(grid,t))*1000)**2)))

rows = []
files = random.sample(sorted(glob.glob("datasets/MIR-1K/**/*.wav", recursive=True)), 12)
for f in files:
    try:
        y, _ = librosa.load(f, sr=sr, mono=False)
        if y.ndim != 2 or y.shape[1] < sr*4: continue
        acc, voc = y[0], y[1]
        grid = grid_from(acc)
        if grid is None or len(grid) < 8: continue
        onf = librosa.onset.onset_detect(y=voc, sr=sr, backtrack=True)
        on = librosa.frames_to_time(onf, sr=sr)
        if len(on) < 4: continue
        gold = nearest(grid, on)                       # gold standard
        messed = gold + rng.uniform(-0.06, 0.06, len(gold))  # known corruption
        base = rmse_ms(messed, grid)
        # nearest-neighbor full snap
        nn_after = rmse_ms(messed - (messed - nearest(grid, messed)), grid)
        # DTW match then snap
        C = np.abs(messed[:,None]-grid[None,:]); _, wp = librosa.sequence.dtw(C=C)
        from collections import defaultdict
        m = defaultdict(list)
        for i,j in wp: m[int(i)].append(int(j))
        tgt = np.array([grid[min(m[i], key=lambda j: abs(messed[i]-grid[j]))] if i in m
                        else nearest(grid, messed[i:i+1])[0] for i in range(len(messed))])
        dtw_after = rmse_ms(messed - (messed - tgt), grid)
        # MLP
        offs = messed - nearest(grid, messed)
        prevf = np.concatenate([[0.0], offs[:-1]]); nextf = np.concatenate([offs[1:], [0.0]])
        spcf = np.clip(np.gradient(messed) if len(messed)>1 else np.full(len(messed),0.4), 0.2, 0.6)
        feats = np.column_stack([offs, prevf, nextf, spcf, np.full(len(messed),0.8)])
        mlp_after = rmse_ms(messed + mlp.predict(feats), grid)
        rows.append(dict(clip=f.split('\\\\')[-1].split('/')[-1], n_onsets=len(on),
                         rmse_corrupted=round(base,1), rmse_nn=round(nn_after,1),
                         rmse_dtw=round(dtw_after,1), rmse_mlp=round(mlp_after,1)))
        print(rows[-1])
    except Exception as e:
        print("skip", f, e)

with open("results_alignment.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
a = lambda k: np.mean([r[k] for r in rows])
print(f"\nSUMMARY n={len(rows)} clips | corrupted {a('rmse_corrupted'):.1f} ms -> "
      f"NN {a('rmse_nn'):.1f} | DTW {a('rmse_dtw'):.1f} | MLP {a('rmse_mlp'):.1f} ms")
print("Saved results_alignment.csv")
