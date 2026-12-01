"""
train_lstm.py -- FINAL REPORT Experiment E: train the LSTM beat aligner on the GPU (RTX 3060),
on REAL vocal data (MIR-1K), and compare it against the baselines.

Why this experiment is designed this way: in Experiment A the corruption (+/-60 ms) stayed within half
a grid cell, so a naive full snap recovered the gold standard by construction. Here we use HARDER
corruption (+/-150 ms), which pushes events past the nearest grid line -- nearest-neighbor then snaps
to the WRONG cell. Recovering that requires using sequence context, which is exactly what an LSTM
provides. This is the regime where a learned model must beat the rule-based baselines.

Run:  py -3.12 train_lstm.py
"""
import glob, random, json
import numpy as np
import librosa
import warnings
warnings.filterwarnings("ignore")
import torch
import torch.nn as nn

SR = 22050
CORRUPT = 0.15          # +/-150 ms: beyond half a grid cell -> nearest-neighbor fails
random.seed(0); np.random.seed(0); torch.manual_seed(0)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", dev, "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only")


def build_sequences(max_clips=900, seq_len=16):
    """From real MIR-1K clips: grid from accompaniment, onsets from vocal.
    Gold = onsets snapped to grid. Input = gold + known corruption.
    Features per step: [corrupted offset to nearest grid, gap to prev event, gap to next event,
                        local grid spacing]. Target: the true correction (gold - corrupted)."""
    X, Y = [], []
    files = sorted(glob.glob("datasets/MIR-1K/**/*.wav", recursive=True))
    random.shuffle(files)
    rng = np.random.default_rng(0)
    used = 0
    for f in files:
        if used >= max_clips: break
        try:
            y, _ = librosa.load(f, sr=SR, mono=False)
            if y.ndim != 2 or y.shape[1] < SR * 5: continue
            acc, voc = y[0], y[1]
            _, beats = librosa.beat.beat_track(y=acc, sr=SR)
            bt = librosa.frames_to_time(beats, sr=SR)
            if len(bt) < 4: continue
            step = np.median(np.diff(bt)) / 4.0
            grid = np.array([bt[i] + (bt[i+1]-bt[i])*k/4 for i in range(len(bt)-1) for k in range(4)])
            onf = librosa.onset.onset_detect(y=voc, sr=SR, backtrack=True)
            on = librosa.frames_to_time(onf, sr=SR)
            if len(on) < 8: continue
            gold = grid[np.abs(grid[None,:]-on[:,None]).argmin(1)]
            corrupted = gold + rng.uniform(-CORRUPT, CORRUPT, len(gold))
            # features
            near = grid[np.abs(grid[None,:]-corrupted[:,None]).argmin(1)]
            off = corrupted - near
            gap_prev = np.concatenate([[0.0], np.diff(corrupted)])
            gap_next = np.concatenate([np.diff(corrupted), [0.0]])
            spacing = np.full(len(corrupted), step)
            feats = np.stack([off, gap_prev, gap_next, spacing], axis=1)
            target = (gold - corrupted).reshape(-1, 1)
            # chop into fixed-length sequences
            for s in range(0, len(feats) - seq_len + 1, seq_len):
                X.append(feats[s:s+seq_len]); Y.append(target[s:s+seq_len])
            used += 1
        except Exception:
            continue
    print(f"built {len(X)} sequences from {used} real clips")
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)


class LSTMAligner(nn.Module):
    def __init__(self, in_dim=4, hidden=64, layers=2):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, layers, batch_first=True, bidirectional=True)
        self.head = nn.Linear(hidden*2, 1)
    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(h)


def main():
    X, Y = build_sequences()
    n = len(X); idx = np.random.permutation(n)
    c1, c2 = int(n*0.70), int(n*0.85)
    tr, va, te = idx[:c1], idx[c1:c2], idx[c2:]
    Xtr = torch.tensor(X[tr]).to(dev); Ytr = torch.tensor(Y[tr]).to(dev)
    Xva = torch.tensor(X[va]).to(dev); Yva = torch.tensor(Y[va]).to(dev)
    Xte = torch.tensor(X[te]).to(dev); Yte = torch.tensor(Y[te]).to(dev)
    print(f"train {len(tr)} / val {len(va)} / test {len(te)} sequences")

    model = LSTMAligner().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    lossf = nn.MSELoss()
    bs = 64
    curve = []
    best_va, best_epoch, best_state = 1e9, -1, None
    for epoch in range(120):
        model.train()
        perm = torch.randperm(len(Xtr), device=dev)
        tot = 0.0
        for i in range(0, len(Xtr), bs):
            b = perm[i:i+bs]
            opt.zero_grad()
            out = model(Xtr[b])
            loss = lossf(out, Ytr[b])
            loss.backward(); opt.step()
            tot += loss.item()*len(b)
        model.eval()
        with torch.no_grad():
            va_rmse = torch.sqrt(lossf(model(Xva), Yva)).item()*1000
        curve.append(va_rmse)
        if va_rmse < best_va:
            best_va = va_rmse; best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch % 20 == 0 or epoch == 119:
            print(f"  epoch {epoch:3d}  train MSE {tot/len(Xtr):.6f}   val RMSE {va_rmse:6.1f} ms")

    # ---- restore best-validation model (early stopping), then evaluate ONCE on test ----
    model.load_state_dict(best_state)
    model.eval()
    print(f"early stopping: best val RMSE {best_va:.1f} ms at epoch {best_epoch}")
    # ---- final comparison on the held-out TEST set (never used for model selection) ----
    with torch.no_grad():
        pred = model(Xte).cpu().numpy()
    Yte_np = Yte.cpu().numpy(); Xte_np = Xte.cpu().numpy()
    # corrupted baseline: doing nothing -> error is the true correction magnitude
    rmse_nothing = float(np.sqrt(np.mean((Yte_np*1000)**2)))
    # nearest-neighbor: snap to nearest grid line = remove measured offset (feature 0)
    nn_resid = Yte_np[...,0] + Xte_np[...,0]          # gold-corrupted + offset-removed
    rmse_nn = float(np.sqrt(np.mean((nn_resid*1000)**2)))
    rmse_lstm = float(np.sqrt(np.mean(((pred-Yte_np)*1000)**2)))
    print("\n=== HELD-OUT RESULTS (harder corruption +/-150 ms) ===")
    print(f"  do nothing (corrupted):      {rmse_nothing:6.1f} ms")
    print(f"  nearest-neighbor full snap:  {rmse_nn:6.1f} ms")
    print(f"  LSTM (trained, GPU):         {rmse_lstm:6.1f} ms")

    json.dump(dict(rmse_nothing=round(rmse_nothing,1), rmse_nn=round(rmse_nn,1),
                   rmse_lstm=round(rmse_lstm,1), best_epoch=best_epoch, best_val_rmse=round(best_va,1), curve=[round(c,1) for c in curve],
                   n_train=len(tr), n_val=len(va), n_test=len(te),
                   device=str(dev)), open("results_lstm.json","w"), indent=2)
    torch.save(model.state_dict(), "lstm_aligner.pt")
    print("saved results_lstm.json + lstm_aligner.pt")


if __name__ == "__main__":
    main()
