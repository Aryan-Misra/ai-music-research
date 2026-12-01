"""
exp_lstm_seeds.py -- Experiment N: multi-seed statistical confidence for the LSTM aligner.

WHY: Experiment J gave the protection thread 5 seeds, error bars and p-values. The alignment thread
was left as a SINGLE run (Experiment E: nearest-neighbor 101.7 ms vs LSTM 70.6 ms), which invites
the obvious question -- "you ran seeds for the classifier, why not for the LSTM?" This closes that gap
with the identical protocol.

The data split is regenerated per seed as well as the model init, so the reported spread covers both
sources of run-to-run variance. Baselines (do-nothing, nearest-neighbor) are recomputed on each
seed's own test split so all three methods are compared on identical data every time.

Paired comparison: because all three methods are evaluated on the SAME test split within a seed, the
LSTM-vs-NN difference is tested with a PAIRED t-test, which is the correct test here and is strictly
more powerful than the unpaired one used in Experiment J.

Run: py -3.12 exp_lstm_seeds.py
"""
import json
import numpy as np
import torch
import torch.nn as nn
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

import train_lstm as T   # reuse build_sequences + LSTMAligner exactly as Experiment E used them

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_SEEDS = 5
EPOCHS = 120
print(f"device: {dev} | {N_SEEDS} seeds x {EPOCHS} epochs")

# sequences are deterministic given the clips, so build once and re-split per seed
X, Y = T.build_sequences()
print(f"dataset: {len(X)} sequences\n")


def run_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.RandomState(seed)

    n = len(X)
    idx = rng.permutation(n)
    c1, c2 = int(n * 0.70), int(n * 0.85)
    tr, va, te = idx[:c1], idx[c1:c2], idx[c2:]
    Xtr, Ytr = torch.tensor(X[tr]).to(dev), torch.tensor(Y[tr]).to(dev)
    Xva, Yva = torch.tensor(X[va]).to(dev), torch.tensor(Y[va]).to(dev)
    Xte, Yte = torch.tensor(X[te]).to(dev), torch.tensor(Y[te]).to(dev)

    model = T.LSTMAligner().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    lossf = nn.MSELoss()
    best_va, best_state = 1e9, None
    for ep in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xtr), device=dev)
        for i in range(0, len(Xtr), 64):
            b = perm[i:i + 64]
            opt.zero_grad()
            lossf(model(Xtr[b]), Ytr[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = torch.sqrt(lossf(model(Xva), Yva)).item() * 1000
        if v < best_va:
            best_va = v
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(Xte).cpu().numpy()
    Yt, Xt = Yte.cpu().numpy(), Xte.cpu().numpy()

    nothing = float(np.sqrt(np.mean((Yt * 1000) ** 2)))
    nn_r = float(np.sqrt(np.mean(((Yt[..., 0] + Xt[..., 0]) * 1000) ** 2)))
    lstm = float(np.sqrt(np.mean(((pred - Yt) * 1000) ** 2)))
    return nothing, nn_r, lstm, best_va


res = {"do nothing": [], "nearest-neighbor": [], "LSTM": []}
for s in range(N_SEEDS):
    a, b, c, bv = run_seed(s)
    res["do nothing"].append(a)
    res["nearest-neighbor"].append(b)
    res["LSTM"].append(c)
    print(f"  seed {s}:  nothing {a:6.1f} | NN {b:6.1f} | LSTM {c:6.1f} ms   (best val {bv:.1f})")

print(f"\n================ EXPERIMENT N: LSTM ALIGNER, {N_SEEDS} SEEDS ================")
print(f"{'method':22s} | {'mean':>7s} | {'sd':>5s} | {'range':>15s}")
print("-" * 60)
summary = {}
for k, v in res.items():
    a = np.array(v)
    summary[k] = dict(mean=round(float(a.mean()), 1), sd=round(float(a.std(ddof=1)), 1),
                      runs=[round(x, 1) for x in v])
    print(f"{k:22s} | {a.mean():6.1f}ms | {a.std(ddof=1):4.1f} | {a.min():6.1f}-{a.max():6.1f} ms")

L = np.array(res["LSTM"])
N = np.array(res["nearest-neighbor"])
D = np.array(res["do nothing"])

# paired tests: same test split per seed, so pairing is valid and more powerful
t1, p_vs_nn = stats.ttest_rel(L, N)
t2, p_vs_nothing = stats.ttest_rel(L, D)
t3, p_nn_vs_nothing = stats.ttest_rel(N, D)

print("\nPaired t-tests (same test split within each seed):")
print(f"  LSTM vs nearest-neighbor : p = {p_vs_nn:.5f}  "
      f"({'SIGNIFICANT' if p_vs_nn < 0.05 else 'not significant'})   "
      f"LSTM better by {N.mean()-L.mean():.1f} ms")
print(f"  LSTM vs doing nothing     : p = {p_vs_nothing:.5f}  "
      f"({'SIGNIFICANT' if p_vs_nothing < 0.05 else 'not significant'})   "
      f"LSTM better by {D.mean()-L.mean():.1f} ms")
print(f"  NN   vs doing nothing     : p = {p_nn_vs_nothing:.5f}  "
      f"({'SIGNIFICANT' if p_nn_vs_nothing < 0.05 else 'not significant'})   "
      f"NN {'WORSE' if N.mean() > D.mean() else 'better'} by "
      f"{abs(N.mean()-D.mean()):.1f} ms")

summary["LSTM"]["p_vs_nn"] = round(float(p_vs_nn), 5)
summary["LSTM"]["p_vs_nothing"] = round(float(p_vs_nothing), 5)
summary["nearest-neighbor"]["p_vs_nothing"] = round(float(p_nn_vs_nothing), 5)

verdict = []
if p_vs_nn < 0.05:
    verdict.append(f"The LSTM beats the nearest-neighbor heuristic by {N.mean()-L.mean():.1f} ms "
                   f"(p = {p_vs_nn:.5f}) -- the Experiment E result holds across seeds.")
else:
    verdict.append("The LSTM advantage over nearest-neighbor is NOT significant across seeds; "
                   "Experiment E's single-run margin was not reproducible.")
if N.mean() > D.mean() and p_nn_vs_nothing < 0.05:
    verdict.append(f"Nearest-neighbor is significantly WORSE than doing nothing "
                   f"(p = {p_nn_vs_nothing:.5f}) -- the headline claim is confirmed with statistics.")
print("\nVERDICT: " + " ".join(verdict))

json.dump(dict(n_seeds=N_SEEDS, epochs=EPOCHS, n_sequences=len(X), summary=summary,
               verdict=" ".join(verdict)), open("results_lstm_seeds.json", "w"), indent=2)
print("saved results_lstm_seeds.json")
