"""
exp_seeds.py -- FINAL REPORT Experiment J: statistical confidence on the protection results.

Every result so far is a SINGLE training run. The headline claim ("HarmonyDagger gives no protection":
53.3% vs 48.3% clean) rests on a 5-point difference that could plausibly be training noise. This
repeats the key conditions across N random seeds and reports mean +/- standard deviation, so the claims
can be stated with a confidence interval instead of a point estimate.

Conditions repeated (protected audio is loaded from cache, so only training is repeated):
  - clean
  - HarmonyDagger @0.03  (quiet, 17.2 dB)
  - HarmonyDagger @0.30  (loud, 9.3 dB)
  - learned protection   (regenerated per seed at the 20 dB budget)

Run: py -3.12 exp_seeds.py
"""
import json
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torchaudio
import warnings
warnings.filterwarnings("ignore")

SR = 22050
N_SEEDS = 5
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", dev, f"| {N_SEEDS} seeds per condition")

d = np.load("ai_dataset.npz", allow_pickle=True)
X, Y, GENRES = d["X"], d["Y"], list(d["genres"])
CHANCE = 100/len(GENRES)

# fixed split (same as Experiment F) so conditions are comparable
rng0 = np.random.RandomState(0)
idx = rng0.permutation(len(X))
c1, c2 = int(len(X)*0.70), int(len(X)*0.85)
tr, va, te = idx[:c1], idx[c1:c2], idx[c2:]
Xva, Yva = torch.tensor(X[va]).to(dev), torch.tensor(Y[va]).to(dev)
Xte, Yte = torch.tensor(X[te]).to(dev), torch.tensor(Y[te]).to(dev)
Ytr = torch.tensor(Y[tr])

mel = torchaudio.transforms.MelSpectrogram(SR, n_fft=1024, hop_length=512, n_mels=64).to(dev)
todb = torchaudio.transforms.AmplitudeToDB().to(dev)
def feats(w): return ((todb(mel(w)) + 40.0)/40.0).unsqueeze(1)

class CNN(nn.Module):
    def __init__(s, ncls):
        super().__init__()
        ch=[1,32,64,128]
        s.blocks = nn.ModuleList([nn.Sequential(
            nn.Conv2d(ch[i],ch[i+1],3,padding=1), nn.BatchNorm2d(ch[i+1]),
            nn.ReLU(), nn.MaxPool2d(2)) for i in range(3)])
        s.head = nn.Linear(ch[-1], ncls)
    def forward(s, w):
        h = feats(w)
        for b in s.blocks: h = b(h)
        return s.head(h.mean(dim=(2,3)))

def train_once(Xt, Yt, seed, epochs=25):
    torch.manual_seed(seed); np.random.seed(seed)
    m = CNN(len(GENRES)).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    Xt, Yt = Xt.to(dev), Yt.to(dev)
    best, bstate = -1, None
    for ep in range(epochs):
        m.train()
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(Xt), 32):
            b = perm[i:i+32]; opt.zero_grad()
            F.cross_entropy(m(Xt[b]), Yt[b]).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            a = (m(Xva).argmax(1) == Yva).float().mean().item()
        if a > best: best, bstate = a, {k:v.detach().clone() for k,v in m.state_dict().items()}
    m.load_state_dict(bstate); m.eval()
    with torch.no_grad():
        pred = torch.cat([m(Xte[i:i+64]).argmax(1) for i in range(0, len(Xte), 64)])
    return (pred == Yte).float().mean().item()*100, m

def learned(model, Xs, Ys, eps, steps=40):
    Xs = torch.tensor(Xs).to(dev); Ys = torch.tensor(Ys).to(dev)
    out = torch.empty_like(Xs)
    for i in range(0, len(Xs), 32):
        x, y = Xs[i:i+32], Ys[i:i+32]
        delta = ((torch.rand_like(x)*2-1)*eps*0.1).requires_grad_(True)
        for _ in range(steps):
            loss = F.cross_entropy(model(torch.clamp(x+delta,-1,1)), y)
            g, = torch.autograd.grad(loss, delta)
            delta = (delta - (eps/8)*g.sign()).clamp(-eps,eps).detach().requires_grad_(True)
        out[i:i+32] = torch.clamp(x+delta,-1,1).detach()
    return out.cpu().numpy()

hd03 = np.load("cache_hd_0.03_tr.npy")
hd30 = np.load("cache_hd_0.30_tr.npy")
eps = float(np.sqrt((X[tr]**2).mean()) / (10**(20.0/20.0)))

conditions = {"clean": X[tr], "HarmonyDagger 0.03": hd03, "HarmonyDagger 0.30": hd30}
runs = {k: [] for k in conditions}; runs["learned (20 dB)"] = []

for seed in range(N_SEEDS):
    print(f"\n--- seed {seed} ---")
    for name, data in conditions.items():
        acc, m = train_once(torch.tensor(data), Ytr, seed)
        runs[name].append(acc)
        print(f"  {name:22s} {acc:5.1f}%")
        if name == "clean":
            ref = m   # generate the learned protection against this seed's own clean model
    lp = learned(ref, X[tr], Y[tr], eps)
    acc, _ = train_once(torch.tensor(lp), Ytr, seed)
    runs["learned (20 dB)"].append(acc)
    print(f"  {'learned (20 dB)':22s} {acc:5.1f}%")

print("\n================ MULTI-SEED RESULTS (mean ± sd over %d seeds) ================" % N_SEEDS)
print(f"{'condition':24s} | {'mean':>6s} | {'sd':>5s} | {'range':>13s}")
print("-"*62)
summary = {}
for k, v in runs.items():
    a = np.array(v)
    summary[k] = dict(mean=round(float(a.mean()),1), sd=round(float(a.std(ddof=1)),1),
                      runs=[round(x,1) for x in v])
    print(f"{k:24s} | {a.mean():5.1f}% | {a.std(ddof=1):4.1f} | {a.min():5.1f}–{a.max():5.1f}%")

# simple significance check vs clean (Welch's t-test, no scipy dependency needed beyond stats)
from scipy import stats
clean = np.array(runs["clean"])
print("\nvs clean baseline (Welch's t-test):")
for k in runs:
    if k == "clean": continue
    t, p = stats.ttest_ind(clean, np.array(runs[k]), equal_var=False)
    verdict = "SIGNIFICANT" if p < 0.05 else "not significant"
    summary[k]["p_vs_clean"] = round(float(p), 4)
    print(f"  {k:24s} p = {p:.4f}   {verdict}")
print(f"\nchance = {CHANCE:.1f}%")
json.dump(dict(chance=CHANCE, n_seeds=N_SEEDS, summary=summary),
          open("results_seeds.json","w"), indent=2)
print("saved results_seeds.json")
