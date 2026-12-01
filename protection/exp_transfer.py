"""
exp_transfer.py -- FINAL REPORT Experiment H: does the learned protection TRANSFER to an architecture
it was never optimized against?

This is the standard critique of adversarial/unlearnable-example protection: the perturbation in
Experiment F was generated white-box (optimized against the same CNN it was evaluated on). A protection
that only defeats the exact model it was built against is of limited practical use, since a real
adversary trains whatever architecture they like.

Protocol:
  1. Train SOURCE model (CNN-A) on clean audio. Generate the protection against CNN-A only.
  2. Train THREE fresh models on that protected data and test each on CLEAN audio:
        - CNN-A   (same architecture)  -> the white-box number, reproduces Experiment F
        - CNN-B   (deeper/wider CNN, different receptive field)
        - CRNN    (conv front-end + bidirectional GRU -- genuinely different inductive bias)
  3. Baselines: each architecture trained on CLEAN data, so the drop is measured per-architecture.

If protection holds for CNN-B and CRNN, it transfers. If only CNN-A collapses, it is white-box only.

Run: py -3.12 exp_transfer.py
"""
import json
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torchaudio
import warnings
warnings.filterwarnings("ignore")

SR = 22050
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0); np.random.seed(0)
print("device:", dev)

d = np.load("ai_dataset.npz", allow_pickle=True)
X, Y, GENRES = d["X"], d["Y"], list(d["genres"])
n = len(X); idx = np.random.permutation(n)
c1, c2 = int(n*0.70), int(n*0.85)
tr, va, te = idx[:c1], idx[c1:c2], idx[c2:]
Xva, Yva = torch.tensor(X[va]).to(dev), torch.tensor(Y[va]).to(dev)
Xte, Yte = torch.tensor(X[te]).to(dev), torch.tensor(Y[te]).to(dev)
Ytr = torch.tensor(Y[tr])
CHANCE = 100/len(GENRES)
print(f"train {len(tr)} / val {len(va)} / test {len(te)} | chance {CHANCE:.1f}%")

mel = torchaudio.transforms.MelSpectrogram(SR, n_fft=1024, hop_length=512, n_mels=64).to(dev)
todb = torchaudio.transforms.AmplitudeToDB().to(dev)
def feats(w): return ((todb(mel(w)) + 40.0)/40.0).unsqueeze(1)


class CNN_A(nn.Module):
    """the architecture the protection is optimized against (same as Experiment F)"""
    def __init__(s, ncls):
        super().__init__()
        ch = [1,32,64,128]
        s.blocks = nn.ModuleList([nn.Sequential(
            nn.Conv2d(ch[i],ch[i+1],3,padding=1), nn.BatchNorm2d(ch[i+1]),
            nn.ReLU(), nn.MaxPool2d(2)) for i in range(3)])
        s.head = nn.Linear(ch[-1], ncls)
    def forward(s, w):
        h = feats(w)
        for b in s.blocks: h = b(h)
        return s.head(h.mean(dim=(2,3)))


class CNN_B(nn.Module):
    """deeper + wider, 5x5 kernels -> different receptive field and capacity"""
    def __init__(s, ncls):
        super().__init__()
        ch = [1,48,96,192,256]
        s.blocks = nn.ModuleList([nn.Sequential(
            nn.Conv2d(ch[i],ch[i+1],5,padding=2), nn.BatchNorm2d(ch[i+1]),
            nn.ReLU(), nn.MaxPool2d(2)) for i in range(4)])
        s.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(ch[-1], ncls))
    def forward(s, w):
        h = feats(w)
        for b in s.blocks: h = b(h)
        return s.head(h.mean(dim=(2,3)))


class CRNN(nn.Module):
    """conv front-end + bidirectional GRU over time: a genuinely different inductive bias"""
    def __init__(s, ncls):
        super().__init__()
        s.conv = nn.Sequential(
            nn.Conv2d(1,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d((2,2)),
            nn.Conv2d(32,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d((2,2)))
        s.gru = nn.GRU(64*16, 96, batch_first=True, bidirectional=True)
        s.head = nn.Linear(96*2, ncls)
    def forward(s, w):
        h = s.conv(feats(w))                 # B,64,16,T'
        B, C, Fr, T = h.shape
        h = h.permute(0,3,1,2).reshape(B, T, C*Fr)
        o, _ = s.gru(h)
        return s.head(o.mean(1))


ARCHS = {"CNN-A (attacked)": CNN_A, "CNN-B (unseen)": CNN_B, "CRNN (unseen)": CRNN}


def train_model(cls, Xt, Yt, tag, epochs=25):
    m = cls(len(GENRES)).to(dev)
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
    acc = (pred == Yte).float().mean().item()*100
    print(f"    [{tag}] clean-test accuracy: {acc:.1f}%")
    return m, acc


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


def snr_of(a, b):
    dd = b - a
    return float(20*np.log10((np.sqrt((a**2).mean())+1e-12)/(np.sqrt((dd**2).mean())+1e-12)))


# 1) source model + protection generated against it only
print("\n[1] training SOURCE model (CNN-A) on clean audio")
src, acc_src_clean = train_model(CNN_A, torch.tensor(X[tr]), Ytr, "CNN-A clean")

eps = float(np.sqrt((X[tr]**2).mean()) / (10**(20.0/20.0)))   # ~20 dB budget, as in Experiment F
print(f"\n[2] generating learned protection against CNN-A only (eps={eps:.5f})")
prot_tr = learned(src, X[tr], Y[tr], eps)
prot_te = learned(src, X[te], Y[te], eps)
snr = snr_of(X[te], prot_te)
print(f"    protection SNR: {snr:.1f} dB")

# 2) train each architecture on clean and on protected
print("\n[3] baselines on CLEAN data")
clean_acc = {}
for name, cls in ARCHS.items():
    if name.startswith("CNN-A"):
        clean_acc[name] = acc_src_clean
        print(f"    [{name} clean] {acc_src_clean:.1f}% (reused source model)")
    else:
        _, a = train_model(cls, torch.tensor(X[tr]), Ytr, f"{name} clean")
        clean_acc[name] = a

print("\n[4] trained on PROTECTED data (protection built against CNN-A only)")
prot_acc = {}
for name, cls in ARCHS.items():
    _, a = train_model(cls, torch.tensor(prot_tr), Ytr, f"{name} protected")
    prot_acc[name] = a

print("\n================ TRANSFER RESULTS ================")
print(f"{'architecture':22s} | {'clean':>7s} | {'protected':>10s} | {'drop':>7s}")
print("-"*56)
res = {}
for name in ARCHS:
    drop = clean_acc[name] - prot_acc[name]
    res[name] = dict(clean=round(clean_acc[name],1), protected=round(prot_acc[name],1),
                     drop=round(drop,1))
    print(f"{name:22s} | {clean_acc[name]:6.1f}% | {prot_acc[name]:9.1f}% | {drop:6.1f}")
print(f"\nchance = {CHANCE:.1f}%   protection SNR = {snr:.1f} dB")
json.dump(dict(chance=CHANCE, snr=round(snr,1), results=res),
          open("results_transfer.json","w"), indent=2)
print("saved results_transfer.json")
