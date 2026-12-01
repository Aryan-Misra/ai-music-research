"""
exp_ai_learning.py -- FINAL REPORT Experiment F: DOES THE PROTECTION ACTUALLY STOP AN AI FROM LEARNING?

This closes the question left open since week 2. Until now we measured the protection's QUALITY COST
(SNR, DNSMOS) but never whether it defeats an AI. Here we build an actual "AI that learns from music"
(a genre classifier over mel-spectrograms) and test protection against it under BOTH threat models:

  Threat model 1 (EVASION):    train the AI on clean audio, test it on protected audio.
                               -> "can protected music fool a model that already learned?"
  Threat model 2 (UNLEARNABLE): train a FRESH AI on protected audio, test it on clean audio.
                               -> "does training on protected music teach the AI nothing?"
                                  This is HarmonyCloak's actual claim.

Protections compared at a MATCHED perturbation budget:
  (a) HarmonyDagger  -- the fixed psychoacoustic method we chose in week 2
  (b) Learned error-minimizing perturbation -- the deep/"unlearnable examples" approach, trained here
      on the GPU. This is the learned protection model.

Run: py -3.12 exp_ai_learning.py
"""
import json, subprocess, sys, os, tempfile
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torchaudio
import soundfile as sf
import warnings
warnings.filterwarnings("ignore")

SR = 22050
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0); np.random.seed(0)
print("device:", dev, "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")

d = np.load("ai_dataset.npz", allow_pickle=True)
X, Y, GENRES = d["X"], d["Y"], list(d["genres"])
print("dataset:", X.shape, "| genres:", GENRES)

n = len(X); idx = np.random.permutation(n)
c1, c2 = int(n*0.70), int(n*0.85)
tr, va, te = idx[:c1], idx[c1:c2], idx[c2:]
Xtr, Ytr = torch.tensor(X[tr]), torch.tensor(Y[tr])
Xva, Yva = torch.tensor(X[va]).to(dev), torch.tensor(Y[va]).to(dev)
Xte, Yte = torch.tensor(X[te]).to(dev), torch.tensor(Y[te]).to(dev)
print(f"train {len(tr)} / val {len(va)} / test {len(te)}")

mel = torchaudio.transforms.MelSpectrogram(sample_rate=SR, n_fft=1024, hop_length=512,
                                           n_mels=64).to(dev)
todb = torchaudio.transforms.AmplitudeToDB().to(dev)

def features(wav):                      # differentiable waveform -> log-mel
    m = todb(mel(wav))
    return ((m + 40.0) / 40.0).unsqueeze(1)

class GenreCNN(nn.Module):
    """The 'AI that learns from music'."""
    def __init__(self, ncls):
        super().__init__()
        ch = [1, 32, 64, 128]
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv2d(ch[i], ch[i+1], 3, padding=1), nn.BatchNorm2d(ch[i+1]),
                          nn.ReLU(), nn.MaxPool2d(2)) for i in range(3)])
        self.head = nn.Linear(ch[-1], ncls)
    def forward(self, wav):
        h = features(wav)
        for b in self.blocks: h = b(h)
        return self.head(h.mean(dim=(2, 3)))

def train_model(Xt, Yt, epochs=25, tag=""):
    """Train a fresh classifier; early-stop on the clean validation set."""
    model = GenreCNN(len(GENRES)).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, best_state = -1, None
    bs = 32
    Xt = Xt.to(dev); Yt = Yt.to(dev)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt), device=dev)
        for i in range(0, len(Xt), bs):
            b = perm[i:i+bs]
            opt.zero_grad()
            loss = F.cross_entropy(model(Xt[b]), Yt[b])
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(Xva).argmax(1) == Yva).float().mean().item()
        if acc > best: best, best_state = acc, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state); model.eval()
    print(f"  [{tag}] best val acc {best*100:.1f}%")
    return model

def acc_of(model, Xs, Ys):
    with torch.no_grad():
        out = []
        for i in range(0, len(Xs), 64):
            out.append(model(Xs[i:i+64]).argmax(1))
        return (torch.cat(out) == Ys).float().mean().item()

def snr_db(clean, pert):
    d = pert - clean
    return float(20*torch.log10((clean.pow(2).mean().sqrt() + 1e-12) /
                                (d.pow(2).mean().sqrt() + 1e-12)))

# ---------------------------------------------------------------- 1) reference AI on clean data
print("\n[1] training the reference AI on CLEAN audio")
ref = train_model(Xtr, Ytr, tag="clean")
acc_clean = acc_of(ref, Xte, Yte)
print(f"    CLEAN test accuracy: {acc_clean*100:.1f}%  (chance = {100/len(GENRES):.1f}%)")

# ---------------------------------------------------------------- 2) HarmonyDagger protection
def harmonydagger_batch(arr, scale="0.03"):
    """Run the real HarmonyDagger tool (installed on py3.14) over a batch of waveforms."""
    out = np.empty_like(arr)
    tmpd = tempfile.mkdtemp()
    fin, fout = os.path.join(tmpd, "i.wav"), os.path.join(tmpd, "o.wav")
    for i, w in enumerate(arr):
        sf.write(fin, w, SR)
        subprocess.run(["py", "-3.14", "-m", "harmonydagger", fin, fout,
                        "--noise-scale", scale, "--adaptive-scaling"], capture_output=True)
        if os.path.exists(fout):
            y, _ = sf.read(fout)
            y = y if y.ndim == 1 else y.mean(1)
            y = y[:arr.shape[1]] if len(y) >= arr.shape[1] else np.pad(y, (0, arr.shape[1]-len(y)))
            out[i] = y.astype(np.float32); os.remove(fout)
        else:
            out[i] = w
        if (i+1) % 50 == 0: print(f"      HarmonyDagger {i+1}/{len(arr)}")
    return out

print("\n[2] generating HarmonyDagger-protected audio (real tool)")
hd_te = torch.tensor(harmonydagger_batch(X[te])).to(dev)
hd_tr = torch.tensor(harmonydagger_batch(X[tr])).to(dev)
snr_hd = snr_db(Xte, hd_te)
print(f"    HarmonyDagger SNR on test set: {snr_hd:.1f} dB")

# ---------------------------------------------------------------- 3) learned protection (GPU)
def learned_perturbation(model, Xs, Ys, eps, steps=40, lr=None):
    """Error-MINIMIZING perturbation (the 'unlearnable examples' / HarmonyCloak idea): make the
    model's loss ~0 so it believes there is nothing to learn. L-inf budget eps, on the waveform."""
    lr = lr or eps/8
    Xs = Xs.clone().to(dev); Ys = Ys.to(dev)
    out = torch.empty_like(Xs)
    for i in range(0, len(Xs), 32):
        x, y = Xs[i:i+32], Ys[i:i+32]
        delta = (torch.rand_like(x)*2-1) * eps * 0.1
        delta.requires_grad_(True)
        for _ in range(steps):
            loss = F.cross_entropy(model(torch.clamp(x+delta, -1, 1)), y)
            g, = torch.autograd.grad(loss, delta)
            delta = (delta - lr*g.sign()).clamp(-eps, eps).detach().requires_grad_(True)
        out[i:i+32] = torch.clamp(x+delta, -1, 1).detach()
    return out

# match the perturbation budget to HarmonyDagger's measured SNR
eps = 0.02
for _ in range(25):
    probe = learned_perturbation(ref, Xte[:32], Yte[:32], eps, steps=5)
    s = snr_db(Xte[:32], probe)
    if abs(s - snr_hd) < 0.4: break
    eps *= 10 ** ((s - snr_hd) / 20.0)
print(f"\n[3] learned protection: eps={eps:.5f} chosen to match SNR {snr_hd:.1f} dB")
lp_te = learned_perturbation(ref, Xte, Yte, eps)
lp_tr = learned_perturbation(ref, Xtr.to(dev), Ytr.to(dev), eps)
snr_lp = snr_db(Xte, lp_te)
print(f"    learned-protection SNR on test set: {snr_lp:.1f} dB")

# ---------------------------------------------------------------- 4) threat model 1: EVASION
print("\n[4] THREAT MODEL 1 - evasion (AI trained on clean, tested on protected)")
acc_ev_hd = acc_of(ref, hd_te, Yte)
acc_ev_lp = acc_of(ref, lp_te, Yte)
print(f"    clean {acc_clean*100:.1f}%  |  HarmonyDagger {acc_ev_hd*100:.1f}%  |  learned {acc_ev_lp*100:.1f}%")

# ---------------------------------------------------------------- 5) threat model 2: UNLEARNABLE
print("\n[5] THREAT MODEL 2 - unlearnable (fresh AI TRAINED on protected, tested on clean)")
m_hd = train_model(hd_tr.cpu(), Ytr, tag="trained-on-HarmonyDagger")
m_lp = train_model(lp_tr.cpu(), Ytr, tag="trained-on-learned")
acc_un_hd = acc_of(m_hd, Xte, Yte)
acc_un_lp = acc_of(m_lp, Xte, Yte)
print(f"    trained on clean -> {acc_clean*100:.1f}%")
print(f"    trained on HarmonyDagger-protected -> {acc_un_hd*100:.1f}%")
print(f"    trained on learned-protected      -> {acc_un_lp*100:.1f}%")

res = dict(n_clips=int(n), genres=GENRES, chance=round(100/len(GENRES),1),
           snr_harmonydagger=round(snr_hd,1), snr_learned=round(snr_lp,1), eps=float(eps),
           acc_clean=round(acc_clean*100,1),
           evasion_harmonydagger=round(acc_ev_hd*100,1), evasion_learned=round(acc_ev_lp*100,1),
           unlearnable_harmonydagger=round(acc_un_hd*100,1), unlearnable_learned=round(acc_un_lp*100,1))
json.dump(res, open("results_ai_learning.json","w"), indent=2)
print("\nsaved results_ai_learning.json")
print(json.dumps(res, indent=2))
