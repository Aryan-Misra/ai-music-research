"""
exp_robustness.py -- FINAL REPORT Experiment I: can the protection be REMOVED?

This is the second standard critique of audio protection, and the open question flagged in the code
survey: De-AntiFake (ICML 2025) showed that determined attackers can often "purify" protected audio --
strip the perturbation and train on it anyway. A protection that dies to an MP3 re-encode is not a
protection.

Protocol: generate the learned protection, then apply realistic purification attacks an adversary would
actually use, retrain a fresh AI on the purified audio, and test on clean audio.

Attacks tested (all cheap, all things a scraper would plausibly do anyway):
  - MP3 re-encode (64 kbps)   : lossy codec, the single most likely real-world transform
  - resample 22.05k -> 16k -> 22.05k : standard preprocessing for most audio models
  - low-pass filter (7 kHz)   : discards high-frequency content where perturbations often hide
  - light additive noise      : crude denoise-by-drowning
  - quantization to 8-bit     : aggressive bit-depth reduction

If accuracy recovers toward the clean baseline after an attack, the protection was removable.

Run: py -3.12 exp_robustness.py
"""
import json, os, subprocess, tempfile
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torchaudio, soundfile as sf
from scipy.signal import butter, sosfilt, resample_poly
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

def train_model(Xt, Yt, tag, epochs=25):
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
    acc = (pred == Yte).float().mean().item()*100
    print(f"    [{tag}] {acc:.1f}%")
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

# ---------------- purification attacks ----------------
def atk_mp3(arr, kbps=64):
    """re-encode through MP3 -- the most realistic transform"""
    out = np.empty_like(arr)
    tmpd = tempfile.mkdtemp()
    w, m = os.path.join(tmpd,"a.wav"), os.path.join(tmpd,"a.mp3")
    ok = 0
    for i, x in enumerate(arr):
        sf.write(w, x, SR)
        r = subprocess.run(["ffmpeg","-y","-i",w,"-b:a",f"{kbps}k",m],
                           capture_output=True)
        if r.returncode == 0 and os.path.exists(m):
            r2 = subprocess.run(["ffmpeg","-y","-i",m,"-ar",str(SR),"-ac","1",w+"2.wav"],
                                capture_output=True)
            if r2.returncode == 0:
                y,_ = sf.read(w+"2.wav")
                y = y if y.ndim==1 else y.mean(1)
                y = y[:arr.shape[1]] if len(y)>=arr.shape[1] else np.pad(y,(0,arr.shape[1]-len(y)))
                out[i]=y.astype(np.float32); ok+=1; continue
        out[i]=x
    print(f"      (mp3: {ok}/{len(arr)} succeeded)")
    return out

def atk_resample(arr):
    out = np.empty_like(arr)
    for i,x in enumerate(arr):
        d16 = resample_poly(x, 16000, SR)
        back = resample_poly(d16, SR, 16000)
        back = back[:arr.shape[1]] if len(back)>=arr.shape[1] else np.pad(back,(0,arr.shape[1]-len(back)))
        out[i]=back.astype(np.float32)
    return out

def atk_lowpass(arr, cut=7000):
    sos = butter(6, cut, btype='low', fs=SR, output='sos')
    return np.array([sosfilt(sos,x).astype(np.float32) for x in arr])

def atk_noise(arr, snr_db=25):
    out = np.empty_like(arr)
    rng = np.random.default_rng(0)
    for i,x in enumerate(arr):
        p = np.sqrt((x**2).mean())/(10**(snr_db/20))
        out[i] = (x + rng.normal(0,p,len(x))).astype(np.float32)
    return out

def atk_quantise(arr, bits=8):
    q = 2**(bits-1)
    return np.array([(np.round(x*q)/q).astype(np.float32) for x in arr])

ATTACKS = {"MP3 64 kbps": atk_mp3, "resample 16k": atk_resample,
           "low-pass 7 kHz": atk_lowpass, "add noise 25 dB": atk_noise,
           "8-bit quantize": atk_quantise}

print("\n[1] clean baseline")
ref, acc_clean = train_model(torch.tensor(X[tr]), Ytr, "clean")

eps = float(np.sqrt((X[tr]**2).mean()) / (10**(20.0/20.0)))
print(f"\n[2] generating learned protection (eps={eps:.5f})")
prot_tr = learned(ref, X[tr], Y[tr], eps)
prot_te = learned(ref, X[te], Y[te], eps)
_, acc_prot = train_model(torch.tensor(prot_tr), Ytr, "protected (no attack)")

print("\n[3] purification attacks applied to the PROTECTED training data")
res = {}
for name, fn in ATTACKS.items():
    print(f"    applying: {name}")
    pur = fn(prot_tr)
    _, a = train_model(torch.tensor(pur), Ytr, f"protected + {name}")
    res[name] = round(a,1)

print("\n================ ROBUSTNESS RESULTS ================")
print(f"clean baseline            : {acc_clean:.1f}%")
print(f"protected (no attack)     : {acc_prot:.1f}%")
for k,v in res.items():
    recov = (v - acc_prot) / max(1e-6, (acc_clean - acc_prot)) * 100
    print(f"protected + {k:20s}: {v:5.1f}%   ({recov:+.0f}% of protection removed)")
print(f"\nchance = {CHANCE:.1f}%")
json.dump(dict(chance=CHANCE, clean=round(acc_clean,1), protected=round(acc_prot,1),
               attacks=res), open("results_robustness.json","w"), indent=2)
print("saved results_robustness.json")
