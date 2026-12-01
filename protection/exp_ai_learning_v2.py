"""
exp_ai_learning_v2.py -- FINAL REPORT Experiment F (definitive version).

DOES AUDIO PROTECTION ACTUALLY STOP AN AI FROM LEARNING?

Improvements over v1 (which had a methodological flaw -- the two methods were compared at different
perturbation budgets, 17.2 dB vs 11.5 dB SNR):
  1. SNR is now matched ANALYTICALLY. For L-inf PGD with sign steps the perturbation saturates near
     +/-eps, so rms(delta) ~ eps and  eps = rms(signal) / 10^(SNR/20).  Verified after generation.
  2. HarmonyDagger is tested at TWO noise levels (quiet 0.03 and very loud 0.30) to answer whether it
     fails because it is too quiet, or because its noise is the wrong KIND of noise.
  3. The learned protection is swept across THREE perceptual budgets to produce a
     protection-vs-perceptibility tradeoff curve.
  4. Protected audio is cached to disk so runs are repeatable without regenerating.

Threat model reported: UNLEARNABLE (train a fresh AI on protected audio, test on clean) -- this is
HarmonyCloak's actual claim. Lower accuracy = better protection. Chance = 12.5%.

Run: py -3.12 exp_ai_learning_v2.py
"""
import os, sys, json, subprocess, tempfile
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torchaudio, soundfile as sf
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
print(f"train {len(tr)} / val {len(va)} / test {len(te)} | chance {100/len(GENRES):.1f}%")

mel = torchaudio.transforms.MelSpectrogram(SR, n_fft=1024, hop_length=512, n_mels=64).to(dev)
todb = torchaudio.transforms.AmplitudeToDB().to(dev)
def features(w): return ((todb(mel(w)) + 40.0)/40.0).unsqueeze(1)

class GenreCNN(nn.Module):
    def __init__(s, ncls):
        super().__init__()
        ch = [1,32,64,128]
        s.blocks = nn.ModuleList([nn.Sequential(
            nn.Conv2d(ch[i],ch[i+1],3,padding=1), nn.BatchNorm2d(ch[i+1]),
            nn.ReLU(), nn.MaxPool2d(2)) for i in range(3)])
        s.head = nn.Linear(ch[-1], ncls)
    def forward(s, w):
        h = features(w)
        for b in s.blocks: h = b(h)
        return s.head(h.mean(dim=(2,3)))

def train_model(Xt, Yt, tag, epochs=25):
    m = GenreCNN(len(GENRES)).to(dev)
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
        out = torch.cat([m(Xte[i:i+64]).argmax(1) for i in range(0, len(Xte), 64)])
    acc = (out == Yte).float().mean().item()*100
    print(f"    [{tag}] clean-test accuracy: {acc:.1f}%")
    return m, acc

def snr_of(clean, pert):
    dd = pert - clean
    return float(20*np.log10((np.sqrt((clean**2).mean())+1e-12)/(np.sqrt((dd**2).mean())+1e-12)))

# ---------------------------------------------------------------- HarmonyDagger (cached)
def _protect_one(args):
    """Protect a single clip via HarmonyDagger's per-file mode (batch/directory mode is broken in
    v0.4.0: it always passes a 'workers' kwarg that batch_process() does not accept)."""
    i, w, scale, tmpd = args
    fin = os.path.join(tmpd, f"i{i:05d}.wav")
    fout = os.path.join(tmpd, f"o{i:05d}.wav")
    sf.write(fin, w, SR)
    subprocess.run(["py", "-3.14", "-m", "harmonydagger", fin, fout,
                    "--noise-scale", str(scale), "--adaptive-scaling"],
                   capture_output=True)
    res = None
    if os.path.exists(fout):
        y, _ = sf.read(fout)
        y = y if y.ndim == 1 else y.mean(1)
        y = y[:len(w)] if len(y) >= len(w) else np.pad(y, (0, len(w)-len(y)))
        res = y.astype(np.float32)
        os.remove(fout)
    os.remove(fin)
    return i, res


def harmonydagger(arr, scale, cache, workers=6):
    """Protect a batch by running many per-file HarmonyDagger calls concurrently."""
    if os.path.exists(cache):
        print(f"    (cached) {cache}")
        return np.load(cache)
    from concurrent.futures import ThreadPoolExecutor
    tmpd = tempfile.mkdtemp()
    out = np.empty_like(arr)
    miss = 0
    jobs = [(i, arr[i], scale, tmpd) for i in range(len(arr))]
    done = 0
    print(f"    HarmonyDagger @{scale} on {len(arr)} clips with {workers} workers...")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, res in ex.map(_protect_one, jobs):
            if res is None:
                out[i] = arr[i]; miss += 1
            else:
                out[i] = res
            done += 1
            if done % 200 == 0:
                print(f"      {done}/{len(arr)}")
    if miss:
        print(f"    WARNING: {miss}/{len(arr)} clips failed (left unprotected)")
    # sanity: protection must actually change the audio
    chk = snr_of(arr[:20], out[:20])
    print(f"    verify: SNR on first 20 clips = {chk:.1f} dB")
    if chk > 60:
        raise RuntimeError(f"HarmonyDagger produced (near-)identical audio (SNR {chk:.1f} dB) - aborting")
    np.save(cache, out)
    return out

# ---------------------------------------------------------------- learned protection
def learned(model, Xs, Ys, eps, steps=40):
    Xs = torch.tensor(Xs).to(dev); Ys = torch.tensor(Ys).to(dev)
    out = torch.empty_like(Xs)
    for i in range(0, len(Xs), 32):
        x, y = Xs[i:i+32], Ys[i:i+32]
        delta = ((torch.rand_like(x)*2-1)*eps*0.1).requires_grad_(True)
        for _ in range(steps):
            loss = F.cross_entropy(model(torch.clamp(x+delta,-1,1)), y)   # error-MINIMIZING
            g, = torch.autograd.grad(loss, delta)
            delta = (delta - (eps/8)*g.sign()).clamp(-eps,eps).detach().requires_grad_(True)
        out[i:i+32] = torch.clamp(x+delta,-1,1).detach()
    return out.cpu().numpy()

def eps_for_snr(sig, target_db):
    """analytic: L-inf PGD saturates near +/-eps so rms(delta) ~ eps"""
    return float(np.sqrt((sig**2).mean()) / (10**(target_db/20.0)))

results = {}
print("\n[1] reference AI on CLEAN audio")
ref, acc_clean = train_model(torch.tensor(X[tr]), Ytr, "clean")
results["clean"] = dict(snr=None, acc=round(acc_clean,1))

print("\n[2] HarmonyDagger at two noise levels")
for scale in ["0.03", "0.30"]:
    prot_tr = harmonydagger(X[tr], scale, f"cache_hd_{scale}_tr.npy")
    prot_te = harmonydagger(X[te], scale, f"cache_hd_{scale}_te.npy")
    s = snr_of(X[te], prot_te)
    _, acc = train_model(torch.tensor(prot_tr), Ytr, f"HarmonyDagger@{scale} ({s:.1f} dB)")
    results[f"harmonydagger_{scale}"] = dict(snr=round(s,1), acc=round(acc,1))

print("\n[3] learned protection swept across perceptual budgets")
for target in [17.2, 20.0, 25.0]:
    eps = eps_for_snr(X[tr], target)
    lp_tr = learned(ref, X[tr], Y[tr], eps)
    lp_te = learned(ref, X[te], Y[te], eps)
    s = snr_of(X[te], lp_te)
    _, acc = train_model(torch.tensor(lp_tr), Ytr, f"learned@{target}dB (actual {s:.1f} dB)")
    results[f"learned_{target}"] = dict(target_snr=target, snr=round(s,1), acc=round(acc,1))

print("\n================ SUMMARY (unlearnable threat model) ================")
print(f"{'condition':32s} | {'SNR (dB)':>9s} | {'AI accuracy':>11s}")
print("-"*60)
for k, v in results.items():
    print(f"{k:32s} | {str(v['snr']) if v['snr'] is not None else '   —':>9s} | {v['acc']:>10.1f}%")
print(f"\nchance = {100/len(GENRES):.1f}%   (lower accuracy = better protection)")
json.dump(dict(chance=100/len(GENRES), n_clips=int(n), results=results),
          open("results_ai_learning_v2.json","w"), indent=2)
print("saved results_ai_learning_v2.json")
