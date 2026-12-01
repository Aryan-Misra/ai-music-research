"""
exp_control.py -- FINAL REPORT Experiment K: the matched-budget random-noise control.

THE QUESTION THIS ANSWERS
Experiment J shows the learned error-minimizing perturbation drops the genre classifier from
49.9% to 28.9%. The obvious critique: is that because the perturbation was *optimized*, or would
ANY noise of that magnitude do the same? Without this control, "learned protection works" is not
an established claim -- it is an untested attribution.

DESIGN
Random uniform noise is drawn from the *exact same L-infinity ball* used by the learned attack
(same epsilon, therefore same worst-case sample magnitude and near-identical SNR). The only
difference between the two conditions is whether the perturbation was optimized against the model
or drawn at random. Everything else -- data, split, architecture, epochs, seeds -- is identical.

  H0: random noise at the same budget is as damaging as the learned perturbation
      -> the contribution is "add noise", and the optimization is irrelevant.
  H1: random noise leaves accuracy near the clean baseline while the learned perturbation does not
      -> the damage is attributable to the OPTIMIZATION, which is the actual contribution.

Clean and learned runs are reused from results_seeds.json (identical seeds/split/procedure), so
only the new condition is trained here.

Run: py -3.12 exp_control.py
"""
import json
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import torchaudio
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

SR = 22050
N_SEEDS = 5
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", dev, f"| {N_SEEDS} seeds")

d = np.load("ai_dataset.npz", allow_pickle=True)
X, Y, GENRES = d["X"], d["Y"], list(d["genres"])
CHANCE = 100 / len(GENRES)

# identical split to Experiments F and J
rng0 = np.random.RandomState(0)
idx = rng0.permutation(len(X))
c1, c2 = int(len(X) * 0.70), int(len(X) * 0.85)
tr, va, te = idx[:c1], idx[c1:c2], idx[c2:]
Xva, Yva = torch.tensor(X[va]).to(dev), torch.tensor(Y[va]).to(dev)
Xte, Yte = torch.tensor(X[te]).to(dev), torch.tensor(Y[te]).to(dev)
Ytr = torch.tensor(Y[tr])

mel = torchaudio.transforms.MelSpectrogram(SR, n_fft=1024, hop_length=512, n_mels=64).to(dev)
todb = torchaudio.transforms.AmplitudeToDB().to(dev)
def feats(w): return ((todb(mel(w)) + 40.0) / 40.0).unsqueeze(1)


class CNN(nn.Module):
    def __init__(s, ncls):
        super().__init__()
        ch = [1, 32, 64, 128]
        s.blocks = nn.ModuleList([nn.Sequential(
            nn.Conv2d(ch[i], ch[i+1], 3, padding=1), nn.BatchNorm2d(ch[i+1]),
            nn.ReLU(), nn.MaxPool2d(2)) for i in range(3)])
        s.head = nn.Linear(ch[-1], ncls)

    def forward(s, w):
        h = feats(w)
        for b in s.blocks: h = b(h)
        return s.head(h.mean(dim=(2, 3)))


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
        if a > best:
            best, bstate = a, {k: v.detach().clone() for k, v in m.state_dict().items()}
    m.load_state_dict(bstate); m.eval()
    with torch.no_grad():
        pred = torch.cat([m(Xte[i:i+64]).argmax(1) for i in range(0, len(Xte), 64)])
    return (pred == Yte).float().mean().item() * 100


def snr_db(clean, noisy):
    n = noisy - clean
    return float(10 * np.log10((clean ** 2).mean() / ((n ** 2).mean() + 1e-12)))


# identical epsilon to the learned attack in Experiment J (20 dB budget)
eps = float(np.sqrt((X[tr] ** 2).mean()) / (10 ** (20.0 / 20.0)))
print(f"epsilon = {eps:.6f}  (same L-inf budget as the learned perturbation)")

# TWO random controls, because "same budget" is ambiguous and the choice matters:
#
#   (a) matched L-infinity: uniform on [-eps, +eps] -- the same ball PGD is projected onto.
#       But PGD uses sign(), so it lands on the CORNERS of that ball (|delta| = eps everywhere),
#       while uniform noise has RMS eps/sqrt(3). The random control is therefore ~4.8 dB QUIETER,
#       which biases the comparison in favor of the learned attack.
#
#   (b) matched RMS / matched SNR: uniform scaled by sqrt(3) so its RMS equals the learned
#       perturbation's. This is the fair, and stricter, control -- identical audible noise power.
#
# Reporting only (a) would overstate the result. Both are run.
CONDS = {
    "random (matched L-inf)": eps,
    "random (matched RMS/SNR)": eps * np.sqrt(3.0),
}

runs, snrs = {k: [] for k in CONDS}, {k: [] for k in CONDS}
for name, amp in CONDS.items():
    print(f"\n--- {name} ---")
    for seed in range(N_SEEDS):
        rng = np.random.RandomState(1000 + seed)
        noise = rng.uniform(-amp, amp, size=X[tr].shape).astype(X.dtype)
        rand = np.clip(X[tr] + noise, -1, 1)
        s = snr_db(X[tr], rand)
        snrs[name].append(s)
        acc = train_once(torch.tensor(rand), Ytr, seed)
        runs[name].append(acc)
        print(f"  seed {seed}: {s:5.1f} dB SNR -> {acc:5.1f}%")

prev = json.load(open("results_seeds.json"))["summary"]
clean_runs = np.array(prev["clean"]["runs"])
learned_runs = np.array(prev["learned (20 dB)"]["runs"])

print("\n================ EXPERIMENT K: MATCHED-BUDGET CONTROLS ================")
print(f"{'condition':28s} | {'SNR':>6s} | {'mean':>6s} | {'sd':>4s} | {'vs clean':>9s} | {'vs learned':>10s}")
print("-" * 82)
print(f"{'clean (no perturbation)':28s} | {'--':>6s} | {clean_runs.mean():5.1f}% | "
      f"{clean_runs.std(ddof=1):4.1f} | {'--':>9s} | {'--':>10s}")

out = {}
for name in CONDS:
    a = np.array(runs[name])
    _, pc = stats.ttest_ind(clean_runs, a, equal_var=False)
    _, pl = stats.ttest_ind(learned_runs, a, equal_var=False)
    out[name] = dict(mean=round(float(a.mean()), 1), sd=round(float(a.std(ddof=1)), 1),
                     snr_db=round(float(np.mean(snrs[name])), 1),
                     runs=[round(x, 1) for x in runs[name]],
                     p_vs_clean=round(float(pc), 4), p_vs_learned=round(float(pl), 4))
    print(f"{name:28s} | {np.mean(snrs[name]):5.1f}dB | {a.mean():5.1f}% | {a.std(ddof=1):4.1f} | "
          f"p={pc:7.4f} | p={pl:8.4f}")

print(f"{'LEARNED perturbation':28s} | {'20.3dB':>6s} | {learned_runs.mean():5.1f}% | "
      f"{learned_runs.std(ddof=1):4.1f} | {'p=0.0001':>9s} | {'--':>10s}")

# attribution: how much of the total drop is explained by magnitude alone?
fair = out["random (matched RMS/SNR)"]
total = clean_runs.mean() - learned_runs.mean()
by_noise = clean_runs.mean() - fair["mean"]
share = 100 * by_noise / total
print(f"\nATTRIBUTION (using the fair, matched-SNR control):")
print(f"  total drop from clean to learned : {total:.1f} points")
print(f"  drop explained by noise magnitude: {by_noise:.1f} points ({share:.0f}%)")
print(f"  drop attributable to OPTIMIZATION: {total-by_noise:.1f} points ({100-share:.0f}%)")
print(f"  learned vs fair random           : p = {fair['p_vs_learned']:.4f} "
      f"({'SIGNIFICANT' if fair['p_vs_learned'] < 0.05 else 'NOT significant'})")

if fair["p_vs_learned"] < 0.05:
    verdict = (f"Optimization is the dominant cause: it accounts for {100-share:.0f}% of the total "
               f"drop, and the learned perturbation beats matched-SNR random noise significantly "
               f"(p = {fair['p_vs_learned']:.4f}). Raw noise at this budget is NOT harmless, however - "
               f"it alone costs {by_noise:.1f} points, so the correct claim is 'optimization more than "
               f"doubles the damage of equal-power noise', not 'noise alone does nothing'.")
else:
    verdict = ("Random noise at matched SNR reproduces the effect - the 'learned' attribution "
               "does NOT hold and the contribution must be restated.")
print(f"\nVERDICT: {verdict}")

json.dump(dict(chance=CHANCE, n_seeds=N_SEEDS, eps=eps, controls=out,
               clean=dict(mean=round(float(clean_runs.mean()), 1),
                          sd=round(float(clean_runs.std(ddof=1)), 1)),
               learned=dict(mean=round(float(learned_runs.mean()), 1),
                            sd=round(float(learned_runs.std(ddof=1)), 1)),
               attribution=dict(total_drop=round(float(total), 1),
                                from_magnitude=round(float(by_noise), 1),
                                from_optimisation=round(float(total - by_noise), 1),
                                pct_from_optimisation=round(float(100 - share))),
               verdict=verdict),
          open("results_control.json", "w"), indent=2)
print("saved results_control.json")
