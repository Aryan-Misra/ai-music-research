"""
make_figures.py -- publication-style figures for the final report (Experiments E, F, H, I).
Run after the experiments; writes fig_*.png.
"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 140})
NAVY, TEAL, CORAL, GRAY = "#1E2761", "#028090", "#F96167", "#7a7a7a"


# ---------------------------------------------------------------- Fig 1: protection efficacy
def fig_protection():
    r = json.load(open("results_ai_learning_v2.json"))["results"]
    chance = json.load(open("results_ai_learning_v2.json"))["chance"]
    clean = r["clean"]["acc"]
    labels = ["HarmonyDagger\n17.2 dB\n(barely audible)", "HarmonyDagger\n9.3 dB\n(clearly audible)",
              "Learned\n20.3 dB\n(inaudible)", "Learned\n22.8 dB", "Learned\n27.4 dB"]
    vals = [r["harmonydagger_0.03"]["acc"], r["harmonydagger_0.30"]["acc"],
            r["learned_17.2"]["acc"], r["learned_20.0"]["acc"], r["learned_25.0"]["acc"]]
    cols = [CORAL, CORAL, TEAL, TEAL, TEAL]

    fig, ax = plt.subplots(figsize=(8, 4.6))
    bars = ax.bar(range(len(vals)), vals, color=cols, width=0.62, zorder=3)
    ax.axhline(clean, color=NAVY, ls="--", lw=1.6, zorder=4,
               label=f"clean baseline ({clean:.1f}%) — no protection")
    ax.axhline(chance, color=GRAY, ls=":", lw=1.6, zorder=4,
               label=f"chance ({chance:.1f}%) — learned nothing")
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+1.2, f"{v:.1f}%", ha="center", fontweight="bold")
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("AI accuracy after training on protected audio\n(lower = better protection)")
    ax.set_title("Does the protection stop an AI from learning?", fontweight="bold", pad=12)
    ax.set_ylim(0, 62); ax.legend(loc="upper right", fontsize=8.5, framealpha=0.95)
    ax.grid(axis="y", alpha=0.25, zorder=0)
    fig.text(0.5, -0.02, "Psychoacoustic cloaking fails at any volume; the learned perturbation "
             "reaches near-chance while remaining inaudible.", ha="center", fontsize=8.5, style="italic")
    plt.tight_layout(); plt.savefig("fig_protection_efficacy.png", bbox_inches="tight"); plt.close()
    print("fig_protection_efficacy.png")


# ---------------------------------------------------------------- Fig 2: transfer
def fig_transfer():
    if not os.path.exists("results_transfer.json"): return
    d = json.load(open("results_transfer.json")); r = d["results"]
    names = list(r.keys())
    clean = [r[k]["clean"] for k in names]
    prot = [r[k]["protected"] for k in names]
    x = np.arange(len(names)); w = 0.36
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.bar(x-w/2, clean, w, label="trained on clean audio", color=NAVY, zorder=3)
    ax.bar(x+w/2, prot, w, label="trained on protected audio", color=TEAL, zorder=3)
    for i,(c,p) in enumerate(zip(clean, prot)):
        ax.text(i-w/2, c+1, f"{c:.1f}", ha="center", fontsize=8.5)
        ax.text(i+w/2, p+1, f"{p:.1f}", ha="center", fontsize=8.5, fontweight="bold")
        ax.annotate("", xy=(i+w/2, p), xytext=(i+w/2, c),
                    arrowprops=dict(arrowstyle="<->", color=CORAL, lw=1.3))
        ax.text(i+w/2+0.06, (c+p)/2, f"−{c-p:.1f}", color=CORAL, fontsize=8.5, fontweight="bold")
    ax.axhline(d["chance"], color=GRAY, ls=":", lw=1.5, label=f"chance ({d['chance']:.1f}%)")
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("accuracy on clean test audio (%)")
    ax.set_title(f"Does the protection transfer to unseen architectures?  (SNR {d['snr']} dB)",
                 fontweight="bold", pad=12)
    ax.legend(fontsize=8.5); ax.grid(axis="y", alpha=0.25, zorder=0); ax.set_ylim(0, 68)
    fig.text(0.5, -0.02, "Protection was optimized against CNN-A only, yet damages architectures "
             "it never saw — including a recurrent CRNN.", ha="center", fontsize=8.5, style="italic")
    plt.tight_layout(); plt.savefig("fig_transfer.png", bbox_inches="tight"); plt.close()
    print("fig_transfer.png")


# ---------------------------------------------------------------- Fig 3: robustness
def fig_robustness():
    if not os.path.exists("results_robustness.json"): return
    d = json.load(open("results_robustness.json"))
    clean, prot = d["clean"], d["protected"]
    names = ["no attack"] + list(d["attacks"].keys())
    vals = [prot] + list(d["attacks"].values())
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    cols = [TEAL] + [CORAL if v > prot + (clean-prot)*0.5 else TEAL for v in vals[1:]]
    bars = ax.bar(range(len(vals)), vals, color=cols, width=0.6, zorder=3)
    ax.axhline(clean, color=NAVY, ls="--", lw=1.6, label=f"unprotected baseline ({clean:.1f}%)")
    ax.axhline(d["chance"], color=GRAY, ls=":", lw=1.5, label=f"chance ({d['chance']:.1f}%)")
    for b,v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+1, f"{v:.1f}%", ha="center", fontsize=8.5,
                fontweight="bold")
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=8.5, rotation=15, ha="right")
    ax.set_ylabel("AI accuracy after training (%)")
    ax.set_title("Can the protection be removed by purification attacks?", fontweight="bold", pad=12)
    ax.legend(fontsize=8.5); ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.set_ylim(0, max(clean, max(vals))+10)
    fig.text(0.5, -0.04, "Bars near the dashed line mean the attack recovered the AI's ability to "
             "learn, i.e. the protection was stripped.", ha="center", fontsize=8.5, style="italic")
    plt.tight_layout(); plt.savefig("fig_robustness.png", bbox_inches="tight"); plt.close()
    print("fig_robustness.png")


# ---------------------------------------------------------------- Fig 4: alignment
def fig_alignment():
    if not os.path.exists("results_lstm.json"): return
    d = json.load(open("results_lstm.json"))
    names = ["do nothing\n(corrupted)", "nearest-neighbor\nsnap", "trained LSTM"]
    vals = [d["rmse_nothing"], d["rmse_nn"], d["rmse_lstm"]]
    cols = [GRAY, CORAL, TEAL]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    bars = ax.bar(range(3), vals, color=cols, width=0.55, zorder=3)
    ax.axhline(d["rmse_nothing"], color=NAVY, ls="--", lw=1.4,
               label="doing nothing (baseline)")
    for b,v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+1.5, f"{v:.1f} ms", ha="center", fontweight="bold")
    ax.set_xticks(range(3)); ax.set_xticklabels(names, fontsize=9)
    ax.set_ylabel("timing error, RMSE (ms) — lower is better")
    ax.set_title("Beat alignment at realistic corruption (±150 ms)", fontweight="bold", pad=12)
    ax.legend(fontsize=8.5); ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.set_ylim(0, max(vals)*1.25)
    fig.text(0.5, -0.03, "The rule-based heuristic makes timing WORSE than doing nothing; "
             "only the learned model improves it.", ha="center", fontsize=8.5, style="italic")
    plt.tight_layout(); plt.savefig("fig_alignment.png", bbox_inches="tight"); plt.close()
    print("fig_alignment.png")


# ---------------------------------------------------------------- Fig 5: multi-seed with error bars
def fig_seeds():
    if not os.path.exists("results_seeds.json"): return
    d = json.load(open("results_seeds.json")); s = d["summary"]
    order = ["clean", "HarmonyDagger 0.03", "HarmonyDagger 0.30", "learned (20 dB)"]
    order = [k for k in order if k in s]
    means = [s[k]["mean"] for k in order]
    sds = [s[k]["sd"] for k in order]
    cols = [NAVY, CORAL, CORAL, TEAL]
    labels = ["clean\n(no protection)", "HarmonyDagger\n0.03 (quiet)",
              "HarmonyDagger\n0.30 (loud)", "learned\n(20 dB)"][:len(order)]

    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    bars = ax.bar(range(len(order)), means, yerr=sds, capsize=6, color=cols,
                  width=0.6, zorder=3, error_kw=dict(ecolor="#333", lw=1.4))
    # scatter the individual runs
    for i, k in enumerate(order):
        pts = s[k]["runs"]
        ax.scatter([i]*len(pts), pts, color="white", edgecolor="#333",
                   s=22, zorder=5, linewidth=0.9)
    ax.axhline(d["chance"], color=GRAY, ls=":", lw=1.5, label=f"chance ({d['chance']:.1f}%)")
    for i,(m,sd) in enumerate(zip(means, sds)):
        ax.text(i, m+sd+1.6, f"{m:.1f}±{sd:.1f}", ha="center", fontsize=9, fontweight="bold")
    # p-values, drawn INSIDE the bar in white for contrast
    for i, k in enumerate(order):
        if "p_vs_clean" in s[k]:
            p = s[k]["p_vs_clean"]
            txt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
            sig = "SIGNIFICANT" if p < 0.05 else "not significant"
            ax.text(i, 4.5, f"{txt}\n{sig}", ha="center", fontsize=8.5,
                    color="white", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.3", fc="#00000055", ec="none"))
    ax.set_xticks(range(len(order))); ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("AI accuracy after training (%)")
    ax.set_title(f"Protection efficacy with statistical confidence\n"
                 f"(mean ± sd over {d['n_seeds']} seeds; dots = individual runs)",
                 fontweight="bold", pad=12)
    ax.legend(fontsize=8.5, loc="upper right"); ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.set_ylim(0, max(m+sd for m,sd in zip(means,sds))+12)
    fig.text(0.5, -0.03, "HarmonyDagger overlaps the clean baseline across seeds (no real effect); "
             "the learned protection separates cleanly.", ha="center", fontsize=8.5, style="italic")
    plt.tight_layout(); plt.savefig("fig_seeds.png", bbox_inches="tight"); plt.close()
    print("fig_seeds.png")


for f in (fig_protection, fig_transfer, fig_robustness, fig_alignment, fig_seeds):
    try: f()
    except Exception as e: print(f"{f.__name__} skipped: {e}")
