"""
make_figures_kl.py -- figures for Experiments K (the control) and L (HNR).
Kept separate from make_figures.py so each file stays readable. Run after both experiments.
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 140})
NAVY, TEAL, CORAL, GRAY = "#1E2761", "#028090", "#F96167", "#7a7a7a"


# ------------------------------------------------- Fig 6: the control (Experiment K)
def fig_control():
    if not os.path.exists("results_control.json"):
        return
    d = json.load(open("results_control.json"))
    c = d["controls"]
    k_linf, k_rms = "random (matched L-inf)", "random (matched RMS/SNR)"
    labels = ["clean\n(no perturbation)",
              "random noise\nmatched L-inf\n(24.8 dB)",
              "random noise\nmatched POWER\n(20.0 dB)",
              "LEARNED\nperturbation\n(20.3 dB)"]
    means = [d["clean"]["mean"], c[k_linf]["mean"], c[k_rms]["mean"], d["learned"]["mean"]]
    sds = [d["clean"]["sd"], c[k_linf]["sd"], c[k_rms]["sd"], d["learned"]["sd"]]
    cols = [NAVY, "#b8b8b8", GRAY, TEAL]

    fig, ax = plt.subplots(figsize=(9.8, 4.9))
    ax.bar(range(4), means, yerr=sds, capsize=6, color=cols, width=0.58, zorder=3,
           error_kw=dict(ecolor="#333", lw=1.4))
    ax.axhline(d["chance"], color=GRAY, ls=":", lw=1.5, label=f"chance ({d['chance']:.1f}%)")
    for i, (m, sd) in enumerate(zip(means, sds)):
        ax.text(i, m + sd + 1.4, f"{m:.1f}±{sd:.1f}", ha="center", fontsize=9,
                fontweight="bold")

    a = d["attribution"]
    pct_noise = 100 - a["pct_from_optimisation"]
    # brackets drawn in the gutter to the right of the bars so they never sit on a label
    ax.annotate("", xy=(2.40, means[2]), xytext=(2.40, means[0]),
                arrowprops=dict(arrowstyle="<->", color="#777", lw=1.6))
    ax.text(2.48, (means[0] + means[2]) / 2,
            f"noise alone\n−{a['from_magnitude']} pts  ({pct_noise}%)",
            fontsize=8.5, color="#555", va="center")
    ax.annotate("", xy=(3.42, means[3]), xytext=(3.42, means[2]),
                arrowprops=dict(arrowstyle="<->", color=CORAL, lw=1.9))
    ax.text(3.50, (means[2] + means[3]) / 2,
            f"OPTIMIZATION\n−{a['from_optimisation']} pts  ({a['pct_from_optimisation']}%)\n"
            f"p = {c[k_rms]['p_vs_learned']}",
            fontsize=8.5, color=CORAL, fontweight="bold", va="center")

    ax.set_xticks(range(4))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("AI accuracy after training (%)")
    ax.set_title("Is it the optimization, or just the noise?\n(mean ± sd over 5 seeds)",
                 fontweight="bold", pad=12)
    ax.legend(fontsize=8.5, loc="lower left")
    ax.grid(axis="y", alpha=0.25, zorder=0)
    ax.set_xlim(-0.6, 5.4)
    ax.set_ylim(0, 62)
    fig.text(0.5, -0.04, "Equal-power random noise already costs 9.5 points; the optimization adds "
             "11.5 more. Both effects are real.", ha="center", fontsize=8.5, style="italic")
    plt.tight_layout()
    plt.savefig("fig_control.png", bbox_inches="tight")
    plt.close()
    print("fig_control.png")


# ------------------------------------------------- Fig 7: HNR vs DNSMOS (Experiment L)
def fig_hnr():
    if not os.path.exists("results_hnr.json"):
        return
    rows = json.load(open("results_hnr.json"))["rows"]
    labels = ["raw human\ntake", "Knob 1\npitch-corrected", "Knob 2\nmy RVC model"]
    hnr = [r["hnr_db"] for r in rows]
    dns = [3.11, 3.06, 3.13]
    cols = [NAVY, CORAL, TEAL]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.6, 4.4))

    a1.bar(range(3), hnr, color=cols, width=0.55, zorder=3)
    for i, v in enumerate(hnr):
        a1.text(i, v + 0.7, f"{v:.1f} dB", ha="center", fontweight="bold")
    a1.axhline(hnr[0], color=NAVY, ls="--", lw=1.3, label="raw take level")
    a1.annotate("", xy=(1.30, hnr[1]), xytext=(1.30, hnr[0]),
                arrowprops=dict(arrowstyle="<->", color=CORAL, lw=1.9))
    a1.text(1.37, (hnr[0] + hnr[1]) / 2, f"−{hnr[0]-hnr[1]:.1f} dB",
            color=CORAL, fontweight="bold", fontsize=9.5, va="center")
    a1.set_xticks(range(3))
    a1.set_xticklabels(labels, fontsize=8.5)
    a1.set_ylabel("Harmonic-to-Noise Ratio (dB) — higher is cleaner")
    a1.set_title("The metric that FITS the artifact", fontweight="bold", fontsize=10.5)
    a1.set_ylim(0, 46)
    a1.legend(fontsize=8)
    a1.grid(axis="y", alpha=0.25, zorder=0)

    a2.bar(range(3), dns, color=cols, width=0.55, zorder=3)
    for i, v in enumerate(dns):
        a2.text(i, v + 0.005, f"{v:.2f}", ha="center", fontweight="bold")
    a2.set_xticks(range(3))
    a2.set_xticklabels(labels, fontsize=8.5)
    a2.set_ylabel("DNSMOS (1–5)")
    a2.set_title("The metric that does NOT", fontweight="bold", fontsize=10.5)
    a2.set_ylim(2.95, 3.20)
    a2.grid(axis="y", alpha=0.25, zorder=0)

    fig.text(0.5, -0.035, "Same three files. HNR shows a 9.4 dB collapse and a full repair; "
             "DNSMOS reports the identical degradation as 0.05 MOS.",
             ha="center", fontsize=8.5, style="italic")
    plt.tight_layout()
    plt.savefig("fig_hnr.png", bbox_inches="tight")
    plt.close()
    print("fig_hnr.png")


for f in (fig_control, fig_hnr):
    try:
        f()
    except Exception as e:
        print(f"{f.__name__} skipped: {e}")
