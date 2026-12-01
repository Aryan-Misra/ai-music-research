# Metrics

Shared evaluation code, and the record of which metrics turned out to be measuring the wrong thing.

| Script | What it does |
|---|---|
| `combined_metric.py` | The combined natural-quality score: 0.6 x quality + 0.4 x naturalness, with user-settable weight presets |
| `correlation_analysis.py` | Correlates candidate metrics against each other to find redundancy |
| `dnsmos_all_projects.py` | Runs DNSMOS (ONNX) across every project's audio |
| `metrics_report.py` | Collects results into the report tables |
| `count_datasets.py` | Counts files and estimates clip totals across the datasets |
| `make_diagrams.py` | Pipeline diagrams |

## The metrics used

| Metric | Measures | Used for |
|---|---|---|
| **RMSE** (ms) | timing error vs. the beat grid | alignment |
| **SNR** (dB) | how hidden an added perturbation is; IFPI line is ≥ 20 dB | protection |
| **DNSMOS** (1–5) | predicted human quality rating, no reference needed | all three |
| **cents-off** | pitch deviation from in-key notes | tuning |
| **HNR** (dB) | harmonic energy vs. noise in the gaps between harmonics | tuning |
| **CPP** (dB) | cepstral peak prominence, how sharply periodic | tuning |
| **jitter / shimmer** (%) | pitch / loudness micro-variation | naturalness |
| **classifier accuracy** (%) | whether a model can still learn from protected audio | protection |

## Four metrics that were falsified

This is the most transferable result in the project. Each was adopted because it was standard and
convenient, not because it had been shown to measure the property that mattered.

**1. SNR, for protection.** High SNR means the perturbation is well hidden from human ears. It was
treated as a proxy for protection strength. Experiment F showed hiddenness and protection are
unrelated: HarmonyDagger at 17.2 dB does nothing, while random noise at a *quieter* 20 dB costs the
classifier 9.5 points.

**2. Shimmer, for "AI-ness".** The assumption was that AI over-smooths micro-variation, so shimmer
should collapse in processed audio. It *rose*, 6.49 → 6.82. Voice **conversion** inherits the
source performance's dynamics; over-smoothing belongs to **synthesis** models. There is no single
AI-ness metric: the right measure depends on which kind of model produced the audio.

**3. DNSMOS, for resynthesis damage.** It reported a 9.4 dB HNR degradation as a **0.05 MOS** drop.
Inter-harmonic vocoder noise is not in its training distribution, and it resamples to 16 kHz.
Still usable for relative same-artifact comparisons; not usable as a general quality judge here.

**4. The tuner's own cents-off score.** The worst of the four, and the most instructive. The tuner
measured its output against **its own key estimate**. When that estimate was wrong, it moved notes
toward the wrong scale and then scored itself as improving, reporting success on 6 of 6 clips while
independent measurement showed no improvement at all.

> **The rule that came out of this:** a metric that shares a failure mode with the component it
> evaluates cannot detect that component failing.

Metric 4 is strictly worse than 1–3, because those at least originated outside the system being
measured.

## On the r values

Correlation analysis is why shimmer entered the combined metric and jitter did not. Jitter
correlated **+0.94** with DNSMOS, meaning it carried essentially no new information. Shimmer was
**−0.26**, effectively independent, so it added signal. That reasoning was sound; the underlying
assumption about what shimmer *means* was the part that turned out to be wrong.
