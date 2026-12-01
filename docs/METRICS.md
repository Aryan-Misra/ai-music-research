# Metrics — quantifying every project (so it's science, not "trust my ears")

Core point from the meeting: every claim has to be shown through a **known, named metric**, logged in a
**data table** and a **plot**, so someone who doesn't trust my ears can still see it. This doc identifies
the metric for each project, shows the numbers we can compute now, and flags what's next.

---

# 🎵 BEAT ALIGNING — metric: RMSE (Root-Mean-Square Error, in ms)

**The metric:** RMSE between the tool's output timing and the ground-truth ("gold standard") timing,
in milliseconds. (You asked "is it RMS / MSE?" — yes, RMSE is the standard alignment-error metric. MSE
is the same thing un-square-rooted; RMSE is in ms so it's readable.)

**How I measured it (gold-standard test):** take a vocal with its notes perfectly on the grid = the gold
standard. Knock the timing off by known amounts (±50 ms). Run the tool at each strength. Measure RMSE
back to the gold standard. Data (plot: `beat_alignment_rmse.png`):

| strength | RMSE to gold standard (ms) |
|---|---|
| 0.00 | 29.7 |
| 0.25 | 22.3 |
| 0.50 | 14.9 |
| 0.75 |  7.4 |
| 1.00 |  0.0 |

**Why this matters / future:** this is exactly the "get closest to the gold standard, measured as RMSE"
idea — so the next step is an **AI model that auto-tunes the strength to minimize RMSE**, and that same
RMSE can **auto-label** training data (low RMSE = well-aligned), turning beat alignment into a standard
supervised-learning problem.

*DTW time-window (literature done):* the standard way to set the warp window is a **Sakoe-Chiba band** —
a band of width R around the diagonal. Typical default ≈ **10% of the sequence length**; in music
alignment a **~2.5-second radius** is common. Best practice: **sweep the band width and pick the one that
minimizes RMSE.** (librosa's `dtw` supports this via its band-radius option.)

---

# 🔒 HARMONYDAGGER — metric: SNR (Signal-to-Noise Ratio, in dB) + per-band

**The metric:** SNR in dB = how loud the hidden protection noise is versus the music. Higher = noise more
hidden. Plus a **per-frequency-band** breakdown (low / mids / presence / air) to see *where* the noise
sits. (This is the standard way to quantify added noise.)

**Data (measured, plot: `harmonydagger_snr.png`):**

| noise-scale | SNR — solo vocal (dB) | SNR — full song (dB) |
|---|---|---|
| 0.01 | 37.6 | 19.8 |
| 0.03 | 29.9 | 19.2 |
| 0.10 | 19.7 | 16.2 |

**What it shows:** the noise stays hidden on a solo vocal (high SNR) but is much more audible on a full
song (low SNR) at the same setting — i.e. **the noise level is material-dependent.**

**Across genres (noise-scale 0.03) — done with built-in example clips:**

| material | SNR (dB) |
|---|---|
| Jazz (solo trumpet) | 31.4 |
| Classical (Brahms, orchestral) | 30.0 |
| My solo vocal | 29.9 |
| Speech (LibriVox) | 25.3 |
| My full song (mastered) | 19.2 |

**Literature check (justifies the metric):** SNR is the **standard** imperceptibility metric for added /
adversarial audio noise, and the **IFPI** guideline is that noise is "imperceptible" at **≥ 20 dB SNR**.
By that line, HarmonyDagger is comfortably imperceptible on sparse material (vocals/classical/jazz ~30 dB,
speech 25 dB) but a **loud full mastered mix at 19.2 dB falls just BELOW the 20 dB threshold** — a clean,
citable version of the "depends on the material" finding. Perceptual upgrade: **segmental SNR (SNR_seg)**
(per-frame, closer to hearing); other options in the literature: PESQ, STOI, dBx, L2/L∞ norms.

**Why this matters / future:** once noise is a logged number per setting/genre, it becomes an **AI
problem** — train a model where the *feature is the noise* to **reduce/hide it better** (add maximum
protection for minimum SNR cost). Keep an SNR log across genres as the dataset for that.

---

# 🎤 TUNING — quality metrics + the "AI-ness" question

This is the hardest one because "good singing" and "sounds AI" are subjective. The meeting ask: pin down
which **known metrics** quantify them, and whether they can capture "AI-ish" — or if we need a new one.

**✅ Result this session — wired in a real metric and it works.** I plugged **DNSMOS** (no-reference
perceptual MOS, runs via ONNX — no PyTorch, works on Python 3.14) into the auto-tuner. With my homemade
metric the "best" was *zero* tuning; **with the real metric the best is a sensible light tune — strength
0.20 (MOS 3.18), which beats both no-tuning (3.11) and hard-tuning (3.00).** So the auto-tuner now finds
a genuinely good tuning amount by itself. (DNSMOS is *speech*-trained, so treat the exact number as
proof-of-concept — a *singing*-trained metric would calibrate it better, but the machinery + principle
now work end to end.) Script: `auto_tune_dnsmos.py`.

## The 5 candidate metrics — strengths & weaknesses

| Metric | Type | What it measures | Strength | Weakness (for us) |
|---|---|---|---|---|
| **ViSQOL** ("viz-coal") | full-reference | overall perceived quality vs the original | built for **music**, open-source, tracks MOS well | needs a clean reference; not specific to AI-ness |
| **PEAQ** ("peek") | full-reference | perceptual audio quality (ITU standard) | standardized, respected | needs reference; designed for **codec** artifacts, not AI synthesis |
| **NISQA** ("niss-kah") | no-reference | predicts MOS **+ sub-scores** (noisiness, coloration, discontinuity) | no reference needed; the **sub-scores** can separate artifact types | trained on **speech**, not singing |
| **DNSMOS** ("D-N-S-moss") | no-reference | predicts MOS for cleaned speech | no reference, fast | built for speech **denoising**, not music |
| **MOS** ("moss") | human | the actual 1–5 listener rating | the gold standard — humans **do** hear AI-ness | slow, subjective, can't automate |

**Tuning-sounding vs AI-sounding:** none of the four *automatic* metrics cleanly separate "robotic
auto-tune artifact" from "synthetic AI timbre" — they score general quality/naturalness. The closest is
**NISQA's sub-scores**: its *discontinuity* score can flag auto-tune glitchiness, and its *coloration*
score can flag timbre change (a hint of AI-ness).

## Can the 5 quantify "AI-ish"? → No, not directly. We likely need a NEW metric.

"AI-ish" is a specific thing — synthetic timbre, over-smoothness, loss of natural micro-variation — that
general quality metrics don't isolate. Proposed **new metrics for AI-ness** (any of these, to be tested):
1. **Voice-embedding similarity to my REAL voice** — run my real recordings and the output through a
   speaker/singer-embedding model; how far the output's "voiceprint" drifts from the real one = AI-ness.
2. **Jitter & shimmer (micro-variation)** — real voices have tiny natural pitch/amplitude wobble; AI
   re-synthesis tends to over-smooth it. If jitter/shimmer is *too low*, it's unnaturally smooth = AI.
   **Computed it now** (no install) to set the natural baseline:

   | version | jitter % (pitch wobble) | shimmer % (loudness wobble) |
   |---|---|---|
   | raw take (natural voice) | 0.99 | 6.49 |
   | after Knob 1 (pitch-corrected) | 1.02 | 6.51 |
   | after Knob 2 (DSP beautify) | 1.04 | 6.53 |

   So my **natural voice baseline ≈ 1% jitter, ~6.5% shimmer**, and normal DSP processing keeps it.
   The AI-ness test: run the **Audimee/AI-converted** version and compare — if its jitter/shimmer drops
   well below this baseline, that **over-smoothing IS the AI-ness, now as a number.**
3. **Synthetic-voice / "deepfake" detector score** — models that output "probability this is AI-generated."
   That probability **is** an AI-ness number, the most direct option (needs a pretrained detector).

**So the answer for the meeting:** the 5 quality metrics measure overall quality, not AI-ness; to put a
number on "this sounds AI," we add a dedicated AI-ness metric (start with jitter/shimmer + voice-embedding
similarity, since those are computable without a big model).

---

# What's computed now vs. what's next (honest)

- **Computed now (real tables + plots):** beat-alignment RMSE; HarmonyDagger SNR (overall, per-band,
  **and across genres**); jitter/shimmer AI-ness baseline.
- **Literature — done:** SNR is the standard noise-imperceptibility metric (IFPI threshold ≥ 20 dB),
  with SNR_seg as the perceptual upgrade; PESQ/STOI/dBx as alternatives.
- **DONE — real metric wired in:** **DNSMOS** (no-reference perceptual MOS) now runs via **ONNX (no
  PyTorch, works on Python 3.14)** in `auto_tune_dnsmos.py`. The auto-tuner picks a **sensible non-zero
  optimum (strength 0.20, MOS 3.18 > untouched 3.11 > hard-tune 3.00)** — fixing the degenerate "pick
  zero" problem. (Speech-trained, so proof-of-concept calibration; a singing-trained metric refines it.)
- **DONE — first-version AI models (lightweight ML, no GPU, run in seconds):**
  - *Beat alignment* (`beat_auto.py`): a trained **mistake-vs-feel classifier** (scikit-learn random
    forest) — 100% on held-out synthetic data; on my vocal it auto-labels 15/54 onsets as mistakes and
    tightens RMSE **37.7 → 22.0 ms**. Deep upgrade: an LSTM over the onset sequence.
  - *HarmonyDagger* (`protect_auto.py`): an **auto-protection model** (fitted SNR-vs-scale regression) —
    recommends the strongest protection still imperceptible (≥20 dB): **~0.097 for my vocal**; for my
    full song it correctly reports even the gentlest setting is <20 dB (dense mixes can't be hidden
    invisibly). Deep upgrade: a learned perturbation generator.
- **Research (next):** the deep-learning versions of both models; running across full genre datasets.

---

# Handoff note (so we can restart fast after travel)

**Built & working:** `vocal_tuner.py` (pitch + homemade metric), `beautify.py` (Knob-2 DSP baseline),
`beat_align.py` (alignment, nearest-neighbor **and** DTW matching), `auto_tune.py` (auto-optimizer,
metric-ready), `protect_and_analyze.py` (HarmonyDagger SNR), `metrics_report.py` (tables + plots).
Data prepped: `voice_recordings_clean.wav` (30 min, for the AI voice model). Decision: HarmonyDagger is
the chosen protection tool. Knob-2 proof path: Audimee voice conversion now, own RVC/Applio model later.

**Metrics locked in:** beat alignment = RMSE; HarmonyDagger = SNR; tuning = ViSQOL/NISQA (quality) + a new
AI-ness metric (jitter/shimmer + voice-embedding similarity).

**Immediate next steps on return:** (1) install + wire a real quality metric into `auto_tune.py`;
(2) run all tools across the genre datasets and log the metric tables; (3) compute the jitter/shimmer
AI-ness proxy; (4) start the HarmonyDagger "does it stop AI learning?" test.
