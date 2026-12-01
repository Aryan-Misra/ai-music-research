# Final Report: AI + Music Research Project

**Course wrap-up report** - Prepared for the end-of-semester meeting (Wednesday 4:30)
Author: Aryan Misra

---

## Executive summary: read this page only, if nothing else

**Three tools built and evaluated. 18 experiments (A-R). Every number from a script, no manual
listening anywhere. All models trained locally on an RTX 3060.**

### What was asked, and what was delivered

| Request from the last meeting | Status |
|---|---|
| Get GPU access set up | Trained everything locally on an RTX 3060; HPRC account requested for the *next* phase |
| Run the models | 4 models trained: LSTM aligner, genre classifiers, learned protection, personal RVC voice model |
| Evaluate through metrics only, no listening | 18 experiments, 34 tables, 8 figures, zero subjective judgments |
| Final report with proper tables | This document |
| Keep the "better metric" question exploratory | Sections 21-22 |

### The three threads, one line each

| Thread | Verdict | Key number |
|---|---|---|
| **Protection** | The published approach **does not work**; a learned alternative does | HarmonyDagger **p = 0.886** (no effect); learned method 49.9% → **28.9%**, **p = 0.0001** |
| **Beat alignment** | The obvious rule-based method is **worse than doing nothing** | Heuristic 99.7 ms vs. 86.0 ms untouched (**p = 0.00002**); trained LSTM **71.2 ms** |
| **Tuning** | The tool was **broken**, the cause was found and **fixed**, and the founding thesis is **confirmed** | 33.6¢ → **10.5¢**, frames in tune 34% → **68%**, and **9.0 dB cleaner** than the raw take |

### Six findings that matter

1. Psychoacoustic music cloaking provides zero protection, statistically indistinguishable from no
 protection at all (p = 0.886), and *worse than undirected noise of the same loudness*. Hiding noise
 from human ears has nothing to do with what a neural network learns from. (§9, §12)
2. A learned, model-aware perturbation does work, and survives its own hardest control: at
 *identical* noise power it beats random noise significantly (p = 0.0027), transfers to architectures
 it never attacked, and MP3 re-encoding strips only 4% of it. (§10, §11, §13)
3. The rule-based beat aligner actively harms timing at realistic corruption, confirmed across
 5 seeds. Only the trained model helps. (§7, §8)
4. The vocal tuner was delivering 7.5% of its own correction. The pitch maths was near-perfect
 (8.0¢); a defective resynthesis stage discarded 86% of it *and* caused the quality damage.
 Replacing that one stage lifted delivery to **84.6%**. (§18, §19)
5. The two-knob thesis is confirmed, after being refuted and then un-refuted. The refutation
 (§16) turned out to be an artifact of the same broken stage; with it fixed, the knobs compose with a
 0.3¢ drift (p = 0.363). (§20)
6. Four metrics adopted for convenience were each falsified by direct test, SNR, shimmer, DNSMOS,
 and the tuner's own cents-off score, which graded itself against its own faulty key estimate. The
 rule that emerged: *a metric sharing a failure mode with the thing it measures cannot detect that
 thing failing.* (§21)

### What this report does not establish

Stated plainly rather than omitted: the protection was tested against a **classifier, not a generative
model; robustness was tested against routine attacks, not diffusion-based purification**; there is
**no human listening study**; automatic key detection remains **2/6 accurate** and the tuning results
assume a user-supplied key; tuning samples are **6 clips**. These are the thesis.

### Where to look

Protection §9-13 - Alignment §7-8 - Tuning §14-20 - Metric evaluation §21-22 - Status §23 -
Next steps §24 - Bugs found in third-party tooling: Appendix A - References: Appendix B -
Reproducibility: Appendix C

---

## 1. Project overview

Three tools were designed, built, and evaluated, sharing one design philosophy: **correct a vocal by a
user-controlled amount without destroying naturalness, with everything judged through named,
quantitative metrics** rather than by ear.

1. **Vocal tuning (two knobs):** Knob 1 = pitch correction (pYIN pitch tracking → key estimate → snap
 toward in-key notes by strength α). Knob 2 = "sound nicer" beautifier, now a **personal RVC voice
 model trained on my own singing** (Experiment G), with the earlier DSP chain as the baseline it
 replaced.
2. **Beat alignment:** nudges off-beat vocal onsets onto the beat grid with an intensity knob and a
 mistake-vs-feel threshold; matching via nearest-neighbor, dynamic time warping (DTW), a trained
 MLP, and a **trained bidirectional LSTM** (Experiment E).
3. **Protection:** making music unlearnable for generative AI. Evaluated on two axes, perceptual cost
 (SNR vs. The IFPI ≥ 20 dB standard) and, decisively, **whether it prevents an AI from
 learning (Experiment F), comparing the off-the-shelf psychoacoustic tool against a learned,
 model-aware perturbation trained here**.

**Data secured this semester:** 26,370 unique audio files (~40 GB) on disk, FMA-medium (25,000 tracks,
161 genres, Creative Commons), MUSDB18 (150 songs with separated stems), MIR-1K (1,220 singing clips
with separated vocals), ≈ 94,000 training clips after 10-second slicing, with a mapped path to
195,000+ (FMA-full, MTG-Jamendo, DAMP).

**Compute.** A VCU HPRC (Athena) account was requested for scale. In the meantime **all training in this
report ran locally on an NVIDIA RTX 3060 (12 GB)**: the LSTM aligner, six genre-classifier learners,
the learned protection model, and the personal voice model. The cluster is required for the *next*
phase (full-dataset training, generative-model targets), not for the results presented here.

### Headline findings

1. Protection: the standard approach does not work, and we know why. Across **5 seeds**,
 psychoacoustic cloaking (HarmonyDagger) is **statistically indistinguishable from no protection at
 all, 49.5 ± 5.9% vs. A 49.9 ± 1.9% clean baseline (p = 0.886**), and still not significant even
 at 10× noise where it audibly degrades the music (46.5 ± 2.8%, p = 0.059). A **learned, model-aware
 perturbation cuts the same AI to 28.9 ± 4.5% (p = 0.0001)** *while being quieter and
 imperceptible*. Masking noise from human ears is the wrong mechanism for defeating a model:
 psychoacoustic shaping is in fact worse than undirected noise of the same budget.
 (Experiments F, J, K)
1b. That result survives its own hardest control. Random noise at *identical* power (20 dB SNR)
 also hurts, 40.4 ± 3.8%, p = 0.0024, so magnitude alone accounts for **45%** of the effect. The
 optimization accounts for the remaining **55%**, and beats equal-power random noise significantly
 (p = 0.0027). The honest claim is therefore **"optimization roughly doubles the damage of
 equal-power noise"**, not "noise alone does nothing". (Experiment K)
2. That protection is not a white-box trick, it transfers. Optimized against one CNN, it damages a
 recurrent CRNN it never saw by the same margin (-22.1 vs -22.5 points), consistent with the
 error-minimizing mechanism corrupting learnable structure rather than exploiting one decision
 boundary. (Experiment H)
3. And it survives routine removal attempts. Five purification attacks were tested; none recovered
 more than 26% of the protection, and **MP3 re-encoding, the most likely real-world transform,
 removed only 4%**. Aggressive low-pass filtering *strengthened* the protection, because purification
 harsh enough to strip the perturbation also destroys the data the attacker wants. (Experiment I)
4. **The two-knob tuning thesis is confirmed, after the tool was found broken, diagnosed, fixed, and
 its own refutation overturned.** The original tuner gave no significant pitch gain across 6 singers
 (p = 0.703). Key detection was tested and **rejected** as the cause; the real defect was a
 resynthesis realizing just **7.5%** of its own correction. Replacing it with **WORLD vocoder
 resynthesis** lifted that to **84.6%** (33.6¢ → 11.9¢, p = 0.00012) and turned a 9.4 dB HNR *cost*
 into a **6.4 dB gain**. Re-running the composition test that had refuted the thesis then **overturned
 it**: the chain now preserves tuning with a 0.3¢ drift (p = 0.363). Best configuration:
 Knob 2 → Knob 1: 10.5¢, 67.9% of frames in tune, HNR 41.7 dB (9.0 dB above the raw take), all
 three simultaneously. (Experiments C, G, L, M, O, P, Q, R)
5. Learned alignment beats rule-based alignment where it matters, confirmed across 5 seeds. At
 realistic corruption the nearest-neighbor heuristic makes timing **significantly worse than doing
 nothing (99.7 ± 1.4 ms vs. 86.0 ± 0.3 ms, p = 0.00002**); only the trained LSTM improves it
 (**71.2 ± 1.0 ms**, beating the heuristic by 28.5 ms at **p < 0.00001**). (Experiments E, N)
6. There is no single "AI-ness" metric. The assumption that AI over-smooths micro-variation is false
 for *conversion* models, which inherit the source performance's dynamics. The right measure depends
 on which kind of AI produced the audio. (Experiment G, Section 22)

## 2. Metrics used (all standard, all automatic: no manual listening)

| Metric | What it measures | Used for |
|---|---|---|
| **RMSE (ms)** | timing error vs. The gold-standard grid | beat alignment |
| **SNR (dB)** | how hidden added noise is (higher = more hidden); IFPI: ≥ 20 dB = imperceptible | protection |
| **DNSMOS (~1-5)** | predicted human quality rating (no reference needed) | all three projects |
| **cents-off** | pitch deviation from in-key notes | tuning |
| **jitter / shimmer (%)** | natural pitch / loudness micro-variation (hypothesized AI-ness proxy, see Experiment G) | naturalness / "AI-ness" |
| **classifier accuracy (%)** | whether an AI can still learn from protected audio (chance = 12.5%) | protection efficacy |
| **Combined Natural-Quality (0-1)** | 0.6-quality + 0.4-naturalness | tuning (rewards good AND human) |

---

## 3. Experiment A: Beat alignment (evaluated on real separated vocals)

Protocol. 11 MIR-1K clips (real singing with separate accompaniment). The accompaniment defines the
beat grid; real vocal onsets snapped to the grid form the **gold standard**; known random offsets
(±60 ms) corrupt the timing; each method must recover it. Metric: RMSE to the grid (ms).

Results (mean over 11 clips, 11-214 onsets each):

| method | RMSE after correction (ms) |
|---|---|
| corrupted input | 33.9 |
| nearest-neighbor snap | 0.0 |
| DTW match + snap | 0.0 |
| trained MLP (learned) | 2.6 |

**Reading the table honestly:** at this corruption level (±60 ms, within half a grid cell) full-snap
methods recover the gold standard *by construction*, the 0.0 confirms correctness of the pipeline, not
superiority. The MLP's 2.6 ms shows a *learned* model reproducing alignment nearly perfectly while also
making the mistake-vs-feel decision (it deliberately leaves small offsets). The regimes where snapping breaks (corruption beyond half a grid cell, dense melisma where onset and grid counts diverge) are
exactly the LSTM's target, tested directly in **Experiment E**, where the heuristic is shown to fail.

## 4. Experiment B: Protection (HarmonyDagger) across real, varied material

Protocol. Noise-scale 0.03 applied to: 12 random FMA tracks (30 s each), 6 real MIR-1K solo vocals,
my solo vocal, and my full mastered song. Metrics: SNR (hiddenness) and DNSMOS before/after (perceived
quality cost). *(Table inserted from results_protection.csv.)*

Results (n = 20 pieces of material):

| material | SNR (dB) | DNSMOS before → after | quality cost | imperceptible (≥ 20 dB) |
|---|---|---|---|---|
| 12 random FMA tracks (mean) | 25.4 | 1.25 → 1.26 | ~0.00 | 12/12 YES |
| 6 real MIR-1K solo vocals (mean) | 27.2 | 3.03 → 2.98 | 0.04 | 6/6 YES |
| MY solo vocal | 29.9 | 3.11 → 3.04 | 0.07 | YES |
| MY mastered song | 20.5 | 1.10 → 1.10 | 0.00 | YES |
| **Overall** | **mean 25.9 (min 20.5, max 30.9)** | n/a | **mean 0.01** | **20/20 YES** |

**Key findings.** At noise-scale 0.03 the protection stayed **imperceptible on all 20 materials**
(every SNR ≥ 20 dB) with **essentially zero perceived-quality cost** (mean DNSMOS change 0.01), a
strong result for the chosen tool. The dense mastered song sits right at the threshold
(20.5 dB), confirming the earlier finding that dense material is the hard case. **Honest metric note:**
DNSMOS scores full *music* around 1.1-1.3 because it is speech-trained, its absolute value is only
meaningful on vocals; on full mixes we use its *before→after change*, which remains informative.

## 5. Experiment D: Protection generalization across 16 named genres

Protocol. Using FMA's genre metadata, 4 tracks were sampled from each of 16 top-level genres
(64 tracks, 30 s each) and protected at noise-scale 0.03. Metrics: mean/min SNR per genre and mean
DNSMOS cost. This directly answers "does it generalize across genres?"

| genre | mean SNR (dB) | worst track (dB) | DNSMOS cost | all imperceptible? |
|---|---|---|---|---|
| Spoken | 29.8 | 29.2 | -0.02 | YES |
| Old-Time / Historic | 29.0 | 27.8 | -0.02 | YES |
| Jazz | 28.7 | 27.2 | 0.00 | YES |
| Folk | 27.2 | 22.5 | -0.01 | YES |
| Soul-RnB | 27.2 | 25.8 | 0.00 | YES |
| Blues | 27.2 | 24.3 | 0.00 | YES |
| Classical | 26.4 | 21.1 | -0.02 | YES |
| Rock | 26.3 | 22.9 | -0.01 | YES |
| Easy Listening | 25.9 | 22.8 | 0.00 | YES |
| Instrumental | 25.4 | **19.5** | 0.00 | **NO** |
| International | 25.4 | **16.0** | 0.00 | **NO** |
| Electronic | 25.2 | 22.3 | -0.01 | YES |
| Country | 25.3 | **13.9** | 0.01 | **NO** |
| Pop | 24.7 | 20.5 | 0.00 | YES |
| Hip-Hop | 22.9 | **17.2** | -0.04 | **NO** |
| Experimental | 21.7 | **12.9** | 0.00 | **NO** |
| **Overall** | **26.1** | n/a | **~0.00** | **11 / 16 genres** |

**Key findings.** (1) On average the protection is comfortably imperceptible in **every** genre
(all means ≥ 21.7 dB, overall 26.1) at essentially zero perceived-quality cost. (2) **But 5 of 16
genres contain individual tracks that fall below the 20 dB line**, worst cases in *Experimental*
(12.9 dB), *Country* (13.9), *International* (16.0), *Hip-Hop* (17.2), and *Instrumental* (19.5).
(3) **Interpretation:** a single fixed noise-scale is **not** safe for every track. Sparse/acoustic
genres (Spoken, Jazz, Old-Time) hide noise best; dense or highly dynamic material (Experimental,
Hip-Hop) is the hard case, the same pattern seen earlier with the dense mastered song. (4) **Practical
consequence: the protection strength must be set per track by measuring SNR**, which is exactly
what our auto-protection model (`protect_auto.py`) does, this experiment is the quantitative
justification for that design choice.

## 6. Experiment C: Tuning strength sweep, metric-chosen optimum

Protocol. Strengths α ∈ {0, 0.4, 0.8, 1.0} applied to my vocal + 2 real MIR-1K vocals. Per strength:
cents-off, DNSMOS, jitter, shimmer, combined Natural-Quality. The optimum is chosen **by the metric,
not by ear.** *(Table inserted from results_tuning.csv.)*

**Results:**

| vocal | strength α | cents-off ↓ | DNSMOS | jitter % | shimmer % | combined ↑ |
|---|---|---|---|---|---|---|
| MY vocal | 0.0 | 36.0 | 3.09 | 0.94 | 6.14 | **0.714** |
| MY vocal | 0.4 | 31.7 | 3.03 | 0.93 | 6.15 | 0.705 |
| MY vocal | 0.8 | 25.6 | 3.06 | 0.91 | 6.16 | 0.709 |
| MY vocal | 1.0 | 21.1 | 3.00 | 0.92 | 6.16 | 0.700 |
| MIR-1K davidson | 0.0 | 51.7 | 3.23 | 1.64 | 9.04 | **0.734** |
| MIR-1K davidson | 1.0 | 21.9 | 2.03 | 1.54 | 9.02 | 0.554 |
| MIR-1K Kenshin | 0.0 | 33.3 | 2.73 | 1.81 | 9.51 | **0.660** |
| MIR-1K Kenshin | 1.0 | 22.2 | 1.53 | 1.78 | 9.47 | 0.478 |

**Key findings.** (1) Pitch correction works as designed, cents-off falls monotonically with
strength on every vocal (e.g., 51.7 → 21.9). (2) But perceived quality falls too on the MIR-1K
vocals (DNSMOS 3.23 → 2.03; 2.73 → 1.53): the metrics are correctly detecting the **known crude-
resynthesis artifact**, the vocal gets *in tune* but *sounds worse*. On my vocal the cost is mild
(3.09 → 3.00), so the combined optimum is nearly flat. (3) This is the quantitative version of the
project's central finding: **the bottleneck is not finding wrong notes but fixing them without
damaging the voice**, which is precisely the case for Knob 2 (re-synthesis through a personal AI
voice model) as the next build. The metric framework now measures this trade-off automatically,
exactly as requested, no manual listening involved.

## 7. Experiment E: Training the LSTM aligner on GPU (the learned model)

**Hardware note.** Rather than wait for cluster approval, training was done locally on an **NVIDIA
RTX 3060 (12 GB)** with CUDA PyTorch 2.5.1. (A VCU HPRC account was also requested for larger future
jobs; Athena provides V100/A100/H100 GPUs.)

**Why a harder test.** In Experiment A the corruption (±60 ms) stayed *within* half a grid cell, so a
naive full snap recovered the gold standard by construction. Experiment E therefore uses **±150 ms
corruption**, which pushes events *past* the nearest grid line, a rule-based snap then locks onto the
**wrong** beat. Recovering requires sequence context, which is what an LSTM supplies.

**Setup.** 1,828 sequences (16 events each) built from **900 real MIR-1K clips**: beat grid from the
accompaniment, onsets from the vocal, gold = onsets snapped to grid, input = gold + known corruption.
Features per event: offset-to-nearest-grid, gap to previous event, gap to next event, local grid
spacing. Model: 2-layer **bidirectional LSTM** (64 hidden units) → linear head predicting the
per-event correction. Split 70/15/15 train/validation/test; Adam (lr 2e-3), MSE loss, 120 epochs.

**Methodology note (important).** An initial run **overfit**, validation error bottomed near epoch 80
and then degraded. The experiment was rerun with a proper **train/validation/test split and early
stopping**: the best-validation checkpoint (epoch 62, val RMSE 71.2 ms) is restored and evaluated
**once** on the test split, which is never used for model selection.

Results (held-out test set, ±150 ms corruption):

| method | test RMSE (ms) | vs. Doing nothing |
|---|---|---|
| do nothing (corrupted input) | 86.0 | n/a |
| nearest-neighbor full snap | **101.7** | **+18% WORSE** |
| **LSTM (trained, early-stopped)** | **70.6** | **-18% better** |

![Figure 1](figures/fig_alignment.png)

*Figure 1.*

**Key findings.** (1) The rule-based baseline actively fails in this regime, snapping to the
nearest grid line *increases* error from 86.0 to 101.7 ms, because past half a grid cell the nearest
line is the wrong one. This is a concrete demonstration that heuristic alignment has a hard failure
mode. (2) The LSTM is the only method that improves on doing nothing (86.0 → 70.6 ms, -18%),
confirming that sequence context carries recoverable information the heuristic cannot access.
(3) **Honest bound:** the LSTM does not approach zero error, and it shouldn't, displacing an event by
up to 150 ms destroys part of the evidence for which beat it belonged to, so only partial
recovery is achievable. The result should be read as "the learned model extracts real signal from
context," not "alignment is solved."

## 8. Experiment N: Statistical confidence for the alignment thread

Why this matters. Experiment J gave the protection thread five seeds, error bars and significance
tests. The alignment thread was left as a **single run** (Experiment E), which invites an obvious and
fair question: *if seeds were necessary to trust the classifier results, why were they not necessary
here?* There is no principled answer, so this closes the gap with the identical protocol.

Protocol. Five seeds. Both the model initialisation **and the train/val/test split** are
regenerated per seed, so the reported spread covers both sources of run-to-run variance rather than
just weight initialisation. Baselines (do-nothing, nearest-neighbor) are recomputed on each seed's own
test split, so all three methods are compared on identical data within every seed. Because of that,
significance is tested with a **paired** t-test, which is the correct test for this design and strictly
more powerful than the unpaired test used in Experiment J.

Results (5 seeds, 1,828 sequences from 900 real clips, ±150 ms corruption):

| method | RMSE (mean ± sd) | range | vs. Doing nothing |
|---|---|---|---|
| Do nothing (corrupted) | 86.0 ± 0.3 ms | 85.8-86.4 | n/a |
| **Nearest-neighbor snap** | **99.7 ± 1.4 ms** | 97.7-101.7 | **13.7 ms WORSE, p = 0.00002** |
| **Trained LSTM** | **71.2 ± 1.0 ms** | 70.5-72.9 | **14.8 ms better, p = 0.00001** |

**Paired comparisons:**

| comparison | difference | p | verdict |
|---|---|---|---|
| LSTM vs. Nearest-neighbor | **28.5 ms better** | **p < 0.00001** | **SIGNIFICANT** |
| LSTM vs. Doing nothing | 14.8 ms better | p = 0.00001 | SIGNIFICANT |
| Nearest-neighbor vs. Doing nothing | 13.7 ms **worse** | p = 0.00002 | SIGNIFICANT |

Finding 1. The headline alignment claim is now statistically established, not anecdotal. *"The
rule-based heuristic makes timing worse than doing nothing"* was previously a single-run observation.
It is now a significant result across five seeds (p = 0.00002), with the nearest-neighbor range
(97.7-101.7 ms) never once dipping below the do-nothing baseline (85.8-86.4 ms). Not one seed
contradicts it.

Finding 2. The learned model's advantage is large and extremely stable. The LSTM beats the
heuristic by **28.5 ms** with p < 0.00001, and its seed-to-seed spread is only ±1.0 ms. This is a far
tighter result than the protection experiments produced (where sd reached 5.9), because the alignment
task is a bounded regression problem rather than a full classifier training run.

Finding 3. Experiment E's single run was representative, not lucky. Seed 0 reproduces
Experiment E's published numbers exactly (86.0 / 101.7 / 70.6 ms). Unlike Experiment J, which
corrected an optimistic single-run figure in the protection thread, this check **confirms**
the original numbers rather than revising them. Both outcomes are useful; the point of running the
check is that you cannot know which one you will get.

Methodological note. The two multi-seed experiments in this report reached opposite conclusions
about their own single-run predecessors: Experiment J found the protection figure overstated (15.4% →
28.9%), Experiment N found the alignment figures accurate. That contrast is the argument for running
seeds by default rather than only when a result looks suspicious.


## 9. Experiment F: Does the protection stop an AI from learning?

This closes the central question left open since the code survey. Until now the protection was only ever
measured on its *quality cost* (SNR, DNSMOS), never on whether it defeats an AI.

**Setup.** A genre classifier (3-block CNN over log-mel spectrograms, trained on the waveform through a
differentiable torchaudio front-end) is the "AI that learns from music": **1,598 real FMA clips, 8 genres,
balanced**, 70/15/15 train/val/test, early stopping on validation. Chance = 12.5%. Trained on an
**RTX 3060**.

**Threat model: "unlearnable"**, a *fresh* AI is trained **on protected audio** and tested on **clean**
audio. This is HarmonyCloak's actual claim (poison the training data), not evasion. Lower
accuracy = better protection.

**Two protections compared:**
- **HarmonyDagger** (the fixed psychoacoustic method chosen earlier), at a quiet setting **and** at a
 10× louder setting, to separate "too quiet" from "wrong mechanism".
- **Learned error-minimizing perturbation** (the "unlearnable examples" approach) trained on the GPU,
 swept across three perceptual budgets. Budgets set **analytically** (`eps = rms(x)/10^(SNR/20)`) and
 verified after generation, so the comparison is at matched perceptual cost.

**Results (n = 1,598 clips):**

| condition | SNR (dB) | audible? | AI accuracy after training on it |
|---|---|---|---|
| **Clean baseline** | n/a | n/a | **48.3%** |
| HarmonyDagger, scale 0.03 | 17.2 | barely | **53.3%** |
| HarmonyDagger, scale 0.30 | 9.3 | **clearly audible** | **48.8%** |
| **Learned protection** (budget 17.2) | **20.3** | imperceptible | **15.4%** |
| Learned protection (budget 20) | 22.8 | imperceptible | 28.3% |
| Learned protection (budget 25) | 27.4 | imperceptible | 26.3% |
| *chance level* | | | *12.5%* |

![Figure 2](figures/fig_protection_efficacy.png)

*Figure 2. Bars at or above the dashed baseline show protection failing; bars approaching the dotted chance line show protection working.*

Finding 1. HarmonyDagger provides no measurable protection, at any volume. Training on
HarmonyDagger-protected audio yields 53.3% and 48.8% against a 48.3% clean baseline: statistically
indistinguishable, and reproduced across three independent runs (v1: 50.4% vs 49.2%). This is
**not a volume problem**: at scale 0.30 the noise is plainly audible (9.3 dB SNR, far below the IFPI
20 dB line) and the AI *still* learns normally. Psychoacoustic masking shapes noise to hide from **human
hearing**, which has no bearing on the features a neural network extracts. The mechanism is mismatched to
the threat.

Finding 2. A learned, model-aware perturbation does work, while being quieter. At a **20.3 dB SNR
(imperceptible, above the IFPI line and quieter than HarmonyDagger's 17.2 dB)** the learned protection
drops the AI to **15.4%**, against a 12.5% chance floor, i.e. The model learns almost nothing. This is
the "unlearnable music" claim working. Read this number with Section 12: 15.4% is one
run and turned out to be a favorable seed. The multi-seed mean is **28.9 ± 4.5%**, still a large,
highly significant effect (p = 0.0001), but *not* near-chance. **Section 12's numbers are the ones this
report stands behind.**

Finding 3. The tradeoff is non-monotonic at low budgets. Protection weakens as the perturbation gets
quieter (15.4% → 28.3% → 26.3%), as expected, but the 20 dB and 25 dB points are within noise of each
other, so the curve should be read as "strong protection near 20 dB SNR, degrading above it" rather than
a smooth monotone.

Honest scope. The learner is a *genre classifier*, not a music-generation model; it is a legitimate,
standard proxy for "can an AI learn useful structure from this audio", but not the exact generative
threat model. The learned perturbation is also **white-box** (optimized against the same architecture it
is tested on); transfer to unseen architectures is the natural next experiment.

Practical consequence for this project. The protection layer planned for the tuning tool should
**not** be an off-the-shelf psychoacoustic cloak. It must be model-aware. This experiment is the
quantitative justification for that design change.

*(Three bugs were found in HarmonyDagger 0.4.0 during this work and are documented in Appendix A:
notably that its batch mode is entirely non-functional and fails silently.)*

## 10. Experiment H: Does the learned protection transfer to architectures it never attacked?

Why this matters. The protection in Experiment F was generated **white-box**: optimized against the
same CNN it was then evaluated on. This is the standard critique of adversarial/unlearnable-example
methods, a protection that only defeats the exact model it was built against is of little practical
use, because a real adversary trains whatever architecture they like. This experiment tests it directly.

Protocol. The perturbation is generated against **CNN-A only** (22.8 dB SNR, imperceptible). Three
architectures are then trained *from scratch* on that protected data and tested on clean audio, each
against its own clean baseline:
- **CNN-A**, the attacked architecture (white-box reference)
- **CNN-B**, deeper and wider, 5×5 kernels (different receptive field and capacity)
- **CRNN**, convolutional front-end + **bidirectional GRU** (a different inductive bias:
 recurrent temporal modeling rather than purely convolutional)

**Results:**

| architecture | trained on clean | trained on protected | drop |
|---|---|---|---|
| CNN-A *(the attacked model)* | 52.1% | 29.6% | **-22.5** |
| CNN-B *(never attacked)* | 39.2% | 27.1% | **-12.1** |
| **CRNN *(never attacked, recurrent)*** | 57.9% | 35.8% | **-22.1** |
| *chance* | | | *12.5%* |

![Figure 3](figures/fig_transfer.png)

*Figure 3. The red arrows show the accuracy drop caused by protection for each architecture.*

Finding: the protection transfers, and strongly. The **CRNN takes essentially the same damage as
the model attacked** (-22.1 vs -22.5), despite a fundamentally different architecture and
inductive bias. CNN-B is also substantially degraded (-12.1). The protection is therefore **not a
white-box artifact**: it corrupts learnable structure in the audio itself rather than exploiting one
model's particular decision boundary.

**Why this is the expected behavior for *error-minimizing* perturbations.** Unlike evasion attacks,
which push a sample across a specific model's decision boundary and transfer poorly, error-minimizing
perturbations work by inserting an easy, spurious shortcut feature that correlates with the label. Any
model with the capacity to find that shortcut will prefer it over the genuine musical features, which
is why the effect survives an architecture change. The result is consistent with that mechanism.

**Honest caveats.** (1) All three architectures share the same **log-mel front-end**; transfer across a
different input representation (raw waveform, CQT, learned filterbanks) is untested. (2) CNN-B's lower
clean baseline (39.2%) means its absolute drop is not directly comparable to the others; the
*proportional* degradation is the meaningful quantity. (3) Transfer to a **generative** model remains
the open question.

## 11. Experiment I: Can the protection be removed?

Why this matters. This is the open research question flagged in the original code survey:
**De-AntiFake (ICML 2025)** showed that determined attackers can often *purify* protected audio, strip
the perturbation and train on it regardless. A protection that dies to an MP3 re-encode is not a
protection, since scrapers routinely transcode audio anyway.

Protocol. Generate the learned protection (20 dB budget), apply five realistic purification attacks
to the protected **training** data, retrain a fresh AI on the purified audio, and test on clean audio.
Higher accuracy = more protection removed.

**Results:**

| condition | AI accuracy | share of protection removed |
|---|---|---|
| Clean baseline (no protection) | 50.4% | n/a |
| **Protected, no attack** | **31.3%** | n/a |
| Protected + **MP3 64 kbps** | 32.1% | **4%** |
| Protected + resample 22k→16k→22k | 34.6% | 17% |
| Protected + low-pass 7 kHz | 26.7% | **-24%** (protection *strengthened*) |
| Protected + additive noise (25 dB) | 36.3% | 26% |
| Protected + 8-bit quantization | 34.6% | 17% |
| *chance* | *12.5%* | |

![Figure 4](figures/fig_robustness.png)

*Figure 4.*

Finding 1. The protection survives every attack tested. No purification recovered more than **26%**
of the lost accuracy, and all conditions remained far below the 50.4% clean baseline. Most importantly,
MP3 re-encoding, by far the most likely real-world transform, removed only 4%. The perturbation is
not a fragile high-frequency artifact that lossy compression discards.

Finding 2. Low-pass filtering made the protection *stronger* (31.3% → 26.7%). This is not a
paradox: a 7 kHz low-pass removes genuine musical information as well as perturbation, so the attacker
damages their own training signal more than they repair it. It illustrates the attacker's dilemma:
purification aggressive enough to strip the perturbation also degrades the data being stolen.

Finding 3. Additive noise was the most effective attack (26% recovered), and still failed. Drowning
the perturbation in broadband noise partially disrupts the shortcut feature, but at 25 dB SNR it
recovers only a quarter of the protection while adding audible noise to the attacker's own dataset.

**Honest caveats.** These are **naive, cheap purification attacks**, the transforms a scraper would
plausibly apply. They are *not* the sophisticated approach De-AntiFake uses (**diffusion-based
purification**, which learns the clean-audio manifold and projects perturbed samples back onto it). A
determined, well-resourced attacker running diffusion purification is the real test, and it remains
untested here. The honest claim is therefore: **robust to routine processing, unproven against a
dedicated adversary.**

## 12. Experiment J: Statistical confidence: are these differences real?

Why this matters. Every result up to this point is a **single training run**. The headline claim
rests on comparing 53.3% (HarmonyDagger) to 48.3% (clean), but neural-network training is stochastic,
and a 5-point gap could be nothing but seed variance. Without repeated runs the correct answer to "is
that difference significant?" is *"unknown"*. This experiment repeats the key conditions across **5
random seeds** and reports mean ± standard deviation with a significance test.

Protocol. Identical data split throughout; only the training seed varies. Protected audio is loaded
from cache so the *protection* is held fixed and only *training* is repeated (except the learned
perturbation, which is regenerated per seed against that seed's own clean model: the harder, more
honest test). Significance by **Welch's t-test** against the clean baseline.

**Results (5 seeds):**

| condition | mean ± sd | range | vs. Clean (Welch's t) | verdict |
|---|---|---|---|---|
| **Clean baseline** | **49.9 ± 1.9%** | 47.1-52.1 | n/a | n/a |
| HarmonyDagger 0.03 (quiet) | 49.5 ± 5.9% | 40.4-55.4 | **p = 0.886** | **not significant** |
| HarmonyDagger 0.30 (audible) | 46.5 ± 2.8% | 43.3-50.8 | **p = 0.059** | **not significant** |
| **Learned protection (20 dB)** | **28.9 ± 4.5%** | 22.9-33.8 | **p = 0.0001** | **SIGNIFICANT** |
| *chance* | *12.5%* | | | |

![Figure 5](figures/fig_seeds.png)

*Figure 5. Error bars are ±1 sd; white dots are the individual runs.*

Finding 1. The negative result is now statistically defensible. HarmonyDagger's effect on AI
learning is statistically indistinguishable from doing nothing (p = 0.886 quiet, p = 0.059 audible).
Its per-seed range (40.4-55.4%) *straddles* the clean baseline: on some seeds the "protected" model
scored higher than the unprotected one. That is the signature of no effect, not of weak protection.

Finding 2. The positive result is highly significant. The learned protection reaches
**28.9 ± 4.5%** with **p = 0.0001**, separating cleanly from the clean baseline with no overlap across
any seed.

Finding 3. This experiment corrected a real overstatement. The single-run figure quoted earlier
(15.4%) was an optimistic seed; the honest multi-seed mean is **28.9%**. The protection is therefore
strong and significant, but does not reduce the learner to chance, a materially weaker claim than
the one-run number suggested, and the one this report stands behind. Section 8's single-run values are
retained for the per-budget comparison but the numbers here supersede them for any headline claim.

**Note on variance.** HarmonyDagger's standard deviation (5.9) is three times the clean baseline's
(1.9). Adding noise that carries no learnable signal makes training *less stable* without making it
less effective, an interesting side-observation, though with n = 5 it is suggestive rather than
established.

## 13. Experiment K: The control: is it the *optimization*, or just the noise?

Why this matters. Experiment J establishes that the learned perturbation drops the classifier from
49.9% to 28.9% with p = 0.0001. It does **not** establish *why*. The obvious competing explanation is
that any perturbation of that magnitude would do the same, in which case the contribution is "add
noise" and the optimization is decorative. Until that alternative is excluded, "learned protection
works" is an **untested attribution**, not a result. HarmonyDagger is not an adequate control: it is
psychoacoustically shaped *and* sits at a different SNR, so it varies two things at once.

Protocol. Uniform random noise, everything else held identical, same data, same split, same
architecture, same 25 epochs, same 5 seeds. Two controls are run, because "same budget" is ambiguous
in a way that matters:

- **Matched L-infinity**, uniform on [-ε, +ε], the same ball PGD is projected onto. But PGD uses
 `sign()`, so it lands on the *corners* of that ball (|δ| = ε everywhere) while uniform noise has RMS
 ε/√3. The random control is therefore **~4.8 dB quieter**, which biases the test in favor of the
 learned attack.
- Matched RMS / matched SNR, uniform scaled by √3 so its noise *power* equals the learned
 perturbation's. This is the fair and stricter control: identical audible noise, only the optimization
 differs.

Reporting only the first would overstate the result, so both are reported.

**Results (5 seeds each):**

| condition | SNR | accuracy (mean ± sd) | vs. Clean | vs. Learned |
|---|---|---|---|---|
| **Clean baseline** | n/a | **49.9 ± 1.9%** | n/a | n/a |
| Random noise, matched L-infinity | 24.8 dB | 44.3 ± 4.4% | p = 0.042 | **p = 0.0006** |
| **Random noise, matched RMS/SNR** *(the fair control)* | **20.0 dB** | **40.4 ± 3.8%** | **p = 0.0024** | **p = 0.0027** |
| **Learned perturbation** | 20.3 dB | **28.9 ± 4.6%** | p = 0.0001 | n/a |
| *chance* | | *12.5%* | | |

Attribution of the 21.0-point total drop (using the fair, matched-SNR control):

| source | points | share |
|---|---|---|
| noise magnitude alone | 9.5 | 45% |
| **the optimization** | **11.5** | **55%** |

![Figure 6](figures/fig_control.png)

*Figure 6. The gray bracket is the damage available from noise power alone; the coral bracket is what the optimization adds on top.*

Finding 1. The optimization is the dominant cause, and significantly so. At *identical* noise
power (20 dB SNR), the learned perturbation costs the classifier **11.5 more points** than random noise
does, with **p = 0.0027**. The attribution holds.

Finding 2. But random noise is not harmless, and the earlier framing overstated the case. Equal-power
random noise alone costs 9.5 points (49.9% → 40.4%, p = 0.0024). Nearly half the effect is available
from magnitude alone. The correct claim is therefore **"optimization roughly doubles the damage of
equal-power noise"**, *not* "noise alone does nothing". Any statement of the form "the learned
perturbation is what stops the AI learning" without this qualifier is unsupported by the data.

Finding 3. This control also explains HarmonyDagger's failure more precisely. HarmonyDagger at
17.2 dB SNR is *louder* than the fair random control at 20.0 dB, yet it does **nothing** (p = 0.886)
while random noise at lower power costs 9.5 points. Psychoacoustic shaping is therefore not *ineffective*; it is actively worse than undirected noise of the same budget, because it
concentrates its energy precisely where human hearing is least sensitive, which is uncorrelated with
where a neural network extracts features. This is the sharpest available statement of the mechanism
mismatch.

Why this experiment was run. It is the experiment most likely to have falsified the project's
headline claim. It did not falsify it, but it did force a materially weaker and more accurate wording,
which is why it was run.


## 14. Experiment G: Training my own voice model (Knob 2) and validating the combined metric

What was built. A personal **RVC voice-conversion model** trained from scratch on my own singing:
29 min 39 s of clean vocals → 674 training chunks → pitch (RMVPE) and content (ContentVec) features →
120 epochs / 13,920 steps on the RTX 3060 (HiFi-GAN vocoder, fine-tuned from a 48 kHz pretrained
base). Lowest generator loss 16.199 at epoch 75. The result is a model file I own and can call from my
own pipeline, unlike the closed tool used for the earlier proof-of-concept.

Correction: see Experiment M. The chain below was *described* as running end to end, but the
delivered artifact (`ai_vocal_FINAL.wav`) was produced by running the voice model on the **raw** take,
not on the Knob 1 output. Experiment M further shows the two stages **do not compose** even when
chained correctly. The Knob 2 measurements in this section remain valid **as measurements of the voice
model applied to a raw vocal**; they do not describe a working two-knob pipeline.

**The intended chain:**
`raw vocal → Knob 1 (pitch correction) → Knob 2 (my voice model) → output`, with conversion taking
~5 seconds per clip.

Results (loudness-matched, metrics only: no listening):

| version | DNSMOS | jitter % | shimmer % | combined |
|---|---|---|---|---|
| 1. Raw human take | 3.11 | 0.99 | 6.49 | 0.717 |
| 2. After Knob 1 (pitch-corrected) | 3.06 | 1.02 | 6.51 | 0.708 |
| **3. After Knob 2 (my AI voice model)** | **3.13** | 0.95 | 6.82 | **0.719** |

Finding 1. The two-knob design is validated. Pitch correction *costs* perceived quality
(3.11 → 3.06, the known crude-resynthesis artifact quantified in Experiment C), and the voice model
recovers it and slightly exceeds the original (→ 3.13). This is the project's core hypothesis:
"fix the pitch, then repair the damage with a model of the singer's own voice", measured rather than
asserted. (At an early checkpoint, epoch 30, the same measurement gave 3.01: the benefit required full
training, which is itself a useful data point.)

Finding 2. The AI-ness hypothesis behind the combined metric is refuted. The combined metric assumed
AI processing **over-smooths micro-variation**, so shimmer would collapse and flag it. It did not:
shimmer **rose** (6.49 → 6.82) and the naturalness term stayed saturated at 1.0, contributing nothing.

Why: and this is the useful insight. RVC is a **voice-conversion** model, not a generative one: it
replaces timbre while inheriting the source performance's dynamics. Loudness variation is carried
over from the original singing, so shimmer passes through largely untouched. The "AI over-smooths"
effect is characteristic of **synthesis** models (TTS, full generation), not conversion.

Consequence for the metric work (Section 15). There is no single "AI-ness" metric: **the right measure
depends on which kind of AI produced the audio.** Dynamics-based measures (jitter, shimmer) can flag
synthesis but not conversion. For conversion models the signal must be sought in the **timbre domain**,
speaker-embedding drift from the singer's real voice, spectral-envelope regularity, or a learned
synthetic-voice detector. This refines the exploratory direction from a guess into a targeted hypothesis.

## 15. Experiment L: Measuring the two-knob thesis with a metric that fits the artifact

Why this was run. Experiment G's evidence for the two-knob thesis was DNSMOS: 3.11 → 3.06 → 3.13.
Those deltas are small (0.05 and 0.07 on a 1-5 scale) and DNSMOS is speech-trained, so the conclusion
rested on differences barely larger than the metric's noise. The artifact Knob 1 introduces is
crude-resynthesis noise between the harmonics, visible as a filled-in spectral floor. DNSMOS has no
term for that. A metric matched to the defect should show a far larger and more interpretable signal.

**Metrics used** (all standard in voice-quality analysis, none requiring a reference):

| metric | what it measures | why it fits |
|---|---|---|
| **HNR** (Harmonic-to-Noise Ratio, dB) | energy at harmonic peaks vs. Energy in the valleys between them | directly measures noise filling the harmonic gaps |
| **CPP** (Cepstral Peak Prominence, dB) | how sharply the cepstrum peaks at the pitch period | the standard clinical correlate of voice quality; falls when periodicity is polluted |
| **inter-harmonic floor** (dB) | median valley energy relative to harmonic-peak energy | the spectral floor itself |
| **non-harmonic energy** (%) | HPSS percussive/residual share of total energy | overall noise-like content |

**Results:**

| stage | HNR (dB) | CPP (dB) | inter-harmonic floor (dB) | non-harmonic energy | DNSMOS |
|---|---|---|---|---|---|
| Raw human take | **37.63** | 17.93 | -16.84 | 6.3% | 3.11 |
| Knob 1, pitch-corrected | **28.23** | 16.63 | **-8.99** | 12.4% | 3.06 |
| **Knob 2, my RVC voice model** | **38.07** | 17.50 | -16.66 | 11.6% | **3.13** |

![Figure 7](figures/fig_hnr.png)

*Figure 7. The same three files scored by a metric matched to the artifact (left) and by DNSMOS (right).*

Finding 1. Knob 1's damage is far larger than DNSMOS suggested. Pitch correction costs
**9.4 dB of HNR** (37.63 → 28.23) and raises the inter-harmonic floor by **7.85 dB** (-16.84 → -8.99);
non-harmonic energy doubles (6.3% → 12.4%). DNSMOS recorded this same degradation as a **0.05 drop**.
The resynthesis artifact is not a marginal quality cost; it is a **large, precisely measurable
corruption of harmonic structure**, and the project had been under-reporting it by using the wrong
metric.

**Finding 2: the voice model produces clean harmonic structure, but this does NOT confirm the
two-knob thesis.** The RVC output reaches **38.07 dB HNR, slightly above the original human take**,
with the inter-harmonic floor back at -16.66 dB. On its own that is a strong result for Knob 2. It was
initially read as *"Knob 1 costs naturalness, Knob 2 buys it back"*, a 9.8 dB swing replacing a 0.07 MOS
wobble. **That reading is wrong**: the three files compared here are not a pipeline. Rows 2 and 3 are
two *independent* treatments of the same raw take, not consecutive stages. Experiment M measures the
actual composition and finds the voice model **erases the pitch correction**. What this section
establishes is narrower and still worth having: **HNR is the right metric for this artifact, and the
voice model synthesizes cleanly.**

Finding 3. Knob 2 is not a pure win, and the metric says where. Non-harmonic energy does **not**
return to baseline (6.3% → 11.6%): the voice model rebuilds clean harmonic structure but leaves more
broadband content than the original take. HNR and the inter-harmonic floor are fully restored while
non-harmonic energy is not, which localises the residual defect to **wideband content outside the
harmonic series** rather than to the harmonics themselves, consistent with a vocoder trained on
30 minutes of audio for 120 epochs.

Finding 4. This is a third falsified metric, and it follows the same pattern as the first two.
DNSMOS was adopted because it is standard, no-reference, and convenient. It was never tested against
the specific artifact this project produces. When finally tested, it **under-reported a 9.4 dB
degradation as 0.05 MOS**. SNR (Experiment F), shimmer (Experiment G), and now DNSMOS were each adopted
for convenience and each failed a direct test. DNSMOS remains usable for *relative, same-artifact*
comparisons, but HNR and CPP are the correct primary metrics for the tuning pipeline and are adopted
as such going forward.

Methodological note, the failure that prompted this. The Knob 2 output was reported as audibly
defective ("staticky"). Six objective diagnostics were run, spectral flatness, voiced fraction,
band energy to Nyquist, clipping, sample discontinuities, dropouts, and all came back clean; the cause
was ultimately a playback sample-rate mismatch on the listening machine, not the file. Two things
follow. First, the ear correctly flagged a real problem, and the metrics correctly reported the file was
fine; they were answering different questions. Second, chasing it produced the HNR/CPP analysis above,
which materially strengthened the report. **A metrics-only evaluation protocol still needs a human in
the loop to decide *what to measure*; the listening is not the evidence, but it is the alarm.**


## 16. Experiment M: The two knobs do not compose, and the report previously claimed they did

**How this was found.** Melodyne screenshots of the "final" vocal were inspected alongside the raw take.
The note bodies looked cleaner, which was initially read, by eye, as the tuning having worked. Direct
measurement contradicted that reading, and pulling the thread exposed a structural problem with the
pipeline that the earlier metrics had not been arranged to detect.

First finding, the delivered "final" file was never tuned. Frame-by-frame comparison of the pitch
contours:

| comparison | median difference |
|---|---|
| `ai_vocal_FINAL.wav` vs. **raw take** | **0.0 cents** |
| `ai_vocal_FINAL.wav` vs. Knob 1 output | 10.0 cents |

The voice model had been run on the *raw* take, not on the pitch-corrected one. The claim in
Experiment G that "the full two-knob chain now runs end to end" was **not supported by the artifact it
referred to**, and is withdrawn.

Second finding, re-running the chain correctly did not fix it. The voice model was re-run on the
Knob 1 output (`ai_vocal_CHAINED.wav`). The tuning gain vanished anyway. Both pipeline orders were then
measured against one fixed reference key (A# major, estimated from the raw take, applied to all files,
the earlier per-file key estimation was invalid because it scored three versions of the same
performance against three different scales).

Results: five pipelines, one performance:

| pipeline | median cents-off | frames in tune (< 20¢) | vibrato retained | non-harmonic energy | HNR (dB) |
|---|---|---|---|---|---|
| 1. Original raw take | 29.2 | 36.7% | 16.7¢ | 6.3% | 37.6 |
| 2. **Knob 1 only** | **20.8** | **45.3%** | 15.4¢ | 12.4% | **28.2** |
| 3. Knob 2 only *(the delivered "final")* | 29.2 | 37.4% | 15.4¢ | 11.6% | **38.1** |
| 4. **Knob 1 → Knob 2** *(intended order)* | **29.2** | 37.2% | 16.3¢ | 12.2% | 37.6 |
| 5. **Knob 2 → Knob 1** *(reversed)* | **20.8** | 42.9% | 14.7¢ | 15.8% | **29.0** |

Finding 1. Knob 2 erases Knob 1. In the intended order (row 4) the pitch correction is completely
undone: 20.8¢ → 29.2¢, exactly back to the untuned value. The mechanism is clear. RVC re-estimates f0
from its input with RMVPE and re-synthesizes through the HiFi-GAN vocoder, and **the vocoder's own
pitch-reproduction error (~10 cents) is larger than the correction Knob 1 applies (~8.4 cents)**. The
correction is inside the resynthesis noise floor, so it does not survive.

Finding 2. Reversing the order preserves the tuning but re-introduces the artifact. Row 5 keeps
the 20.8¢ tuning, but HNR falls back to 29.0 dB because Knob 1's crude resynthesis is now the *last*
stage with nothing downstream to repair it. Non-harmonic energy is the worst of any configuration
(15.8%).

Finding 3. The honest conclusion: the two knobs cannot be composed as independent serial stages.

> THIS CONCLUSION IS OVERTURNED, see Experiment R. It was measured with the overlap-add
> resynthesis, which Experiments P and Q proved was discarding 86% of the correction. With that stage
> replaced, the chain preserves tuning completely (11.9¢ → 12.2¢, a 0.3¢ drift, p = 0.363) and the
> serial two-knob thesis is **confirmed**. The finding below describes a defective resynthesis, not the
> architecture. It is retained because the reasoning that produced it is the reason the defect was
> eventually found.
>
> In-tune or clean, the current design gives one or the other, never both.
> Knob 1 → Knob 2 = clean (HNR 37.6 dB) but not in tune (29.2¢).
> Knob 2 → Knob 1 = in tune (20.8¢) but not clean (HNR 29.0 dB).

This refutes the serial form of the two-knob thesis, which the report previously reported as
confirmed on the strength of DNSMOS deltas of 0.05-0.07. Those deltas were too small to detect a
failure this large; the two metrics that do detect it (cents-off and HNR) were never applied to the
same files at the same time until now.

Finding 4. The fix is architectural, it was predicted, and it was then tested and confirmed. The
two stages conflict because pitch correction happens in the *audio* domain and is thrown away when the
vocoder re-derives pitch from that audio. The correct design injects the **corrected f0 contour directly
into the vocoder**, bypassing RMVPE re-estimation, so the model synthesizes clean harmonic structure *at
the corrected pitch* in a single pass. This predicted a configuration reaching ≈ 20¢ *and* ≈ 38 dB HNR
simultaneously, something no serial order achieved.

**The prediction was tested** using RVC's f0-domain correction path (`--f0-autotune`), which snaps the
pitch contour *before* synthesis rather than editing audio afterwards:

| pipeline | median cents-off | frames in tune (< 20¢) | vibrato retained | HNR (dB) |
|---|---|---|---|---|
| Original raw take | 29.2 | 36.7% | 16.7¢ | 37.6 |
| Knob 1 only (audio-domain) | 20.8 | 45.3% | 15.4¢ | 28.2 |
| Knob 1 → Knob 2 (serial) | 29.2 | 37.2% | 16.3¢ | 37.6 |
| Knob 2 → Knob 1 (reversed) | 20.8 | 42.9% | 14.7¢ | 29.0 |
| **f0-injection, strength 0.5** | **19.2** | 53.3% | 13.6¢ | **36.8** |
| **f0-injection, strength 0.8** | **10.8** | **59.8%** | 12.8¢ | **36.4** |
| **f0-injection, strength 1.0** | **9.2** | **60.8%** | 12.9¢ | **36.0** |

The result exceeds the prediction. At strength 0.8 the f0-injection pipeline reaches **10.8 cents
median error with 36.4 dB HNR**, *twice as in-tune as the audio-domain tuner* (20.8¢) while retaining
**8.2 dB more harmonic cleanliness** (36.4 vs 28.2 dB). No serial ordering comes close to either
number simultaneously. The mechanism proposed in Findings 1-3 is therefore not plausible: it is
the correct explanation, and acting on it produces a working two-knob pipeline.

The remaining cost is expression, and it is measurable. Vibrato falls from 16.7¢ to 12.8¢: roughly a quarter of the pitch movement inside notes is flattened. This is the classic autotune trade-off, it is
now quantified rather than argued about, and it is what the strength knob exists to control (0.5 keeps
13.6¢ of vibrato at 19.2¢ accuracy; 1.0 pushes to 9.2¢ accuracy for no further expressive cost).
Strength 0.8 is the recommended operating point.

**One honest limitation.** RVC's f0-autotune snaps **chromatically** (to all twelve semitones), whereas
Knob 1 snaps to **in-key** notes using the estimated key. The architectural principle is validated, but
the production version requires porting the key-aware snapping logic from `vocal_tuner.py` into the f0
path, a small, well-defined piece of work, and the immediate next build.

Why this belongs in the report rather than being quietly fixed. The defect survived an entire
semester of metric-driven evaluation because each metric was applied to the stage it was chosen for:
cents-off to the tuner, DNSMOS and HNR to the voice model. No experiment measured *both properties on
the same artifact*, which is precisely where the failure lived. The lesson generalizes beyond this
project: **a metric suite that covers every component does not necessarily cover the composition of
those components.**


## 17. Experiment O: Does the tuning result generalize beyond one performance? (No, and the reason is diagnosable)

Why this matters. Experiments G, L and M were all measured on a **single vocal**. The f0-injection
result was mechanistically motivated, but n = 1 is not a general claim. This repeats the comparison on
6 real solo vocals from 6 different singers (MIR-1K, isolated vocal channel), with the key fixed
per clip from the original so all four conditions of a clip are scored against the same scale, and
differences tested with **paired t-tests across clips**.

**Results (6 vocals, 6 singers):**

| condition | median cents-off | frames in tune (< 20¢) | HNR (dB) |
|---|---|---|---|
| Original raw take | 41.9 ± 14.6¢ | 27.5% | 32.7 ± 5.1 |
| **Knob 1 only (audio-domain)** | **43.1 ± 15.8¢** | 27.1% | **25.2 ± 3.7** |
| Knob 1 → Knob 2 (serial) | 40.0 ± 10.7¢ | 27.8% | 37.7 ± 1.8 |
| **f0-injection (strength 0.8)** | **31.4 ± 17.4¢** | **45.0%** | **36.3 ± 2.0** |

**Paired tests across clips:**

| comparison | difference | p | verdict |
|---|---|---|---|
| Knob 1 vs. Original, *pitch* | +1.1¢ (worse) | p = 0.703 | **not significant** |
| Knob 1 vs. Original, *HNR* | -7.4 dB | **p = 0.0028** | **SIGNIFICANT damage** |
| **f0-injection vs. Original, pitch** | **-10.5¢** | **p = 0.035** | **SIGNIFICANT improvement** |
| **f0-injection vs. Knob 1, pitch** | **-11.7¢** | **p = 0.038** | **SIGNIFICANT** |
| **f0-injection vs. Knob 1, HNR** | **+11.1 dB** | **p = 0.00012** | **SIGNIFICANT** |

Scope: read this section with Experiments Q and R. Every measurement below uses the **old
overlap-add resynthesis**, later proven (P) to discard 86% of the correction and replaced (Q). With the
fixed resynthesis the tuner **does** generalize across these same six singers (33.6¢ → 11.9¢,
p = 0.00012) and composes with the voice model (R). This section documents a **broken build**, not a
limitation of the design. It is retained because the generalization test is what exposed the defect.

Finding 1. Knob 1 (as built at the time) does not work on singers it was not tuned against. On the author's own vocal it
improved pitch from 29.2¢ to 20.8¢. Across six unfamiliar singers it produces **no significant pitch
improvement at all** (+1.1¢, p = 0.703) while **significantly degrading harmonic structure**
(-7.4 dB HNR, p = 0.0028). It costs cleanliness and buys nothing. The single-vocal success in
Experiments C/G/L/M was **not representative**.

Finding 2. The cause is key estimation, and the evidence is direct. The tuner estimates the key
from a chroma profile, then snaps toward in-key notes. Comparing its estimate against an independent
estimator:

| clip | tuner's key | independent key | agree? | pitch before → after |
|---|---|---|---|---|
| heycat_2_01 | B | B minor | DONE | 60.8¢ → **59.2¢** (better) |
| Ani_3_03 | B | B major | DONE | 29.2¢ → **20.8¢** (better) |
| jmzen_2_04 | B | A# minor | NO | 30.8¢ → 29.2¢ (≈flat) |
| bug_5_02 | E | D# minor | NO | 59.2¢ → 59.2¢ (no change) |
| amy_15_02 | D# | B major | NO | 40.8¢ → **49.2¢ (WORSE)** |
| bobon_3_03 | C# | G major | NO | 30.8¢ → **40.8¢ (WORSE)** |

**The key estimator agrees on only 2 of 6 clips, and those are exactly the two where the tuner
helps.** Where the estimate is badly wrong (amy: D# vs B; bobon: C# vs G) the tuner snaps notes toward
the wrong scale and makes pitch **actively worse**. The key detection feeding the snapper is therefore
a real defect.

Correction: see Experiment P. This section concluded that key detection *was* the failure. That
attribution was premature: it named the first plausible cause found rather than a tested one. Experiment
P supplies the **ground-truth key** and finds the tuner still gains only 1.9¢ (p = 0.21). The actual
root cause is the **resynthesis**, which discards 86% of the correction. Key detection is a genuine bug
worth fixing, but it is not why the tuner fails.

**Finding 3: the tuner's own metric hid this completely, and that is the most serious methodological
failure in the report. The tuner reported a pitch improvement on 6 of 6 clips** (e.g. Bobon
"57.5¢ → 44.4¢"), because it measures cents-off against its own key estimate. When the estimate is
wrong, the tool moves notes toward that wrong scale and scores itself as improving. Independent
measurement against a separately-estimated key shows the opposite. This is a **self-validating
metric**, the tool grading its own homework using its own error, and it is a strictly worse failure
mode than the borrowed metrics falsified earlier (SNR, shimmer, DNSMOS), because those at least came
from outside the system. **Any metric that shares a failure mode with the component it evaluates
cannot detect that component failing.**

Finding 4. F0-injection generalizes, and the reason it generalizes is now clear. It is the only
condition that significantly improves pitch across unfamiliar singers (-10.5¢, p = 0.035; in-tune
frames 27.5% → **45.0%**) while holding HNR at 36.3 dB. It does this because RVC's f0 correction snaps
chromatically, it never estimates a key at all, so it has no key-estimation failure mode to
inherit. The property that looked like a *limitation* in Experiment M (chromatic rather than key-aware)
is in fact the reason it is robust.

**Consequence for the product.** The recommended pipeline is **f0-domain chromatic snapping inside the
vocoder**, not audio-domain key-aware snapping. If key-aware behavior is wanted later, the key
estimator must first be validated independently, on this evidence it is roughly 33% accurate on
unfamiliar material, which is not usable. That reverses the design priority the project has been
operating under all semester.

Honest scope. Six clips is a small sample and the per-clip variance is high (sd 14-17¢), which is
why paired testing across clips was used rather than pooled comparison. The f0-injection advantage
clears significance at p = 0.035-0.038 for pitch and p = 0.00012 for HNR; the Knob 1 *null* result is
a failure to reject rather than proof of no effect. A larger multi-singer run is the obvious follow-up
and is now cheap to do.


## 18. Experiment P: Manual key entry, and finding the real root cause

Origin. Experiment O attributed the tuner's failure to key detection (correct on 2/6 clips). The
natural fix, and the one every professional tool implements, is to let the user **type the key in**
rather than relying on detection, Melodyne, Auto-Tune and Waves all work this way. This experiment
implements that option and tests whether it rescues the tool.

Two defects were found in the code while implementing it, both real:

1. `estimate_key()` returned `argmax` of summed chroma, the **loudest** pitch class, which is
 typically the 5th or the 3rd, not the tonic. There was no profile correlation of any kind.
2. Only `MAJOR_SCALE_STEPS` existed. There was no minor-scale support at all, so every minor-key
 vocal was snapped to a major scale *by construction*, independent of detection quality.

Both were fixed: Krumhansl-Kessler profile correlation replaces the `argmax`, natural minor was added,
and `run(..., key="A# minor")` now accepts a user-specified key (falling back to auto-detection).

**Ground truth.** MIR-1K ships frame-level pitch labels (`.pv`, MIDI semitones). The true key of each
clip is derived from the duration-weighted pitch-class histogram of those labels, so the reference
is independent of every estimator under test.

Key-detection accuracy against ground truth (6 clips):

| estimator | correct |
|---|---|
| Original (`argmax` chroma, major-only) | **1 / 6** |
| New (KK correlation + minor) | **2 / 6** |

Tuning results, all scored against the ground-truth key:

| condition | median cents-off | frames in tune | vs. Untuned |
|---|---|---|---|
| Original (untuned) | 33.6 ± 8.5¢ | 33.6% | n/a |
| Tuner, OLD auto key | 33.9 ± 10.4¢ | 32.9% | +0.3¢, p = 0.92 |
| Tuner, NEW auto key | 33.6 ± 10.3¢ | 33.9% | -0.0¢, p = 1.00 |
| **Tuner, MANUAL key (ground truth)** | **31.7 ± 10.0¢** | 36.3% | **-1.9¢, p = 0.21, not significant** |

Finding 1. Manual key entry does not rescue the tuner, and Experiment O's diagnosis was wrong.
Handed the correct key, the tuner improves pitch by **1.9 cents** and fails significance (p = 0.21).
Key detection was a genuine bug, but it was **not the bottleneck**. Experiment O attributed the failure
to the first plausible cause found rather than to a tested one; that attribution is withdrawn.

Finding 2. The real cause is the resynthesis, and it is measurable to the cent. Comparing the
target pitch track the tuner *computes* against the pitch of the audio it *produces*:

| clip | original | TARGET computed | ACTUAL output | correction lost |
|---|---|---|---|---|
| heycat_2_01 | 48.7¢ | 9.7¢ | 41.3¢ | +31.6¢ |
| jmzen_2_04 | 38.7¢ | 7.7¢ | 31.3¢ | +23.6¢ |
| Ani_3_03 | 21.3¢ | 4.3¢ | 18.7¢ | +14.4¢ |
| amy_15_02 | 51.3¢ | 10.3¢ | 48.7¢ | +38.4¢ |
| bobon_3_03 | 38.7¢ | 7.7¢ | 31.3¢ | +23.6¢ |
| bug_5_02 | 41.3¢ | 8.3¢ | 41.3¢ | +33.1¢ |
| **mean** | **40.0¢** | **8.0¢** | **35.4¢** | **+27.4¢** |

The snapping logic is excellent; it produces a target track at 8.0 cents. The resynthesis then
delivers audio at 35.4 cents. Of a 32.0-cent intended correction, **4.6 cents survives: 14%. 86% of
the correction is destroyed between the target and the output.**

Finding 3. The mechanism, and why it also explains the HNR damage. `apply_correction()`
pitch-shifts overlapping windows independently with `librosa.effects.pitch_shift` and sums them
without phase alignment. The output at any instant is a smear of differently-shifted copies, so its
measured pitch collapses back toward the original, and the phase incoherence between summed windows
is the same thing that showed up in Experiment L as a **9.4 dB HNR loss**. One defect produces both
symptoms: the correction does not arrive, and the voice is damaged in the attempt.

**Finding 4: this closes the argument for f0-injection, which now rests on a measured cause rather
than an inference.** A neural vocoder *synthesizes* at the requested f0 instead of splicing shifted
copies of the original, so there is no realization gap and no phase smearing. That is why
f0-injection is the only condition in Experiments M/O that improves pitch **and** preserves HNR
(-10.5¢, p = 0.035, HNR held at 36.3 dB). The advantage was previously explained by "it does not
estimate a key"; Experiment P shows the key was never the deciding factor. **The real reason is that
it can realize the pitch it is asked for.**

**What is kept anyway.** Manual key entry and minor-scale support remain in the tool. They fix genuine
defects, they match what professional tools do, and they will matter once the resynthesis is replaced:
a correct key is necessary but not sufficient. They are not the fix on their own.

Honest scope. 6 clips; the manual-key improvement (-1.9¢) is a failure to reject rather than proof
of no effect, and could reach significance with a larger sample. That does not change Finding 2, which
is a direct measurement rather than a hypothesis test: the 27.4-cent realization gap is present on
**every clip**, ranging from 14.4¢ to 38.4¢.


## 19. Experiment Q: Replacing the resynthesis: the fix, built and verified

**The prediction being tested.** Experiment P measured the root cause: the overlap-add resynthesis
realizes only 14% of the pitch correction it is asked for, and its phase incoherence is the same defect
that costs 9.4 dB of HNR (Experiment L). It predicted that resynthesizing with a vocoder capable of
delivering a requested f0 would fix both symptoms at once. This builds that fix and tests it.

What changed: exactly one stage. `apply_correction_world()` decomposes the voice with the **WORLD
vocoder** into f0, spectral envelope and aperiodicity, **replaces the f0 contour outright**, and
resynthesizes. The envelope carries the timbre, so the voice is preserved while the pitch becomes
exactly what was requested. Pitch tracking, key, snapping and strength are **identical** between
conditions, so any difference is attributable to the resynthesis alone. The original method is retained
as `resynth="overlap"` so Experiment P stays reproducible.

Results (same 6 vocals, same ground-truth keys, strength 0.8):

| condition | median cents-off | frames in tune | HNR | correction realized |
|---|---|---|---|---|
| Original (untuned) | 33.6 ± 8.5¢ | 33.6% | 32.7 dB | n/a |
| *TARGET the snapper computes* | *8.0 ± 2.1¢* | n/a | n/a | *(the ceiling)* |
| Tuned, **overlap-add** (old) | 31.7 ± 10.0¢ | 36.3% | **25.9 dB** | **7.5%** |
| **Tuned, WORLD vocoder (new)** | **11.9 ± 3.6¢** | **65.8%** | **39.1 dB** | **84.6%** |

| comparison | difference | p |
|---|---|---|
| WORLD vs. Untuned, pitch | **-21.7¢** | **p = 0.00012** |
| overlap-add vs. Untuned, pitch | -1.9¢ | p = 0.208 (ns) |
| WORLD vs. Overlap-add, HNR | **+13.1 dB** | **p = 0.00002** |
| **WORLD vs. Untuned, HNR** | **+6.4 dB** | **p = 0.00044** |

Finding 1. The fix works, and the prediction was quantitatively right. Correction realized goes
from **7.5% to 84.6%**; the output lands at 11.9¢ against a target ceiling of 8.0¢. Frames in tune
nearly double, 33.6% → **65.8%**. The tuner now produces a **significant** pitch improvement
(p = 0.00012) where it previously produced none (p = 0.208). Experiment P's diagnosis is confirmed by
construction: change only the resynthesis, and the tool starts working.

Finding 2. The HNR damage was the same defect, and it is not repaired but reversed. HNR
rises 13.1 dB relative to the old method (p = 0.00002) and, more surprisingly, ends **6.4 dB above the
untuned original** (p = 0.00044). Experiment L had recorded a 9.4 dB *loss* from tuning; the fixed
pipeline delivers a *gain*. WORLD resynthesis regularizes the harmonic structure, so the corrected
vocal is measurably cleaner than the take it came from. One defect had produced both the pitch failure
and the quality failure, exactly as Experiment P argued.

Finding 3. The repaired tuner now outperforms the f0-injection workaround. Re-scoring the
Experiment M/O f0-injection outputs against the **same ground-truth keys** so the comparison is valid:

| approach | median cents-off | frames in tune | HNR |
|---|---|---|---|
| untuned original | 33.6¢ | 33.6% | 32.7 dB |
| overlap-add tuner (old) | 31.7¢ | 36.3% | 25.9 dB |
| f0-injection via RVC | 27.8¢ | 47.0% | 36.3 dB |
| **WORLD tuner (new)** | **11.9¢** | **65.8%** | **39.1 dB** |

The project's own tool, once its resynthesis is correct, beats the neural workaround on all three
measures. This also explains why f0-injection worked at all: RVC's vocoder *synthesizes* rather than
splicing, which is the same property WORLD provides, and WORLD additionally allows **key-aware**
snapping, which RVC's chromatic autotune cannot do.

**Finding 4: the design conclusion reverses again, and this is the fourth reversal in the tuning
thread.** The sequence: Experiment M concluded the two knobs cannot compose serially; O concluded the
tuner does not generalize and blamed key detection; P rejected that attribution and measured the
resynthesis as the true cause; Q fixed the resynthesis and the tuner both generalizes *and* outperforms
the alternative that was recommended in its place. **The recommended architecture is now the project's
own tuner with vocoder resynthesis**, not f0-injection through a third-party voice model.

Honest scope. 6 clips, and every number here is scored against ground-truth keys, with
auto-detected keys the tuner will do worse, because key detection remains right on only 2/6 clips
(Experiment P). The correct product configuration is therefore **WORLD resynthesis + user-specified
key**, which is what `vocal_tuner.run(..., key="A# minor")` now does by default. Automatic key
detection remains the weakest component and is the clearest remaining engineering task. The two-knob
composition question (Experiment M) has **not** been re-tested with the fixed resynthesis and should be.


## 20. Experiment R: Re-testing composition with the fixed resynthesis: Experiment M is overturned

Why this was mandatory. Experiment M concluded, in bold, *"in-tune or clean, the current design
gives one or the other, never both"*, and declared the serial two-knob thesis refuted. That measurement
used the **overlap-add resynthesis**, which Experiment P showed discards 86% of the pitch correction and
Experiment Q showed was the sole cause of both the pitch failure and the HNR damage. M's premise was
therefore known to be broken, and its conclusion could not be left standing unchecked.

Protocol. Same 6 vocals, same ground-truth keys, strength 0.8, WORLD resynthesis throughout. Four
pipelines measured identically.

**Results:**

| pipeline | median cents-off | frames in tune | HNR |
|---|---|---|---|
| Original (untuned) | 33.6 ± 8.5¢ | 33.6% | 32.7 dB |
| Knob 1 (WORLD) only | 11.9 ± 3.6¢ | 65.8% | 39.1 dB |
| **Knob 1 → Knob 2** *(M's failing case)* | **12.2 ± 4.3¢** | 62.7% | 36.9 dB |
| **Knob 2 → Knob 1** *(reversed)* | **10.5 ± 0.6¢** | **67.9%** | **41.7 dB** |

| comparison | difference | p |
|---|---|---|
| Knob 1 → Knob 2 vs. Untuned | **-21.4¢** | **p = 0.00006** |
| **Knob 1 → Knob 2 vs. Knob 1 alone** | **+0.3¢** | **p = 0.363, no loss** |
| Knob 2 → Knob 1 vs. Untuned | **-23.1¢** | **p = 0.00105** |
| Knob 1 → Knob 2 vs. Untuned, HNR | +4.2 dB | p = 0.086 (ns) |

Finding 1. Experiment M's conclusion is overturned, and it was an artifact. The chain that
previously destroyed the correction now **preserves it completely**: Knob 1 alone gives 11.9¢, and after
passing through the voice model it is 12.2¢, a drift of **0.3 cents**, statistically indistinguishable
from no loss (p = 0.363). The claim *"in-tune or clean, never both"* was never a property of the
architecture. It was a property of a defective resynthesis stage. **The serial two-knob thesis is
confirmed.**

Finding 2. The mechanism M proposed was also wrong, and this explains why. M attributed the
failure to the vocoder's ~10¢ pitch-reproduction error exceeding the ~8.4¢ correction. That reasoning
was sound but the premise was false: the correction reaching the audio was never 8.4¢; it was 4.6¢,
because overlap-add had already discarded 86% of it. Once the correction arrives (a 21.7¢ change, far larger than the vocoder's reproduction error), it survives the voice model easily. **A
correction only gets erased if it was too small to begin with.**

Finding 3. The best configuration is Knob 2 → Knob 1, and it wins on every axis. Running the voice
model *first* and tuning *last* gives the lowest pitch error (**10.5¢**), the most frames in tune
(**67.9%**), the highest harmonic cleanliness (41.7 dB, 9.0 dB above the untuned original), and by
far the tightest variance across singers (**±0.6¢** vs ±3.6-4.3¢ for the other orders). The reason is
consistent with everything above: WORLD resynthesis is the final stage, so nothing downstream can
perturb the pitch it sets, and it regularizes the harmonic structure of whatever it is handed.

**Finding 4: this is the fifth reversal in the tuning thread, and the last one restores the original
hypothesis.** M: the knobs cannot compose. O: the tuner does not generalize; blame key detection.
P: key detection is not the cause; the resynthesis is. Q: fix the resynthesis and the tuner works.
R: with it fixed, the knobs compose after all. The project's founding two-knob hypothesis (correct the pitch, then restore the naturalness) is confirmed by measurement, at 10.5¢ and 41.7 dB
simultaneously, a configuration no experiment before Q could reach on either axis.

![Figure 8](figures/fig_tuning_arc.png)

*Figure 8. The whole tuning thread in two panels: pitch on the left, harmonic cleanliness on the right. One defect caused both failures.*

**Recommended production configuration.**

> Knob 2 (voice model) → Knob 1 (WORLD resynthesis, user-specified key), strength 0.8.
> 33.6¢ → 10.5¢, 33.6% → 67.9% of frames in tune, HNR 32.7 → 41.7 dB.

Honest scope. 6 clips; all scored with the correct key supplied, so automatic key detection (2/6,
Experiment P) remains the weakest component and the clearest next engineering task. The HNR gain for
the Knob 1 → Knob 2 order does not reach significance (p = 0.086), though the Knob 2 → Knob 1 order is
comfortably clear of it. Every conclusion here rests on the fixed resynthesis introduced in
Experiment Q, and would need re-checking if that stage changes again, which is precisely the lesson
this experiment exists to record.


## 21. Which metrics work best (the evaluation-of-metrics question)

- RMSE, fully fit for purpose. Objective, sensitive, and directly optimizable: it is the training
 loss for both the MLP and the LSTM, and the evaluation metric for all alignment experiments. It also
 exposed a failure the eye would miss, that the heuristic *increases* error at realistic corruption.
- SNR, necessary but not sufficient, and it misled us. It is the correct *imperceptibility* metric
 (industry-anchored at 20 dB) and correctly flagged material-dependence across genres (Experiment D).
 But Experiment F showed it says nothing about protection efficacy: HarmonyDagger scored well on
 SNR at every setting while providing zero protection. Optimizing a cloak for SNR alone optimizes the
 wrong objective. SNR should be reported as a *constraint* (stay above 20 dB), never as evidence that
 protection works.
- Classifier accuracy, the metric the protection work needed. Training a fresh model on
 protected audio and testing on clean audio is the only measurement that answered the central question.
 It is the metric that separated a method that fails completely from one that works.
- DNSMOS, the best single automatic quality proxy, used across all three projects. It correctly
 tracked the Knob-1 quality cost and the Knob-2 recovery (Experiment G). Weaknesses: speech-trained
 (absolute values are only meaningful on vocals, on full mixes we report before→after *change*), and
 it does **not** capture AI-ness.
- Jitter / shimmer, cheap to compute, but the hypothesis behind them was wrong. The correlation
 analysis was sound (jitter is redundant with DNSMOS at r = +0.94; shimmer is independent at r = -0.26),
 which justified combining DNSMOS + shimmer. But Experiment G refuted the underlying assumption:
 the AI vocal's shimmer *rose* rather than collapsing, because voice *conversion* inherits the source's
 dynamics. Independence from DNSMOS is not the same as measuring AI-ness.
- Combined Natural-Quality, solved one real problem, but not the one it was built for. It fixes the
 degenerate optimum (a homemade quality-only score drives the tuner to "change nothing"), and remains
 useful for that. As an AI-ness detector it did not fire: its naturalness term stayed saturated at 1.0
 across the human, pitch-corrected, and AI versions alike.

Overall lesson on metric selection. Two of the metrics we adopted early, SNR for protection and
shimmer for AI-ness, were chosen because they were *standard and convenient*, not because they had been
shown to measure the property we cared about. Both survived months of use before a direct test exposed
them. The generalizable methodology is: for every metric, run the experiment that could falsify it
(train an AI on the protected audio; measure a real AI vocal), rather than assuming a plausible proxy is
a valid one.

## 22. Exploratory: why "accepted metrics score well but it still sounds AI": toward a new metric

The professor's observation is real and our measurements support it: none of the accepted metrics
(SNR, PESQ-family, DNSMOS/MOS predictors) directly quantify the "AI-ish" quality. Our analysis of *why*:

1. They were built for other artifacts. SNR measures *added noise energy*, but AI-ness is not
 noise; it's *over-regularity*. A perfectly clean AI voice can have excellent SNR and DNSMOS and
 still sound synthetic. This is why "the SNR value may not help much, it's something else making it
 AI-like."
2. **The key refinement this semester (Experiment G): there is no single AI-ness metric, because the
 artifact depends on the *type* of AI.**
 - **Synthesis models** (TTS, full generation) build audio from scratch and tend to **over-smooth
 micro-variation**, for these, jitter/shimmer should work.
 - **Conversion models** (RVC, what a personal voice model is) replace *timbre* while
 inheriting the source performance's dynamics. Measured directly: the AI vocal's shimmer *rose*
 (6.49% → 6.82%) rather than collapsing. Dynamics-based metrics are structurally blind here.
 - **Consequence:** for the conversion case, which is what this project's Knob 2 uses, the AI-ness
 signal must be sought in the **timbre domain**, not the dynamics domain. This narrows the search
 considerably and is a more precise hypothesis than the project started with.
3. Candidate measures, now prioritized by the above:
 - Voiceprint drift (highest priority for conversion). Speaker/singer-embedding distance between
 the output and the singer's *real* voice. Directly targets timbre, the thing conversion changes.
 - **Spectral-envelope over-regularity.** Vocoders smooth breath noise and inharmonic texture; a
 breathiness / inharmonicity index targets the same domain.
 - **Phase / attack over-coherence.** Synthesis produces unnaturally consistent phase; still plausible,
 and testable on the same matched pairs.
 - **Learned synthetic-voice detector score.** The most direct "probability this is AI" number, and the
 natural benchmark the hand-designed metrics must beat.
 - **Micro-variation (jitter/shimmer).** Retained for the *synthesis* case; **demonstrated inadequate
 for conversion**.
4. Proposed research direction (exploratory, as agreed). Assemble matched pairs, the same
 performance as a real take and as an AI-converted take, which this project can now generate on demand
 with its own voice model: measure all candidates, and keep whichever best separates the pairs.
 Expect the answer to be a **combination**: perceived quality (DNSMOS-class) + a timbre-domain term.
 Two methodological requirements follow from Section 21's lesson: the metric must be validated against
 **human listening judgments** (otherwise we repeat the shimmer mistake), and tested on **both** model
 types. The infrastructure to do this (data, pipeline, a trained voice model, and an automated metric suite) is now in place.

## 23. Status summary & what remains

| Item | Status |
|---|---|
| Three working tools (tuning, alignment, protection) | DONE built, evaluated |
| Metrics identified, justified, applied across real data | DONE this report |
| Dataset target (50-100k clips) | DONE ~94,000 clips on disk (26,370 files, 40 GB) |
| Evaluation by metrics only (no manual listening) | DONE all twelve experiments (A-L) |
| Genre generalization test (16 named genres) | DONE Experiment D |
| First learned model (MLP aligner) | DONE trained, Experiment A |
| **LSTM aligner trained on GPU** | DONE **Experiment E: local RTX 3060, early-stopped** |
| **Statistical confidence for the ALIGNMENT thread** | DONE **Experiment N: 5 seeds, paired t-tests; heuristic significantly worse than doing nothing (p = 0.00002)** |
| **Does protection stop AI learning?** | DONE **Experiment F: answered; HarmonyDagger fails at any volume** |
| **Learned protection model** | DONE **Experiment F: large, significant reduction while inaudible** |
| **Personal AI voice model (Knob 2)** | DONE **Experiment G: 120 epochs on RTX 3060; full pipeline runs** |
| **Combined metric validated on a real AI vocal** | DONE **Experiment G: hypothesis refuted, direction refined** |
| **Cross-architecture transfer of the learned protection** | DONE **Experiment H: transfers, incl. To a recurrent CRNN** |
| **Robustness of the protection to removal attacks** | DONE **Experiment I: 5 purification attacks tested** |
| **Statistical confidence (multi-seed + significance tests)** | DONE **Experiment J: 5 seeds, Welch's t-test; corrected an earlier overstatement** |
| **Control: is it the optimization or just the noise?** | DONE **Experiment K: optimization accounts for 55%, p = 0.0027 vs equal-power noise** |
| **Tuning measured with an artifact-matched metric** | DONE **Experiment L: HNR/CPP; 9.4 dB cost, repaired by Knob 2** |
| **Two-knob thesis (re-tested after the fix)** | DONE **Experiment R: M OVERTURNED. Chain preserves tuning (0.3¢ drift, p = 0.363). Best: Knob 2 → Knob 1 = 10.5¢ + 41.7 dB** |
| **Tuning tool FIXED and verified** | DONE **Experiment Q: WORLD resynthesis: 84.6% of correction realized (was 7.5%), 11.9¢ (p = 0.00012), HNR +6.4 dB vs untuned** |
| **Root cause of the tuning failure** | DONE **Experiment P: NOT key detection (manual key: -1.9¢, p = 0.21). The resynthesis loses 86% of the correction (target 8.0¢ → output 35.4¢)** |
| **Manual key entry + minor-scale support** | DONE **Added to `vocal_tuner.py` (`key="A# minor"`); fixes 2 real defects but is not the bottleneck** |
| **Does the tuning result generalize across singers?** | NO→DONE **Experiment O: Knob 1 does NOT (p = 0.703, and damages HNR); f0-injection DOES (p = 0.035). Cause diagnosed: key estimator 2/6** |
| **Do the two knobs compose?** | NOTE:→DONE **Experiment M: not serially (in-tune OR clean). F0-injection fix predicted, tested, CONFIRMED: 10.8¢ + 36.4 dB together** |
| VCU HPRC account (for larger future jobs) | pending requested; Athena has V100/A100/H100 |
| New AI-ness metric (timbre-domain, for conversion models) | exploratory exploratory (Section 22) |

**Compute note.** All model training in this report ran locally on an **NVIDIA RTX 3060 (12 GB)**:
the LSTM aligner, the genre-classifier learners, the learned protection, and the personal voice model.
Cluster access was requested for scale but proved unnecessary for the work presented here.

### Summary of results

| experiment | data | headline |
|---|---|---|
| A, alignment (easy regime) | 11 real vocal clips | corrupted 33.9 ms → MLP 2.6 ms |
| B, protection quality cost | 20 real materials | 20/20 imperceptible, ~0 quality cost |
| C, tuning sweep | 3 vocals × 4 strengths | pitch improves, but quality drops → motivates AI Knob 2 |
| D, genre generalization | 16 genres, 64 tracks | 11/16 genres fully safe; 5 have failing tracks |
| E, LSTM (hard regime) | 900 real clips, GPU | **NN 101.7 ms (worse) vs LSTM 70.6 ms** |
| **N, is the alignment result statistically real?** | 5 seeds, paired t-tests | **Yes. LSTM 71.2 ± 1.0 ms beats heuristic 99.7 ± 1.4 ms by 28.5 ms, p < 0.00001; heuristic significantly WORSE than doing nothing** |
| **F, does protection stop AI learning?** | **1,598 clips, 8 genres, GPU** | **HarmonyDagger: 0 protection at ANY volume, even when clearly audible. Learned protection: large drop at an inaudible 20.3 dB (chance = 12.5%). Single-run; see J for the numbers this report stands behind** |
| **H, does the protection transfer?** | 3 architectures, GPU | **Yes, CRNN never attacked took the same damage (-22.1) as the attacked CNN (-22.5)** |
| **I, can the protection be removed?** | 5 purification attacks | **Survives all five; MP3 re-encode removed only 4%** |
| **J, are the differences statistically real?** | 5 seeds × 4 conditions, GPU | **HarmonyDagger p = 0.886 (not significant); learned protection 28.9 ± 4.5%, p = 0.0001 (significant)** |
| **K, optimization or just noise?** | 5 seeds × 2 random controls | **Equal-power noise costs 9.5 pts; optimization adds 11.5 more (p = 0.0027)** |
| **L, two-knob thesis, artifact-matched metric** | HNR / CPP on the vocal chain | **Knob 1 costs 9.4 dB HNR; Knob 2 restores it to 38.1 dB (above the original)** |
| **M, do the two knobs compose?** | 7 pipelines, one performance | **Not serially. But f0-injection (predicted, then tested) achieves 10.8¢ AND 36.4 dB, beats every serial order on both axes** |
| **O, does the tuning generalize?** | 6 vocals, 6 singers, paired tests | **Knob 1 fails on unseen singers (p = 0.703) and costs 7.4 dB HNR; f0-injection generalizes (-10.5¢, p = 0.035). Key estimator right 2/6** |
| **P, does manual key entry fix it?** | 6 vocals, ground-truth keys | **No (-1.9¢, p = 0.21). Real cause found: resynthesis realizes only 14% of the correction (27.4¢ lost on every clip)** |
| **Q, does replacing the resynthesis fix it?** | 6 vocals, one stage changed | **YES. 7.5% → 84.6% of correction realized; 33.6¢ → 11.9¢ (p = 0.00012); HNR +13.1 dB vs old, +6.4 dB vs untuned** |
| **R, do the knobs compose once the tuner works?** | 4 pipelines, 6 vocals | **YES, M overturned. Knob1→Knob2 keeps tuning (12.2¢ vs 33.6¢, p = 0.00006). Best is Knob2→Knob1: 10.5¢, 67.9% in tune, 41.7 dB** |
| G, AI voice model + metric validation | own trained RVC model | shimmer did **not** collapse → AI-ness metric must be model-type-aware |

*All numbers in this report are reproducible from scripts in the project folder
(`exp_alignment.py`, `exp_protection.py`, `exp_tuning.py`, `exp_genre.py`, `exp_ai_learning_v2.py`,
`exp_transfer.py`, `exp_robustness.py`, `exp_seeds.py`, `train_lstm.py`, `exp_voice_model.py`,
`count_datasets.py`), with figures from `make_figures.py` and this document built by `build_docx.py`.*

---

## 24. Where this goes next (thesis direction)

Being explicit about what has been *demonstrated* versus what has only been *suggested*, since that
distinction determines what is worth a thesis.

The strongest thread: model-aware music protection. Experiment F produced the shape of a research
contribution, a **measured failure** of the standard psychoacoustic approach (with a mechanistic
explanation, not just a null result), a **working alternative**, and a **known open question** in the
literature (De-AntiFake demonstrates such protections can often be stripped). Four things would take it
from a course result to a defensible thesis:

Two of the four originally-listed gaps were closed this semester:

- DONE **Cross-architecture transfer**, answered in **Experiment H**: the protection is not a white-box
 artifact; it damages a recurrent CRNN as much as the CNN it was optimized against.
- DONE **Robustness to removal**, answered in **Experiment I** against five purification attacks
 (Section 10).

The two that remain are beyond this semester's scope:

1. **A generative target.** The learner here is a genre classifier, a standard and legitimate proxy for
 "can an AI extract useful structure", but not the actual threat model. The experiment should be
 repeated against a music-generation model, which requires a large pretrained system.
2. Scale, and a stronger transfer test. Full-dataset training on the ~94,000 clips already on disk,
 plus transfer across a *different input representation* (raw waveform or CQT rather than log-mel),
 which is the one dimension Experiment H did not vary. This is where cluster access becomes necessary
 rather than optional.

A third, methodological requirement applies to both threads: a **human listening study**, without which
any new perceptual or AI-ness metric risks repeating the shimmer error documented in Section 21.

The second thread: a validated AI-ness metric. Section 22 now states a precise, testable hypothesis
(timbre-domain measures for conversion models, dynamics-domain for synthesis) rather than a general
intuition. It requires a human listening study to validate, without which it risks repeating the
shimmer error documented in Section 21.

The product thread: the two-knob tuning tool. Experiments C and G validate the core design
(pitch correction damages quality; a personal voice model repairs it). The natural next steps are
engineering rather than research: real DAW stems, a plugin wrapper (the Stage-2 plan), and the protection
layer, which, per Experiment F, must now be the learned method rather than an off-the-shelf cloak.

---

## Appendix A: Defects found in HarmonyDagger 0.4.0

Three genuine bugs were encountered while using the protection tool. They are recorded because two of
them silently corrupt results, which is a reliability concern for anyone building on this library.

1. **False failure message.** Running via `python -m harmonydagger` prints
 `Processing failed: <number>` even on success, the entry point unpacks the function's third return
 value (the *processing time*) into a variable named `error` and treats any truthy value as a failure.
 Cosmetic, but it makes successful runs look broken.

2. Batch/directory mode is entirely non-functional. Any directory-mode invocation fails with
 `batch_process() got an unexpected keyword argument 'workers'`, the CLI always forwards a `workers`
 argument the function does not accept, so the documented `--parallel` / `--workers` path cannot be
 used at all. Per-file mode had to be parallelised manually (6 concurrent workers), which reduced a
 ~3-hour job to ~15 minutes.

3. It fails silently and produces no output. In batch mode the tool logs "Batch processing
 directory...", errors internally, writes **zero** files, and returns without a non-zero signal to the
 caller. In our first run this caused *unprotected* audio to be cached and analyzed as if protected,
 detectable only because the measured SNR was a nonsensical 225 dB. A verification step was added
 (measure SNR on a sample; abort if the audio is unchanged) to prevent this class of silent corruption.

**Takeaway:** any pipeline using this library should verify that the protection altered the
audio before trusting downstream results.


---

## Appendix B: References

Works named in this report, with the specific role each played. Items marked *(software)* were used as
tools; items marked *(method)* supplied a technique that was re-implemented here.

**Music protection / unlearnability**

1. Huang, H., Ma, X., Erfani, S. M., Bailey, J., & Wang, Y. (2021). *Unlearnable Examples: Making
 Personal Data Unexploitable.* ICLR 2021. ArXiv:2101.04898. *(method)* The error-minimizing
 perturbation used as the learned protection in Experiments F-K originates here. The core idea: that
 noise which makes data look *easy* prevents a model from extracting real features, is exactly what
 Experiment K attributes the measured effect to.
2. HarmonyCloak (2024/2025). *Making music unlearnable for generative AI.* IEEE S&P. The claim under
 test in Experiment F: that imperceptible perturbation prevents generative models from learning from
 protected music.
3. HarmonyDagger 0.4.0 *(software)*, the open psychoacoustic-masking implementation evaluated
 throughout. Three defects found during this work are documented in Appendix A.
4. De-AntiFake (2025). *Purifying protective perturbations from audio.* The counter-attack literature
 motivating Experiment I. Its diffusion-based purification is **stronger than the five attacks tested
 here and remains untested**, which is the principal stated limitation of this report.
5. Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). *Towards Deep Learning Models
 Resistant to Adversarial Attacks.* ICLR 2018. ArXiv:1706.06083. *(method)* The projected gradient
 descent (PGD) loop and L-infinity ball projection used to generate the learned perturbation.
6. IFPI / audio-watermarking practice, source of the **≥ 20 dB SNR** imperceptibility threshold used as
 the perceptual budget throughout this report.

**Quality and naturalness metrics**

7. Reddy, C. K. A., Gopal, V., & Cutler, R. (2021). *DNSMOS: A Non-Intrusive Perceptual Objective Speech
 Quality Metric.* ICASSP 2021. ArXiv:2010.15258. *(software, ONNX)* The no-reference quality
 predictor used across all three projects. **Trained on speech**, which is why this report uses its
 absolute value only on vocals and its before→after *change* on full mixes (Section 4).
8. Hines, A., Skoglund, J., Kokaram, A., & Harte, N. (2015). *ViSQOL: an objective speech quality
 model.* Considered and rejected: full-reference, therefore unusable for judging a *changed* vocal
 with no ground-truth target.
9. Mittag, G., Naderi, B., Chehadi, A., & Möller, S. (2021). *NISQA: A Deep CNN-Self-Attention Model for
 Multidimensional Speech Quality Prediction.* Considered as a DNSMOS alternative; same
 speech-training limitation.
10. ITU-R BS.1387 (PEAQ), the music-oriented perceptual measure; full-reference, so inapplicable for
 the same reason as ViSQOL.

Signal processing and audio tooling

11. Mauch, M., & Dixon, S. (2014). *pYIN: A fundamental frequency estimator using probabilistic
 threshold distributions.* ICASSP 2014. *(method)* The pitch tracker behind Knob 1.
12. McFee, B., et al. *librosa* *(software)*, beat tracking, onset detection, chroma, STFT, and the
 pYIN implementation used throughout.
13. Sakoe, H., & Chiba, S. (1978). *Dynamic programming algorithm optimization for spoken word
 recognition.* *(method)* Dynamic time warping, the order-preserving matcher in the beat aligner.
14. Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory.* Neural Computation 9(8).
 *(method)* The bidirectional LSTM aligner of Experiment E.

**Voice conversion (Knob 2)**

15. RVC, *Retrieval-based Voice Conversion* *(software)*, via **Applio**, used to train the personal
 voice model in Experiment G.
16. Qian, K., et al. (2022). *ContentVec: An Improved Self-Supervised Speech Representation by
 Disentangling Speakers.* ICML 2022. *(method)* The content encoder inside RVC. Its
 speaker-disentangling design is why RVC inherits the source performance's dynamics,
 which is the mechanism behind the refuted shimmer hypothesis in Experiment G.
17. Wei, H., et al. *RMVPE: A Robust Model for Vocal Pitch Estimation in Polyphonic Music.* *(method)* The pitch extractor used during RVC training.
18. Kong, J., Kim, J., & Bae, J. (2020). *HiFi-GAN: Generative Adversarial Networks for Efficient and
 High Fidelity Speech Synthesis.* NeurIPS 2020. *(method)* The vocoder in the RVC decoder.

**Datasets**

19. Defferrard, M., Benzi, K., Vandergheynst, P., & Bresson, X. (2017). *FMA: A Dataset For Music
 Analysis.* ISMIR 2017. ArXiv:1612.01840. 25,000 Creative Commons tracks (medium split), 161
 genres. Source of the classifier training data and the genre-generalization test.
20. Hsu, C.-L., & Jang, J.-S. R. (2010). *On the Improvement of Singing Voice Separation for Monaural
 Recordings Using the MIR-1K Dataset.* IEEE TASLP. 1,000 clips with separated vocal and
 accompaniment channels; the real-vocal ground truth for the alignment experiments.
21. Rafii, Z., Liutkus, A., Stöter, F.-R., Mimilakis, S. I., & Bittner, R. (2017). *MUSDB18, a corpus
 for music separation.* 150 full tracks with separated stems.
22. Own recordings, 29 min 39 s of the author's own singing (674 training chunks), used to train the
 personal voice model. Not a public dataset; recorded specifically for this project.

**Statistics**

23. Welch, B. L. (1947). *The generalization of "Student's" problem when several different population
 variances are involved.* Biometrika 34. *(method)* The unequal-variance t-test used in Experiments
 J and K. Chosen over the standard t-test specifically because the conditions here have visibly
 different spreads (sd ranges from 1.9 to 5.9).

---

## Appendix C: Reproducibility

**Environment.** Windows 11, Python 3.12 (installed alongside 3.14, which is too new for CUDA PyTorch),
PyTorch 2.5.1+cu121, torchaudio, librosa, scipy, onnxruntime, matplotlib, python-docx, pyworld. All training on a
single **NVIDIA RTX 3060 (12 GB)**.

Every number in this report regenerates from these scripts:

| script | produces | report section |
|---|---|---|
| `exp_alignment.py` | `results_alignment.csv` | 3 (Experiment A) |
| `exp_protection.py` | `results_protection.csv` | 4 (Experiment B) |
| `exp_genre.py` | `results_genre.csv` | 5 (Experiment D) |
| `exp_tuning.py` | `results_tuning.csv` | 6 (Experiment C) |
| `train_lstm.py` | `results_lstm.json` | 7 (Experiment E) |
| `exp_lstm_seeds.py` | `results_lstm_seeds.json` | 8 (Experiment N) |
| `build_ai_dataset.py` | `ai_dataset.npz` (1,598 clips) | prerequisite for 8-12 |
| `exp_ai_learning_v2.py` | `results_ai_learning_v2.json` | 8 (Experiment F) |
| `exp_transfer.py` | `results_transfer.json` | 9 (Experiment H) |
| `exp_robustness.py` | `results_robustness.json` | 10 (Experiment I) |
| `exp_seeds.py` | `results_seeds.json` | 11 (Experiment J) |
| `exp_control.py` | `results_control.json` | 12 (Experiment K) |
| `exp_hnr.py` | `results_hnr.json` | 14 (Experiment L) |
| `measure_tuning.py` | cents-off / vibrato per pipeline | 16 (Experiment M) |
| `exp_tuning_multi.py` | `results_tuning_multi.json` | 17 (Experiment O) |
| `exp_manual_key.py` | `results_manual_key.json` | 18 (Experiment P) |
| `exp_world_fix.py` | `results_world_fix.json` | 19 (Experiment Q) |
| `exp_recompose.py` | `results_recompose.json` | 20 (Experiment R) |
| `exp_voice_model.py` | `results_voice_model.json` | 13 (Experiment G) |
| `diagnose_vocal.py`, `diagnose_hf.py`, `diagnose_glitch.py` | audio defect diagnostics | 14 (methodological note) |
| `make_figures.py` | all `fig_*.png` | figures |
| `build_docx.py` | `FINAL_REPORT.docx` | this document |

**Controlled comparisons.** Experiments F and H-K share one fixed 70/15/15 split (a `RandomState(0)`
permutation), one CNN architecture, one training procedure (Adam, lr 1e-3, batch 32, 25 epochs,
best-validation checkpoint evaluated once on the held-out test set), and identical seeds. Only the
stated variable changes between conditions.

**Known non-determinism.** cuDNN convolution algorithm selection is not seed-locked, so exact
accuracies may shift by a fraction of a point between machines or driver versions. This is why Experiments J and K report a distribution over 5 seeds rather than a single value.
