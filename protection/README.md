# Protection: making music unlearnable

Can a perturbation stop an AI from learning from your music? The published approach says yes. This
tests it, finds it does nothing, and builds one that works.

## The threat model

The weak test is "does a trained AI misclassify protected files", which would not stop anyone. The
test used here is the strong one, and it is what artists actually want:

> Train a **fresh** model from scratch on **protected** audio, then evaluate it on **clean** audio.

If protection works, a model raised on protected music should be permanently worse at its job.

## Scripts, in the order they were run

| Script | Experiment | What it does |
|---|---|---|
| `build_ai_dataset.py` | prerequisite | Builds `ai_dataset.npz`: 1,598 FMA clips, 8 balanced genres, 5 s at 22050 Hz |
| `exp_protection.py` | B | Perceptual cost of HarmonyDagger across 20 real materials (SNR, DNSMOS) |
| `exp_genre.py` | D | Does that cost generalise across 16 named genres? |
| `exp_ai_learning.py` | F (v1) | First pass at the learning test |
| `exp_ai_learning_v2.py` | **F** | The real test. Trains a fresh CNN per condition, evaluates on clean audio |
| `exp_transfer.py` | H | Does the learned perturbation transfer to CNN-B and a CRNN it never attacked? |
| `exp_robustness.py` | I | Five purification attacks: MP3, resample, low-pass, additive noise, 8-bit |
| `exp_seeds.py` | **J** | 5 seeds per condition, Welch's t-test. The result the report stands behind |
| `exp_control.py` | **K** | Matched-power random-noise control. Is it the optimisation or just the noise? |
| `protect_and_analyze.py` | tool | Protect a file and report SNR + DNSMOS before/after |
| `protect_auto.py` | tool | Pick the noise scale per track by measuring SNR, instead of a fixed setting |
| `genre_test.py` | tool | Quick single-genre check |
| `make_figures.py` | figures | Figures for F, H, I and the alignment experiments |
| `make_figures_kl.py` | figures | Figures for K and L |

## The two methods compared

**HarmonyDagger (third-party, evaluated here).** Computes the psychoacoustic masking threshold of
the audio frame by frame and shapes a perturbation to sit beneath it. Never looks at a model. The
same file would be produced regardless of which AI you are worried about.

**Learned error-minimising perturbation (implemented here).** Follows Huang et al., *Unlearnable
Examples* (ICLR 2021). Rather than hiding anything, it plants an easy shortcut feature that
correlates with the label. The model takes the shortcut, stops extracting real musical structure,
and has nothing left when the shortcut is absent at test time. Optimised with PGD inside an
L-infinity budget, against CNN-A.

## Key numbers

- HarmonyDagger: **p = 0.886** vs. clean. No effect, at any volume tested.
- Learned perturbation: 49.9% → **28.9%**, **p = 0.0001**, at a *quieter* 20.3 dB SNR.
- Equal-power random noise alone: 40.4%. So ~45% of the effect is magnitude, ~55% the optimisation
  (p = 0.0027).
- Transfer: CRNN never attacked **−22.1** vs. attacked CNN −22.5.
- Removal: MP3 at 64 kbps recovers only **4%**; a 7 kHz low-pass makes protection *stronger*.

## Caveats

The learner is a genre classifier, a standard proxy for "can a model extract structure from this",
but not a generative music model. Robustness was tested against cheap attacks, not diffusion-based
purification.

## A bug worth knowing about

HarmonyDagger 0.4.0's batch mode is non-functional and fails **silently**: it writes zero files and
returns without error. In one run this caused unprotected audio to be cached and analysed as
protected, detectable only because the measured SNR came back as a nonsensical 225 dB. The code
here parallelises per-file calls instead and verifies the audio actually changed before trusting
any downstream number.
