# Vocal tuning: two knobs

**Knob 1** corrects pitch: track f0 with pYIN, estimate the key, snap toward in-key notes by a
user-controlled strength, resynthesize. **Knob 2** restores naturalness with a personal
voice-conversion model.

The thesis: Knob 1 costs naturalness, Knob 2 buys it back. That thesis was reported as confirmed,
then refuted, then confirmed again. The sequence is the interesting part.

## Scripts

| Script | Experiment | What it does |
|---|---|---|
| `vocal_tuner.py` | **Knob 1** | The tuner. `run(infile, outfile, strength, preset, key, resynth)` |
| `beautify.py` | Knob 2 baseline | DSP chain (de-ess, EQ, compress, warmth) that the voice model replaced |
| `auto_tune.py` / `auto_tune_dnsmos.py` | tool | Sweep strength, pick the optimum by metric |
| `lock_vocal.py`, `mix_preview.py` | tool | Utilities for placing a tuned vocal back in a mix |
| `exp_tuning.py` | **C** | Strength sweep across 3 vocals x 4 strengths |
| `exp_voice_model.py` | **G** | Validates the chain with the trained RVC model; tests the shimmer hypothesis |
| `exp_hnr.py` | **L** | HNR / CPP / inter-harmonic floor: the metrics that actually fit the artifact |
| `exp_tuning_multi.py` | **O** | Does it generalise? 6 vocals, 6 singers, paired t-tests |
| `exp_manual_key.py` | **P** | Manual key entry vs. ground-truth keys. Finds the real root cause |
| `exp_world_fix.py` | **Q** | Replaces the resynthesis with a WORLD vocoder and measures the fix |
| `exp_recompose.py` | **R** | Re-tests composition now the resynthesis works. Overturns Experiment M |
| `measure_tuning.py` | tool | Cents-off, frames in tune, vibrato retention |
| `diagnose_vocal.py` / `diagnose_hf.py` / `diagnose_glitch.py` | tool | Audio defect diagnostics at 22 kHz, native rate, and transient level |
| `make_figure_tuning.py` | figures | The two-panel tuning arc figure |

## Usage

```python
from vocal_tuner import run

# auto-detected key (unreliable: 2/6 on unfamiliar material)
run("vocal.wav", "tuned.wav", strength=0.8, preset="natural")

# user-specified key, which is the recommended configuration
run("vocal.wav", "tuned.wav", strength=0.8, key="A# minor")

# reproduce the original broken resynthesis for Experiment P
run("vocal.wav", "tuned.wav", key="A# minor", resynth="overlap")
```

`resynth="world"` is the default and is the fixed path. `resynth="overlap"` is the original
overlap-add method, kept only so Experiment P stays reproducible.

## What went wrong, and how it was found

**It failed on unfamiliar singers.** Across 6 singers: no significant pitch improvement
(+1.1 cents, p = 0.703) while significantly degrading the voice (−7.4 dB HNR, p = 0.0028).

**The first diagnosis was wrong.** Key detection was correct on only 1 clip in 6, which looked
conclusive. Manual key entry was added (as Melodyne and Auto-Tune offer) and the **ground-truth
key** from MIR-1K's pitch labels was supplied directly. It still gained only −1.9 cents, p = 0.21.

**The real cause, found by comparing intent against output:**

| | median cents-off |
|---|---|
| target the snapper computes | **8.0** (near-ideal) |
| audio actually produced | **35.4** |
| correction lost | **27.4, on every clip** |

The tuner was delivering **14%** of its own correction. `apply_correction()` pitch-shifted
overlapping windows independently and summed them without phase alignment, so the output was a
smear of differently-shifted copies: the pitch collapsed back toward the original, and the phase
incoherence was itself the 9.4 dB HNR loss measured in Experiment L. **One defect, both symptoms.**

**The fix.** `apply_correction_world()` uses the WORLD vocoder: decompose into f0, spectral
envelope and aperiodicity, replace the f0 contour outright, resynthesize. Timbre is preserved and
the pitch is exactly what was requested.

| Pipeline | Pitch error | In tune | HNR | Correction delivered |
|---|---|---|---|---|
| untuned original | 33.6 cents | 33.6% | 32.7 dB | – |
| overlap-add (old) | 31.7 | 36.3% | 25.9 dB | **7.5%** |
| **WORLD (new)** | **11.9** | **65.8%** | **39.1 dB** | **84.6%** |
| **Knob 2 → Knob 1 (best)** | **10.5** | **67.9%** | **41.7 dB** | |

HNR is now **6.4 dB above the untuned original** (p = 0.00044). Tuning used to damage the voice;
it now cleans it.

## Two knobs, three verdicts

Experiment M concluded the knobs cannot compose: "in-tune or clean, never both". That was measured
with the broken resynthesis, so after the fix it was re-tested in Experiment R. The chain now
preserves tuning with a **0.3 cent drift (p = 0.363)**, statistically no loss. The original
two-knob thesis is confirmed, and the best order is **voice model first, tuner last**.

## The voice model

A personal RVC model, fine-tuned from a pretrained 48 kHz base on 29 min 39 s of the author's own
singing (674 chunks, 120 epochs, 13,920 steps) using Applio. ContentVec for content, RMVPE for
pitch, HiFi-GAN as the vocoder.

**The weights are not published**, since the model is a voice clone of a real person. Training
steps are in [`../docs/APPLIO_TRAINING_STEPS.md`](../docs/APPLIO_TRAINING_STEPS.md).

A finding that came out of it: the assumption that AI over-smooths micro-variation, so shimmer
should collapse, is **false for conversion models**. Shimmer rose (6.49 → 6.82), because ContentVec
strips speaker identity while the performance's dynamics pass straight through. Over-smoothing
belongs to *synthesis* models.

## Known limitation

Automatic key detection is correct on **2 of 6** clips even after replacing argmax-of-chroma with
Krumhansl-Kessler profile correlation and adding minor-scale support. Every tuning result above
assumes a supplied key, so the shipping configuration is **WORLD resynthesis + user-specified
key**. Rebuilding the key estimator is the clearest remaining task.
