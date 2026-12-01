# AI + Music Research

Three audio tools, built and evaluated end to end: **protecting music from AI training**,
**beat alignment**, and **vocal tuning**. Eighteen experiments (A–R), every result from a script,
no subjective listening anywhere in the evaluation.

All models trained locally on a single NVIDIA RTX 3060 (12 GB).

**Author:** Aryan Misra, Virginia Commonwealth University

---

## Headline results

### 1. The standard approach to making music "unlearnable" does not work

Psychoacoustic cloaking (the HarmonyCloak / HarmonyDagger approach) hides a perturbation in the
blind spots of human hearing. Across 5 random seeds it is **statistically indistinguishable from no
protection at all**, and it does not become significant even at 10x the noise, where it audibly
ruins the music.

| AI trained on | SNR | Accuracy | p vs. clean |
|---|---|---|---|
| clean audio | – | 49.9 ± 1.9% | – |
| HarmonyDagger, quiet | 17.2 dB | 49.5 ± 5.9% | **0.886** |
| HarmonyDagger, 10x louder | 9.3 dB | 46.5 ± 2.8% | 0.059 |
| random noise, equal power | 20.0 dB | 40.4 ± 3.8% | 0.0024 |
| **learned perturbation** | 20.3 dB | **28.9 ± 4.5%** | **0.0001** |
| *chance* | | *12.5%* | |

The mechanism is mismatched, not the volume. Masking hides noise from a cochlea; a network has no
cochlea. The sharpest evidence: **undirected random noise at lower power does more damage than
HarmonyDagger at higher power**, so psychoacoustic shaping is actively counterproductive.

A learned **error-minimising perturbation** works instead. It does not hide the music; it plants an
easy shortcut feature so the model learns the shortcut and never learns the music. It
[transfers to architectures it never attacked](results/results_transfer.json) (CRNN −22.1 vs.
attacked CNN −22.5) and [survives five purification attacks](results/results_robustness.json)
(MP3 re-encoding removes only 4%).

![Protection efficacy](docs/figures/fig_seeds.png)

**Honest attribution.** A matched-power control shows ~45% of the effect is noise magnitude and
~55% is the optimisation (p = 0.0027). The claim is "optimisation roughly doubles the damage of
equal-power noise", not "noise alone does nothing".

### 2. The obvious beat-alignment method is worse than doing nothing

At realistic corruption (±150 ms, beyond half a grid cell), snapping each onset to the nearest beat
**relocates notes onto the wrong beat**. Confirmed across 5 seeds with paired t-tests.

| Method | RMSE | vs. doing nothing |
|---|---|---|
| do nothing | 86.0 ± 0.3 ms | – |
| nearest-neighbour snap | **99.7 ± 1.4 ms** | **13.7 ms WORSE, p = 0.00002** |
| trained bidirectional LSTM | **71.2 ± 1.0 ms** | 14.8 ms better, p = 0.00001 |

![Alignment](docs/figures/fig_alignment.png)

### 3. A tuner that reported success while delivering 14% of its correction

The vocal tuner computed a target pitch track 8.0 cents from ideal, and emitted audio 35.4 cents
from ideal. It was discarding **86% of its own correction** in the resynthesis stage, which
overlap-added pitch-shifted windows without phase alignment. The same defect caused a 9.4 dB loss
of harmonic-to-noise ratio: one bug, two symptoms.

Replacing that single stage with a WORLD vocoder:

| Pipeline | Pitch error | Frames in tune | HNR |
|---|---|---|---|
| untuned original | 33.6 cents | 33.6% | 32.7 dB |
| old tuner | 31.7 | 36.3% | 25.9 dB (damaged) |
| **fixed tuner** | **11.9** | **65.8%** | **39.1 dB** |
| **voice model → tuner (best)** | **10.5** | **67.9%** | **41.7 dB** |

![Tuning arc](docs/figures/fig_tuning_arc.png)

---

## Five conclusions this project overturned

Each was a claim made earlier in the work and then disproved by a later experiment in the same work.

1. **Protection reduces the AI to 15.4%.** That was one lucky seed. The honest multi-seed mean is
   **28.9%**.
2. **The optimisation is what stops the AI learning.** A matched-power control showed only ~55% of
   the effect is the optimisation.
3. **Shimmer measures "AI-ness".** Shimmer *rose* (6.49 → 6.82). Voice *conversion* inherits the
   source performance's dynamics; over-smoothing belongs to *synthesis* models.
4. **The tuner fails because key detection is wrong.** Supplying the ground-truth key still gave
   only −1.9 cents (p = 0.21). The real cause was the resynthesis.
5. **The two knobs cannot compose.** That was an artifact of the broken resynthesis. After the fix
   the chain preserves tuning with a 0.3 cent drift (p = 0.363).

**The methodological thread.** Four metrics were adopted because they were standard and convenient,
and each was later falsified by direct test: SNR, shimmer, DNSMOS, and the tuner's own cents-off
score, which graded itself against its own faulty key estimate.

> A metric that shares a failure mode with the component it evaluates cannot detect that component
> failing.

---

## Repository layout

```
protection/       making music unlearnable; the genre classifier used as the test subject
beat-alignment/   onset-to-grid alignment; rule-based baselines and the trained LSTM
tuning/           two-knob vocal tuner: pitch correction + personal voice model
metrics/          shared quality/naturalness metrics and correlation analysis
tools/            build the report in .docx / .html from markdown
docs/             full report, plain-English guide, dataset and metric notes, figures
results/          every published number, as JSON/CSV
```

Each folder has its own README mapping scripts to the experiments they produce.

## Reproducing

```bash
pip install -r requirements.txt
```

PyTorch needs the CUDA build matching your GPU. This work used **PyTorch 2.5.1+cu121 on Python
3.12** (3.14 was too new for CUDA wheels at the time):

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
```

Then, for example:

```bash
python protection/build_ai_dataset.py      # builds the 1,598-clip dataset
python protection/exp_ai_learning_v2.py    # Experiment F
python protection/exp_seeds.py             # Experiment J, 5 seeds
python protection/exp_control.py           # Experiment K, the matched-power control
```

**Controlled comparisons.** Experiments F and H–K share one fixed 70/15/15 split
(`RandomState(0)`), one architecture, one training procedure (Adam, lr 1e-3, batch 32, 25 epochs,
best-validation checkpoint evaluated once on held-out test data) and identical seeds. Only the
stated variable changes between conditions.

**Known non-determinism.** cuDNN convolution algorithm selection is not seed-locked, so exact
accuracies shift by a fraction of a point across machines. That is precisely why Experiments J, K
and N report distributions over 5 seeds rather than single values.

## Data

Not included: roughly 40 GB, and most of it is not mine to redistribute.

| Dataset | What it provides | Where |
|---|---|---|
| **FMA-medium** | 25,000 Creative Commons tracks, 161 genres | [github.com/mdeff/fma](https://github.com/mdeff/fma) |
| **MIR-1K** | 1,220 clips with vocal and accompaniment on separate channels, plus ground-truth pitch labels | publicly distributed research corpus |
| **MUSDB18** | 150 full tracks with separated stems | [sigsep.github.io/datasets/musdb.html](https://sigsep.github.io/datasets/musdb.html) |

MIR-1K's separated channels are what make the alignment test possible: the accompaniment supplies a
beat grid independent of the vocal, and its pitch labels supply a key reference independent of any
estimator in this repo.

**Not published:** the personal RVC voice model (`myvoice_*.pth`). It is a voice clone of a real
person. The training procedure is documented in [docs/APPLIO_TRAINING_STEPS.md](docs/APPLIO_TRAINING_STEPS.md).

## What this work does not establish

Stated plainly rather than omitted:

- Protection was tested against a **classifier, not a generative model**, which is the actual threat.
- Robustness was tested against routine attacks, **not diffusion-based purification** (De-AntiFake).
- There is **no human listening study** validating any metric on singing.
- Automatic key detection is correct on **2 of 6** clips; the tuning results assume a supplied key.
- The multi-singer tuning results use **6 clips**.

## Full report

[docs/FINAL_REPORT.md](docs/FINAL_REPORT.md) — 18 experiments, 36 tables, 8 figures, references and
a reproducibility appendix. [docs/PLAIN_ENGLISH_GUIDE.md](docs/PLAIN_ENGLISH_GUIDE.md) explains the
same work without jargon.

## Third-party tools evaluated

**HarmonyDagger 0.4.0** was evaluated, not authored here. Three defects found during this work are
documented in Appendix A of the report, including that its batch mode is non-functional and fails
silently — which in one run caused unprotected audio to be cached and analysed as protected. A
verification step was added that aborts if the audio was not altered.

## License

MIT for the code in this repository. The datasets above carry their own licenses.
