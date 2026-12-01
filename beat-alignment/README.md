# Beat alignment

Nudging off-beat vocal onsets onto the beat grid, with an intensity knob and a
mistake-versus-feel threshold. Singers push ahead and drag behind on purpose; a tool that snaps
everything to the grid sounds dead, so the model has to tell an error from a stylistic choice.

## How the test is made fair

To grade a timing fixer you have to already know the right answer. MIR-1K provides that, because
the singing and the accompaniment are on **separate channels**:

1. The accompaniment gives a beat grid that is independent of the vocal
2. Real vocal onsets snapped to that grid become the **gold standard**
3. Known random offsets corrupt the timing
4. Each method has to recover it; score is RMSE in milliseconds against the grid

## Scripts

| Script | Experiment | What it does |
|---|---|---|
| `beat_align.py` | tool | The 4-stage aligner. `--match nn\|dtw`, accent-pattern anchoring, `--first-word-at` override |
| `beat_auto.py` | tool | Runs the aligner end to end on a vocal + instrumental pair |
| `beat_train.py` | A | Trains the MLP offset-regression baseline |
| `exp_alignment.py` | **A** | Easy regime (±60 ms): nearest-neighbour, DTW, trained MLP |
| `train_lstm.py` | **E** | Trains the bidirectional LSTM. Train/val/test split, early stopping |
| `exp_lstm_seeds.py` | **N** | 5 seeds with paired t-tests. Splits regenerated per seed |

## Results

**Easy regime, ±60 ms** (Experiment A): corrupted input 33.9 ms, nearest-neighbour 0.0, DTW 0.0,
trained MLP 2.6 ms.

The 0.0 figures are **by construction, not superiority**, and the report says so. At that
corruption every onset stays within half a grid cell, so a full snap recovers the gold standard
trivially. It validates the pipeline. The MLP's 2.6 ms is the interesting number, because it is a
*learned* model that deliberately leaves small offsets in place.

**Realistic regime, ±150 ms** (Experiments E and N, 5 seeds, paired t-tests):

| Method | RMSE | vs. doing nothing |
|---|---|---|
| do nothing | 86.0 ± 0.3 ms | – |
| nearest-neighbour snap | **99.7 ± 1.4 ms** | **13.7 ms worse, p = 0.00002** |
| trained bidirectional LSTM | **71.2 ± 1.0 ms** | 14.8 ms better, p = 0.00001 |

LSTM beats the heuristic by **28.5 ms at p < 0.00001**. Not one of the five seeds contradicts it.

## Why the simple rule fails

It is rounding. Once an onset drifts past the halfway point between two beats, the *nearest* beat
is the *wrong* beat, so the rule confidently relocates the note rather than failing to move it.
That is why it scores worse than leaving the audio untouched.

The LSTM wins because it is **bidirectional**: it sees each onset together with its neighbours on
both sides, so it can distinguish "this note is late" from "this whole phrase is laid back". A
per-note rule has no access to that context.

## Model

Bidirectional LSTM, 64 hidden units, 2 layers. Input per onset: measured offset from the nearest
grid line, gap to the previous and next onsets, and grid spacing. Output: how far that onset should
actually move. 1,828 sequences from 900 real clips.

Trained with early stopping after the first version overfit around epoch 80; the reported number is
the best-validation checkpoint evaluated once on held-out test data.

## A note on the two seed checks

Experiment N **confirmed** the original single-run numbers exactly (seed 0 reproduces 86.0 / 101.7 /
70.6). The equivalent check on the protection thread **corrected** an overstated figure. Two
identical checks, opposite outcomes, which is the argument for running seeds by default rather than
only when a result looks suspicious.
