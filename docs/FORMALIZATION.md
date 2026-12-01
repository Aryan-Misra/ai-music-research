# Formalization — how each project actually works (data, formats, equations)

Per the meeting: before more testing, formalize the technical setup — what the input is, how the audio is
parsed, the data structures, and the exact equations. Plain English first, then the math. Diagrams are in
`harmonydagger_flowchart.png` and `beat_lstm_architecture.png`; the correlation plot is
`correlation_jitter_dnsmos.png`.

---

## 0. How audio is represented (shared by all projects)

- An audio file (.wav/.mp3/.flac) is loaded into a **1-D array of samples** (mono) or **2-D** (stereo,
  shape N×2). Each sample is a **floating-point number, NOT an integer** — values run from **-1.0 to
  +1.0** (a fraction). There are `sr` samples per second (the **sample rate**, 44,100 or 48,000 Hz).
  So a 10-second mono clip at 48 kHz is an array of 480,000 floats.
- For frequency analysis we take the **STFT (Short-Time Fourier Transform)** → a **2-D matrix of complex
  numbers**, rows = frequency bins, columns = short time frames. Its **magnitude** `|STFT|` (real,
  non-negative) is the spectrogram. This matrix is what "shape the noise" and "measure timbre" operate on.

---

## 1. HarmonyDagger (protection) — diagram: `harmonydagger_flowchart.png`

**In words:** load the song to a float array → take its STFT (the time–frequency matrix) → add tiny noise
*shaped* to hide under the loud parts (psychoacoustic masking), with overall level set by the noise-scale
knob → convert back to audio = the protected file. Then measure how loud that hidden noise is vs. the
music (SNR), and only keep a setting where the noise stays below the audible threshold.

**The SNR equation.** Let `x` = original samples and `x̂` = protected samples. The added noise is
`δ = x̂ − x`. With `RMS(s) = sqrt( mean( s² ) )` (the signal's "loudness"):

    SNR(dB) = 20 · log10( RMS(x) / RMS(δ) )

(Equivalently 10·log10 of the power ratio.) **Higher SNR = quieter, more hidden noise.** I also compute
it per frequency band (low / mids / presence / air) by restricting `x` and `δ` to each band of the matrix.

**The threshold.** Industry standard (IFPI): noise is "imperceptible" at **SNR ≥ 20 dB**. So the rule is:
pick the largest noise-scale (strongest protection) whose measured SNR is still ≥ 20 dB. (My `protect_auto.py`
does exactly this automatically per song.)

---

## 2. Tuning — pitch correction + the quality score

**Pitch correction (Knob 1), in words + math.** Track the pitch `f0(t)` over time (pYIN), estimate the
key, and for each note move it toward the nearest in-key note by a fraction α (the strength knob), in
semitone space:

    corrected_pitch = original_pitch + α · ( nearest_in_key_note − original_pitch )

α = 0 leaves it; α = 1 snaps fully. Then resynthesize the audio at the corrected pitch.

**The quality score: DNSMOS — exactly what it outputs (he asked).**
- **Input:** any audio clip (resampled to 16 kHz, sliced into 9.01-second segments). No clean original
  needed (it's "no-reference").
- **Output:** a **MOS (Mean Opinion Score) on roughly a 1-to-5 scale** — **1 = sounds bad** (distorted,
  unnatural), **5 = sounds excellent** (clean, natural). It actually returns three numbers — SIG (the
  voice), BAK (the background), OVRL (overall) — and I use **OVRL**. On my vocal it sits around 3.0–3.2.
  (It is NOT 0–1; it's ~1–5.)
- **How:** the model gives raw scores per segment; I apply its standard polynomial calibration and average
  across segments. Code: `auto_tune_dnsmos.py`.
- **Reusable across ALL projects** — because it just answers "how good does this sound to a human?", I can
  use the same DNSMOS score as an extra feature/metric for the beat-alignment output and the protected
  audio too, not just tuning.

**Correlation analysis — does "AI-ness" (jitter/shimmer) track quality (DNSMOS)?** (plot:
`correlation_jitter_dnsmos.png`.) Metrics: `jitter = mean(|ΔF0|)/mean(F0)`, `shimmer = mean(|ΔRMS|)/mean(RMS)`
(the natural micro-wobble). Result across processed versions of my vocal:

| pair | Pearson r | meaning |
|---|---|---|
| jitter vs DNSMOS | **+0.94** | strongly correlated — more natural pitch-wobble ≈ sounds better |
| shimmer vs DNSMOS | **−0.26** | basically independent — measures something DNSMOS misses |

**Conclusion (his exact framing):** jitter and DNSMOS move together (somewhat redundant), but **shimmer is
independent**, so a combined "natural-quality" metric should be **DNSMOS + shimmer** — shimmer adds the
AI-ness signal that the quality score alone doesn't capture. *(Honest caveat: small sample, narrow range
since these are all variations of one take — re-run once we have real AI-converted versions to confirm.)*

**The combined metric (built — `combined_metric.py`).** Natural-Quality score (0–1):

    Q     = (DNSMOS − 1) / 4                       # perceived quality, 0–1
    Nat   = min(1, shimmer / natural_baseline)      # naturalness: < 1 when over-smoothed (AI-like)
    SCORE = 0.6 · Q  +  0.4 · Nat

Rewards sounding good (Q) AND keeping the natural micro-variation a real voice has (Nat). On the natural
take it scores ~0.72; an artificially over-smoothed version drops to ~0.31. (Caveat: a *clean* demo needs
a real AI-converted version — high DNSMOS but low shimmer — which we'll have once the voice model is built.)

**DNSMOS used across ALL three projects (built — `dnsmos_all_projects.py`).** One quality number for every
project's output, so it's a shared "sounds-good-to-a-human" feature:

| output | DNSMOS (~1–5) |
|---|---|
| Tuning — raw vocal | 3.11 |
| Tuning — pitch-corrected (Knob 1) | 3.06 |
| Tuning — beautified (Knob 2) | 3.18 |
| Beat align — aligned vocal | 3.11 |
| Protection — protected (scale 0.01) | 3.07 |
| Protection — protected (scale 0.10) | 3.06 |

(Beautify raises quality; pitch-correction slightly lowers it; protection's perceptual cost grows with
the noise-scale — complementing the SNR metric.)

---

## 3. Beat alignment — the LSTM approach — diagram: `beat_lstm_architecture.png`

**Where the labels come from (he asked):** right now "perfect timing" is set **manually** — I listen and
mark where each note *should* land = the **gold standard**. There's no automatic labeler yet; I make the
labels by hand, and those labeled examples become the **training data**.

**Current vs. next model.** The current tool aligns with **dynamic time warping** (a fixed rule). The next
step is a **learned model — an LSTM** (a sequence neural network) that reads the whole sequence of note
features and predicts the alignment, trained on enough hand-labeled examples so it generalizes.

**Formalization of the LSTM:**
- **Input (a sequence, one step per onset):** features = [offset-to-grid, local note spacing, onset
  strength, ...].
- **Model:** LSTM over that sequence → outputs, per onset, a **correction amount** (and a mistake-vs-feel
  flag).
- **Training label:** the hand-marked gold-standard timing.
- **Loss:** `RMSE( predicted_timing , gold_standard_timing )` = `sqrt( mean( (t_pred − t_gold)² ) )` — the
  model learns to minimize the same RMSE we already use as the metric.
- **Why LSTM:** timing depends on context (a note's "right" place depends on the notes around it); an LSTM
  reads the sequence in order, which DTW/nearest-neighbor can't learn from data.

**Update — a trained model now works (`beat_train.py`).** I trained a real neural network (an MLP) on
labeled timing data using neighbor-context features (previous/next note offsets — the idea the LSTM
extends). Held-out correction error ~17 ms; applied to my vocal it tightened RMSE **37.7 -> ~2.5 ms
automatically.** So the trained-model pipeline works end to end today.

**Honest status:** the **MLP version is trained and working**; the **LSTM** is the same idea with full
sequence memory (better for long runs / melisma) and needs a GPU — that's the next build. The diagram +
this formalization are what to react to on July 5.

---

## What's formalized + built vs. still to build
- **Done now (this doc + 3 diagrams/plots + code):** audio data format; HarmonyDagger SNR equation + flow +
  threshold; pitch-correction math; DNSMOS output spec; jitter/shimmer math + the correlation result; the
  **combined DNSMOS+shimmer metric**; **DNSMOS used across all three projects**; a **trained neural-net
  beat aligner (MLP)** that aligns automatically; the LSTM architecture (design).
- **To build after vacation:** the **LSTM** version of the aligner (full sequence memory, needs a GPU);
  confirm the combined metric on a real AI-converted vocal (high quality + low shimmer).
