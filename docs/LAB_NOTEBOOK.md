# Lab Notebook — AI + Music Research Project

A running log of weekly progress, kept honestly — including things I'm still unsure about or
that may not pan out — so the direction of the project is easy to follow over time.

**Project in one line:** music tools that correct a vocal by a user-controlled amount without
destroying its naturalness, plus a protection layer so the AI-generated output can't easily be
re-used to train other AI. Three threads: (1) AI vocal tuning, (2) AI vocal timing / beat
alignment, (3) music "unlearning" / protection.

**Near-term milestone:** have everything well-defined by ~July 15 — prototype validated, the CS
specs written, and a clear timeline of deliverables. Longer term this grows into the MS thesis
(Fall 2027).

---

## Week 1 (ending ~2026-05-29)

**Focus this week:** lock in the three project directions and get a first working prototype on the
board, so there's something concrete to build on.

### Goals I set for the week
- **Vocal tuning:** build an initial pitch-correction prototype, plus a *customizable* performance
  metric (so the user can dial "more vs. less" tuning), and survey how vocal quality is measured in
  the literature for benchmarking.
- **Beat / timing alignment:** write a CS sketch that formalizes the problem (it's essentially a
  matchmaking-then-classification problem).
- **Music unlearning / protection:** survey what runnable code actually exists.

### What I did
Three deliverables, one per direction:

- **Vocal tuning — built a working pitch-correction prototype + a custom metric.**
  `vocal_tuner.py` (Python + librosa/numpy) runs end to end on my own 13-second vocal:
  pYIN pitch tracking → chroma-based key estimate → snap each note toward the nearest in-key note
  by a strength factor α → resynthesize → score. The custom performance metric is a weighted sum
  of four normalized sub-metrics — pitch accuracy, naturalness, smoothness, tone preservation —
  where the user sets the weights, so tuning becomes "maximize a quality function you define."
  Presets: Natural 0.25 / 0.35 / 0.15 / 0.25; Polished pop 0.40 / 0.20 / 0.25 / 0.15; Heavy
  autotune 0.55 / 0.05 / 0.30 / 0.10. (Full write-up: `Vocal_Tuning_CS_Spec.pdf`.)

- **Beat / timing alignment — defined the tool as a concrete CS problem.** Formalized it in four
  stages: (A) beat-track the instrumental to get the target grid; (B) onset-detect the vocal to get
  the events; (C) match events to the grid — nearest-neighbor as the baseline, with dynamic time
  warping (DTW) for when the counts don't line up (e.g. 10 vocal events vs. 20 grid points); (D)
  time-warp each event by α × its offset, where a "smart" version only hard-corrects offsets above
  a threshold (real mistakes) and leaves small ones (intentional feel). That mistake-vs-feel
  threshold is the novel/research part. (Full write-up: `Beat_Alignment_CS_Spec.pdf`.)

- **Music unlearning / protection — found runnable code.** HarmonyCloak (IEEE S&P 2025) has no
  official public code, but there IS working code in the same family: HarmonyDagger (an unofficial
  music reimplementation, MIT-licensed, installable via pip), AntiFake (the official voice-protection
  cousin from WUSTL), and De-AntiFake (the attack that removes these protections — the open
  robustness question). So I can start experimenting now, just not with the authors' own code.
  (Full write-up: `HarmonyCloak_Code_Check.pdf`.)

### Results (real numbers from my own voice)

| Setting | Cents off BEFORE | Cents off AFTER | Weighted score |
|---|---|---|---|
| strength 0.8, "natural" | 35.9 | 25.6 | 0.73 |
| strength 1.0, "heavy"   | 35.9 | 21.1 | 0.69 |

- The pitch correction works — deviation from the correct notes dropped, and more strength pulled
  it tighter.
- The metric scores "natural" higher than "heavy," which is the intended behavior (it rewards
  keeping the voice human).

### Key finding
Pitch detection and the metric both work, but the **resynthesis** step (rebuilding the audio at
the new pitch) came out **staticky / robotic** — the prototype uses a crude frame-by-frame pitch
shifter, and the seams between windows click and warble. That's actually the most useful result:
the hard part isn't *finding* the wrong notes (mostly solved), it's *fixing* them without
destroying the natural voice. That points the next phase toward a second "make it sound nicer"
stage driven by a model of my own voice (Singing Voice Beautifying), with protection layered on
top.

### Honest notes
- The crude resynthesis is a known dead-end for quality — it's the motivation for the next stage,
  not a final approach.
- I've already trained my voice in Audimee and use it for harmonies, which shows a personal voice
  model can sound close to me. But it can still sound slightly AI — closing that last gap from
  "natural enough" to "indistinguishable from me" is exactly the open research question. Promising,
  not proven yet.

---

## Week 2 (starting 2026-05-30) — in progress

**Focus this week:** start turning the sketches into working pieces — the vocal beautifier, the
beat-alignment tool, and the protection experiment — beginning with the protection side since it's
the most concrete.

### Plan for the week (three builds)
1. **Vocal beautifier ("sound nicer" stage)** — *not started.* Prove the concept with Applio/RVC on
   Colab (train on my own voice, run my rough take through it), then sketch the full pipeline:
   raw vocal → pitch correction → personal-voice enhancement → output.
2. **Beat-alignment tool** — *engine built and working.* Standalone Python tool that tightens a
   vocal to the beat grid with a user-controlled intensity wheel (like Auto-Tune's retune speed)
   and a smart mistake-vs-feel threshold. Validated on real audio. Real-stem DAW test pending an
   isolated vocal export. (See log + scope note.)
3. **Protection experiment (HarmonyDagger)** — *quality side done.* Installed, ran on real music,
   measured the quality cost across noise levels. AntiFake (2nd tool) and the "does it stop AI
   learning" efficacy test still pending (both need a heavier ML setup).

### Log

- **2026-05-30** — Set up this lab notebook and recorded Week 1.

- **2026-05-30 — Installed and ran HarmonyDagger on my own track.**
  - Installed with `py -m pip install harmonydagger` (v0.4.0; Python 3.14.5). Its command-line
    shortcut isn't on PATH, so I run it as `py -m harmonydagger ...`.
  - Ran: `py -m harmonydagger "tuning test.wav" "protected_harmonydagger.wav" --noise-scale 0.1 --adaptive-scaling --visualize-diff --verbose`
  - Got a valid protected file (48 kHz stereo, same length as the input) plus a difference image,
    `tuning test_difference.png`. The image clearly shows the added noise tracking the loudness of
    my vocal and sitting mostly in the low frequencies — i.e. it's hidden under the louder parts of
    the signal (psychoacoustic masking). Good visual to show.

- **2026-05-30 — Measured the quality cost across noise levels.** I wrote a small reusable script,
  `protect_and_analyze.py`, that takes any audio file, makes protected copies at three noise levels,
  measures how much noise was added (overall and per frequency band), and exports a "noise-only"
  file so I can hear just the injected noise. Results:

  | noise level | added-noise RMS | SNR (dB) | rough perceptibility* |
  |---|---|---|---|
  | 0.01 | 0.00025 | 37.6 | barely audible |
  | 0.03 | 0.00060 | 29.9 | subtle |
  | 0.10 | 0.00195 | 19.7 | audible |

  *Signal RMS was 0.0188. The added noise grows roughly linearly with the knob (SNR drops ~9 dB each
  time the noise level roughly triples). The tool's default (0.01) is quiet; the higher example
  value (0.1) is noticeably audible. Breaking it down by frequency band: at 0.01 the core of the
  voice (mids, presence, air) stays clean (32–40 dB), and the only relatively present noise is in
  the low/rumble band (~15 dB), which a full mix's bass would likely cover.

- **2026-05-30 — Note on a quirk:** running via `py -m harmonydagger` prints a
  `Processing failed: <number>` message even when it succeeds. It's a bug in the tool (it mistakes
  the processing *time* for an error); the file is written correctly before that message. Harmless,
  but worth knowing so I don't chase a non-issue.

- **2026-05-30 — Honest scope note:** so far I've measured the *quality cost* of the protection,
  but not yet whether the added noise actually stops an AI from learning the audio. Those are two
  different claims. The real protection test is to take a clean vocal vs. a protected one, run both
  through a voice-cloning / generative model, and compare how well each can be reproduced. That's
  the next meaningful experiment.

- **2026-06-04 — Built a first working beat-alignment tool** (`beat_align.py`). It implements the
  full 4-stage spec: (A) beat-track to a subdivided grid, (B) onset-detect the vocal, (C) match
  each onset to the nearest grid point, (D) time-warp each event toward the grid by α × its offset,
  with the smart mistake-vs-feel threshold (offsets above a ms threshold get full correction, small
  ones get a gentle nudge). Runs locally on libraries I already have (librosa/numpy/soundfile).
  Tested on `tuning test.wav` (no instrumental yet, so the grid was beat-tracked from the vocal
  itself — a self-contained demo). The tightness metric behaves exactly as designed — mean
  onset-to-grid distance drops as strength rises:

  | strength α | mean onset-to-grid distance |
  |---|---|
  | before | 31.9 ms |
  | 0.5 | 24.2 ms |
  | 0.8 | 19.5 ms |
  | 1.0 | 16.4 ms |

  The smart threshold (50 ms) flagged 3 of 51 onsets as real mistakes (hard-corrected) and nudged
  the rest to keep the feel. **Honest caveats:** (1) with no instrumental the grid came from the
  vocal, and the tempo estimate (~208 BPM) is rough/likely double-time — real use needs an
  instrumental; (2) the time-warp resynthesis will have artifacts on very short segments — the same
  "resynthesis is where quality is won or lost" lesson from the tuner.

- **2026-06-04 — Ran beat_align with a REAL instrumental** ("Starlight-Lover" MJ-type beat,
  loaded straight from .mp3). The grid now comes from the beat, and the tempo estimate is realistic
  (~110 BPM, vs. the bogus 208 from the vocal-only demo). 13 of 51 onsets were flagged as real
  mistakes. Tightness vs strength:

  | strength α | mean onset-to-grid distance |
  |---|---|
  | before | 32.1 ms |
  | 0.5 | 23.4 ms |
  | 0.8 | 18.2 ms |
  | 1.0 | 14.7 ms |

  Also wrote a small helper `mix_preview.py` that overlays a vocal on the instrumental, and produced
  A/B preview mixes so the alignment can be judged by ear in context.

- **2026-06-04 — Deep dive on the beat-alignment tool + an important scope correction (the most
  useful learning of the week).** I tried to lock my isolated vocal take onto the Starlight beat and
  kept getting an off-beat result no matter how I placed it. Working through *why* clarified what the
  tool actually is:
  - The hard part wasn't tightening — it was **placement**: *which bar* of a looping beat a 13-second
    clip belongs in. I tried to auto-detect it two ways: (a) cross-correlating the vocal's onset
    pattern against the beat, and (b) subtracting the standalone beat out of the official master to
    expose the vocals. **Both were unreliable** — vocal onsets are soft, a looping beat correlates at
    many bar positions, and the *mastered* instrumental differs from the standalone beat so it won't
    cleanly cancel.
  - **Key realization: placement is not the tool's job.** In any DAW you drag the clip to where it
    belongs; the software never guesses the arrangement. The tool's real job is **tightening a vocal
    that's already roughly in place** — which is exactly the realistic plugin workflow.
  - **Correct scope, locked in:** input = an isolated vocal track already on the session timeline
    (slightly loose) + the beat; output = the vocal snapped to the grid by a user-controlled
    **intensity wheel** (0 = natural, 1 = hard-snap; same idea as Auto-Tune's retune speed). This
    matches the spec's two-stage plan: **Stage 1 = standalone engine (built); Stage 2 = wrap as a
    DAW/VST plugin (later).**
  - **Verified the engine on real audio:** took a 16 s slice of the official master, knocked its
    timing off on purpose, and the tool pulled it back — intensity 0.3 → 0.6 → 1.0 drove mean
    onset-to-grid distance **54 → 31 → 0 ms**. The wheel works.
  - **Honest limits found:** a finished master can't be used to tighten vocals (vocals are fused with
    the drums — moving one moves the other). Auto-placement from a full mix would need AI source
    separation (Demucs) — logged as future work, and a legitimate research angle on its own.
  - **Tools written this week:** `beat_align.py` (the tightening engine, with intensity + smart
    threshold), `mix_preview.py`, `lock_vocal.py` (two-anchor manual lock), `protect_and_analyze.py`.

### Next steps
- **Beat tool — real test:** export an isolated vocal stem **and** the beat from the DAW, both from
  bar 1, and run `beat_align.py` to tighten a genuinely loose take (the true use case).
- **Beat tool — robustness:** add the DTW matcher for busy vocals where onset/grid counts don't line
  up (the spec's robust matching), beyond the nearest-neighbor baseline.
- **Protection:** run AntiFake as the 2nd tool and design the "does it stop AI learning?" efficacy
  test — both need a heavier ML setup, so batch them with the Knob-2 RVC/Colab session.
- **Vocal beautifier (Knob 2):** start the Applio/RVC proof-of-concept on Colab.

## Week 2 update (June 4) — vocal beautifier (Knob 2), first working version

**Built `beautify.py` — the Knob 2 "sound nicer" stage, running end to end.** It takes a vocal and
one intensity knob (0–1) and applies a tasteful polish chain — de-ess → EQ (cut low-mid mud, lift
presence + air) → gentle compression → subtle harmonic warmth. It slots right after the pitch
corrector, so the two-knob pipeline now works: `raw vocal → vocal_tuner.py (Knob 1) → beautify.py
(Knob 2) → output`. Tested on my own take at strengths 0.4 / 0.7 / 1.0 — by ear it sounds more
polished and still natural (no robotic artifacts).

**Honest scope:** this is the **DSP baseline** for Knob 2 — traditional sweetening. It is *not yet*
the AI-voice-model approach, which is the actual project novelty (replacing this DSP/Auto-Tune polish
with a model of my own voice = Singing Voice Beautifying). I built it so the pipeline is real and
demoable today; the AI voice model drops into this exact same Knob-2 slot once trained.

**Prepped the training data for the AI model:** cleaned my 30-min singing recording into
`voice_recordings_clean.wav` (mono, normalized, low-frequency rumble high-passed out — sub-bass/voice
ratio 0.766 → 0.025). Confirmed it's solo vocal (no backing track). Ready to train on.

### Next steps (Knob 2)
- Train the **personal AI voice model** (RVC / Applio on Google Colab) on `voice_recordings_clean.wav`.
- Run my rough take through the trained model and judge by ear whether it beautifies while still
  sounding like me (and removes roboticness vs. plain Auto-Tune).
- If it works, swap the AI voice model into the Knob-2 slot in place of the DSP baseline, and measure
  the result with the custom naturalness metric.
