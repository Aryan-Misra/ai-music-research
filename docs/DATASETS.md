# Dataset Plan — my recordings + public datasets, and the path to 50,000–100,000 files

The meeting ask: document exactly how many audio files I have of my own, how many can come from public
datasets (and which ones), and show a realistic path to a 50,000–100,000-file training scale. GPU access
is available, so data is the bottleneck — this is the plan to remove it.

---

## 1. My own recordings (honest inventory)

**Original source material: 4 files, ~35 minutes total.**

| file | length | what it is |
|---|---|---|
| voice_recordings_clean.wav | 29.7 min | my solo singing (cleaned: mono, rumble filtered) — the voice-model training data |
| tuning test.wav | 13 s | the rough vocal take used in all experiments |
| girl i official song mastered.wav | 2:21 | my finished mastered song |
| Starlight-Lover (beat).mp3 | 2:21 | the instrumental |

**Derived/processed files: ~40 more** (protected versions, aligned versions, beautified versions, demo
mixes) — useful as before/after test pairs, but they're outputs, not new source data.

**How far my own data stretches:** slicing the 30-minute recording into standard ~10-second training
clips gives **~180 clips**. That's enough to train a personal voice model (RVC needs 10–30 min), but it
is **nowhere near** the 50k–100k scale needed for the deep models (LSTM aligner, learned protection).
Conclusion: **public datasets are required for scale; my recordings are the personal-voice and
ground-truth test layer on top.**

---

## 2. Public datasets (which ones, real sizes, what each is for)

### The scale backbone (gets us to 50k–100k+)
| dataset | size | license/access | use for |
|---|---|---|---|
| **FMA (Free Music Archive)** | **106,574 tracks**, 161 genres, 917 GB full (has small/medium subsets) | Creative Commons | genre-diverse testing + training at the 100k scale (protection + quality metrics) |
| **MTG-Jamendo** | **~55,000 full tracks**, 195 tags | CC (research) | second large-scale music source; genre generalization |
| **DAMP (Smule)** | **34,000+ amateur singing performances** (DAMP-VPB/VSEP families total ~1,900 hours) | research license via Stanford CCRMA | *the* large-scale VOCAL dataset — real amateur singing = exactly the "slightly off" vocals my tools fix |

### The vocal-stem layer (for beat alignment + tuning, where I need isolated vocals)
| dataset | size | license/access | use for |
|---|---|---|---|
| **MUSDB18** | 150 full songs **with isolated vocal/drum/bass stems** (~10 h) | research | alignment + tuning tests with real vocal+instrumental pairs |
| **MedleyDB** | 74–196 multitrack songs with stems | research | harder multi-genre stem tests |
| **MIR-1K** | 1,000 clips of singing with separated tracks | free | quick vocal experiments |

### The clean-singing layer (for voice-model / beautifier work)
| dataset | size | license/access | use for |
|---|---|---|---|
| **VocalSet** | 10.1 h of 20 professional singers, many techniques | CC | clean professional singing reference; jitter/shimmer baselines across singers |
| **OpenSinger** | ~85 h multi-singer clean vocals | research | large clean-singing corpus for beautifier training |
| **M4Singer** | ~700 songs, 20 professional vocalists (SATB) | research | pro-quality singing with labels |
| **GTZAN** | 1,000 30-s clips, 10 genres | research | quick genre benchmark (already planned) |

---

## 3. The path to 50,000–100,000 files (the professor's target)

- **50k target:** MTG-Jamendo alone (~55k tracks). ✅
- **100k target:** FMA full (~106k tracks). ✅
- **Combined ceiling:** FMA + MTG-Jamendo + DAMP ≈ **195k+ files** before any slicing.
- **Slicing multiplier:** cutting tracks into 10-second training clips multiplies counts by ~15–20× (a
  3-min track → ~18 clips). Even the *vocal-only* layer (DAMP 34k performances) becomes **hundreds of
  thousands of clips** after slicing. Scale is genuinely not the problem.
- **Storage/practical note (honest):** FMA-full is 917 GB — start with FMA-medium (25,000 tracks, 22 GB)
  + MTG-Jamendo subsets + DAMP vocal subsets; that already exceeds 50k files at manageable size.

### Which dataset feeds which project
- **Beat alignment (LSTM):** MUSDB18 + MedleyDB stems (vocal + beat pairs) for supervised training; DAMP
  for scale (amateur timing errors are the real-world input!).
- **Protection (HarmonyDagger deep model):** FMA + MTG-Jamendo for genre-diverse music; log SNR per genre.
- **Tuning/beautifier + metrics:** VocalSet/OpenSinger/M4Singer (clean pro singing = "gold standard"
  sound), DAMP (amateur = "before"), my own recordings (personal voice layer).

---

## 4. GPU + next step
GPU access is confirmed available (per the meeting), so the pipeline is: download FMA-medium +
MUSDB18 + DAMP subset → slice to 10-s clips → we're at 50k+ training files → train the LSTM aligner and
the deep protection model on GPU.

---

## 5. STATUS UPDATE — downloads executed (verified on disk)

| dataset | files on disk | size | status |
|---|---|---|---|
| FMA-medium | **25,000 tracks** (includes the 8,000 of FMA-small as a subset) | 24.8 GB | ✅ downloaded, verified, extracted |
| FMA-small | 8,000 tracks | 8.0 GB | ✅ (subset of medium — kept as the quick-experiment set) |
| MUSDB18 | **150 stem songs (= 750 stems)** | 5.7 GB | ✅ downloaded, verified, extracted |
| MIR-1K | **1,220 files** | 1.2 GB | ✅ downloaded, verified, extracted |
| **Total on disk** | **34,370 files (≈ 26,370 unique)** | **39.7 GB** | in `datasets/`, verified by `count_datasets.py` |

**Clip-level math (10-s clips, unique files):** FMA 25,000 × 3 + MUSDB18 ≈ 18,000 + MIR-1K ≈ 1,220 →
**≈ 94,000 training clips** — at the top of the professor's 50k–100k target range. (Raw-track headroom
beyond this: FMA-large/full, MTG-Jamendo, DAMP → 195k+.)
