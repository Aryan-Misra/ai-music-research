"""
beat_align.py  --  Automatic vocal-to-beat alignment.

Given a vocal clip that was sung to an instrumental, this:
  1. AUTO-DETECTS THE DROP   -- where the instrumental's energy jumps (drums come in).
  2. ANCHORS THE FIRST WORD  -- places the vocal's first onset on the first downbeat of the drop.
  3. TIGHTENS PER-NOTE       -- snaps each later onset toward the beat grid by alpha * offset,
                               with a smart threshold (big offsets = real mistakes, fully corrected;
                               small ones = intentional feel, nudged gently).
  4. OUTPUTS A FINISHED MIX  -- the aligned vocal placed over the instrumental, ready to audition.

No need to tell it where the vocal goes -- that's the point.

HOW TO RUN (Windows):
    py beat_align.py "tuning test.wav" "Starlight-Lover--Michael-Jackson-type-beat.mp3"
    py beat_align.py vocal.wav beat.mp3 --alpha 0.8 --entry-shift 1   # nudge entry by +1 beat

Knobs:
    --alpha         tighten strength 0..1 (default 0.8; 1.0 = hard snap, 0 = anchor only)
    --threshold-ms  offsets bigger than this are treated as mistakes (full alpha); default 60
    --soft          nudge factor for sub-threshold onsets (default 0.15)
    --subdiv        grid subdivisions per beat (default 4 = 16th notes)
    --drop          override the auto-detected drop time (seconds)
    --entry-shift   move the entry by N beats (+/-) if the auto downbeat is off by a beat
    --no-tighten    anchor + place only, skip per-note time-warp (hear the raw placement)

Outputs (next to the vocal):
    <name>_ON_BEAT.wav        the aligned vocal mixed with the instrumental (audition this)
    <name>_aligned_stem.wav   the aligned vocal alone (full song length, silent until it enters)

Requires: librosa, numpy, soundfile.
"""

import sys
import argparse
import warnings
from pathlib import Path

import numpy as np
import librosa
import soundfile as sf

warnings.filterwarnings("ignore", message=r"n_fft=.* is too large")


def detect_drop(y, sr):
    """Find where the instrumental's energy jumps and stays high (the drums coming in)."""
    hop = 512
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    t = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop)
    sm = np.convolve(rms, np.ones(8) / 8, mode="same")
    thr = 0.4 * (sm.max() + sm.min())
    for i in range(len(sm) - 10):
        if sm[i] < thr and sm[i + 1] >= thr and np.mean(sm[i + 1:i + 11]) > thr:
            return float(t[i + 1])
    return 0.0  # no clear drop -> start of track


def beat_grid(y, sr, subdiv):
    """Beat times + a subdivided target grid."""
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    tempo = float(np.ravel(tempo)[0])
    bt = librosa.frames_to_time(beats, sr=sr)
    grid = []
    for i in range(len(bt) - 1):
        a, b = bt[i], bt[i + 1]
        for k in range(subdiv):
            grid.append(a + (b - a) * (k / subdiv))
    if len(bt):
        grid.append(bt[-1])
    return tempo, bt, np.array(grid)


def nearest(grid, times):
    idx = np.abs(grid[None, :] - times[:, None]).argmin(axis=1)
    return grid[idx]


def time_warp(vocal, sr, old_onsets, new_onsets):
    """Cut at onset boundaries; time-stretch each segment so its start lands at the new position."""
    dur = len(vocal) / sr
    ob = np.concatenate([[0.0], old_onsets, [dur]])
    nb = np.concatenate([[0.0], new_onsets, [dur]])
    for i in range(1, len(nb)):
        if nb[i] <= nb[i - 1]:
            nb[i] = nb[i - 1] + 1e-3
    out = []
    for i in range(len(ob) - 1):
        s0, s1 = int(round(ob[i] * sr)), int(round(ob[i + 1] * sr))
        seg = vocal[s0:s1]
        if len(seg) < 2:
            out.append(seg)
            continue
        new_len = max(1, int(round((nb[i + 1] - nb[i]) * sr)))
        try:
            w = librosa.effects.time_stretch(seg, rate=len(seg) / new_len)
        except Exception:
            w = seg
        w = np.pad(w, (0, new_len - len(w))) if len(w) < new_len else w[:new_len]
        out.append(w)
    return np.concatenate(out)


def dtw_match(onsets, grid):
    """Robust matching via Dynamic Time Warping.

    Nearest-neighbor matching breaks when the vocal has more onsets than grid slots (fast runs) or
    fewer (held notes): it can map two onsets to the same slot, or skip one. DTW instead finds the
    best MONOTONIC (order-preserving) correspondence between the whole onset sequence and the grid
    sequence, so nothing crosses over or doubles up. Returns one target grid time per onset.
    """
    from collections import defaultdict
    C = np.abs(onsets[:, None] - grid[None, :])      # cost matrix = time distance (onsets x grid)
    _, wp = librosa.sequence.dtw(C=C)                 # wp = warping path of (onset_idx, grid_idx) pairs
    matched = defaultdict(list)
    for i, j in wp:
        matched[int(i)].append(int(j))
    targets = np.empty(len(onsets))
    for i in range(len(onsets)):
        js = matched.get(i)
        if js:                                        # of the grid points this onset aligns to, take closest
            j = js[int(np.argmin([abs(onsets[i] - grid[j]) for j in js]))]
        else:
            j = int(np.argmin(np.abs(grid - onsets[i])))   # fallback
        targets[i] = grid[j]
    return targets


def to_stereo(x):
    return np.stack([x, x], axis=1) if x.ndim == 1 else x


def main():
    ap = argparse.ArgumentParser(description="Automatic vocal-to-beat alignment.")
    ap.add_argument("vocal")
    ap.add_argument("instrumental")
    ap.add_argument("--alpha", type=float, default=0.8)
    ap.add_argument("--threshold-ms", type=float, default=60.0)
    ap.add_argument("--soft", type=float, default=0.15)
    ap.add_argument("--subdiv", type=int, default=4)
    ap.add_argument("--drop", type=float, default=None, help="override auto drop time (s)")
    ap.add_argument("--first-word-at", type=float, default=None,
                    help="pin the first vocal sound to this time in the song (s); overrides auto-anchor")
    ap.add_argument("--entry-shift", type=int, default=0, help="nudge entry by N beats")
    ap.add_argument("--no-tighten", action="store_true")
    ap.add_argument("--match", choices=["nn", "dtw"], default="nn",
                    help="onset->grid matching: nn = nearest-neighbor (baseline), "
                         "dtw = dynamic time warping (robust when note/beat counts don't line up)")
    args = ap.parse_args()

    vpath = Path(args.vocal)
    sr = 44100
    vocal, _ = librosa.load(str(vpath), sr=sr, mono=True)
    instr_m, _ = librosa.load(args.instrumental, sr=sr, mono=True)   # mono for analysis
    instr_st, sr2 = librosa.load(args.instrumental, sr=sr, mono=False)  # keep stereo for mix
    instr_st = to_stereo(instr_st.T if instr_st.ndim == 2 else instr_st)

    print(f"\nVocal: {vpath.name} ({len(vocal)/sr:.1f}s)   Instrumental: {Path(args.instrumental).name} ({len(instr_m)/sr:.1f}s)")

    # 1) drop
    drop = args.drop if args.drop is not None else detect_drop(instr_m, sr)
    print(f"Drop {'(given)' if args.drop is not None else '(auto)'}: {drop:.2f}s")

    # 2) beat grid
    tempo, beats, grid = beat_grid(instr_m, sr, args.subdiv)
    beat_dur = 60.0 / tempo

    # 3) vocal onsets + their strengths (strength tells the accented syllables apart from pickups)
    hop = 512
    env = librosa.onset.onset_strength(y=vocal, sr=sr, hop_length=hop)
    on_f = librosa.onset.onset_detect(y=vocal, sr=sr, hop_length=hop, backtrack=True)
    onsets = librosa.frames_to_time(on_f, sr=sr, hop_length=hop)
    strengths = env[np.clip(on_f, 0, len(env) - 1)]
    if len(onsets) == 0:
        print("No vocal onsets found."); sys.exit(1)

    # 4) ANCHOR BY ACCENT PATTERN: slide the vocal near the drop and find the placement where
    #    the STRONG syllables best land on the grid. Pickups (weak onsets) fall before the beat
    #    naturally -- no assumption that the first onset is the downbeat.
    tol = 0.045
    best = None
    for P in np.arange(drop - 2.5, drop + 1.0, 0.005):
        ab = P + onsets
        d = np.min(np.abs(grid[None, :] - ab[:, None]), axis=1)
        score = float(np.sum(strengths * np.exp(-(d / tol) ** 2)))
        if best is None or score > best[1]:
            best = (P, score)
    placement = best[0] + args.entry_shift * beat_dur   # manual beat nudge if a section is ambiguous

    # Manual override: pin the first vocal sound to a known song time (your ear beats the algorithm).
    if args.first_word_at is not None:
        placement = args.first_word_at - onsets[0]
        print(f"Tempo ~{tempo:.1f} BPM. First word PINNED at {args.first_word_at:.2f}s "
              f"-> vocal starts at {placement:.2f}s")
    else:
        print(f"Tempo ~{tempo:.1f} BPM. Auto-anchored by accent pattern -> vocal starts at {placement:.2f}s")

    abs_onsets = placement + onsets
    # report where the next word ("I") lands
    nxt = next((i for i in range(len(onsets)) if onsets[i] > onsets[0] + 1.0), 0)
    print(f"   first word at {abs_onsets[0]:.2f}s; next word at {abs_onsets[nxt]:.2f}s "
          f"(nearest beat {nearest(beats, abs_onsets[nxt:nxt+1])[0]:.2f}s)")

    # 4) MATCH onsets -> grid: nearest-neighbor baseline, or DTW for robust matching
    if args.match == "dtw":
        targets = dtw_match(abs_onsets, grid)
    else:
        targets = nearest(grid, abs_onsets)
    before = float(np.mean(np.abs(abs_onsets - targets)) * 1000)

    # 5) tighten per-note toward the matched grid targets
    thr = args.threshold_ms / 1000.0
    off = abs_onsets - targets
    corr = np.where(np.abs(off) > thr, args.alpha * off, args.alpha * args.soft * off)
    new_abs = abs_onsets - corr
    after = float(np.mean(np.abs(new_abs - nearest(grid, new_abs)) * 1000))
    print(f"Matching: {args.match.upper()}")

    n_fixed = int(np.sum(np.abs(off) > thr))
    print(f"Anchored {len(onsets)} onsets; {n_fixed} treated as mistakes (alpha={args.alpha}, thr={args.threshold_ms:.0f}ms)")
    print(f"Mean onset-to-grid distance:  anchored {before:5.1f} ms  ->  tightened {after:5.1f} ms")

    # warp vocal in its own local timeline (new local onset = new_abs - placement)
    if args.no_tighten:
        warped = vocal
    else:
        warped = time_warp(vocal, sr, onsets, new_abs - placement)

    # place warped vocal over the instrumental
    n = instr_st.shape[0]
    start = int(round(placement * sr))
    stem = np.zeros((n, 2), dtype=np.float32)
    seg = to_stereo(warped)
    m = min(n - start, seg.shape[0])
    if m > 0:
        stem[start:start + m] = seg[:m]

    mix = instr_st * 0.70 + stem * 1.0
    mix = mix / (float(np.max(np.abs(mix))) or 1.0) * 0.97

    out_mix = vpath.with_name(f"{vpath.stem}_ON_BEAT.wav")
    out_stem = vpath.with_name(f"{vpath.stem}_aligned_stem.wav")
    sf.write(out_mix, mix, sr)
    sf.write(out_stem, stem, sr)
    print(f"Wrote: {out_mix.name}  (vocal mixed on the beat)")
    print(f"       {out_stem.name}  (aligned vocal alone)\n")


if __name__ == "__main__":
    main()
