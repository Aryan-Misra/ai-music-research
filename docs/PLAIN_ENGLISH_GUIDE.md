# EVERYTHING I DID, IN PLAIN ENGLISH
### Read this to understand your own project. No jargon without an explanation.

---

## FIRST: HOW AI "HEARS" MUSIC (you need this for all three projects)

A computer cannot hear. It turns sound into a picture called a **spectrogram**: time runs left to
right, pitch runs bottom to top, and brightness shows how much energy is at each pitch at each moment.

Once audio is a picture, you can use the same kind of AI that recognizes cats in photos. That is what
a **CNN** (convolutional neural network) does: it looks for small visual patterns and builds them up
into bigger ones.

**Training** a model means: show it thousands of examples with the right answer attached, let it guess,
tell it how wrong it was, and let it nudge itself. Repeat. One full pass over all the data is an
**epoch**.

Two things that trip people up:

- **Training is random.** The model starts from random numbers and the data gets shuffled randomly.
  Run identical code twice and you get slightly different results. The random starting number is the
  **seed**. This is why a single run proves nothing, and why I re-ran things five times.
- **The model can cheat.** If there is an easy shortcut in the data, the model will take it instead of
  learning the real thing. That fact is the entire basis of my protection method.

---

# PROJECT 1: PROTECTION (the HarmonyDagger project)

## The problem

AI music generators are trained by scraping music off the internet. Artists want a way to say "you can
listen to my song, but you cannot train on it."

The proposed solution in the literature: add a tiny bit of noise to your music that humans cannot hear
but that wrecks any AI trying to learn from it. That is what **HarmonyCloak** (the published paper)
claims, and **HarmonyDagger** (the free tool) implements.

## How their approach works, and why I doubted it

Human hearing has blind spots. If a loud sound is playing, you cannot hear a quiet sound right next to
it in pitch. This is called **psychoacoustic masking**, and it is how MP3 compression works. The tool
hides its noise in those blind spots, so you cannot hear it.

Here is the thing that bothered me. That hides the noise from **ears**. But an AI does not have ears.
It is looking at a picture. There is no reason the places your ears ignore are the same places a neural
network ignores. That is an assumption nobody had tested.

## What I built to test it

You cannot test "can an AI learn from this music" without having an AI that learns from music. So I
built one: a **genre classifier**. Give it a clip, it says "this is jazz" or "this is hip-hop."

- 1,598 real song clips from the Free Music Archive, 8 genres, 5 seconds each
- A CNN with three layers of pattern-detectors
- Trained from scratch on my own RTX 3060

**Chance level is 12.5%**, because with 8 genres you would get one in eight right by guessing. Trained
on normal music it gets about 50%. That is my measuring stick.

## The test design (this is the important part)

There is a weak version of the test and a strong version.

**Weak:** protect a song, feed it to a trained AI, see if the AI gets confused. This is nearly useless,
because it does not stop anyone training on your music.

**Strong, and what artists actually want:** take protected music, train a **brand new AI on it from
scratch**, then test that AI on **normal, clean music**. If the protection works, the AI that trained
on your protected songs should come out permanently bad at its job.

I used the strong version.

## What I found

**HarmonyDagger does nothing.** An AI trained on clean music scored 49.9%. An AI trained on protected
music scored 49.5%. That is not a small effect, it is *no* effect.

The statistic for this is the **p-value**: the chance you would see a gap this size if there were
really no difference at all. Below 0.05 counts as real. Mine came out at **p = 0.886**, meaning you
would see this by luck nearly nine times out of ten.

I also turned the noise up ten times, loud enough that it audibly ruins the song. Still nothing
significant. **So it is not a volume problem, it is the wrong idea entirely.**

## My replacement, explained simply

There is a technique called an **error-minimizing perturbation**, sometimes called making
"unlearnable examples." The idea is sneaky and I like it.

Instead of trying to confuse the model, you make the data look **too easy**. You plant a fake pattern
that perfectly predicts the answer. The model finds that shortcut immediately, decides it has solved
the problem, and never bothers learning what actual jazz sounds like. Then you take the shortcut away,
and the model has nothing.

Think of a student who studies for an exam using a leaked answer key that happens to be "the answer is
always C." They ace the practice test and learn nothing. On the real exam they are lost.

Result: the AI drops from 49.9% to **28.9%**, with **p = 0.0001**, and my noise is *quieter* than
HarmonyDagger's.

## The three checks I ran on myself

**1. Is it just noise?** The obvious objection: maybe any noise of that size does this. So I added
plain random noise at exactly the same loudness. It cost the AI 9.5 points on its own. Mine costs 21.
So roughly **45% of my effect is just "noise is noise" and 55% is the clever part.** The clever part
still wins significantly, but I had to soften my claim, and I did.

**2. Does it only work on my own model?** I built the attack against one specific AI. If it only breaks
that one, it is useless. So I trained three different AI designs on the protected data, including a
**CRNN**, which processes audio in time order rather than as a flat picture. It took the same damage as
the model I actually attacked. So it is not a trick.

**3. Can someone wash it off?** I tried five ways to strip it: MP3 compression, resampling, reducing
audio quality, adding noise, and filtering out high frequencies. **MP3 removed only 4%.** The
interesting one: heavy filtering made the protection *stronger*, because filtering that aggressive
destroys the music the attacker wanted in the first place.

## What this does not prove

My AI is a **classifier**, not a music generator. It is a reasonable stand-in for "can an AI learn
structure from this," but it is not the actual thing artists are worried about. And I tested cheap
removal attacks, not the sophisticated diffusion-based purification from the De-AntiFake paper.

---

# PROJECT 2: BEAT ALIGNMENT

## The problem

A singer records a take and some words land slightly early or late. I want a tool that nudges them onto
the beat, with a knob for how hard to nudge.

The catch, and this is the musical part: **being slightly off the beat is often deliberate.** Singers
push ahead to sound urgent and drag behind to sound relaxed. A tool that snaps everything perfectly
onto the grid sounds robotic and dead. So it has to tell a mistake from a stylistic choice.

## How I made the test fair

This was the hard part of the design. I needed to know the *right* answer to check against.

I used **MIR-1K**, a research dataset where the singing and the instrumental are on separate channels.
That matters because:

1. The instrumental gives me the **beat grid**, the evenly spaced ticks, independent of the vocal
2. The real vocal, snapped onto that grid, becomes my **gold standard**, the known correct answer

Then I deliberately shift the vocal timing by known random amounts and see which method can put it
back. The score is **RMSE in milliseconds**, basically "on average, how far off is each note." Lower is
better.

## The easy test, and why I do not brag about it

I first shifted notes by up to 60 ms. Simple snapping scored a perfect 0.0 ms.

**I say clearly in the report that this proves nothing.** A beat grid tick comes along every few hundred
milliseconds. If you only move a note 60 ms, it is still closest to its own correct tick, so "snap to
the nearest tick" gets it right automatically. That 0.0 tells me my pipeline is wired up correctly, not
that the method is good.

## The real test, and the surprise

So I shifted notes by up to 150 ms, past the halfway point between ticks. Now everything changes.

Think of it like rounding. If a note belongs on beat 3 and you shove it far enough, it ends up closer
to beat 4. "Snap to nearest" then confidently moves it to beat 4, which is the wrong beat. It does not
just fail to fix the note, **it relocates the note**.

| method | timing error |
|---|---|
| leave the audio alone | 86.0 ms |
| nearest-neighbour snap | **99.7 ms, worse than doing nothing** |
| my trained LSTM | **71.2 ms** |

## Why the trained model can do better

An **LSTM** is a neural network with memory that reads a sequence in order. Mine is **bidirectional**,
meaning it reads the notes forwards *and* backwards, so when it decides where a note belongs it can see
the notes on both sides.

That is the whole advantage. A simple rule looks at one note alone. The LSTM can reason "this note
looks late, but so do the three around it, so this is the singer's phrasing, not an error." That is the
mistake-versus-feel judgment, and it is why the learned model can beat a rule instead of just matching it.

## The statistics

I ran the whole thing five times with different random seeds. The LSTM beat the simple rule by 28.5 ms
with **p below 0.00001**, and "the simple rule is worse than doing nothing" came out at **p = 0.00002**.
Not one of the five runs disagreed.

**Important framing: this project worked.** The trained model works. What failed is the naive baseline,
and that failure is the whole justification for using a learned model.

---

# PROJECT 3: TUNING (the two knobs)

## The design

**Knob 1: get it in tune.** Track the singer's pitch, work out what key the song is in, and move each
note toward the nearest correct note. The knob controls how far you move it, from "not at all" to "snap
it hard."

**Knob 2: make it sound good again.** Knob 1 damages the voice, because you are stretching the audio
around. So Knob 2 runs it through an AI voice model trained on my own singing, to restore the natural
sound.

**The thesis:** Knob 1 costs you naturalness and Knob 2 buys it back.

## Some units you need

**Cents.** A semitone, one piano key, is 100 cents. About 10 cents off is where a listener starts to
notice. My raw recordings sit around 30 to 50 cents off.

**HNR (harmonic-to-noise ratio).** A sung note is not one frequency, it is a stack of related
frequencies called harmonics. In a clean voice the gaps between those harmonics are quiet. In a damaged
voice, noise fills the gaps and it sounds fuzzy. HNR measures how clean those gaps are. Higher is
better.

## My own voice model

I trained a **voice conversion** model on myself: 29 minutes 39 seconds of my own singing, chopped into
674 pieces, 120 epochs on my 3060.

Voice conversion keeps *how* you sang, the timing and the pitch movement, and swaps *who* it sounds
like. This matters later: because it keeps the performance, it also keeps the performance's flaws,
which is how one of my assumptions got disproved.

## Failure 1: it did not work on other people

On my own voice it looked fine. So I tested it on six singers who are not me.

**No significant improvement in pitch at all**, and it made their voices measurably worse: HNR dropped
7.4 dB. It was costing quality and buying nothing. My earlier success on one vocal was not
representative.

## Wrong diagnosis, and how I caught it

My key detector was right on only 1 clip out of 6. That looked like the answer: wrong key means you
snap notes to the wrong scale, which would make things worse.

So I did the fix that every professional tool offers: **let the user type in the key**, like Melodyne
and Auto-Tune. I even used the dataset's ground-truth pitch labels to hand it the *correct* key.

**It barely helped: 1.9 cents, p = 0.21, not significant.** My diagnosis was wrong. I had grabbed the
first plausible explanation instead of a tested one.

## The real cause

So I asked a different question: what does my tool *decide* to do, versus what does it *actually do*?

- The corrected pitch it calculated: **8.0 cents off**, nearly perfect
- The audio it produced: **35.4 cents off**

**It was throwing away 86% of its own correction.**

Why: to change pitch, my code chopped the audio into overlapping chunks, pitch-shifted each chunk on
its own, and added them back together. But sound is a wave, and when you add two shifted copies of a
wave without lining up their peaks, they partly cancel and smear. The result drifts back toward the
original pitch, and the smearing is *also* what was making the voice fuzzy. **One bug, both symptoms.**

## The fix

I replaced that stage with the **WORLD vocoder**. It pulls a voice apart into three things: the pitch,
the timbre (what makes you sound like you), and the breathiness. You can replace the pitch outright and
rebuild the voice around it. No chopping, no smearing.

| | pitch error | in tune | HNR |
|---|---|---|---|
| untouched recording | 33.6 cents | 34% | 32.7 dB |
| old broken version | 31.7 | 36% | 25.9 (damaged) |
| **fixed version** | **11.9** | **66%** | **39.1** |
| **best order (voice model, then tuner)** | **10.5** | **68%** | **41.7** |

Correction actually delivered went from **7.5% to 84.6%**. And the quality damage did not just go
away, it reversed: the tuned vocal now measures **9 dB cleaner than the raw recording**.

## Failure 2: I had to disprove myself

Before the fix I had concluded, in writing, that the two knobs cannot be chained. You get in tune or
you get clean, never both.

But that was measured with the broken stage. Once I fixed it, that conclusion was no longer safe. So I
re-ran it.

**The chain now holds perfectly.** Knob 1 alone gives 11.9 cents; after passing through the voice
model it is 12.2. A drift of 0.3 cents, p = 0.363, which means statistically no loss at all.

**My original two-knob thesis was right after all.** I just could not see it while the tool was broken.

## Failure 3: my theory about "sounding AI" was wrong

I had assumed AI voices sound artificial because they are **too smooth**, so the natural loudness wobble
in a voice, called **shimmer**, should drop when a model processes it. I built that assumption into my
own quality metric.

When I finally tested it, **shimmer went up**, 6.49 to 6.82.

The reason is the thing I mentioned earlier: voice *conversion* keeps the original performance's
dynamics. Over-smoothing is a problem for *synthesis* models, ones that generate a voice from nothing.
So there is no single "AI-ness" measurement. It depends entirely on which kind of AI made the audio.

---

# THE THREAD THAT RUNS THROUGH ALL THREE

Four times I picked a measurement because it was standard and convenient, and four times testing it
properly showed it was measuring the wrong thing.

1. **SNR** (how hidden the noise is). I assumed hidden noise meant protection. It does not.
2. **Shimmer.** I assumed AI over-smooths. It does not, for conversion models.
3. **DNSMOS** (an AI that predicts quality scores). It rated a badly damaged file as fine, because the
   specific damage was not in its training data.
4. **My tuner's own pitch score.** The worst one. It measured itself against its *own* key guess, so
   when the guess was wrong it moved notes to the wrong scale and then congratulated itself.

**The lesson, and it is the best sentence in the report:** a measurement that shares a blind spot with
the thing it is measuring cannot detect that thing failing.

---

# IF YOU REMEMBER NOTHING ELSE

- **All three tools work.** Two of them also proved that a method people assume works, does not.
- **Protection:** the published approach does nothing (p = 0.886). Mine works (p = 0.0001). About half
  my effect is just noise, and I checked that myself.
- **Alignment:** the obvious rule makes timing *worse*. Only the trained model helps.
- **Tuning:** it was broken, I found out exactly why, fixed it, and my original idea turned out right.
- **Five of my own conclusions got overturned by my own follow-up experiments**, and all five are
  written down.
