# ARPAbet to Sound: Plan

This module turns the output of `text_to_arpabet` into audio:

```
[HH, AY, ",", B, AA, B, "|", S, M, IH, TH, "."]   ->   numpy array of samples   ->   speakers
```

It's a **formant synthesizer**, the same family as DECtalk (Stephen Hawking's voice) and the MITalk system it grew out of. Nothing is recorded: every sound is computed from a small model of how the human voice works. Expect robotic but intelligible speech.

This file explains the concepts first, then the architecture, then the milestones in the order to build them.

---

## Part 1: Concepts

### Digital audio
Sound is air pressure changing over time. A digital recording measures that pressure at evenly spaced instants. Each measurement is a **sample**, and how many are taken per second is the **sample rate**.

- This module uses **16,000 Hz** (`SAMPLE_RATE`), so 1 second of audio is a numpy array of 16,000 floats.
- Samples are floats between -1.0 and 1.0. Values outside that range **clip** (get cut off) when written to a file, which sounds like crackly distortion. `normalize()` keeps the loudest sample at 0.9.
- The highest frequency a sample rate can represent is half the rate, called the **Nyquist frequency**: 8,000 Hz here. Speech carries almost all of its information below that.
- **Frequency** (Hz) is how many times per second something repeats. Higher frequencies sound higher pitched.

### The source-filter model
This is the central idea of the whole module. Speech is made in two independent steps:

1. **Source:** something makes a raw sound.
   - **Voiced** sounds (vowels, M, L, Z...): the vocal folds in your larynx snap open and shut over and over, releasing puffs of air. On its own that sounds like a flat, nasal buzz.
   - **Unvoiced** sounds (S, F, SH...): air is forced through a narrow gap, making turbulent hiss (noise).
2. **Filter:** the throat, mouth and lips (the **vocal tract**) act like a tube that makes some frequencies of that raw sound louder and others quieter. Moving your tongue and lips changes the shape of the tube, which changes the filter.

Try it: hum a steady pitch and slide your mouth from "ee" to "ah" to "oo". The source (your hum) never changes; only the filter does, and that alone is enough to change the vowel.

In code, this is `synthesize_vowel()`: generate the source, then run it through the filters.

### Pitch (F0) and harmonics
The rate the vocal folds vibrate is the **fundamental frequency**, **F0**, which you hear as pitch. Typical speaking pitch is around 100-130 Hz for an adult male and 180-220 Hz for an adult female.

Because the glottal pulses repeat, their energy sits only at whole-number multiples of F0, called **harmonics**: at 120 Hz, the energy is at 120, 240, 360, 480 Hz and so on. The filter can only make existing harmonics louder or quieter. That's why the milestone 1 spectrum peaks at 720 Hz (the 6th harmonic) rather than exactly at AA's 768 Hz first formant: 720 is the harmonic closest to it.

### Formants
The vocal tract resonates at several frequencies at once. These resonances are the **formants**, numbered upward from the lowest: **F1, F2, F3**, and so on. Do not confuse F1 (a formant) with F0 (pitch); the naming is a historical accident.

**F1 and F2 alone are almost enough to tell vowels apart:**
- **F1 tracks how open the mouth is.** "ah" (AA, jaw dropped) has a high F1 of about 770 Hz. "ee" (IY, jaw nearly closed) has a low F1 of about 340 Hz.
- **F2 tracks how far forward the tongue is.** "ee" (IY, tongue forward) has a high F2 of about 2300 Hz. "oo" (UW, tongue back) has a low F2 of about 1000 Hz.

Plot F1 against F2 for every vowel and you get the familiar "vowel triangle" from phonetics textbooks. F3 and up matter less for vowel identity, except F3 drops sharply for R and ER. F4 and F5 hardly change at all, which is why they're fixed in `FIXED_FORMANTS`.

Each formant also has a **bandwidth**: how wide its peak is. A narrow bandwidth gives a sharp, ringing peak; a wide one gives a broad, damped peak. Real vocal tracts have bandwidths around 50-200 Hz, widening for higher formants.

### Resonators: the filters in code
A **resonator** is a digital filter that boosts frequencies near one target and lets the rest fade. Klatt's version, which `resonator()` implements:

```
y[n] = A*x[n] + B*y[n-1] + C*y[n-2]
```

`x` is the input, `y` the output, and `n` the sample index. Each output sample mixes the current input with the **previous two outputs**. That feedback is what makes it ring at its frequency, the same way a struck bell keeps ringing. `A`, `B` and `C` are computed from the formant frequency and bandwidth.

Running the signal through several resonators one after another (a **cascade**) stacks the formants: F1, then F2, then F3, F4 and F5. The cascade mirrors how sound travels down the vocal tract tube.

### The glottal pulse
The simplest source is one spike per pitch period (an **impulse train**). That works but sounds harsh. `glottal_source()` uses the **Rosenberg pulse** instead, a smooth model of airflow through the vocal folds over one period:

```
airflow
  |      __
  |    /    \
  |   /      \
  |__/        \_____________
     opening closing  closed
```

The folds open gradually and close faster. `open_quotient` is the fraction of the period they're open; `speed_quotient` is how much longer opening takes than closing. Changing these alters the voice quality: a lower open quotient sounds pressed and buzzy, a higher one breathy.

The final step takes the **derivative** of the airflow (`np.diff`). That models the sound radiating out of the lips, which boosts high frequencies.

### Clicks
If a waveform starts or stops suddenly, the jump is heard as a click. `fade()` ramps the first and last 10 ms. Later, when phonemes are joined, parameters must change smoothly for the same reason.

---

## Part 2: Architecture

```
ARPAbet list ──> prosody ──> parameters ──> synthesizer ──> audio
                  (when)      (what)         (how)          (out)
```

| File | Stage | Input | Output | Status |
|---|---|---|---|---|
| `prosody.py` | How long each phoneme lasts; the pitch over time; how loud each vowel is | `["HH", "AY1", ",", ...]` | `list[Segment]` (phoneme, duration_ms, pitch targets, stress, amplitude) | Done (duration table, pre-pause lengthening, declination, stress) |
| `phoneme_targets.py` | The formant targets for each phoneme | | lookup tables | Every phoneme: vowels, diphthongs, nasals, liquids, glides, fricatives, stops (formants and bursts), affricates |
| `stops.py` | Split each stop into closure, burst and aspiration, and each affricate into closure and fricative | `list[Segment]` | `list[Segment]` | Done (milestone 7) |
| `parameters.py` | Smooth, sample-by-sample control values, interpolated between phoneme targets | `list[Segment]` | `ParameterTracks` | Voicing, formants, nasal zero, hiss and frication bumps, breath noise (HH) |
| `synthesizer.py` | Source plus resonators | parameters | float samples | Voice and breath noise through the cascade (with nasal pole-zero pair); hiss through a parallel bank |
| `audio.py` | Write WAV files, play sound | float samples | file / speakers | Done |
| `arpabet_to_sound.py` | Chains the stages | ARPAbet | samples | Done |
| `__main__.py` | Listening demo: a vowel, ARPAbet or text | command line | WAV + playback | Done |

**Why split prosody from parameters?** Prosody decides *when* things happen and is all about language: stress, punctuation, questions. Parameters decide *what the vocal tract is doing* at each instant and are all about acoustics. Keeping them apart means you can debug one at a time.

`Segment` mirrors the input format of MBROLA (a well known synthesizer), so if you ever want to compare against it, the conversion is trivial.

---

## Part 3: Milestones

Each milestone should end with something you can **listen to**. Use your ears first, then the tools in Part 4 to see why something sounds wrong.

### Milestone 1: A sustained "AA" (done)
```
python -m vocal_synthesis.arpabet_to_sound              # writes aa.wav and plays it
python -m vocal_synthesis.arpabet_to_sound --f0 200     # higher pitch, same vowel
python -m vocal_synthesis.arpabet_to_sound --duration 2 --no-play
```
**What you should hear:** a steady, buzzy "ahhh", like a doctor asking you to say "ah", sung by a robot.

**Experiments to build intuition:**
- Change F1 in `VOWEL_FORMANTS["AA"]` to 400 and listen. Then change F2 to 2000. You'll hear the vowel move.
- Widen all the bandwidths to 400. It goes muffled and vague.
- Remove the resonators entirely (return the source) to hear the raw buzz.
- Change `open_quotient` to 0.4, then 0.8.

### Milestone 2: All ten monophthongs (done)
**Monophthongs** are vowels that hold one position: AA AE AH AO EH ER IH IY UH UW.
- Fill in `VOWEL_FORMANTS` from Hillenbrand et al. (1995), Table V, adult male averages. ARPAbet to IPA (the symbols the paper uses): AA=ɑ, AE=æ, AH=ʌ, AO=ɔ, EH=ɛ, ER=ɝ, IH=ɪ, IY=i, UH=ʊ, UW=u.
- Keep bandwidths around 60-90 (F1), 90-120 (F2), 150-200 (F3) to start.
- **Done when:** someone listening can tell most of them apart. AH/AA/AO and IH/EH are naturally the hardest pairs. Some vowels also sound off because real vowels drift slightly; that's milestone 3's job.

### Milestone 3: Moving formants (diphthongs and transitions) (done)
**This is the most important milestone.** Real speech is never still: formants are always gliding from one phoneme's targets to the next. Listeners identify consonants mostly from those glides.
1. Make `resonator()` accept per-sample `frequency` and `bandwidth` arrays (recompute `A`, `B`, `C` each sample).
2. Implement `build_tracks()`: for each segment, hold its targets in the middle and linearly interpolate across each boundary (start with ~30-50 ms transitions).
3. Add a synthesize-from-tracks function and finish `arpabet_to_sound()`.
4. **Diphthongs** are glides between two vowels: AY ≈ AA→IY, AW ≈ AA→UW, OY ≈ AO→IY, EY ≈ EH→IY, OW ≈ AH→UW. Give each a start and end target.
- **Done when:** a hand-written `[Segment("AA", 200), Segment("IY", 200)]` sounds like one smooth glide, and AY sounds like "eye".

### Milestone 4: Prosody (implemented; confirm by ear)
```
python -m vocal_synthesis.arpabet_to_sound --arpabet "AY | OW | Y UW ."
python -m vocal_synthesis.arpabet_to_sound --text "I owe you?"
```
Implement `assign_prosody()`. Without it every phoneme lasts the same time at one pitch, which sounds deeply unnatural.
- **Durations:** start with a table. Rough values: long vowels and diphthongs 150-200 ms, short vowels (IH, EH, AH, UH) 80-120 ms, most consonants 60-90 ms, stop closures 50-70 ms. Klatt's duration rules (in *From Text to Speech*, see References) adjust these by position: longer before a pause, shorter in long words.
- **Pauses:** "," about 150-250 ms, "." "!" "?" about 400-600 ms. `|` gets no segment.
- **Pitch:** start near 130 Hz and drift down to ~100 Hz over a sentence (declination). Raise the end of questions.
- **Done when:** "I owe you." built from vowels and glides sounds like a sentence, not a list.

### Milestone 5: Nasals, liquids and glides (M N NG L R W Y) (implemented; confirm by ear)
```
python -m vocal_synthesis.arpabet_to_sound --text "Will you marry me?"
python -m vocal_synthesis.arpabet_to_sound --text "We are all well."
python -m vocal_synthesis.arpabet_to_sound --arpabet "AA M AA . AA N AA . AA NG AA ."
```
These are voiced and vowel-like, so they reuse everything so far.
- **W, Y** are just fast vowel glides (W ≈ a quick UW, Y ≈ a quick IY).
- **L, R** have their own formant targets. R's defining feature is a very low F3 (about 1600 Hz).
- **M, N, NG** need something new: the nose adds an **antiresonance** (a dip in the spectrum, the opposite of a formant). Klatt's antiresonator is the resonator equation inverted. M, N and NG then sound alike on their own; they're told apart by the formant transitions into the neighboring vowel.

### Milestone 6: Fricatives (S SH Z ZH F TH V DH HH) (implemented; confirm by ear)
```
python -m vocal_synthesis.arpabet_to_sound --arpabet "AA S AA . AA SH AA ."
python -m vocal_synthesis.arpabet_to_sound --arpabet "AA Z AA . AA ZH AA ."
python -m vocal_synthesis.arpabet_to_sound --arpabet "AA F AA . AA TH AA . AA V AA . AA DH AA ."
python -m vocal_synthesis.arpabet_to_sound --arpabet "HH AA . HH IY . HH UW ."
python -m vocal_synthesis.arpabet_to_sound --text "Miss Shaw saw me."
python -m vocal_synthesis.arpabet_to_sound --text "The zoo has five thin vases."
python -m vocal_synthesis.arpabet_to_sound --text "He measures her fever?"
```
**As built.** A fricative is air forced through a narrow gap, so it adds a second sound source, **noise** (hiss), to the voice. The fricatives come in three kinds:

- **Unvoiced (S SH F TH):** voicing turns off and the hiss turns on (the `noise_amplitude` track, ramping over 20 ms). The hiss goes through two broad bumps added side by side (`parallel_bank`), whose frequencies and loudness come from `FRICATION` in `phoneme_targets.py`:
  - S: bumps at 5000 and 6800 Hz, about 10 dB below a vowel
  - SH: 2700 and 4200 Hz, about 7 dB below (SH is the loudest fricative in real speech too)
  - F and TH: two very wide bumps that spread a weak hiss over everything above about 2.5 kHz, about 22 dB below a vowel. Their hiss is nearly the same, as it is in real speech. What tells them apart is their formant targets (F2 lower for F, which is made with the lips), which the neighboring vowels glide toward.
- **Voiced (Z ZH V DH):** the unvoiced fricative's bumps, 6 dB quieter, plus voicing at 0.3 (a low buzz under the hiss, about as loud as a nasal). While the voice plays, the hiss dips by half each time the vocal folds close (`VOICED_NOISE_DIP`), so the buzz and the hiss pulse together and sound like one sound rather than two. V and DH come out mostly buzz with only a trace of hiss, as in real speech (the DH in "the" is barely a fricative). Their buzz is weaker still, 0.15: at 0.3, DH was nearly as loud as L, with nearly the same formants, and "that" sounded like "let". So their hiss is only 2 dB below F and TH's. Even so, "the" and "that" still sounded like "luh" and "lat", so a DH that starts a word (including after a pause) is said as D instead (`WORD_INITIAL_STOPS` in `prosody.py`), as real speakers often do. Inside a word ("other") it stays a fricative. They're also shorter than the unvoiced ones: 70 ms against 90.
- **HH:** no bumps. HH is just breathing out through a mouth that's already shaped for the next sound, so its noise (the `aspiration_amplitude` track) goes through the *vowel* formants, the same path as the voice. HH takes the next phoneme's formant targets (`borrowed_targets`), which makes it a whispered start of that vowel: "he" and "ha" begin with different-sounding HHs. With a pause next, it takes the previous phoneme's instead.

All fricatives except HH also have formant targets (approximately Klatt's), never heard during the hiss itself but pulling the neighboring vowels' formants toward them.

**To tune by ear:**
- each fricative's bumps and gains: `FRICATION` in `phoneme_targets.py`
- how loud the buzz in Z ZH V DH is: `CONSONANT_VOICING` in `parameters.py`
- how strongly their hiss pulses with the voice: `VOICED_NOISE_DIP` in `synthesizer.py`
- how loud HH is: `ASPIRATION_LEVEL` in `synthesizer.py` (currently about 16 dB below a vowel)
- how fast the hiss fades in and out: `NOISE_RAMP_MS` in `parameters.py`
- fricative durations (90 ms unvoiced, 70 ms voiced): `CLASS_DURATION_MS` in `prosody.py`

**Done when:** S/SH/Z/ZH are recognizable in context (e.g. "Miss Shaw saw me", "measures"), HH sounds like a breathy start to its vowel, and F/TH/V/DH are at least heard as soft fricatives. Don't sink much time into telling F from TH or V from DH: listeners often can't, even in real speech.

### Milestone 7: Stops and affricates (P T K B D G, CH JH) (implemented; confirm by ear)
```
python -m vocal_synthesis.arpabet_to_sound --arpabet "AA P AA . AA T AA . AA K AA ."
python -m vocal_synthesis.arpabet_to_sound --arpabet "AA B AA . AA D AA . AA G AA ."
python -m vocal_synthesis.arpabet_to_sound --arpabet "P AY . S P AY ."
python -m vocal_synthesis.arpabet_to_sound --arpabet "SH IY Z . CH IY Z ."
python -m vocal_synthesis.arpabet_to_sound --text "Peter picked a peck of pickled peppers."
python -m vocal_synthesis.arpabet_to_sound --text "Did Bob get the cheese and jam?"
```
**As built.** A stop isn't one steady sound but a short sequence of events, so a new step, `expand_stops` in `stops.py`, splits each stop into parts before the parameter tracks are built. After that, each part is treated like any other segment:

1. **Closure** (keeps the stop's name, e.g. `T`): the mouth is sealed. Silence for P T K. For B D G the vocal folds keep buzzing faintly (the "voice bar", voicing 0.1, about 22 dB below a vowel), which is what tells B from P during the closure.
2. **Burst** (`T:burst`, 5 ms): the seal opens and the trapped air pops out. The pop's spectrum depends on where the seal was (`BURSTS` in `phoneme_targets.py`):
   - lips (P B): weakest, low and spread out, and no louder than the aspiration right after it (any louder and it's heard as a separate click)
   - tongue tip (T D): strong and high, like a very short S
   - tongue back (K G): strong, gathered around 2-3 kHz

   The noise starts within 1 ms (`RELEASE_RAMP_MS`), where a fricative's fades in over 20 ms.
3. **Aspiration** (P T K only, 45 ms): breath noise before the voice starts, sent through the formants the same way as HH. It's the puff of air you feel on your hand saying "pie" but not "spy". P T K are aspirated before a vowel, L, R, W or Y, but not after S, and not before a pause or another consonant.

**Transitions:** each stop has formant targets (the locus) that it holds right up to the release; after the release, the formants glide into the vowel. For P T K most of that glide happens during the aspiration. The direction of the glide is the main cue for which stop it was: lips pull every formant down, the tongue tip pulls F2 toward about 1600 Hz, and the tongue back brings F2 and F3 together.

**Affricates:** CH is a closure followed by SH, and JH a closure (with voice bar) followed by ZH, each half and half. What makes CH not SH is the silence before it and how suddenly the hiss starts.

**Durations** are totals, which `expand_stops` splits up: P T K 100 ms (50 closure, 5 burst, 45 aspiration), B D G 75 ms, CH 100 ms, JH 80 ms.

**To tune by ear:**
- each burst's spectrum and loudness: `BURSTS` in `phoneme_targets.py`
- the formant loci (where the transitions start): `CONSONANT_FORMANTS` in `phoneme_targets.py`
- how long aspiration lasts: `ASPIRATION_MS` in `stops.py`; how loud: `STOP_ASPIRATION_LEVEL` in `parameters.py`
- the voice bar: `CONSONANT_VOICING` in `parameters.py`
- the split of an affricate: `AFFRICATE_FRICATION` in `stops.py`

**Known simplifications:**
- K and G have one locus, but real ones move with the vowel: further forward before IY ("key") than before UW ("coo").
- Word-final stops are always released, where real speech often leaves them unreleased ("stop" ends with the lips just closing).
- Without stress (milestone 8), every P T K before a vowel is fully aspirated, even in unstressed syllables, where it's normally weaker ("pepper": the second P barely is).

**Done when:** the six stops are recognizable between vowels ("AA _ AA"), "pie" and "spy" differ in the way you'd expect, and CH, JH, SH and ZH are distinct.

### Milestone 8: Wire it up and refine (wiring, stress and the web demo implemented; confirm by ear)
```
python -m vocal_synthesis                      # type a sentence, hear it; a blank line quits
python -m vocal_synthesis.arpabet_to_sound --text "Peter picked a peck of pickled peppers."
python -m vocal_synthesis.arpabet_to_sound --text "He will insult you. That was an insult."
python -m vocal_synthesis.arpabet_to_sound --arpabet "P EH1 P ER0 ."
```
**Wiring:** `python -m vocal_synthesis` now speaks what you type: text -> `text_to_arpabet` -> `arpabet_to_sound` -> `play`.

**Stress, as built.** In every word, one syllable is stressed: it's longer, higher pitched and louder than the rest ("PEP-per"). CMUdict marks each vowel with a stress digit: 1 primary, 2 secondary, 0 unstressed (`P EH1 P ER0`).
- **Text side:** `text_to_arpabet` now keeps the digits. Words CMUdict doesn't have come from the letter to ARPAbet HMM without any, so `stress.add_default_stress` stresses their first vowel, which is right for most English words of two syllables (but not "about" or "today"). Heteronyms that differ only in stress now come out differently: "insult" the verb is `IH0 N S AH1 L T`, the noun `IH1 N S AH2 L T`, picked by the POS tag.
- **Sound side**, in `prosody.py` (`parse_token` splits "AH0" into AH and 0, and each `Segment` keeps its `stress`):
  - **length:** unstressed vowels are held 0.7 times as long, secondary 0.85 (`STRESS_DURATION`)
  - **loudness:** unstressed vowels at 0.6 (about 4 dB quieter), secondary 0.85 (`STRESS_AMPLITUDE`, carried as each segment's `amplitude` and applied to voicing in `parameters.py`)
  - **pitch:** vowels with primary stress sit `ACCENT_HZ` (15 Hz) above the falling sentence line, so each word's stressed syllable stands out. The question rise at the end still wins.
  - **aspiration:** P T K before an unstressed vowel get a short puff (`UNSTRESSED_ASPIRATION_MS`, 15 ms, in `stops.py`) instead of 45 ms; "pepper"'s second P barely has one.
- Vowels with no digit (hand-typed `--arpabet "AA S AA"`) count as primary stress for length and loudness but get no pitch accent, so they sound exactly as they did before stress.

**To tune by ear:** `STRESS_DURATION`, `STRESS_AMPLITUDE` and `ACCENT_HZ` in `prosody.py`; `UNSTRESSED_ASPIRATION_MS` in `stops.py`. If speech sounds sing-song, lower `ACCENT_HZ`: every word gets an accent, including small words like "of" (CMUdict stresses `AH1 V`), where real speech would leave most of them flat.

**GUI:** a web demo for the portfolio. `api/speak.py` is a Vercel Python function around `vocal_synthesis.web.build_response`, which runs the whole pipeline and returns every stage (normalized words, tags and pronunciations, phoneme timings, the WAV and a spectrogram). `web/` is a React + Vite page that shows them. Run it locally with `python api/speak.py` and `npm run dev` in `web/`. After changing the synthesizer, regenerate `web/public/example.json`.

**Still to do:**
- Possible refinements: no accent on small function words (the, of, a...), and per-word stress for generated words from a model rather than the first-vowel rule.

---

## Part 4: Tools and techniques

- **Listen constantly.** Every change should be followed by listening. The command line demo exists for this.
- **Praat** (free, praat.org): the standard phonetics tool. Open a WAV and it shows a spectrogram with formant tracks drawn over it. Most valuable of all: **record yourself** saying the same vowel or word and compare it with the synthesized version side by side. This is how to fill in the gap of not having a reference.
- **Spectrograms in matplotlib:** `plt.specgram(samples, Fs=SAMPLE_RATE)`. Formants show as dark horizontal bands. Worth adding as a debug helper in milestone 3, once things start moving.
- **eSpeak NG** (formant-based like this module) as a point of comparison: what's achievable with the same technique.
- **Tests** check measurable properties: pulses repeating at F0, a resonator's peak at its frequency. They can't check whether something *sounds* right; only you can.

### Common pitfalls
- **Clicks/pops:** a parameter or the waveform changed abruptly. Interpolate or fade.
- **Distortion:** samples went outside [-1, 1]. Normalize.
- **Silence or explosions:** a resonator with a frequency above Nyquist (8 kHz) or a near-zero bandwidth becomes unstable. Keep bandwidths at 40 Hz or more.
- **Slowness:** the resonator loop is pure Python. Fine for now (a 1-second vowel takes a fraction of a second). `scipy.signal.lfilter` does the same thing in C if you need it, but only works directly for *constant* coefficients, so the time-varying version in milestone 3 will stay a loop (or move to numba).
- **Unintelligible consonants with good-sounding vowels:** almost always a transitions problem (milestone 3), not a target problem.

---

## References

- **Dennis H. Klatt, "Software for a cascade/parallel formant synthesizer"**, *Journal of the Acoustical Society of America* 67(3), 1980. The blueprint for this module: the resonator equations, cascade/parallel structure, and a table of parameter values for every English phoneme. Freely available online as a PDF.
- **Hillenbrand, Getty, Clark & Wheeler, "Acoustic characteristics of American English vowels"**, *JASA* 97(5), 1995. Measured formant frequencies for every American English vowel; the source of `VOWEL_FORMANTS`.
- **Peterson & Barney, "Control methods used in a study of the vowels"**, *JASA* 24, 1952. The original vowel formant study; Hillenbrand is its modern replication.
- **Allen, Hunnicutt & Klatt, *From Text to Speech: The MITalk System***, 1987. A complete text-to-speech system with the same pipeline as this project; its duration rules are the reference for milestone 4.
- **Rosenberg, "Effect of glottal pulse shape on the quality of natural vowels"**, *JASA* 49, 1971. The glottal pulse used in `glottal_source()`.
- **Peter Ladefoged, *Elements of Acoustic Phonetics*** (2nd ed., 1996). The most approachable introduction to everything in Part 1. If you read one thing, read this.
- **Gunnar Fant, *Acoustic Theory of Speech Production***, 1960. Where the source-filter model comes from. Dense; for later.
- **Jurafsky & Martin, *Speech and Language Processing***, the text-to-speech chapter, for how this pipeline fits into TTS more broadly.
