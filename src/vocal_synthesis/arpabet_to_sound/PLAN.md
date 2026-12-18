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
| `prosody.py` | How long each phoneme lasts; the pitch over time | `["HH", "AY", ",", ...]` | `list[Segment]` (phoneme, duration_ms, pitch targets) | Done (duration table, pre-pause lengthening, declination) |
| `phoneme_targets.py` | The formant targets for each phoneme | | lookup tables | Vowels, diphthongs, nasals, liquids, glides, fricatives |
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
- **Voiced (Z ZH V DH):** the unvoiced fricative's bumps, 6 dB quieter, plus voicing at 0.3 (a low buzz under the hiss, about as loud as a nasal). While the voice plays, the hiss dips by half each time the vocal folds close (`VOICED_NOISE_DIP`), so the buzz and the hiss pulse together and sound like one sound rather than two. V and DH come out mostly buzz with only a trace of hiss, as in real speech (the DH in "the" is barely a fricative). They're also shorter than the unvoiced ones: 70 ms against 90.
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

### Milestone 7: Stops and affricates (P T K B D G, CH JH)
The hardest class. A stop is a short sequence:
1. **Closure:** silence (or near-silent voicing for B D G), 50-70 ms
2. **Burst:** a few ms of noise when the lips/tongue release
3. **Aspiration** (P T K before a stressed vowel): noise through the following vowel's formants
4. **Transitions** into the next vowel. Lips (P, B) pull formants down; the tongue tip (T, D) pulls F2 toward ~1800 Hz; the tongue back (K, G) brings F2 and F3 together.

**Affricates** are a stop followed by a fricative: CH ≈ T + SH, JH ≈ D + ZH.

### Milestone 8: Wire it up and refine
- Call `arpabet_to_sound()` and `play()` from `vocal_synthesis.__main__.main()`.
- Stress: carry the 0/1/2 markers through `text_to_arpabet` and use them to lengthen, raise the pitch of, and amplify stressed vowels (see the TODO on `strip_stress`).
- Then the GUI. It just calls `text_to_arpabet` and `arpabet_to_sound`.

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
