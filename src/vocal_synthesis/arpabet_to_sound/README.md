# ARPAbet to Sound
## About
The code in this module was written via Claude Code, directed by [Collin Giles](https://github.com/Cgiles8773), who also tuned the result by ear. How sound is formed (the signal processing) wasn't the part of the project I wanted to write by hand; understanding the process from text to sound was. [PLAN.md](PLAN.md) is the explanation of every concept and milestone that came out of that.

## References
Dennis H. Klatt, "Software for a cascade/parallel formant synthesizer," *Journal of the Acoustical Society of America* 67(3), 1980: the blueprint for this module, from the resonator equations to the parameter values for every English phoneme

Hillenbrand, Getty, Clark & Wheeler, "Acoustic characteristics of American English vowels," *JASA* 97(5), 1995: the measured vowel formants

Allen, Hunnicutt & Klatt, *From Text to Speech: The MITalk System*, 1987: the duration rules

Peter Ladefoged, *Elements of Acoustic Phonetics*: the most approachable introduction to all of it

The full list is at the end of [PLAN.md](PLAN.md#references).

## What is it?
The last stage of the pipeline: it turns a list of ARPAbet phonemes into audio.
```
[DH, AH0, |, K, AE1, T, .]   ->   16,000 numbers per second of sound   ->   speakers
```
It's a **formant synthesizer**, the same family as DECtalk (Stephen Hawking's voice). Nothing is recorded: every sound is computed from a small model of how the human voice works. The result is robotic, but intelligible.

## How it works
### The source-filter model
Speech is made in two independent steps:

1. **A source makes a raw sound.** For vowels and other voiced sounds, the vocal folds snap open and shut over and over, making a buzz. For sounds like S and F, air rushing through a narrow gap makes a hiss.
2. **The throat and mouth filter it.** They act like a tube that makes some frequencies louder and others quieter. Those peaks are the **formants**, and moving the tongue and lips moves them. Two of them are almost enough to tell every vowel apart: F1 rises the more open the mouth is, and F2 rises the further forward the tongue is.

The synthesizer copies that: a model of the vocal folds' airflow (`glottal_source()`) and a noise generator are the sources, and a chain of resonators (`resonator()`, digital filters that ring at one frequency, like a struck bell) are the formants.

### The stages
```
ARPAbet ──> prosody ──> stops ──> parameters ──> synthesizer ──> audio
            (when)      (split)    (what)          (how)          (out)
```

| File | What it does |
|---|---|
| `prosody.py` | How long each phoneme lasts, the pitch over time, and how loud each vowel is. Stressed syllables are longer, louder and higher; the pitch falls over a sentence and rises at the end of a question; punctuation becomes silence |
| `stops.py` | Splits each stop (P T K B D G) into the events it's made of: the closure (silence), the burst (a pop as the lips or tongue release) and, for P T K, the puff of breath after it |
| `phoneme_targets.py` | Where the formants aim for each phoneme, and the shape of each hiss and burst |
| `parameters.py` | Turns those targets into smooth sample-by-sample controls, gliding between neighbors. Those glides matter most: listeners recognize consonants mostly from how the formants move into the next vowel |
| `synthesizer.py` | Runs the sources through the filters: the voice through the formant chain (with an extra dip for nasals), and the hiss through a separate bank of filters |
| `audio.py` | Writes WAV files and plays sound |

Splitting *when* (prosody, all about language) from *what* (parameters, all about acoustics) means each can be worked on, and debugged, on its own.

## Running it
From the project root:
```
python -m vocal_synthesis.arpabet_to_sound --text "Peter picked a peck of pickled peppers."
python -m vocal_synthesis.arpabet_to_sound --arpabet "HH AH0 L OW1 ."
python -m vocal_synthesis.arpabet_to_sound                # a sustained "ah"
```
Each writes a WAV file and plays it (`--no-play` to skip playback).

From code:
```python
from vocal_synthesis.arpabet_to_sound.arpabet_to_sound import arpabet_to_sound
from vocal_synthesis.arpabet_to_sound.audio import play

samples = arpabet_to_sound(["HH", "AH0", "L", "OW1", "."])  # a NumPy array of floats, 16,000 per second
play(samples)
```

## Tuning
Whether something *sounds* right can't be tested, only heard, so every constant that shapes the sound is named and documented where it's defined, and [PLAN.md](PLAN.md) lists which ones to adjust for each kind of sound. A few fixes that came from listening:

- R sounded like L until its transitions were slowed down (R's low third formant has to spread into the neighboring vowels)
- P's burst was heard as a click until it was turned down to match the breath after it
- "the" and "that" sounded like "luh" and "lat" until DH at the start of a word was said as a quick D, the way speakers often say it

## Known limitations
- K and G have one fixed starting position, where real ones move with the next vowel ("key" vs "coo")
- Word-final stops are always released
- Every word gets a pitch accent, including small words like "of" and "the", which can sound sing-song
- One voice: an adult male pitch range, with no control over speaking rate or emotion
