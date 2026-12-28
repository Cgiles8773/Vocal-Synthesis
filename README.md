# Vocal Synthesis

A text-to-speech engine built from first principles. Type a sentence and it works out how to say it, then computes the sound from a model of the human voice: no recordings and no neural networks, just two hidden Markov models, a pronouncing dictionary and a formant synthesizer in the style of 1980s systems like DECtalk.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshot-dark.png">
  <img alt="The Vocal Synthesis demo: a sentence in a text box above its waveform and a heatmap spectrogram, with each phoneme labelled underneath" src="docs/screenshot-light.png">
</picture>

**[Try it online](https://collin-giles-portfolio.vercel.app/)** (linked from my portfolio), or **[download it for Windows](https://github.com/Cgiles8773/Vocal-Synthesis/releases/latest)**.

## Try it

**In the browser:** the web demo is linked from [my portfolio](https://collin-giles-portfolio.vercel.app/). Type a sentence, hear it, and see every step from text to sound.

**On Windows:** download `Vocal Synthesis.exe` from the [latest release](https://github.com/Cgiles8773/Vocal-Synthesis/releases/latest) and run it. Nothing else to install, and everything runs on your computer. The app isn't code-signed, so Windows may warn that it's from an unknown publisher: choose **More info**, then **Run anyway**.

**From source** (Python 3.12+ and Node.js 20+):

```
python -m pip install -e ".[desktop]"
cd web && npm ci && npm run build && cd ..
python -m vocal_synthesis.desktop     # the app, in its own window
python -m vocal_synthesis             # or type sentences in the terminal
```

## How it works

```mermaid
flowchart LR
    A[Text] --> B[Normalize]
    B --> C[Tag parts of speech<br/>HMM #1]
    C --> D{In CMUdict?}
    D -- yes --> E[Dictionary<br/>tag picks heteronyms]
    D -- no --> F[Letter to ARPAbet<br/>HMM #2]
    E --> G[Prosody<br/>timing, pitch, stress]
    F --> G
    G --> H[Formant synthesizer]
    H --> I[Sound]
```

Here's one sentence on its way through:

| Stage | Result |
|---|---|
| Text | The Zorblax will refuse the refuse on May 4th. |
| Normalized | the zorblax will refuse the refuse on may **fourth** . |
| Tagged | the/DT zorblax/NN will/MD **refuse/VB** the/DT **refuse/NN** on/IN may/NNP fourth/JJ |
| Pronounced | `DH AH0` · `Z AO1 R B L AE0 K S` · `W IH1 L` · `R AH0 F Y UW1 Z` · `DH AH0` · `R EH1 F Y UW2 Z` · ... |
| Synthesized | 3.8 seconds of audio, computed sample by sample |

"Refuse" is said two ways (re-FUSE the verb, REF-use the noun), and the part-of-speech tag picks the right one. "Zorblax" isn't in any dictionary, so its pronunciation is predicted from its spelling.

| Stage | What it does | Code |
|---|---|---|
| **Normalization** | Turns numbers, dates, money, abbreviations and contractions into words ("Dr." → doctor, "$5" → five dollars, "4th" → fourth) | [`text_normalization.py`](src/vocal_synthesis/text_normalization.py) |
| **Part-of-speech tagging** | Labels each word's role with a hidden Markov model trained on the Penn Treebank, so heteronyms like *record*, *present* and *refuse* get the right reading | [`pos_tagger/`](src/vocal_synthesis/pos_tagger/README.md) |
| **Pronunciation** | Looks each word up in the CMU Pronouncing Dictionary, using the tag for heteronyms ([`cmudict_lookup.py`](src/vocal_synthesis/cmudict_lookup.py)) | [`pipeline.py`](src/vocal_synthesis/pipeline.py) |
| **Letter to ARPAbet** | Predicts the pronunciation of words the dictionary doesn't have from their spelling, with a second hidden Markov model; a rule adds stress ([`stress.py`](src/vocal_synthesis/stress.py)) | [`letter_to_arpabet/`](src/vocal_synthesis/letter_to_arpabet/README.md) |
| **Prosody and synthesis** | Decides each sound's length, pitch and loudness, then computes the audio: a model of the vocal folds shaped by filters standing in for the throat and mouth | [`arpabet_to_sound/`](src/vocal_synthesis/arpabet_to_sound/README.md) |

Both hidden Markov models share one implementation, written from scratch with NumPy: Viterbi decoding and supervised training, explained in [`hidden_markov_models/`](src/vocal_synthesis/hidden_markov_models/README.md).

## Results

Measured on data held out from training:

| Model | Test set | Result |
|---|---|---|
| Part-of-speech tagger | 10% of NLTK's Penn Treebank sample (9,590 words) | **94.4%** of words tagged correctly; 82.0% of words it never saw in training |
| Heteronym pronunciation | The heteronyms in that test set (36 words) | **94.4%** pronounced correctly |
| Letter to ARPAbet | 10% of CMUdict (about 12,000 words) | **34.7%** of words exactly right; 17.3% phoneme error rate |

Each module's README breaks these down further: which tags get confused, why vowels cause most pronunciation errors, and what to try next.

The voice itself is robotic but intelligible, as formant synthesis is. Consonants are the hardest part: listeners recognize most of them from how the formants glide into the next vowel, so getting those transitions right mattered more than any single sound.

## Challenges

- **Text normalization:** abbreviations, contractions, digits, dates and money all need to become words before anything can be pronounced.
- **Heteronyms:** words spelled the same but said differently (*record*, *present*, *lead*) can't be told apart from spelling alone, which is why the pipeline needs a part-of-speech tagger.
- **Words outside CMUdict:** names, brands and new words still have to be pronounced, which needed a second model.
- **Alignment:** letters and phonemes don't line up one to one (*knight* has 6 letters and 3 sounds), so training the letter-to-sound model first needs an alignment step.
- **Letter-to-sound accuracy:** the first version got only 12% of words right, since a single letter often depends on its neighbors (the *k* in *knight* is silent because of the *n*). Observing each letter in a 3-letter window nearly tripled that, to 35%.

More in [Plan.md](Plan.md), my running notes.

## Project layout

```
src/vocal_synthesis/
├── text_normalization.py    text -> words
├── pos_tagger/              HMM part-of-speech tagger
├── cmudict_lookup.py        heteronym readings by tag
├── letter_to_arpabet/       HMM letter-to-sound model
├── hidden_markov_models/    the shared HMM
├── stress.py                default stress for generated words
├── pipeline.py              text -> ARPAbet
├── arpabet_to_sound/        ARPAbet -> audio (the synthesizer)
├── web.py, server.py        the demo's backend
└── desktop.py               the Windows app
api/speak.py                 the demo's Vercel function
web/                         the demo's page (React + Vite)
scripts/build_exe.py         builds the Windows .exe
tests/                       pytest suite
```

## Development

```
python -m pip install -e ".[dev,desktop]"
python -m pytest                                   # the test suite
python -m vocal_synthesis.arpabet_to_sound --text "Hello there."    # hear one sentence, write a WAV
```

The trained models are committed (`src/vocal_synthesis/*/data/*.npz`), so nothing needs training to run. To see each model's evaluation on held-out data:

```
python -m vocal_synthesis.pos_tagger.pos_tagger_training
python -m vocal_synthesis.letter_to_arpabet.letter_to_arpabet_training    # takes a few minutes
```

After changing a model's training code, delete its `.npz` file: the next run trains a fresh model and saves it. The web demo and the desktop app are covered in [`web/README.md`](web/README.md).

## References

- Daniel Jurafsky & James H. Martin, [*Speech and Language Processing*](https://web.stanford.edu/~jurafsky/slp3/): hidden Markov models, part-of-speech tagging and text-to-speech
- Dennis H. Klatt, "Software for a cascade/parallel formant synthesizer," *JASA* 67(3), 1980: the synthesizer's design
- Hillenbrand, Getty, Clark & Wheeler, "Acoustic characteristics of American English vowels," *JASA* 97(5), 1995: the vowel formants
- Allen, Hunnicutt & Klatt, *From Text to Speech: The MITalk System*, 1987: the overall pipeline

## Data

- [The CMU Pronouncing Dictionary](http://www.speech.cs.cmu.edu/cgi-bin/cmudict), via NLTK. A copy is included in [`nltk_data/`](nltk_data/) with its license.
- NLTK's sample of the [Penn Treebank](https://catalog.ldc.upenn.edu/LDC99T42), for training the tagger
- Google's [WikipediaHomographData](https://github.com/google-research-datasets/WikipediaHomographData), for mapping heteronym readings to parts of speech

## License

[MIT](LICENSE), except the bundled copy of CMUdict in `nltk_data/`, which keeps its own license (included with it).

## About

Built by [Collin Giles](https://collin-giles-portfolio.vercel.app/), with assistance from [Claude Code](https://claude.com/claude-code). Each module's README describes who wrote what.
