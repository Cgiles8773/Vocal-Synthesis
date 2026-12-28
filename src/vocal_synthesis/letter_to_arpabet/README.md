# Letter to ARPAbet
## About
Code was written by [Collin Giles](https://github.com/Cgiles8773), with assistance, boilerplate, and some implementation via Claude Code.

The architecture of this model was planned with Claude/Claude Code: Chronologically, this was the third HMM I defined (General purpose model first, POS tagger second) but I asked for help designing the specifics of this one - the state set (silent and compound states), `ALLOWED_MAPPINGS` and its alignment conventions, the two-phase EM alignment → supervised training approach, and the stubbed-out pipeline with pseudocode that I then filled in.

Implemented entirely via Claude Code:
- `split_entries()`, the train/test split
- The letter window observations: `letter_windows()`, `unknown_token()`, `window_to_token()`, the window-based `build_observations()`, and the window changes to `to_labeled_sequences()`, `train_letter_to_arpabet()` and `predict_phonemes()`
- Phoneme error rate: `edit_table()`, `edit_distance()` and `phoneme_error_rate()`
- The error breakdown: `edit_ops()`, `error_breakdown()`, `print_breakdown()`, and their helpers (`VOWELS`, `LENGTH_BUCKETS`, `phoneme_class()`, `length_bucket()`)
- The `__main__` block
- The next-steps note at the top of `letter_to_arpabet_training.py`
- This README (for the most part.)
## References
[The CMU Pronouncing Dictionary](http://www.speech.cs.cmu.edu/cgi-bin/cmudict) (CMUdict), used for both training and testing

[Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/) by Daniel Jurafsky & James H. Martin

The HMM appendix referenced in [hidden_markov_models](../hidden_markov_models/README.md) covers the model itself; this module reuses that `HiddenMarkovModel` unchanged.

I didn't use these next two, but Claude wanted to include them, which I thought was interesting (How does an LLM trace where it learned something?):
*Issues in Building General Letter to Sound Rules* by Alan W. Black, Kevin Lenzo & Vincent Pagel (1998), the letter-window idea behind Festival's letter-to-sound rules

*Joint-Sequence Models for Grapheme-to-Phoneme Conversion* by Maximilian Bisani & Hermann Ney (2008), a stronger statistical approach and a good benchmark to compare against

## What is letter to ARPAbet?
Letter to ARPAbet converts a word's spelling into its pronunciation, written in ARPAbet phonemes with stress markers removed. The general task is usually called letter to sound, or grapheme-to-phoneme (G2P); this module is named for the specific output it produces:
```
word:      knight
phonemes:  [N, AY, T]
```

## Why does text to speech need one?
CMUdict covers about 123,000 words, but real input will always contain words it doesn't have — names, brands, typos, new slang. Those words still have to be pronounced, so when the dictionary lookup comes up empty, the letter to ARPAbet model generates a pronunciation from the spelling instead.

The synthesizer needs to know which syllable is stressed (it's held longer, louder and higher), but the model predicts phonemes without stress markers. So the pipeline adds them with a rule, `add_default_stress()` in [`stress.py`](../stress.py): the first vowel is stressed and the rest aren't, which is right for most two-syllable English words (*PEPper*, *TAble*) but wrong for words like *aBOUT*.

## How it works
Pronunciation is framed as a [Hidden Markov Model](../hidden_markov_models/README.md) problem:

- **Hidden states** $Q$ are phonemes (`build_states()`), since the pronunciation is what we want to infer
- **Observations** $O$ are letters (more precisely, letter windows — see below), since the spelling is what we can actually see

Each letter emits exactly one state, so for a word of $n$ letters Viterbi finds the most probable state sequence:
$$
\hat{q}_{1:n} = \underset{q_1 \dots q_n}{\arg\max} \prod_{i=1}^{n} P(o_i \mid q_i)\,P(q_i \mid q_{i-1})
$$
and that state sequence is turned back into phonemes.

### States
Letters and phonemes don't line up one to one, so $Q$ contains more than just the 39 ARPAbet phonemes (59 states in total):

- **`_` (`EPSILON`)** — a silent letter, like the *k* in *knight* or the second *t* in *butter*
- **Compound states** like `K_S` — a single letter that makes two sounds, like the *x* in *box*

`ALLOWED_MAPPINGS` lists which states each letter may take. It only limits the alignment search (below); the actual probabilities are learned. It also fixes a few conventions so that equivalent alignments don't compete with each other — digraphs put the phoneme on the first letter (*th* → `TH _`), double letters do the same (*butter* → `B AH T _ ER _`), and *-le*/*-m* endings put the extra vowel on the consonant (*able* → `EY B AH_L _`).

`states_to_phonemes()` undoes all of this on output: silent states are dropped and compound states are split, so `[B, AA, K_S]` becomes `[B, AA, K, S]`.

### Training data and alignment
`HiddenMarkovModel.train_supervised()` needs every letter paired with its state, but CMUdict only gives a word and its phonemes — *knight* has 6 letters and 3 phonemes, and nothing says which letter made which sound. So training happens in two phases:

1. **Alignment** (`train_alignments()`), a hard EM loop:
    - Start with every letter's allowed states equally likely (`uniform_probs()`)
    - **E-step:** find the best alignment for every word with the current probabilities (`align_word()`, a dynamic programming search much like Viterbi)
    - **M-step:** count how often each letter took each state, and renormalize (`estimate_probs()`)
    - Repeat until no alignment changes (about 5 iterations on the full dictionary)

    Words with no valid alignment under `ALLOWED_MAPPINGS` (about 0.4% — mostly acronyms like *tb* → `T IY B IY`) are left out of training.
2. **HMM training:** the alignments become `(observation, state)` sequences (`to_labeled_sequences()`) and are passed to `train_supervised()`, exactly like the POS tagger.

Only the first pronunciation of each word is used for training, and words containing characters outside `ALLOWED_MAPPINGS` (digits, hyphens, periods) are dropped by `load_entries()`.

### Letter windows
Observing single letters has a big weakness: a letter's sound often depends on the letters *after* it, which a first-order HMM never sees. The *k* in *knight* is only silent because an *n* follows it.

So each letter is observed together with its neighbors, with `#` padding the word boundaries:
```
knight -> #kn, kni, nig, igh, ght, ht#
```
Alignment still happens on single letters; only the tokens the HMM observes change. There's still one token per letter, so they line up with the states the same way. This took word accuracy from 12% to 35%.

### Unknown windows
Unlike a fixed alphabet, the set of windows is learned from the training data, and real input will contain windows that never appeared. To handle this:

1. `build_observations()` keeps every window seen at least `MIN_WINDOW_FREQ` (2) times in training, plus one unknown class per letter (`<UNK:a>`, `<UNK:b>`, ...) and a plain `<UNK>`
2. `window_to_token()` returns a window as-is if it's known, otherwise its center letter's unknown class — or `<UNK>` if the center character isn't a letter at all

Rare windows are folded into their unknown class during training too, so each `<UNK:x>` learns real emission probabilities — an unseen window centered on *k* still tells the model "this is a k". The plain `<UNK>` never appears in training, but smoothing gives it a small probability so decoding doesn't crash on a digit or hyphen.

### Smoothing
$B$ uses add-$k$ smoothing with `K = 0.001` (see the [HMM README](../hidden_markov_models/README.md#supervised-training)). $k$ needs to be much smaller here than in the POS tagger: with about 8,000 observations, each state's row of $B$ gets $kM$ extra counts, and a large $k$ would flatten the emission probabilities of rare states like `K_SH` or `Y_ER` toward uniform.

## Evaluation
`split_entries()` holds out 10% of the dictionary (with a fixed seed, so the split is reproducible) before alignment, so test words don't influence any part of training. A predicted pronunciation counts as correct if it matches **any** of the word's CMUdict pronunciations.

Two metrics are reported:

- **Word accuracy** — the fraction of words pronounced exactly right
- **Phoneme error rate** (PER) — total edits (substitutions, insertions, deletions) divided by total reference phonemes, which gives partial credit when only one sound is wrong. For words with several pronunciations, the closest one is used.

Current results on the full dictionary:

| Observations | Word accuracy | Phoneme error rate |
|---|---|---|
| Single letters | 12.2% | 31.8% |
| 3-letter windows | 34.7% | 17.3% |

`error_breakdown()` goes further, aligning each prediction against its reference (`edit_ops()`) to report which phonemes get confused, error rates for vowels vs consonants, per-phoneme error rates, and accuracy by word length. The main takeaways so far:

- **Vowels are 77% of errors** (34% vowel error rate vs 6% for consonants), spread across many vowel pairs (`AH`↔`AE`, `AA`→`AH`, `IY`→`IH`, ...). Part of this is a ceiling for any spelling-only model: unstressed vowels reduce to schwa (`AH`), and spelling doesn't mark stress.
- **Long words aren't harder per sound** — PER is flat at about 17% across word lengths; word accuracy only drops because longer words have more chances to miss.

### Running it
From the project root:
```
python -m vocal_synthesis.letter_to_arpabet.letter_to_arpabet_training
```
This trains on the full dictionary and prints the breakdown, which takes a few minutes. It must be run with `-m`, since the file uses relative imports.

## Functions
### `LetterToArpabet`
```python
from vocal_synthesis.letter_to_arpabet import LetterToArpabet

lta = LetterToArpabet()  # loads the trained model from data/letter_to_arpabet_model.npz
lta.get_phonemes("zorblax")  # ['Z', 'AO', 'R', 'B', 'L', 'AE', 'K', 'S']
```
What the rest of the pipeline uses. It loads the saved model if there is one; otherwise it trains on all of CMUdict and saves the result, which takes a few minutes. Pass `retrain=True` (or delete the file) after changing anything in `letter_to_arpabet_training.py`, since a saved model won't pick up the change. Unlike the evaluation below, the saved model is trained on the whole dictionary, with nothing held out.

### `train_letter_to_arpabet(entries, k=K, max_iters=10, floor=0.01)`
Runs alignment, builds the window vocabulary, and returns a trained `HiddenMarkovModel`. `floor` is the pseudo-count added to every letter/state pair during alignment, so a state that loses every word in one iteration can still come back in the next.
```python
from nltk.corpus import cmudict
from vocal_synthesis.letter_to_arpabet.letter_to_arpabet_training import (
    load_entries, split_entries, train_letter_to_arpabet, predict_phonemes,
)

cmu = cmudict.dict()
train_entries, test_entries = split_entries(load_entries(cmu))
hmm = train_letter_to_arpabet(train_entries)
known_windows = set(hmm.observations)

predict_phonemes(hmm, "knight", known_windows)  # ['N', 'AY', 'T']
```
Training takes a few minutes, so train once and reuse the model.

### `predict_phonemes(hmm, word, known_windows)`
Pronounces one word: splits it into windows, maps each to a token, decodes, and converts the states to phonemes. Returns `[]` for an empty word. `known_windows` should be a `set` (e.g. `set(hmm.observations)`) for fast lookups.

Since the observation list is learned from training data, a saved model needs `hmm.observations` stored alongside its matrices to rebuild `known_windows` later.

### `train_alignments(entries, max_iters=10, floor=0.01)`
Runs the hard EM alignment loop and returns `(alignments, failures)`: a list of `(word, states)` pairs, and the `(word, phonemes)` entries that couldn't be aligned.

### `split_entries(entries, test_fraction=0.1, seed=0)`
Shuffles a copy of `entries` and returns `(train_entries, test_entries)`. The caller's list is left untouched.

### `letter_windows(word)` / `window_to_token(window, known_windows)`
`letter_windows` turns a word into one 3-letter window per letter; `window_to_token` maps a window to a known window or its unknown class.

### `evaluate(hmm, test_entries, cmu)` / `phoneme_error_rate(hmm, test_entries, cmu)`
Return word accuracy and phoneme error rate as floats.

### `error_breakdown(hmm, test_entries, cmu)` / `print_breakdown(results)`
`error_breakdown` computes everything above in a single pass over the test set and returns it as a dict; `print_breakdown` formats it as a report.

## Next steps
Roughly in order (also noted at the top of `letter_to_arpabet_training.py`):

1. **Wider windows with backoff** — try a 5-letter window, fall back to 3 letters, then `<UNK:x>`. Aims at vowels decided by letters two away (*hope* → `HH AA P` misses the silent *e*) and vowel teams (*ea*, *oa*, *ough*).
2. **Tune `K` and `MIN_WINDOW_FREQ`** on a validation split carved out of the training data, not the test set. Alignment doesn't depend on either, so it only needs to run once for the whole sweep.
3. **Second-order HMM** — states become (previous, current) phoneme pairs. Aims at errors like plural *s* → `Z`, where voicing depends on the sound before it.
4. **Clean up `ER`/`R`** — both *e* and *r* may align to `ER`, and CMUdict itself varies (`AY ER` vs `AY R`), so some of these errors are near-equivalent pronunciations.
5. **Beyond an HMM** — a linear-chain CRF can use overlapping features (the letter, 3- and 5-letter windows, suffixes like *-tion*) without a backoff scheme, with the same Viterbi decoding.
