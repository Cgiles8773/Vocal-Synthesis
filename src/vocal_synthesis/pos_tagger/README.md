# Part of Speech Tagger
## About
All code was written by [Collin Giles](https://github.com/Cgiles8773), with assistance and boilerplate via Claude Code.
## References
[Penn Treebank Part of Speech Tags](https://www.ling.upenn.edu/courses/Fall_2003/ling001/penn_treebank_pos.html)

[Wikipedia Homograph Data](https://github.com/google-research-datasets/WikipediaHomographData)

[Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/) by Daniel Jurafsky & James H. Martin

The chapter *Sequence Labeling for Parts of Speech and Named Entities* covers HMM part of speech tagging directly, and pairs well with the HMM appendix referenced in [hidden_markov_models](../hidden_markov_models/README.md).

## What is a POS tagger?
A part of speech tagger labels words in a text with their grammatical category based on definition and context. This project uses the Penn Treebank part of speech tagset, so an example would be:
```
words: [I,   want, to, record, a,  record]
tags:  [PRP, VBP,  TO, VB,     DT, NN    ]
```
(PRP = personal pronoun, VBP = verb, non-3rd person singular present, TO = "to", VB = verb, base form, DT = determiner, NN = noun, singular)

## Why does text to speech need one?
Some words are spelled the same but pronounced differently depending on how they're used (heteronyms). In the example above, the verb *record* is pronounced re-CORD and the noun *record* is pronounced REC-ord. Text alone can't tell them apart, but the part of speech can — so the tagger runs before [letter to ARPAbet](../letter_to_arpabet/README.md) conversion, and its tags are used to pick the right pronunciation out of CMUdict.

## How it works
Tagging is framed as a [Hidden Markov Model](../hidden_markov_models/README.md) problem:

- **Hidden states** $Q$ are the Penn Treebank POS tags (`POS_TAGS` in `pos_tagger_training.py`), since the tag is what we want to infer
- **Observations** $O$ are the (lowercased) words of the sentence, since the words are what we can actually see

So the transition matrix $A$ captures how likely one tag is to follow another (a determiner is very likely followed by a noun or adjective), and the emission matrix $B$ captures how likely a tag is to produce a given word (a VB produces *record* fairly often, a DT never does). Viterbi's algorithm then finds the most probable tag sequence for a sentence of $n$ words:
$$
\hat{t}_{1:n} = \underset{t_1 \dots t_n}{\arg\max} \prod_{i=1}^{n} P(w_i \mid t_i)\,P(t_i \mid t_{i-1})
$$

### Training data
The model is trained with `HiddenMarkovModel.train_supervised()` on NLTK's sample of the Penn Treebank (`nltk.corpus.treebank.tagged_sents()`), where every word is already labelled with its tag.

Tags that aren't in `POS_TAGS` — punctuation, `-NONE-` (Treebank's placeholder for empty elements), `$`, `#`, etc. — are skipped during training, along with any transitions into or out of them.

### Unknown words
The emission matrix $B$ can only hold words in its vocabulary, but real input will contain words the training data never saw. To handle this:

1. `build_vocabulary()` keeps only words that appear at least `MIN_WORD_FREQ` (2) times in the training data, plus a set of **unknown-word classes**
2. `word_to_token()` maps every word to its lowercased form if it's in the vocabulary, and otherwise to a class picked from its spelling by `unknown_class()`, checked in this order:
    - `<UNK-NUM>`: contains a digit
    - `<UNK-CAP>`: capitalized, and not the first word of the sentence (which is capitalized anyway)
    - `<UNK-ing>`, `<UNK-ed>`, `<UNK-ly>`, `<UNK-tion>`, ... `<UNK-s>`: ends in a common suffix (`UNKNOWN_SUFFIXES`, longest first)
    - `<UNK-HYPHEN>`: contains a hyphen
    - `<UNK>`: anything else

Since rare training words are folded into these classes too, the model learns real emission probabilities for each: an unseen *-ing* word is probably a VBG, an unseen capitalized word probably a proper noun, and an unseen word of any kind is much more likely to be a noun than a determiner, because the set of determiners is small and they're all common.

### Smoothing
$B$ uses add-$k$ smoothing with `K = 0.1` (see the [HMM README](../hidden_markov_models/README.md#supervised-training)), so a word that never appeared with a tag in training still has a small, nonzero chance of being that tag.

## Evaluation
`split_sentences()` holds out 10% of the Treebank sentences (with a fixed seed, so the split is reproducible) before the vocabulary is built, so words that only appear in the test set really are unknown to the model. Current results:

| Measure | Result |
|---|---|
| Token accuracy (the standard metric) | 94.36% of 9,590 words |
| Accuracy on words outside the vocabulary | 81.95% of 942 words |
| Sentences tagged entirely correctly | 29.34% |
| Heteronyms given the right pronunciation | 94.44% of 36 (83.33% with the exact tag) |

The heteronym score is the one that matters for speech: tagging *record* as NNS instead of NN is a tag error, but still picks the noun's pronunciation. The test set only has 36 heteronyms whose reading depends on the tag, so that figure is rough.

`error_breakdown()` reports which tags get confused and how each unknown-word class does. The most common confusions are between nouns, proper nouns and adjectives (NN ↔ NNP, NN ↔ JJ), and between past tense and past participle (VBD ↔ VBN), which share a spelling for most verbs. Plain `<UNK>` words are the weakest class, at about 74%.

### Running it
From the project root:
```
python -m vocal_synthesis.pos_tagger.pos_tagger_training
```
This trains on 90% of the Treebank sample and prints the breakdown for the rest.

## Functions
### `PosTagger`
```python
from vocal_synthesis.pos_tagger import PosTagger

tagger = PosTagger()  # loads the trained model from data/pos_tagger_model.npz
tagger.get_tags(["I", "want", "to", "record", "a", "record"])
```
`PosTagger()` loads the saved model if there is one. Otherwise, it trains on the full Treebank sample and saves the result, which takes a moment, so create one and reuse it rather than constructing it per sentence. Pass `retrain=True` (or delete the file) after changing anything in `pos_tagger_training.py`, since a saved model won't pick up the change.

### `train_pos_tagger(tagged_sents, min_word_freq=MIN_WORD_FREQ, k=K)`
Builds the vocabulary, converts each `(word, tag)` pair into `(token, tag)`, and returns a trained `HiddenMarkovModel`. `tagged_sents` must be re-iterable (a list, or an NLTK corpus view), since it's walked once to build the vocabulary and again to train.

### `build_vocabulary(tagged_sents, min_word_freq=MIN_WORD_FREQ)`
Returns the sorted list of lowercased words seen at least `min_word_freq` times, with the unknown-word classes appended at the end.

### `word_to_token(word, known_words, is_first=False)`
Lowercases `word`, returning it if it's in `known_words` and its unknown-word class otherwise. `is_first` marks the first word of a sentence, so its capital letter isn't taken as a sign of a proper noun. `known_words` should be a `set` for fast lookups.

## Heteronym data (`find_h.py`)
An exploration script for connecting POS tags to pronunciations. It looks through CMUdict for words with more than one pronunciation, and groups them into:

- **Stress-shift heteronyms** — primary stress moves to a different syllable (record, present, object, permit)
- **Vowel-change heteronyms** — same stress pattern, different sounds (lead, wind, tear, bass)

It then downloads Google's WikipediaHomographData (cached in `data/wordids.tsv`), which ties each pronunciation of a homograph to a sense. Each CMUdict pronunciation is converted from ARPAbet to IPA and matched to its closest sense (by segment similarity, with a bonus for matching primary stress), and each sense is mapped to the Penn Treebank tags that select it — e.g. a "past tense" sense maps to `VBD`/`VBN`. The result is a list of `(word, phones, wordid, pos_tags)` rows: given a word and its tag, which CMUdict pronunciation to use.

Senses that differ only in meaning, not part of speech (*bass* the fish vs. *bass* the instrument), get no tags, since a POS tagger alone can't separate them.
