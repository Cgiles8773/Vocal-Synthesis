import random
from collections import Counter

from ..hidden_markov_models.hidden_markov_model import HiddenMarkovModel

POS_TAGS = (
    "CC",
    "CD",
    "DT",
    "EX",
    "FW",
    "IN",
    "JJ",
    "JJR",
    "JJS",
    "LS",
    "MD",
    "NN",
    "NNS",
    "NNP",
    "NNPS",
    "PDT",
    "POS",
    "PRP",
    "PRP$",
    "RB",
    "RBR",
    "RBS",
    "RP",
    "SYM",
    "TO",
    "UH",
    "VB",
    "VBD",
    "VBG",
    "VBN",
    "VBP",
    "VBZ",
    "WDT",
    "WP",
    "WP$",
    "WRB",
    # Punctuation and symbol tags, so the model learns e.g. that "." ends a sentence
    "#",
    "$",
    ",",
    ".",
    ":",
    "``",
    "''",
    "-LRB-",
    "-RRB-",
)

UNKNOWN_WORD = "<UNK>"
# Training words seen fewer than this many times are folded into <UNK> instead of getting their own vocabulary slot.
MIN_WORD_FREQ = 2

# Used to tune the smoothing for matrix B: emission probabilities
K = 0.1

# Treebank's tag for empty elements (traces like "*-1", "*T*-2", "0") that aren't spoken words.
EMPTY_ELEMENT_TAG = "-NONE-"


# Maps a raw word to the token the HMM observes: its lowercased form if it's in the vocabulary, otherwise <UNK>.
# known_words should be a set for fast lookups, e.g. set(hmm.observations).
def word_to_token(word: str, known_words: set) -> str:
    word = word.lower()
    return word if word in known_words else UNKNOWN_WORD


# Drops empty elements so they don't take vocabulary slots or break the transition counts around them.
def strip_empty_elements(sentence) -> list:
    return [(word, tag) for word, tag in sentence if tag != EMPTY_ELEMENT_TAG]


# Builds the emission-matrix vocabulary from a corpus.tagged_sents()-shaped iterable, i.e. an
# iterable of sentences, each sentence a list/sequence of (word, tag) pairs. tagged_sents gets
# walked twice over a full training run (once here, again in train_pos_tagger), so it needs
# to be re-iterable -- a list, or an NLTK corpus view like corpus.tagged_sents() -- not a
# one-shot generator.
def build_vocabulary(tagged_sents, min_word_freq: int = MIN_WORD_FREQ) -> list:
    word_counts = Counter(
        word.lower() for sentence in tagged_sents for word, _ in sentence
    )
    vocabulary = sorted(
        word for word, count in word_counts.items() if count >= min_word_freq
    )
    vocabulary.append(UNKNOWN_WORD)
    return vocabulary


# Trains an HMM whose states are Treebank POS tags and whose observations are vocabulary words.
# Empty elements (-NONE-) are stripped first; any other tag outside POS_TAGS is skipped by train_supervised.
# NOTE: In the future, changing matrix B into a sparse matrix (via scipy.sparse) may be worthwhile if memory becomes an issue.
def train_pos_tagger(
    tagged_sents, min_word_freq: int = MIN_WORD_FREQ, k: float = K
) -> HiddenMarkovModel:
    tagged_sents = [strip_empty_elements(sentence) for sentence in tagged_sents]
    vocabulary = build_vocabulary(tagged_sents, min_word_freq)
    known_words = set(vocabulary)
    labeled_sequences = (
        [(word_to_token(word, known_words), tag) for word, tag in sentence]
        for sentence in tagged_sents
    )
    return HiddenMarkovModel(POS_TAGS, vocabulary).train_supervised(
        labeled_sequences, k=k
    )


# Holds out part of the sentences so accuracy is measured on text the model never saw.
# Split before train_pos_tagger, so the vocabulary is built from training sentences only and
# words that only appear in the test set really are unknown to the model.
def split_sentences(
    tagged_sents, test_fraction: float = 0.1, seed: int = 0
) -> tuple[list, list]:
    sentences = list(tagged_sents)
    # Seeded shuffle, so the split is reproducible
    random.Random(seed).shuffle(sentences)
    cut = int(len(sentences) * (1 - test_fraction))
    return sentences[:cut], sentences[cut:]


# Tags every test sentence and compares against the gold tags.
# Returns token accuracy (the standard POS metric), accuracy on words the model maps to <UNK>,
# and the fraction of sentences tagged entirely correctly.
def evaluate(hmm: HiddenMarkovModel, test_sents) -> dict:
    known_words = set(hmm.observations)
    tokens = correct = 0
    unknown_tokens = unknown_correct = 0
    sentences = correct_sentences = 0

    for sentence in test_sents:
        sentence = strip_empty_elements(sentence)
        if not sentence:
            continue
        words, gold_tags = zip(*sentence)
        observed = [word_to_token(word, known_words) for word in words]
        state_ids, _ = hmm.decode(observed)
        predicted_tags = [hmm.states[i] for i in state_ids]

        sentence_correct = True
        for token, gold, predicted in zip(observed, gold_tags, predicted_tags):
            hit = gold == predicted
            tokens += 1
            correct += hit
            if token == UNKNOWN_WORD:
                unknown_tokens += 1
                unknown_correct += hit
            sentence_correct &= hit
        sentences += 1
        correct_sentences += sentence_correct

    return {
        "accuracy": correct / tokens if tokens else 0.0,
        "unknown_accuracy": unknown_correct / unknown_tokens if unknown_tokens else 0.0,
        "sentence_accuracy": correct_sentences / sentences if sentences else 0.0,
        "tokens": tokens,
        "unknown_tokens": unknown_tokens,
    }


if __name__ == "__main__":
    from nltk.corpus import treebank

    train_sents, test_sents = split_sentences(treebank.tagged_sents())
    hmm = train_pos_tagger(train_sents)

    print(
        f"pi: {hmm.pi.shape}, A: {hmm.A.shape}, B: {hmm.B.shape}, |V|: {len(hmm.observations)}"
    )

    results = evaluate(hmm, test_sents)
    print(
        f"Token accuracy: {results['accuracy']:.2%} ({results['tokens']} tokens)\n"
        f"Unknown-word accuracy: {results['unknown_accuracy']:.2%} ({results['unknown_tokens']} tokens)\n"
        f"Sentence accuracy: {results['sentence_accuracy']:.2%}"
    )
