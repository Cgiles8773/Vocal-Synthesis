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


if __name__ == "__main__":
    from nltk.corpus import treebank

    hmm = train_pos_tagger(treebank.tagged_sents())

    print(
        f"pi: {hmm.pi.shape}, A: {hmm.A.shape}, B: {hmm.B.shape}, |V|: {len(hmm.observations)}"
    )
