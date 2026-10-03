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
    "<UNK>",
)

UNKNOWN_WORD = "<UNK>"
# Training words seen at most this many times are folded into <UNK> instead of getting their own vocabulary slot.
MIN_WORD_FREQ = 2

# Used to tune the smoothing for matrix B: emission probabilities
K = 0.1


# Maps a raw word to the token the HMM observes: its lowercased form if it's in the vocabulary, otherwise <UNK>.
# known_words should be a set for fast lookups, e.g. set(hmm.observations).
def word_to_token(word: str, known_words: set) -> str:
    word = word.lower()
    return word if word in known_words else UNKNOWN_WORD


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
# Tags outside POS_TAGS (punctuation, -NONE-, ...) are skipped by train_supervised.
# NOTE: In the future, changing matrix B into a sparse matrix (via scipy.sparse) may be worthwhile if memory becomes an issue.
def train_pos_tagger(
    tagged_sents, min_word_freq: int = MIN_WORD_FREQ, k: float = K
) -> HiddenMarkovModel:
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
