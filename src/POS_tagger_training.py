from collections import Counter

from numpy import ndarray, zeros

POS_TAGS = (
    "CC", "CD", "DT", "EX", "FW", "IN", "JJ", "JJR", "JJS", "LS", "MD",
    "NN", "NNS", "NNP", "NNPS", "PDT", "POS", "PRP", "PRP$", "RB", "RBR",
    "RBS", "RP", "SYM", "TO", "UH", "VB", "VBD", "VBG", "VBN", "VBP",
    "VBZ", "WDT", "WP", "WP$", "WRB", "<UNK>"
)
TAG_TO_INDEX = {tag: i for i, tag in enumerate(POS_TAGS)}

UNKNOWN_WORD = "<UNK>"
# Training words seen at most this many times are folded into <UNK> instead of getting their own vocabulary slot.
MIN_WORD_FREQ = 2

# Used to tune the smoothing for matrix B: emission probabilities
K = 0.1

def is_treebank_tag(tag) -> bool:
    return tag in TAG_TO_INDEX

def tag_to_index(tag) -> int:
    if not is_treebank_tag(tag):
        raise ValueError(f"'{tag}' is not a recognized treebank POS tag")
    return TAG_TO_INDEX[tag]

def word_to_index(word: str, vocab_index: dict) -> int:
    return vocab_index.get(word.lower(), vocab_index[UNKNOWN_WORD])

# Builds the emission-matrix vocabulary from a corpus.tagged_sents()-shaped iterable, i.e. an
# iterable of sentences, each sentence a list/sequence of (word, tag) pairs. tagged_sents gets
# walked twice over a full training run (once here, again in gen_emission_matrix), so it needs
# to be re-iterable -- a list, or an NLTK corpus view like corpus.tagged_sents() -- not a
# one-shot generator.
def build_vocabulary(tagged_sents, min_word_freq: int = MIN_WORD_FREQ) -> tuple[list, dict]:
    word_counts = Counter(word.lower() for sentence in tagged_sents for word, _ in sentence)
    vocabulary = sorted(word for word, count in word_counts.items() if count >= min_word_freq)
    vocabulary.append(UNKNOWN_WORD)
    vocab_index = {word: i for i, word in enumerate(vocabulary)}
    return vocabulary, vocab_index

# Initial probability distribution
# For the first tag in each sentece, count how often each tag appears as the first tag across all sentences in
# a corpus, divided by the total number of sentences in the corpus
def gen_init_dist(tagged_sents) -> ndarray:
    pi = zeros((len(POS_TAGS),))
    for sentence in tagged_sents:
        first_tag = sentence[0][1]
        try:
            pi[tag_to_index(first_tag)] += 1
        except ValueError:
            continue
    pi /= pi.sum()
    return pi


# Transition probability matrix
# Walk through every tagged sentence, count every adjacent tag pair, and normalize each row so it sums to 1
def gen_transition_matrix(tagged_sents) -> ndarray:
    A = zeros((len(POS_TAGS), len(POS_TAGS)))
    for sentence in tagged_sents:
        for i in range(len(sentence) - 1):
            current_tag = sentence[i][1]
            next_tag = sentence[i + 1][1]
            try:
                A[tag_to_index(current_tag)][tag_to_index(next_tag)] += 1
            except ValueError:
                continue
    for row in A:
        total = row.sum()
        if total > 0:
            row /= total
    return A

# NOTE: In the future, changing matrix B into a sparse matrix (via scipy.sparse) may be worthwhile if memory becomes an issue.
def gen_emission_matrix(tagged_sents, vocabulary: list, vocab_index: dict) -> ndarray:
    B = zeros((len(POS_TAGS), len(vocabulary)))
    for sentence in tagged_sents:
        for word, tag in sentence:
            try:
                B[tag_to_index(tag)][word_to_index(word, vocab_index)] += 1
            except ValueError:
                continue
    # Add-k smoothing: B(tag, word) = (count(tag, word) + k) / (count(tag) + k*V)
    V = len(vocabulary)
    for row in B:
        total = row.sum() + K * V
        row += K
        row /= total
    return B


if __name__ == "__main__":
    from nltk.corpus import treebank

    tagged_sents = treebank.tagged_sents()
    vocabulary, vocab_index = build_vocabulary(tagged_sents)

    pi = gen_init_dist(tagged_sents)
    A = gen_transition_matrix(tagged_sents)
    B = gen_emission_matrix(tagged_sents, vocabulary, vocab_index)

    print(f"pi: {pi.shape}, A: {A.shape}, B: {B.shape}, |V|: {len(vocabulary)}")
