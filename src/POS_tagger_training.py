from nltk.corpus import treebank as corpus
from numpy import ndarray, zeros

POS_TAGS = (
    "CC", "CD", "DT", "EX", "FW", "IN", "JJ", "JJR", "JJS", "LS", "MD",
    "NN", "NNS", "NNP", "NNPS", "PDT", "POS", "PRP", "PRP$", "RB", "RBR",
    "RBS", "RP", "SYM", "TO", "UH", "VB", "VBD", "VBG", "VBN", "VBP",
    "VBZ", "WDT", "WP", "WP$", "WRB",
)
TAG_TO_INDEX = {tag: i for i, tag in enumerate(POS_TAGS)}

UNKNOWN_WORD = "<UNK>"
VOCABULARY = sorted({word.lower() for word in corpus.words()})
WORD_TO_INDEX = {word: i for i, word in enumerate(VOCABULARY)}
WORD_TO_INDEX[UNKNOWN_WORD] = len(WORD_TO_INDEX)

def is_treebank_tag(tag) -> bool:
    return tag in TAG_TO_INDEX

def tag_to_index(tag) -> int:
    if not is_treebank_tag(tag):
        raise ValueError(f"'{tag}' is not a recognized treebank POS tag")
    return TAG_TO_INDEX[tag]

def word_to_index(word) -> int:
    return WORD_TO_INDEX.get(word.lower(), WORD_TO_INDEX[UNKNOWN_WORD])

# Initial probability distribution
# For the first tag in each sentece, count how often each tag appears as the first tag across all sentences in
# a corpus, divided by the total number of sentences in the corpus
def gen_init_dist() -> ndarray:
    pi = zeros((len(POS_TAGS),))
    for sentence in corpus.tagged_sents():
        first_tag = sentence[0][1]
        try:
            pi[tag_to_index(first_tag)] += 1
        except ValueError:
            continue
    pi /= pi.sum()
    return pi


# Transition probability matrix
# Walk through every tagged sentence, count every adjacent tag pair, and normalize each row so it sums to 1
def gen_transition_matrix() -> ndarray:
    A = zeros((len(POS_TAGS), len(POS_TAGS)))
    for sentence in corpus.tagged_sents():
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
def gen_emission_matrix() -> ndarray:

    return #B